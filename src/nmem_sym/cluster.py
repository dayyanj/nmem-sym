"""
Entity Resolution via Embedding Clustering

Finds near-duplicate nodes using cosine similarity on embeddings,
merges them using union-find. Below-merge pairs get alias edges.

Usage:
    python -m nmem_sym.cluster [--merge-threshold 0.90] [--dry-run]
"""
import argparse
import asyncio
import logging
from collections import defaultdict
from datetime import datetime

import asyncpg

from nmem_sym import config
from nmem_sym.graph import normalize_label
from nmem_sym.viz_events import viz_emit

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


class UnionFind:
    """Disjoint set for clustering nodes."""
    def __init__(self):
        self.parent: dict[int, int] = {}
        self.rank: dict[int, int] = {}

    def find(self, x: int) -> int:
        if x not in self.parent:
            self.parent[x] = x
            self.rank[x] = 0
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x: int, y: int):
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return
        if self.rank[rx] < self.rank[ry]:
            rx, ry = ry, rx
        self.parent[ry] = rx
        if self.rank[rx] == self.rank[ry]:
            self.rank[rx] += 1

    def clusters(self) -> dict[int, list[int]]:
        groups: dict[int, list[int]] = defaultdict(list)
        for x in self.parent:
            groups[self.find(x)].append(x)
        return {root: members for root, members in groups.items() if len(members) > 1}


async def find_similar_pairs(
    pool: asyncpg.Pool, threshold: float,
    since: datetime | None = None,
    knn_k: int = 20,
) -> list[dict]:
    """Find active node pairs above similarity threshold using KNN.

    Uses pgvector HNSW index via LATERAL + ORDER BY for O(K·log N) per
    seed node instead of O(N²) cross-join.

    Incremental: if ``since`` is provided, only seeds are nodes created
    after that timestamp — their K nearest neighbors are found via index.
    Full mode (since=None): all nodes are seeds (first run / cold start).
    """
    # Build seed set: new nodes only (incremental) or all (cold start)
    if since is not None:
        seed_filter = "AND created_at > $3"
        params = [threshold, knn_k, since]
    else:
        seed_filter = ""
        params = [threshold, knn_k]

    query = f"""
        WITH seeds AS (
            SELECT id, label, node_type, groundedness, embedding
            FROM symbol_nodes
            WHERE NOT archived {seed_filter}
        )
        SELECT DISTINCT ON (LEAST(s.id, nb.id), GREATEST(s.id, nb.id))
               s.id AS id_a, s.label AS label_a, s.node_type AS type_a,
               s.groundedness AS ground_a,
               nb.id AS id_b, nb.label AS label_b, nb.node_type AS type_b,
               nb.groundedness AS ground_b,
               1 - (s.embedding <=> nb.embedding) AS similarity
        FROM seeds s
        CROSS JOIN LATERAL (
            SELECT id, label, node_type, groundedness, embedding
            FROM symbol_nodes
            WHERE NOT archived AND id != s.id
            ORDER BY embedding <=> s.embedding
            LIMIT $2
        ) nb
        WHERE 1 - (s.embedding <=> nb.embedding) > $1
        ORDER BY LEAST(s.id, nb.id), GREATEST(s.id, nb.id),
                 similarity DESC
    """
    rows = await pool.fetch(query, *params)
    # Re-sort by similarity descending (DISTINCT ON resets ordering)
    result = sorted([dict(r) for r in rows], key=lambda x: x["similarity"], reverse=True)
    return result


async def merge_nodes(pool: asyncpg.Pool, keep_id: int, remove_id: int, dry_run: bool):
    """Merge remove_id into keep_id: rewire edges, combine metadata, archive removed."""
    if dry_run:
        return

    # Curated-plasticity guardrail (docs/integrated-agency-plasticity-design.md): never merge/archive a
    # FOUNDATIONAL node (identity / self-model / pinned) — merging soft-archives one side, which is a
    # form of weakening. Single choke-point (also guards direct callers + the deliberate `consolidate`
    # verb). Inert until foundational.recompute_foundational marks nodes → byte-identical when off.
    #
    # Self-model nodes (node_type LIKE 'self%') have their OWN dedup path (self_model backfill /
    # opposite-verdict retirement, a direct UPDATE — not this function); they must never be
    # ENTITY-merged by prose-label similarity. The foundational guard covered them incidentally, but
    # under `foundational_self_requires_anchor` a derived self node is no longer foundational, so guard
    # the self node_type explicitly here. No-op when the flag is off (such nodes are already
    # foundational → `f` is true), so OFF stays byte-identical. (node_type is authoritative for self
    # nodes — all are self_* — so it needs no normalized_label belt-and-suspenders.)
    guard = await pool.fetchrow(
        "SELECT bool_or(is_foundational) AS f, bool_or(node_type LIKE 'self%') AS s "
        "FROM symbol_nodes WHERE id = ANY($1::bigint[])",
        [keep_id, remove_id])
    if guard and (guard["f"] or guard["s"]):
        log.info("[cluster] refusing merge touching a foundational/self-model node (keep=%s remove=%s)",
                 keep_id, remove_id)
        return

    # Rewire outgoing edges
    await pool.execute(
        """
        UPDATE symbol_edges SET source_id = $1, updated_at = NOW()
        WHERE source_id = $2
          AND NOT EXISTS (
            SELECT 1 FROM symbol_edges e2
            WHERE e2.source_id = $1 AND e2.target_id = symbol_edges.target_id
              AND e2.edge_type = symbol_edges.edge_type
          )
        """,
        keep_id, remove_id,
    )
    # Rewire incoming edges
    await pool.execute(
        """
        UPDATE symbol_edges SET target_id = $1, updated_at = NOW()
        WHERE target_id = $2
          AND NOT EXISTS (
            SELECT 1 FROM symbol_edges e2
            WHERE e2.target_id = $1 AND e2.source_id = symbol_edges.source_id
              AND e2.edge_type = symbol_edges.edge_type
          )
        """,
        keep_id, remove_id,
    )
    # Delete leftover edges that couldn't be rewired (duplicates)
    await pool.execute(
        "DELETE FROM symbol_edges WHERE source_id = $1 OR target_id = $1",
        remove_id,
    )
    # Merge groundedness + source_ids + aliases
    await pool.execute(
        """
        UPDATE symbol_nodes SET
            groundedness = groundedness + (SELECT groundedness FROM symbol_nodes WHERE id = $2),
            source_ids = source_ids || (SELECT source_ids FROM symbol_nodes WHERE id = $2),
            metadata = jsonb_set(
                COALESCE(metadata, '{}'::jsonb),
                '{aliases}',
                COALESCE(metadata->'aliases', '[]'::jsonb) ||
                    to_jsonb((SELECT label FROM symbol_nodes WHERE id = $2))
            ),
            updated_at = NOW()
        WHERE id = $1
        """,
        keep_id, remove_id,
    )
    # Archive removed node (unchanged — the mandatory step; byte-identical when the feature is off)
    await pool.execute(
        "UPDATE symbol_nodes SET archived = TRUE, updated_at = NOW() WHERE id = $1",
        remove_id,
    )
    # §12.x: competence CONSOLIDATES with the graph. Gated on the scoped-competence flag and fully
    # guarded (its own statement, off the mandatory archive) so it can NEVER abort the merge and is
    # byte-identical when off. (1) stamp merged_into so scope resolvers follow the absorbed node to
    # the survivor; (2) fold its scoped-competence rows into keep_id (additive, atomic).
    if config.settings.metacog_scoped_competence_enabled:
        try:
            await pool.execute(
                "UPDATE symbol_nodes SET metadata = jsonb_set(COALESCE(metadata, '{}'::jsonb), "
                "'{merged_into}', to_jsonb($2::bigint)) WHERE id = $1",
                remove_id, keep_id)
            from nmem_sym.capability import merge_scoped_capability
            await merge_scoped_capability(pool, keep_id, remove_id)
        except Exception as e:  # noqa: BLE001
            log.debug("merge_nodes: competence consolidation failed (non-fatal): %s", e)
    await viz_emit("cluster.merged", {"kept_id": keep_id, "merged_id": remove_id})
    # Item 6 (retirement): the merged node is now archived (soft-deleted — REST filters
    # `WHERE NOT archived`, so it won't reload). Announce it so the viz retires the husk live
    # (fade+shrink+remove) instead of leaving it stranded until a refresh. Emitted AFTER
    # cluster.merged so the merge-trail handler still sees the node before it fades. The viz
    # consumes `node.removed {id}`; fire-and-forget + no-op when viz is disabled.
    await viz_emit("node.removed", {"id": remove_id})


async def create_alias_edge(pool: asyncpg.Pool, id_a: int, id_b: int, similarity: float, dry_run: bool):
    """Create a related_to edge between similar but distinct nodes."""
    if dry_run:
        return
    await pool.execute(
        """
        INSERT INTO symbol_edges (source_id, target_id, edge_type, weight, confidence, groundedness)
        VALUES ($1, $2, 'related_to', $3, $3, 1)
        ON CONFLICT (source_id, target_id, edge_type) DO UPDATE SET
            -- T116/T064: `weight` is PLASTICITY-owned once the edge exists (apply_ltp raises it,
            -- apply_ltd lowers it toward the floor). Re-running clustering on the same pair must NOT
            -- restore an LTD-weakened `related_to` edge to its similarity — that erased what negative
            -- outcomes had learned (`related_to` is plasticity-reachable: activation's default
            -- edge_type_filter=None traverses it). Corroboration from a higher similarity rides on
            -- `confidence`; groundedness is NOT bumped (re-finding the same similarity pair is not new
            -- evidence — the same non-idempotent inflation the self-model edge had).
            confidence = GREATEST(symbol_edges.confidence, $3),
            updated_at = NOW()
        """,
        id_a, id_b, similarity,
    )
    await viz_emit("cluster.alias", {"a_id": id_a, "b_id": id_b})


async def run_clustering(
    merge_threshold: float = config.MERGE_THRESHOLD,
    alias_threshold: float = config.ALIAS_THRESHOLD,
    dry_run: bool = False,
    db_dsn: str | None = None,
    since: datetime | None = None,
):
    dsn = db_dsn or config.settings.db_dsn
    if not dsn:
        raise ValueError("db_dsn required — set NMEM_SYM_DB_DSN or pass explicitly")
    pool = await asyncpg.create_pool(dsn)

    node_count = await pool.fetchval("SELECT COUNT(*) FROM symbol_nodes WHERE NOT archived")
    edge_count = await pool.fetchval("SELECT COUNT(*) FROM symbol_edges")
    log.info(f"Before: {node_count} active nodes, {edge_count} edges")

    pairs = await find_similar_pairs(
        pool, alias_threshold, since=since, knn_k=config.settings.cluster_knn_k
    )
    mode = "incremental" if since is not None else "full rescan"
    log.info(f"Found {len(pairs)} pairs above {alias_threshold} similarity ({mode}, knn_k={config.settings.cluster_knn_k})")

    # Cluster with union-find. Lexical-equality merge gate
    # (investigation-dedup-analogy-waste.md): embedding similarity alone
    # collapses distinct entities and antonyms even at >=0.90 cosine — e.g.
    # curiosity_signal_3160 vs curiosity_signal_30162, "stuck" vs "not stuck",
    # "accuracy: 0%" vs "1%" — because digit/negation differences barely move
    # the vector. So a high-similarity pair only MERGES when its labels are
    # lexically equal under normalize_label (which preserves digits); otherwise
    # it falls through to an alias edge. The temporal/event skip is kept as an
    # extra guard, though lexical equality already protects occurrence identity.
    SKIP_MERGE_TYPES = {"temporal", "event"}
    uf = UnionFind()
    # Track which pairs we actually merged so the alias path can pick
    # up everything else above the alias threshold. Bug fix for the
    # entity-resolution dead zone (docs/issue-clustering-dead-zone.md):
    # pre-fix a pair at similarity ≥ merge_threshold with mismatched
    # node_type or with type in SKIP_MERGE_TYPES failed the type guard
    # (no merge) AND was excluded from `alias_pairs` by the previous
    # `< merge_threshold` upper bound (no alias edge either). The pair
    # fell through both branches and no edge was ever created between
    # the two nodes, so `detect_structural_holes` re-flagged them on
    # every cycle, generating unresolvable curiosity signals.
    #
    # Fix: make the two branches exhaustive over `pairs`. Anything at
    # or above alias_threshold that wasn't actually merged becomes an
    # alias — even at ≥ merge_threshold — so at minimum every pair the
    # system considered similar gets some edge between the nodes.
    merged_keys: set[tuple[int, int]] = set()
    for p in [pair for pair in pairs if pair["similarity"] >= merge_threshold]:
        if (
            p["type_a"] == p["type_b"]
            and p["type_a"] not in SKIP_MERGE_TYPES
            and normalize_label(p["label_a"]) == normalize_label(p["label_b"])
        ):
            uf.union(p["id_a"], p["id_b"])
            merged_keys.add((p["id_a"], p["id_b"]))

    # Everything above alias_threshold that didn't get merged (either
    # because it was below merge_threshold in the first place, or above
    # it but failed the type guard / hit SKIP_MERGE_TYPES) becomes an
    # alias edge.
    alias_pairs = [
        p for p in pairs
        if p["similarity"] >= alias_threshold
        and (p["id_a"], p["id_b"]) not in merged_keys
    ]

    clusters = uf.clusters()
    log.info(f"\nMerge clusters (threshold={merge_threshold}):")
    merged = 0
    for root, members in clusters.items():
        nodes = await pool.fetch(
            "SELECT id, label, node_type, groundedness FROM symbol_nodes WHERE id = ANY($1)",
            members,
        )
        nodes = sorted(nodes, key=lambda n: (-n["groundedness"], len(n["label"])))
        keeper = nodes[0]
        for r in nodes[1:]:
            log.info(f"  [{keeper['label']}] ← merge ← [{r['label']}]")
            await merge_nodes(pool, keeper["id"], r["id"], dry_run)
            merged += 1

    log.info(f"\nAlias edges ({alias_threshold}-{merge_threshold}):")
    aliases = 0
    for p in alias_pairs:
        log.info(f"  [{p['label_a']}] ↔ [{p['label_b']}] (sim={p['similarity']:.3f})")
        await create_alias_edge(pool, p["id_a"], p["id_b"], p["similarity"], dry_run)
        aliases += 1

    node_count = await pool.fetchval("SELECT COUNT(*) FROM symbol_nodes WHERE NOT archived")
    edge_count = await pool.fetchval("SELECT COUNT(*) FROM symbol_edges")
    prefix = "[DRY RUN] " if dry_run else ""
    log.info(f"\n{prefix}Merged: {merged}, Aliases: {aliases}")
    log.info(f"{prefix}After: {node_count} active nodes, {edge_count} edges")

    await pool.close()


def main():
    parser = argparse.ArgumentParser(description="Cluster and merge similar symbol nodes")
    parser.add_argument("--merge-threshold", type=float, default=config.MERGE_THRESHOLD)
    parser.add_argument("--alias-threshold", type=float, default=config.ALIAS_THRESHOLD)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--db-dsn", type=str, help="Database DSN")
    args = parser.parse_args()
    asyncio.run(run_clustering(args.merge_threshold, args.alias_threshold, args.dry_run, args.db_dsn))


if __name__ == "__main__":
    main()
