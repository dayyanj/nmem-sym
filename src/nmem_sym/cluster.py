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

import asyncpg

from nmem_sym import config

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


async def find_similar_pairs(pool: asyncpg.Pool, threshold: float) -> list[dict]:
    """Find all active node pairs above similarity threshold."""
    rows = await pool.fetch(
        """
        SELECT a.id AS id_a, a.label AS label_a, a.node_type AS type_a,
               a.groundedness AS ground_a,
               b.id AS id_b, b.label AS label_b, b.node_type AS type_b,
               b.groundedness AS ground_b,
               1 - (a.embedding <=> b.embedding) AS similarity
        FROM symbol_nodes a, symbol_nodes b
        WHERE a.id < b.id
          AND NOT a.archived AND NOT b.archived
          AND 1 - (a.embedding <=> b.embedding) > $1
        ORDER BY similarity DESC
        """,
        threshold,
    )
    return [dict(r) for r in rows]


async def merge_nodes(pool: asyncpg.Pool, keep_id: int, remove_id: int, dry_run: bool):
    """Merge remove_id into keep_id: rewire edges, combine metadata, archive removed."""
    if dry_run:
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
    # Archive removed node
    await pool.execute(
        "UPDATE symbol_nodes SET archived = TRUE, updated_at = NOW() WHERE id = $1",
        remove_id,
    )


async def create_alias_edge(pool: asyncpg.Pool, id_a: int, id_b: int, similarity: float, dry_run: bool):
    """Create a related_to edge between similar but distinct nodes."""
    if dry_run:
        return
    await pool.execute(
        """
        INSERT INTO symbol_edges (source_id, target_id, edge_type, weight, confidence, groundedness)
        VALUES ($1, $2, 'related_to', $3, $3, 1)
        ON CONFLICT (source_id, target_id, edge_type) DO UPDATE SET
            weight = GREATEST(symbol_edges.weight, $3),
            updated_at = NOW()
        """,
        id_a, id_b, similarity,
    )


async def run_clustering(
    merge_threshold: float = config.MERGE_THRESHOLD,
    alias_threshold: float = config.ALIAS_THRESHOLD,
    dry_run: bool = False,
    db_dsn: str | None = None,
):
    dsn = db_dsn or config.DB_DSN
    if not dsn:
        raise ValueError("db_dsn required — set NMEM_SYM_DB_DSN or pass explicitly")
    pool = await asyncpg.create_pool(dsn)

    node_count = await pool.fetchval("SELECT COUNT(*) FROM symbol_nodes WHERE NOT archived")
    edge_count = await pool.fetchval("SELECT COUNT(*) FROM symbol_edges")
    log.info(f"Before: {node_count} active nodes, {edge_count} edges")

    pairs = await find_similar_pairs(pool, alias_threshold)
    log.info(f"Found {len(pairs)} pairs above {alias_threshold} similarity")

    merge_pairs = [p for p in pairs if p["similarity"] >= merge_threshold]
    alias_pairs = [p for p in pairs if alias_threshold <= p["similarity"] < merge_threshold]

    # Cluster with union-find (skip temporal nodes — date embeddings are too similar)
    SKIP_MERGE_TYPES = {"temporal", "event"}
    uf = UnionFind()
    for p in merge_pairs:
        if p["type_a"] == p["type_b"] and p["type_a"] not in SKIP_MERGE_TYPES:
            uf.union(p["id_a"], p["id_b"])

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
