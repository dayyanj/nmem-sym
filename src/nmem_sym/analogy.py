"""
Analogy engine — finds structurally similar subgraphs across graph regions.

Given schemas discovered by schema_induction, the analogy engine compares
instances of the same schema to find cross-domain structural matches.
For example: [Metformin→treats→T2D] and [Insulin→treats→T1D] share the
"treats" schema but involve different entities — that's an analogy.

Scoring combines:
- Structural: edge pattern match quality (exact = 1.0)
- Semantic: embedding cosine similarity of aligned node pairs
- Weight: edge weight alignment across corresponding edges

Runs as a post-dreamstate hook (depends_on schema_induction).
Opt-in: NMEM_SYM_ANALOGY_ENABLED=1 (default off).
"""
import json
import logging
from dataclasses import dataclass, field
from itertools import combinations
from typing import TYPE_CHECKING

import asyncpg

from nmem_sym import config
from nmem_sym.schema_induction import get_active_schemas
from nmem_sym.viz_events import viz_emit
from nmem_sym.drive_events import drive_emit

if TYPE_CHECKING:
    from nmem_sym.api import SymbolGraph
    from nmem_sym.bridge import SymbolBridge

log = logging.getLogger(__name__)

ANALOGIES_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS symbol_analogies (
    id               BIGSERIAL PRIMARY KEY,
    schema_id        BIGINT REFERENCES symbol_schemas(id),
    source_nodes     JSONB NOT NULL DEFAULT '[]',
    source_edges     JSONB NOT NULL DEFAULT '[]',
    target_nodes     JSONB NOT NULL DEFAULT '[]',
    target_edges     JSONB NOT NULL DEFAULT '[]',
    alignment        JSONB NOT NULL DEFAULT '{}',
    structural_score FLOAT NOT NULL DEFAULT 0.0,
    semantic_score   FLOAT NOT NULL DEFAULT 0.0,
    weight_score     FLOAT NOT NULL DEFAULT 0.0,
    overall_score    FLOAT NOT NULL DEFAULT 0.0,
    status           TEXT NOT NULL DEFAULT 'candidate',
    created_at       TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    confirmed_at     TIMESTAMP WITH TIME ZONE,
    metadata         JSONB NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_analogies_schema
    ON symbol_analogies (schema_id) WHERE status != 'rejected';
CREATE INDEX IF NOT EXISTS idx_analogies_score
    ON symbol_analogies (overall_score DESC) WHERE status != 'rejected';
"""


@dataclass
class AnalogyCandidate:
    """A potential structural analogy between two subgraph instances."""
    schema_id: int
    schema_name: str
    source_nodes: list[int]
    source_edges: list[int]
    target_nodes: list[int]
    target_edges: list[int]
    alignment: dict[int, int]  # source_node_id → target_node_id
    structural_score: float = 0.0
    semantic_score: float = 0.0
    weight_score: float = 0.0
    overall_score: float = 0.0


# ── Core algorithms ───────────────────────────────────────────


async def find_analogies_for_schema(
    pool: asyncpg.Pool,
    schema: dict,
) -> list[AnalogyCandidate]:
    """Find analogous subgraph pairs within a single schema's instances.

    Groups instances by whether they share nodes (disjoint = potential analogy).
    Scores each disjoint pair by structural + semantic + weight similarity.
    """
    instances = schema.get('instance_ids', [])
    if len(instances) < 2:
        return []

    # Extract valid instances with path_nodes
    valid = []
    for inst in instances:
        nodes = inst.get('path_nodes', [])
        edges = inst.get('path_edges', [])
        if nodes and len(nodes) >= 2:
            valid.append({'nodes': nodes, 'edges': edges})

    if len(valid) < 2:
        return []

    candidates = []

    # Compare all pairs of instances (bounded by instance count ≤ 100)
    for a, b in combinations(valid[:50], 2):  # cap at 50 to bound O(n²)
        # Check disjointness — instances that share nodes are not analogies
        a_nodes = set(a['nodes'])
        b_nodes = set(b['nodes'])
        if a_nodes & b_nodes:
            continue  # shared nodes = same scenario, not analogy

        # Build alignment: position-based (node at position i maps to position i)
        alignment = {}
        for i, (an, bn) in enumerate(zip(a['nodes'], b['nodes'])):
            alignment[an] = bn

        candidate = AnalogyCandidate(
            schema_id=schema['id'],
            schema_name=schema['name'],
            source_nodes=a['nodes'],
            source_edges=a['edges'],
            target_nodes=b['nodes'],
            target_edges=b['edges'],
            alignment=alignment,
            structural_score=1.0,  # exact schema match = perfect structural score
        )

        # Score semantic similarity (embedding-based)
        candidate.semantic_score = await _score_semantic(pool, a['nodes'], b['nodes'])

        # Fix B (investigation-dedup-analogy-waste.md): near-duplicate guard.
        # A pair whose aligned nodes are near-identical is the same scenario
        # spelled two ways, not a cross-domain analogy — but _score_semantic
        # *rewards* it, so these would rank highest and crowd the per-cycle cap.
        # Reject before the (cheap) weight query to save the round-trip.
        if candidate.semantic_score > config.settings.analogy_max_aligned_sim:
            continue
        # The ID-based disjointness test above cannot see that two nodes are
        # near-duplicates. Clustering can: it links such pairs with a
        # `related_to` alias edge. If any aligned pair is so linked, this
        # "analogy" is a duplicate the disjointness test let through.
        if config.settings.analogy_reject_alias_pairs and await _aligned_pair_is_aliased(
            pool, a['nodes'], b['nodes']
        ):
            continue

        # Score weight alignment
        candidate.weight_score = await _score_weights(pool, a['edges'], b['edges'])

        # Compute overall score
        candidate.overall_score = (
            config.ANALOGY_STRUCTURAL_WEIGHT * candidate.structural_score +
            config.ANALOGY_SEMANTIC_WEIGHT * candidate.semantic_score +
            config.ANALOGY_WEIGHT_WEIGHT * candidate.weight_score
        )

        if candidate.overall_score >= config.settings.analogy_min_score:
            candidates.append(candidate)

    candidates.sort(key=lambda c: c.overall_score, reverse=True)
    return candidates[:config.settings.analogy_max_per_cycle]


async def _score_semantic(
    pool: asyncpg.Pool,
    source_nodes: list[int],
    target_nodes: list[int],
) -> float:
    """Score semantic similarity between aligned node pairs using embeddings."""
    if not source_nodes or not target_nodes:
        return 0.0

    pairs = list(zip(source_nodes, target_nodes))
    if not pairs:
        return 0.0

    total_sim = 0.0
    valid_count = 0

    for src_id, tgt_id in pairs:
        row = await pool.fetchrow("""
            SELECT 1 - (a.embedding <=> b.embedding) AS similarity
            FROM symbol_nodes a, symbol_nodes b
            WHERE a.id = $1 AND b.id = $2
              AND a.embedding IS NOT NULL AND b.embedding IS NOT NULL
        """, src_id, tgt_id)

        if row and row['similarity'] is not None:
            total_sim += max(0.0, float(row['similarity']))
            valid_count += 1

    return total_sim / valid_count if valid_count > 0 else 0.0


async def _aligned_pair_is_aliased(
    pool: asyncpg.Pool,
    source_nodes: list[int],
    target_nodes: list[int],
) -> bool:
    """True if any position-aligned (source_i, target_i) pair is joined by a
    `related_to` alias edge in either direction.

    Position-aligned via unnest of the two id arrays as (a, b) tuples, so this
    only matches the pairs the analogy actually aligns — not any src×tgt cross
    product. Used by Fix B to drop near-duplicate scenarios the ID-based
    disjointness test admits.
    """
    if not source_nodes or not target_nodes:
        return False
    row = await pool.fetchrow(
        """
        SELECT 1
        FROM unnest($1::bigint[], $2::bigint[]) AS p(a, b)
        JOIN symbol_edges e
          ON (e.source_id = p.a AND e.target_id = p.b)
          OR (e.source_id = p.b AND e.target_id = p.a)
        WHERE e.edge_type = 'related_to'
        LIMIT 1
        """,
        list(source_nodes), list(target_nodes),
    )
    return row is not None


async def _score_weights(
    pool: asyncpg.Pool,
    source_edges: list[int],
    target_edges: list[int],
) -> float:
    """Score edge weight alignment between corresponding edge pairs."""
    if not source_edges or not target_edges:
        return 0.5  # neutral when no edges to compare

    pairs = list(zip(source_edges, target_edges))
    if not pairs:
        return 0.5

    total_score = 0.0
    valid_count = 0

    for src_eid, tgt_eid in pairs:
        row = await pool.fetchrow("""
            SELECT a.weight AS aw, b.weight AS bw
            FROM symbol_edges a, symbol_edges b
            WHERE a.id = $1 AND b.id = $2
        """, src_eid, tgt_eid)

        if row:
            total_score += max(0.0, 1.0 - abs(float(row['aw']) - float(row['bw'])))
            valid_count += 1

    return total_score / valid_count if valid_count > 0 else 0.5


# ── Storage ───────────────────────────────────────────────────


async def store_analogy(pool: asyncpg.Pool, candidate: AnalogyCandidate) -> int | None:
    """Store a discovered analogy — IDEMPOTENT per (schema, source-set, target-set).

    T067: analogy discovery is deterministic, so every pass re-found the SAME pairs; the prior
    unconditional INSERT accumulated duplicate rows AND re-emitted ``analogy.found`` each time (a
    spurious novelty signal that re-fires the drive on nothing new). We now coalesce on the node
    SETS (order-independent — a re-discovery may enumerate the same nodes in a different order):
    if a non-rejected analogy already covers this (schema, {source}, {target}), refresh its score and
    return ``None`` (nothing NEW to announce) — the caller gates its viz emit + "found N analogies"
    count on a truthy return, so this suppresses the re-announcement AND the over-count for a
    re-discovery. Only a genuinely new pairing inserts, emits ``analogy.found``, and returns its id."""
    try:
        src = sorted(candidate.source_nodes or [])
        tgt = sorted(candidate.target_nodes or [])
        # Existing non-rejected analogy for this schema whose node SETS match (JSONB order-insensitive
        # containment both ways == set equality): refresh its score (the graph may have shifted) but
        # do NOT re-announce it as novel.
        existing = await pool.fetchrow(
            """
            SELECT id FROM symbol_analogies
            WHERE schema_id = $1 AND status <> 'rejected'
              AND source_nodes @> $2::jsonb AND source_nodes <@ $2::jsonb
              AND target_nodes @> $3::jsonb AND target_nodes <@ $3::jsonb
            ORDER BY id ASC LIMIT 1
            """,
            candidate.schema_id, json.dumps(src), json.dumps(tgt),
        )
        if existing:
            await pool.execute(
                "UPDATE symbol_analogies SET overall_score = $2 WHERE id = $1",
                existing["id"], candidate.overall_score)
            return None                  # re-seen → refresh score only; NOT novel (no emit, no count)

        row = await pool.fetchrow("""
            INSERT INTO symbol_analogies
                (schema_id, source_nodes, source_edges, target_nodes, target_edges,
                 alignment, structural_score, semantic_score, weight_score, overall_score)
            VALUES ($1, $2::jsonb, $3::jsonb, $4::jsonb, $5::jsonb,
                    $6::jsonb, $7, $8, $9, $10)
            RETURNING id
        """,
            candidate.schema_id,
            json.dumps(candidate.source_nodes),
            json.dumps(candidate.source_edges),
            json.dumps(candidate.target_nodes),
            json.dumps(candidate.target_edges),
            json.dumps({str(k): v for k, v in candidate.alignment.items()}),
            candidate.structural_score,
            candidate.semantic_score,
            candidate.weight_score,
            candidate.overall_score,
        )
        if row:
            await drive_emit('analogy.found', {
                'analogy_id': row['id'],
                'schema_id': candidate.schema_id,
                'score': candidate.overall_score,
            })
        return row['id'] if row else None
    except Exception as e:
        log.warning("Failed to store analogy: %s", e)
        return None


async def get_analogies_for_nodes(pool: asyncpg.Pool, node_ids: list[int]) -> list[dict]:
    """Find analogies where source or target nodes overlap with given node IDs."""
    if not node_ids:
        return []

    # Build a JSONB array of node IDs for containment check.
    # JSONB @> checks if the array contains any of the given IDs as numbers.
    node_ids_jsonb = json.dumps(node_ids[:20])  # cap to prevent query explosion

    # The prior version used `jsonb_array_elements(...) AS needle` and then
    # `needle::bigint`, which fails at runtime because `needle` was the table
    # alias, not a column. jsonb_array_elements_text() returns SETOF text;
    # aliased as `AS t(needle)` gives a text column named `needle` that casts
    # directly to bigint. Caught by codex peer review.
    rows = await pool.fetch("""
        SELECT a.id, a.schema_id, s.name AS schema_name,
               a.source_nodes, a.target_nodes, a.alignment,
               a.overall_score, a.status
        FROM symbol_analogies a
        JOIN symbol_schemas s ON s.id = a.schema_id
        WHERE a.status != 'rejected'
          AND EXISTS (
              SELECT 1 FROM jsonb_array_elements_text($1::jsonb) AS t(needle)
              WHERE a.source_nodes @> jsonb_build_array(needle::bigint)
                 OR a.target_nodes @> jsonb_build_array(needle::bigint)
          )
        ORDER BY a.overall_score DESC
        LIMIT 5
    """, node_ids_jsonb)

    return [{
        'id': r['id'],
        'schema_id': r['schema_id'],
        'schema_name': r['schema_name'],
        'source_nodes': r['source_nodes'] if isinstance(r['source_nodes'], list) else json.loads(r['source_nodes']),
        'target_nodes': r['target_nodes'] if isinstance(r['target_nodes'], list) else json.loads(r['target_nodes']),
        'overall_score': float(r['overall_score']),
        'status': r['status'],
    } for r in rows]


async def confirm_analogy(pool: asyncpg.Pool, analogy_id: int) -> bool:
    """Promote a candidate analogy to `confirmed` (T068). Idempotent and safe:

    Guarded on `status = 'candidate'`, so it never resurrects a rejected analogy and a
    second confirm is a no-op. Returns True only on the REAL candidate→confirmed transition
    (so a caller can count genuine confirmations). Analogies confirm by USE — the echo pass
    calls this for analogies the produced answer actually referenced on a positive turn —
    and `confirmed` analogies are the ones retention keeps rather than ageing out."""
    updated = await pool.execute(
        "UPDATE symbol_analogies SET status = 'confirmed', confirmed_at = NOW() "
        "WHERE id = $1 AND status = 'candidate'",
        int(analogy_id),
    )
    return isinstance(updated, str) and not updated.endswith(" 0")


async def analogy_stats(pool: asyncpg.Pool) -> dict:
    """Return analogy statistics."""
    total = await pool.fetchval("SELECT count(*) FROM symbol_analogies WHERE status != 'rejected'")
    confirmed = await pool.fetchval("SELECT count(*) FROM symbol_analogies WHERE status = 'confirmed'")
    avg_score = await pool.fetchval(
        "SELECT COALESCE(avg(overall_score), 0) FROM symbol_analogies WHERE status != 'rejected'"
    )
    return {
        'total_analogies': total,
        'confirmed_analogies': confirmed,
        'avg_score': round(float(avg_score), 3),
    }


# ── Plugin class ──────────────────────────────────────────────


class AnalogyPlugin:
    """Analogy engine plugin for nmem-sym.

    Hooks into dreamstate via register_post_dreamstate (depends_on schema_induction).
    """

    def __init__(self, graph: "SymbolGraph"):
        self._graph = graph

    async def setup(self):
        """Create tables if needed (idempotent)."""
        await self._graph.pool.execute(ANALOGIES_TABLE_SQL)
        log.info("Analogy engine: tables ready")

    def register_dreamstate(self, bridge: "SymbolBridge"):
        """Register as a post-dreamstate hook (after schema_induction)."""
        bridge.register_post_dreamstate(
            "analogy_search",
            self._dreamstate_analogy,
            depends_on="schema_induction",
        )
        log.info("Analogy engine: registered dreamstate hook (depends_on schema_induction)")

    async def _dreamstate_analogy(self):
        """Run analogy search during dreamstate."""
        pool = self._graph.pool
        schemas = await get_active_schemas(pool)

        if not schemas:
            log.debug("Analogy search: no active schemas")
            return

        total_analogies = 0

        for schema in schemas:
            candidates = await find_analogies_for_schema(pool, schema)

            for candidate in candidates:
                analogy_id = await store_analogy(pool, candidate)
                if analogy_id:
                    total_analogies += 1

                    # Resolve labels for viz
                    source_labels = await _resolve_labels(pool, candidate.source_nodes)
                    target_labels = await _resolve_labels(pool, candidate.target_nodes)

                    await viz_emit('analogy.found', {
                        'analogy_id': analogy_id,
                        'schema_name': candidate.schema_name,
                        'source_labels': source_labels,
                        'target_labels': target_labels,
                        'overall_score': round(candidate.overall_score, 3),
                    })

        log.info("Analogy search: found %d analogies across %d schemas",
                total_analogies, len(schemas))


async def _resolve_labels(pool: asyncpg.Pool, node_ids: list[int]) -> list[str]:
    """Resolve node IDs to labels."""
    if not node_ids:
        return []
    rows = await pool.fetch(
        "SELECT id, label FROM symbol_nodes WHERE id = ANY($1::bigint[])",
        node_ids,
    )
    label_map = {r['id']: r['label'] for r in rows}
    return [label_map.get(nid, '?') for nid in node_ids]
