"""
Schema induction — discovers recurring edge patterns and promotes them to
abstract templates.

When the graph accumulates 50 instances of [drug]→treats→[condition]→causes→[symptom],
this module recognizes "treatment-side-effect" as a reusable schema. Schemas enable:
1. Gap-guided exploration: find partial schema matches and fill in missing positions
2. Analogy search: find structurally similar subgraphs via shared schemas
3. Schema-guided prediction: boost confidence for paths matching confirmed schemas

Runs as a post-dreamstate hook via SymbolBridge.register_post_dreamstate().
Opt-in: NMEM_SYM_SCHEMAS_ENABLED=1 (default off).
"""
import json
import logging
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import asyncpg

from nmem_sym import config
from nmem_sym.viz_events import viz_emit
from nmem_sym.drive_events import drive_emit

if TYPE_CHECKING:
    from nmem_sym.api import SymbolGraph
    from nmem_sym.bridge import SymbolBridge

log = logging.getLogger(__name__)

# SQL for table creation (idempotent — run on setup)
SCHEMAS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS symbol_schemas (
    id              BIGSERIAL PRIMARY KEY,
    name            TEXT NOT NULL,
    edge_pattern    JSONB NOT NULL,
    role_types      JSONB NOT NULL DEFAULT '[]',
    pattern_length  INTEGER NOT NULL,
    instance_count  INTEGER NOT NULL DEFAULT 0,
    confidence      FLOAT NOT NULL DEFAULT 0.0,
    last_matched    TIMESTAMP WITH TIME ZONE,
    instance_ids    JSONB NOT NULL DEFAULT '[]',
    status          TEXT NOT NULL DEFAULT 'active',
    created_at      TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    metadata        JSONB NOT NULL DEFAULT '{}'
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_schemas_pattern
    ON symbol_schemas (edge_pattern, role_types) WHERE status = 'active';
CREATE INDEX IF NOT EXISTS idx_schemas_confidence
    ON symbol_schemas (confidence DESC) WHERE status = 'active';
"""


@dataclass
class PatternCandidate:
    """A recurring edge type sequence discovered from hypotheses/predictions."""
    edge_types: tuple[str, ...]    # ordered edge type sequence
    node_types: tuple[str, ...]    # node types at each position
    instances: list[dict] = field(default_factory=list)  # [{path_nodes, path_edges, source}]
    confidence: float = 0.0        # mean confidence of instances


# ── Pattern extraction ────────────────────────────────────────


async def extract_patterns(pool: asyncpg.Pool) -> list[PatternCandidate]:
    """Extract recurring edge patterns from hypotheses and predictions.

    Gathers multi-hop paths from:
    1. symbol_hypotheses (path_nodes + path_edges → resolve edge types)
    2. symbol_predictions (causal_chain → already edge type sequences)

    Groups by (edge_type_sequence, node_type_sequence), counts instances.
    Returns candidates with instance_count >= SCHEMA_MIN_INSTANCES.
    """
    pattern_groups: dict[tuple, PatternCandidate] = {}

    # Source 1: Hypotheses with paths
    hyp_rows = await pool.fetch("""
        SELECT h.id, h.path_nodes, h.path_edges, h.confidence
        FROM symbol_hypotheses h
        WHERE jsonb_array_length(h.path_edges) >= 2
          AND h.status IN ('speculative', 'grounded')
        ORDER BY h.created_at DESC
        LIMIT 500
    """)

    for row in hyp_rows:
        path_nodes = row['path_nodes'] if isinstance(row['path_nodes'], list) else json.loads(row['path_nodes'])
        path_edges = row['path_edges'] if isinstance(row['path_edges'], list) else json.loads(row['path_edges'])

        if len(path_edges) < 2 or len(path_edges) > config.settings.schema_max_pattern_length:
            continue

        # Resolve edge types and node types
        edge_types = await _resolve_edge_types(pool, path_edges)
        node_types = await _resolve_node_types(pool, path_nodes)

        if not edge_types or not node_types:
            continue

        key = (tuple(edge_types), tuple(node_types))
        if key not in pattern_groups:
            pattern_groups[key] = PatternCandidate(
                edge_types=key[0], node_types=key[1],
            )

        pattern_groups[key].instances.append({
            'path_nodes': path_nodes,
            'path_edges': path_edges,
            'source': 'hypothesis',
            'source_id': row['id'],
        })
        pattern_groups[key].confidence += float(row['confidence'] or 0)

    # Source 2: Predictions with causal chains
    pred_rows = await pool.fetch("""
        SELECT p.id, p.causal_path_nodes, p.causal_path_edges, p.causal_chain, p.confidence
        FROM symbol_predictions p
        WHERE jsonb_array_length(p.causal_chain) >= 2
          AND p.status IN ('pending', 'confirmed')
        ORDER BY p.created_at DESC
        LIMIT 500
    """)

    for row in pred_rows:
        causal_chain = row['causal_chain'] if isinstance(row['causal_chain'], list) else json.loads(row['causal_chain'])
        path_nodes = row['causal_path_nodes'] if isinstance(row['causal_path_nodes'], list) else json.loads(row['causal_path_nodes'] or '[]')
        path_edges = row['causal_path_edges'] if isinstance(row['causal_path_edges'], list) else json.loads(row['causal_path_edges'] or '[]')

        if len(causal_chain) < 2 or len(causal_chain) > config.settings.schema_max_pattern_length:
            continue

        # Resolve node types from path_nodes
        node_types = await _resolve_node_types(pool, path_nodes) if path_nodes else []
        if not node_types:
            # Fallback: use generic types
            node_types = ['*'] * (len(causal_chain) + 1)

        key = (tuple(causal_chain), tuple(node_types))
        if key not in pattern_groups:
            pattern_groups[key] = PatternCandidate(
                edge_types=key[0], node_types=key[1],
            )

        pattern_groups[key].instances.append({
            'path_nodes': path_nodes,
            'path_edges': path_edges,
            'source': 'prediction',
            'source_id': row['id'],
        })
        pattern_groups[key].confidence += float(row['confidence'] or 0)

    # Compute mean confidence and filter by minimum instances
    result = []
    for candidate in pattern_groups.values():
        n = len(candidate.instances)
        if n >= config.settings.schema_min_instances:
            candidate.confidence = candidate.confidence / n if n > 0 else 0
            result.append(candidate)

    result.sort(key=lambda c: len(c.instances), reverse=True)
    return result[:config.settings.schema_max_patterns_per_cycle]


async def _resolve_edge_types(pool: asyncpg.Pool, edge_ids: list[int]) -> list[str]:
    """Fetch edge types for a list of edge IDs."""
    if not edge_ids:
        return []
    rows = await pool.fetch(
        "SELECT id, edge_type FROM symbol_edges WHERE id = ANY($1::bigint[])",
        edge_ids,
    )
    type_map = {r['id']: r['edge_type'] for r in rows}
    return [type_map[eid] for eid in edge_ids if eid in type_map]


async def _resolve_node_types(pool: asyncpg.Pool, node_ids: list[int]) -> list[str]:
    """Fetch node types for a list of node IDs."""
    if not node_ids:
        return []
    rows = await pool.fetch(
        "SELECT id, node_type FROM symbol_nodes WHERE id = ANY($1::bigint[])",
        node_ids,
    )
    type_map = {r['id']: r['node_type'] for r in rows}
    return [type_map.get(nid, '*') for nid in node_ids]


# ── Pattern promotion ─────────────────────────────────────────


async def promote_patterns(
    pool: asyncpg.Pool,
    candidates: list[PatternCandidate],
) -> list[dict]:
    """Promote pattern candidates to named schemas in the database.

    For each candidate, UPSERT into symbol_schemas.
    Returns list of promoted schema dicts.
    """
    promoted = []

    for candidate in candidates:
        if candidate.confidence < config.settings.schema_min_confidence:
            continue

        # Generate a readable name from edge types
        name = "-".join(candidate.edge_types)

        edge_pattern = json.dumps(list(candidate.edge_types))
        role_types = json.dumps(list(candidate.node_types))
        instance_ids = json.dumps(candidate.instances[:50])  # cap stored instances

        row = await pool.fetchrow("""
            INSERT INTO symbol_schemas (name, edge_pattern, role_types, pattern_length,
                                        instance_count, confidence, last_matched, instance_ids)
            VALUES ($1, $2::jsonb, $3::jsonb, $4, $5, $6, NOW(), $7::jsonb)
            ON CONFLICT (edge_pattern, role_types) WHERE status = 'active'
            -- T029/STRUCT-001: RECOMPUTE support from THIS cycle's matches instead of accumulating.
            -- extract_patterns re-scans the newest 500 hypotheses/predictions every cycle, so it
            -- re-finds the same instances; the old `instance_count + $5` therefore inflated support
            -- nightly with no new evidence (and the confidence weighted-average drifted with it), and
            -- a refuted instance that fell out of the window never subtracted. $5/$6/$7 are the
            -- current-cycle distinct match count / mean confidence / instance sample — replacing with
            -- them makes support track CURRENT corroboration: re-finding the same set is a no-op, and
            -- instances that stop matching drop off. (A pattern that falls below schema_min_instances
            -- is simply not re-mined as a candidate, so its last support stands until it recurs.)
            DO UPDATE SET
                instance_count = $5,
                confidence = $6,
                last_matched = NOW(),
                instance_ids = $7::jsonb,
                updated_at = NOW()
            RETURNING id, instance_count
        """,
            name,
            edge_pattern,
            role_types,
            len(candidate.edge_types),
            len(candidate.instances),
            round(candidate.confidence, 4),
            instance_ids,
        )

        if row:
            schema_info = {
                'schema_id': row['id'],
                'name': name,
                'edge_pattern': list(candidate.edge_types),
                'role_types': list(candidate.node_types),
                'instance_count': row['instance_count'],
                'confidence': round(candidate.confidence, 4),
            }
            promoted.append(schema_info)

            await viz_emit('schema.promoted', {
                'schema_id': row['id'],
                'name': name,
                'edge_pattern': list(candidate.edge_types),
                'instance_count': row['instance_count'],
            })
            await drive_emit('schema.promoted', {
                'schema_id': row['id'],
                'instance_count': row['instance_count'],
            })

            log.info("Schema promoted: '%s' (%d instances, confidence=%.3f)",
                    name, row['instance_count'], candidate.confidence)

    return promoted


# ── Schema gap detection ──────────────────────────────────────


async def find_schema_gaps(pool: asyncpg.Pool) -> list[dict]:
    """Find partial schema matches with missing positions.

    For each active schema, searches for node chains that match the first
    N-1 edge types but lack the final edge. These gaps are exploration targets.

    Returns list of {schema_id, schema_name, partial_nodes, missing_edge_type}.
    """
    schemas = await pool.fetch("""
        SELECT id, name, edge_pattern, role_types, confidence
        FROM symbol_schemas
        WHERE status = 'active'
          AND instance_count >= $1
        ORDER BY confidence DESC
        LIMIT $2
    """, config.settings.schema_min_instances, config.settings.schema_max_patterns_per_cycle)

    gaps = []

    for schema in schemas:
        edge_pattern = schema['edge_pattern'] if isinstance(schema['edge_pattern'], list) else json.loads(schema['edge_pattern'])
        role_types = schema['role_types'] if isinstance(schema['role_types'], list) else json.loads(schema['role_types'])

        if len(edge_pattern) < 2:
            continue

        # Look for the pattern with the last edge missing
        # For a 2-edge pattern ["treats", "causes"]:
        # Find: n0 --treats--> n1 WHERE n1 has NO outgoing "causes" edge
        first_edge = edge_pattern[0]
        missing_edge = edge_pattern[-1]

        # Build parameterized role type filters
        n0_type = role_types[0] if role_types and role_types[0] != '*' else None
        n1_type = role_types[1] if len(role_types) > 1 and role_types[1] != '*' else None

        gap_rows = await pool.fetch("""
            SELECT n0.id AS n0_id, n0.label AS n0_label,
                   n1.id AS n1_id, n1.label AS n1_label
            FROM symbol_edges e0
            JOIN symbol_nodes n0 ON n0.id = e0.source_id AND NOT n0.archived
            JOIN symbol_nodes n1 ON n1.id = e0.target_id AND NOT n1.archived
            WHERE e0.edge_type = $1
              AND ($3::text IS NULL OR n0.node_type = $3)
              AND ($4::text IS NULL OR n1.node_type = $4)
              AND NOT EXISTS (
                  SELECT 1 FROM symbol_edges e1
                  WHERE e1.source_id = n1.id AND e1.edge_type = $2
              )
            LIMIT 10
        """, first_edge, missing_edge, n0_type, n1_type)

        for gap in gap_rows:
            gap_info = {
                'schema_id': schema['id'],
                'schema_name': schema['name'],
                'partial_nodes': [gap['n0_id'], gap['n1_id']],
                'partial_labels': [gap['n0_label'], gap['n1_label']],
                'missing_edge_type': missing_edge,
                'schema_confidence': float(schema['confidence']),
            }
            gaps.append(gap_info)

    if gaps:
        await viz_emit('schema.gap_found', {
            'count': len(gaps),
            'schemas': list(set(g['schema_name'] for g in gaps)),
        })
        await drive_emit('schema.gap_found', {'count': len(gaps)})
        log.info("Schema gaps: found %d gaps across %d schemas",
                len(gaps), len(set(g['schema_id'] for g in gaps)))

    return gaps


# ── Active schema queries ─────────────────────────────────────


async def get_active_schemas(pool: asyncpg.Pool) -> list[dict]:
    """Return all active schemas for use by the analogy engine."""
    rows = await pool.fetch("""
        SELECT id, name, edge_pattern, role_types, pattern_length,
               instance_count, confidence, instance_ids
        FROM symbol_schemas
        WHERE status = 'active'
          AND instance_count >= $1
        ORDER BY confidence DESC
    """, config.settings.schema_min_instances)

    return [{
        'id': r['id'],
        'name': r['name'],
        'edge_pattern': r['edge_pattern'] if isinstance(r['edge_pattern'], list) else json.loads(r['edge_pattern']),
        'role_types': r['role_types'] if isinstance(r['role_types'], list) else json.loads(r['role_types']),
        'pattern_length': r['pattern_length'],
        'instance_count': r['instance_count'],
        'confidence': float(r['confidence']),
        'instance_ids': r['instance_ids'] if isinstance(r['instance_ids'], list) else json.loads(r['instance_ids']),
    } for r in rows]


async def schema_stats(pool: asyncpg.Pool) -> dict:
    """Return schema statistics."""
    active = await pool.fetchval("SELECT count(*) FROM symbol_schemas WHERE status = 'active'")
    total_instances = await pool.fetchval(
        "SELECT COALESCE(sum(instance_count), 0) FROM symbol_schemas WHERE status = 'active'"
    )
    return {
        'active_schemas': active,
        'total_instances': total_instances,
    }


# ── Plugin class ──────────────────────────────────────────────


class SchemaInductionPlugin:
    """Schema induction plugin for nmem-sym.

    Hooks into dreamstate via register_post_dreamstate.
    Follows the same pattern as PredictionPlugin.
    """

    def __init__(self, graph: "SymbolGraph"):
        self._graph = graph

    async def setup(self):
        """Create tables if needed (idempotent)."""
        await self._graph.pool.execute(SCHEMAS_TABLE_SQL)
        log.info("Schema induction: tables ready")

    def register_dreamstate(self, bridge: "SymbolBridge"):
        """Register as a post-dreamstate hook."""
        bridge.register_post_dreamstate("schema_induction", self._dreamstate_induction)
        log.info("Schema induction: registered dreamstate hook")

    async def _dreamstate_induction(self):
        """Run schema induction during dreamstate."""
        pool = self._graph.pool

        # Phase 1: Extract recurring patterns
        candidates = await extract_patterns(pool)
        if not candidates:
            log.debug("Schema induction: no patterns found")
            return

        # Phase 2: Promote to named schemas
        promoted = await promote_patterns(pool, candidates)

        # Phase 3: Find gaps for future exploration
        gaps = await find_schema_gaps(pool)

        log.info("Schema induction: promoted %d schemas, found %d gaps",
                len(promoted), len(gaps))
