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


def _gap_exploration_objective(gap: dict) -> str:
    """Objective text for a schema-gap exploration goal (T069). A gap is a partial-schema chain
    whose LAST matched node lacks the schema's final edge; exploring it = finding/establishing that
    missing relationship, which completes the pattern."""
    labels = [str(x) for x in (gap.get("partial_labels") or []) if x]
    last = labels[-1] if labels else "the end of the partial chain"
    chain = " → ".join(labels) if labels else "the partial chain"
    return (f"Explore the '{gap['missing_edge_type']}' relationship from '{last}' to complete the "
            f"'{gap['schema_name']}' schema pattern ({chain} → ?).")


def _gap_key(d: dict) -> tuple:
    """A STABLE structural identity for a gap (T069 dedup). Keyed on schema + the missing edge +
    the partial node ids — NOT the label text, so relabeling a node doesn't make the same gap look
    new (which would re-mint). Works on both a gap dict and a stored goal's source_ref."""
    nodes = d.get("partial_nodes") or []
    try:
        nodes = tuple(int(n) for n in nodes)
    except (TypeError, ValueError):
        nodes = tuple(nodes)
    return (d.get("schema_id"), d.get("missing_edge_type"), nodes)


async def mint_gap_goals(pool, embedder, gaps: list[dict], *, owner: str | None) -> int:
    """T069: mint bounded, structurally-deduped, owner-scoped exploration goals from schema gaps.

    Highest-confidence schemas' gaps come first (``find_schema_gaps`` orders schemas by confidence
    DESC). Each NEW gap becomes a low-priority ``schema_gap`` goal to fill the missing edge.

    Two guards keep this off the repo's known pending-goal-runaway path:
      * STRUCTURAL dedup — a gap whose (schema, missing_edge, partial_nodes) key already has an OPEN
        goal is skipped, so a re-found OR relabeled gap never re-mints (create_goal's own objective
        dedup keys on label text, which relabeling defeats). This also advances the mint window to
        genuinely-unexplored gaps instead of re-offering the top ones.
      * STOCK cap — never mint while ``schema_gap_goals_max_open`` are already open (these goals mint
        `pending` and `abandon_stale_goals` never reaps pending, so nothing ages them out on its own).

    Per-cycle flow is additionally capped by ``schema_gap_goals_max_per_cycle``. Returns the count of
    genuinely-new goals minted; fail-open. No-op unless ``schema_gap_goals_enabled`` + an embedder."""
    if not (config.settings.schema_gap_goals_enabled and gaps and embedder is not None):
        return 0
    from .goals import create_goal
    max_open = int(config.settings.schema_gap_goals_max_open)

    # Existing OPEN schema_gap goals for this owner → count (stock cap) + their structural keys.
    try:
        existing = await pool.fetch(
            "SELECT source_ref FROM symbol_goals "
            "WHERE source_type = 'schema_gap' "
            "  AND status NOT IN ('achieved', 'failed', 'abandoned') "
            "  AND ($1::text IS NULL OR owner_agent = $1)",
            owner)
    except Exception:  # noqa: BLE001 — fail-open: if we can't read the stock, don't mint (safer)
        log.debug("schema gap goals: open-stock read failed; skipping mint", exc_info=True)
        return 0
    if len(existing) >= max_open:
        log.debug("schema gap goals: %d open >= cap %d — skipping mint this cycle",
                  len(existing), max_open)
        return 0
    seen: set = set()
    for r in existing:
        sr = r["source_ref"]
        sr = json.loads(sr) if isinstance(sr, str) else (sr or {})
        seen.add(_gap_key(sr))

    minted = 0
    per_cycle = int(config.settings.schema_gap_goals_max_per_cycle)
    room = max_open - len(existing)
    for gap in gaps:
        if minted >= per_cycle or minted >= room:
            break
        key = _gap_key(gap)
        if key in seen:
            continue                                 # already has an open goal (or minted this cycle)
        seen.add(key)
        try:
            gid = await create_goal(
                pool, embedder,
                objective=_gap_exploration_objective(gap),
                priority=0.35,                       # idle curiosity — below obligations
                source_type="schema_gap",
                source_ref={"schema_id": gap["schema_id"],
                            "schema_name": gap["schema_name"],
                            "partial_nodes": gap["partial_nodes"],
                            "missing_edge_type": gap["missing_edge_type"]},
                owner_agent=owner)
            if gid and gid > 0:
                minted += 1
        except Exception:  # noqa: BLE001 — a goal-mint failure must not break induction
            log.warning("Schema induction: gap-goal mint failed", exc_info=True)
    return minted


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
      # Per-schema isolation: a single malformed schema (bad role_types/edge_pattern) or a query
      # error must not abort gap detection for every OTHER schema this cycle.
      try:
        edge_pattern = schema['edge_pattern'] if isinstance(schema['edge_pattern'], list) else json.loads(schema['edge_pattern'])
        role_types = schema['role_types'] if isinstance(schema['role_types'], list) else json.loads(schema['role_types'] or '[]')

        if not isinstance(edge_pattern, list) or len(edge_pattern) < 2:
            continue

        # T066: match the FULL partial chain, not just the first edge. A k-edge schema
        # [e0, e1, …, e_{k-1}] describes a chain n0 -e0-> n1 -e1-> … -e_{k-1}-> nk. A gap is a
        # chain that matches the first k-1 edges (nodes n0..n_{k-1}) whose LAST matched node
        # (n_{k-1}) lacks the final edge e_{k-1}. The old code only ever matched e0 (n0 -e0-> n1)
        # and asked whether n1 had e_{k-1}, skipping every middle edge and checking the wrong node
        # — so for a ≥3-edge schema it reported gaps that aren't gaps (and missed real ones),
        # misdirecting exploration. Build the join chain dynamically; for a 2-edge schema this is
        # byte-identical to the old query.
        k = len(edge_pattern)                       # number of edges; partial chain = first k-1
        missing_edge = edge_pattern[-1]
        partial_edges = edge_pattern[:-1]           # e0 .. e_{k-2}  (k-1 edges → k nodes n0..n_{k-1})

        def _role(idx: int):
            return role_types[idx] if idx < len(role_types) and role_types[idx] != '*' else None

        params: list = []
        def _p(v):
            params.append(v)
            return f"${len(params)}"

        joins = [
            "FROM symbol_edges e0",
            "JOIN symbol_nodes n0 ON n0.id = e0.source_id AND NOT n0.archived",
            "JOIN symbol_nodes n1 ON n1.id = e0.target_id AND NOT n1.archived",
        ]
        where = [f"e0.edge_type = {_p(partial_edges[0])}"]
        # Additional partial edges e1..e_{k-2}, extending the chain n1→n2→…→n_{k-1}.
        for i in range(1, len(partial_edges)):
            joins.append(
                f"JOIN symbol_edges e{i} ON e{i}.source_id = n{i}.id "
                f"AND e{i}.edge_type = {_p(partial_edges[i])}")
            joins.append(
                f"JOIN symbol_nodes n{i+1} ON n{i+1}.id = e{i}.target_id AND NOT n{i+1}.archived")
        # Per-node role-type filters (n0..n_{k-1}); '*'/missing → unconstrained.
        for idx in range(k):
            rt = _role(idx)
            if rt is not None:
                where.append(f"n{idx}.node_type = {_p(rt)}")
        # The gap: the last matched node lacks the final edge.
        where.append(
            f"NOT EXISTS (SELECT 1 FROM symbol_edges ef "
            f"WHERE ef.source_id = n{k-1}.id AND ef.edge_type = {_p(missing_edge)})")

        select_cols = ", ".join(f"n{i}.id AS n{i}_id, n{i}.label AS n{i}_label" for i in range(k))
        # DISTINCT: parallel edges of the same type at a hop would otherwise multiply identical
        # chains and let LIMIT 10 fill with duplicates. ORDER BY the node ids for a DETERMINISTIC
        # mint window across cycles (paired with mint_gap_goals' structural dedup so the window
        # advances instead of re-offering the same gaps).
        order_cols = ", ".join(f"n{i}.id" for i in range(k))
        gap_sql = (f"SELECT DISTINCT {select_cols} " + " ".join(joins)
                   + " WHERE " + " AND ".join(where)
                   + f" ORDER BY {order_cols} LIMIT 10")
        gap_rows = await pool.fetch(gap_sql, *params)

        for gap in gap_rows:
            gap_info = {
                'schema_id': schema['id'],
                'schema_name': schema['name'],
                'partial_nodes': [gap[f'n{i}_id'] for i in range(k)],
                'partial_labels': [gap[f'n{i}_label'] for i in range(k)],
                'missing_edge_type': missing_edge,
                'schema_confidence': float(schema['confidence']),
            }
            gaps.append(gap_info)
      except Exception:  # noqa: BLE001 — isolate a bad schema; keep detecting the rest
        log.debug("schema gap detection failed for schema %s: %s",
                  schema.get('id') if hasattr(schema, 'get') else schema['id'],
                  "", exc_info=True)
        continue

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
        self._bridge = None                       # set in register_dreamstate; used for owner-scoped goal minting (T069)

    async def setup(self):
        """Create tables if needed (idempotent)."""
        await self._graph.pool.execute(SCHEMAS_TABLE_SQL)
        log.info("Schema induction: tables ready")

    def register_dreamstate(self, bridge: "SymbolBridge"):
        """Register as a post-dreamstate hook."""
        self._bridge = bridge                     # for owner-scoped gap-exploration goal minting (T069)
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

        # T069: turn the corrected gaps into concrete exploration GOALS instead of discarding the
        # list (pre-T069, only the count fed drive pressure). See mint_gap_goals.
        owner = self._bridge.effective_owner() if self._bridge is not None else None
        minted = await mint_gap_goals(
            pool, getattr(self._graph, "_embedder", None), gaps, owner=owner)

        log.info("Schema induction: promoted %d schemas, found %d gaps, %d gap-exploration goals",
                len(promoted), len(gaps), minted)
