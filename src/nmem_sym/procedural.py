"""
Procedural memory for nmem-sym.

Observes successful multi-step reasoning patterns and compiles them into
reusable procedures — like SOAR's chunking adapted to a graph architecture.

Procedures come from three sources:
1. Activation path compilation — recurring edge-type sequences in successful traces
2. Prediction success patterns — confirmed prediction causal chains
3. Schema-guided — schemas that consistently produce confirmed predictions

Procedures use the same plasticity infrastructure as edges: LTP on success,
LTD on failure, myelination when highly reliable. Myelinated procedures get
priority injection during search augmentation.

Opt-in via NMEM_SYM_PROCEDURES_ENABLED=1.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import httpx

from . import config
from .viz_events import viz_emit, viz_llm, viz_record_usage, REGION_PREMOTOR

if TYPE_CHECKING:
    from .api import SymbolGraph
    from .bridge import SymbolBridge

log = logging.getLogger(__name__)


# ── Table SQL (idempotent) ──────────────────────────────────

PROCEDURES_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS symbol_procedures (
    id                    BIGSERIAL PRIMARY KEY,
    name                  TEXT NOT NULL,
    description           TEXT NOT NULL DEFAULT '',
    trigger_embedding     vector(384),
    trigger_description   TEXT NOT NULL DEFAULT '',
    edge_type_sequence    JSONB NOT NULL DEFAULT '[]',
    node_type_sequence    JSONB NOT NULL DEFAULT '[]',
    preconditions         JSONB NOT NULL DEFAULT '{}',
    expected_outcome      TEXT NOT NULL DEFAULT '',
    success_count         INTEGER NOT NULL DEFAULT 0,
    trial_count           INTEGER NOT NULL DEFAULT 0,
    avg_confidence        FLOAT NOT NULL DEFAULT 0.0,
    ltp_score             FLOAT NOT NULL DEFAULT 0.0,
    ltd_score             FLOAT NOT NULL DEFAULT 0.0,
    reward                FLOAT NOT NULL DEFAULT 0.0,
    myelinated            BOOLEAN NOT NULL DEFAULT FALSE,
    source_trace_ids      JSONB NOT NULL DEFAULT '[]',
    source_prediction_ids JSONB NOT NULL DEFAULT '[]',
    source_schema_id      BIGINT,
    status                TEXT NOT NULL DEFAULT 'active',
    created_at            TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    updated_at            TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    metadata              JSONB NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_procedures_status
    ON symbol_procedures (status) WHERE status = 'active';
CREATE INDEX IF NOT EXISTS idx_procedures_ltp
    ON symbol_procedures (ltp_score DESC) WHERE status = 'active';
CREATE INDEX IF NOT EXISTS idx_procedures_trigger_emb
    ON symbol_procedures USING hnsw (trigger_embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
"""


# ── Data types ──────────────────────────────────────────────

@dataclass
class Procedure:
    """A compiled reasoning pattern."""
    id: int
    name: str
    description: str
    edge_type_sequence: list[str]
    node_type_sequence: list[str]
    preconditions: dict
    expected_outcome: str
    success_count: int
    trial_count: int
    avg_confidence: float
    ltp_score: float
    ltd_score: float
    myelinated: bool
    status: str
    prerequisite_ids: list[int] = field(default_factory=list)
    depth: int = 0


@dataclass
class PatternGroup:
    """A group of activation traces sharing the same edge-type sequence."""
    edge_type_sequence: list[str]
    node_type_sequence: list[str]
    trace_ids: list[int]
    query_texts: list[str]
    confidences: list[float]
    has_confirmed_prediction: bool = False
    confirmed_prediction_ids: list[int] = field(default_factory=list)


@dataclass
class CompilationStats:
    """Results from one compilation cycle."""
    traces_scanned: int = 0
    patterns_found: int = 0
    procedures_compiled: int = 0
    procedures_reinforced: int = 0
    elapsed_ms: float = 0


# ── Core functions ──────────────────────────────────────────


async def compile_procedures(pool, embedder) -> CompilationStats:
    """Main compilation loop. Called during dreamstate.

    1. Scan activation traces for recurring patterns
    2. Cross-reference with confirmed predictions
    3. Compile successful patterns into procedures
    """
    t0 = time.monotonic()
    stats = CompilationStats()

    # Phase 1: Scan activation traces for edge-type sequences
    trace_groups = await _scan_activation_traces(pool)
    stats.traces_scanned = sum(len(g.trace_ids) for g in trace_groups)
    stats.patterns_found = len(trace_groups)

    if not trace_groups:
        stats.elapsed_ms = (time.monotonic() - t0) * 1000
        return stats

    # Phase 2: Cross-reference with confirmed predictions
    await _match_confirmed_predictions(pool, trace_groups, embedder)

    # Phase 3: Compile patterns that have confirmed predictions
    compiled = 0
    for group in trace_groups:
        if compiled >= config.settings.procedure_max_per_cycle:
            break
        if not group.has_confirmed_prediction:
            continue
        if len(group.trace_ids) < config.settings.procedure_min_instances:
            continue

        result = await _promote_to_procedure(pool, embedder, group)
        if result == "compiled":
            compiled += 1
            stats.procedures_compiled += 1
        elif result == "reinforced":
            stats.procedures_reinforced += 1

    stats.elapsed_ms = (time.monotonic() - t0) * 1000
    log.info(
        "Procedural compilation: scanned %d traces, found %d patterns, "
        "compiled %d, reinforced %d (%.1fms)",
        stats.traces_scanned, stats.patterns_found,
        stats.procedures_compiled, stats.procedures_reinforced,
        stats.elapsed_ms,
    )
    return stats


async def _scan_activation_traces(pool) -> list[PatternGroup]:
    """Scan recent activation traces and group by edge-type sequence."""
    lookback_hours = config.settings.procedure_trace_lookback_hours

    rows = await pool.fetch("""
        SELECT id, query_text, trace_data, path_diversity, hops_reached
        FROM activation_traces
        WHERE created_at > NOW() - make_interval(hours => $1)
          AND hops_reached >= 2
          AND path_diversity > 0.1
        ORDER BY created_at DESC
        LIMIT 500
    """, lookback_hours)

    if not rows:
        return []

    # Group by edge-type sequence
    groups: dict[tuple[str, ...], PatternGroup] = {}

    for row in rows:
        trace_data = row["trace_data"]
        if isinstance(trace_data, str):
            trace_data = json.loads(trace_data)

        edge_seq, node_seq = _extract_sequences(trace_data)
        if not edge_seq:
            continue

        key = tuple(edge_seq)
        if key not in groups:
            groups[key] = PatternGroup(
                edge_type_sequence=edge_seq,
                node_type_sequence=node_seq,
                trace_ids=[],
                query_texts=[],
                confidences=[],
            )
        g = groups[key]
        g.trace_ids.append(row["id"])
        g.query_texts.append(row["query_text"] or "")
        g.confidences.append(row.get("path_diversity", 0.5))

    # Filter to groups with enough instances
    return [
        g for g in groups.values()
        if len(g.trace_ids) >= config.settings.procedure_min_instances
    ]


def _extract_sequences(trace_data: dict | list) -> tuple[list[str], list[str]]:
    """Extract edge-type and node-type sequences from trace JSONB.

    The trace_data contains HopSignalTrace entries. We walk the fired
    nodes and extract the edge types that contributed to each firing.
    """
    traces = trace_data if isinstance(trace_data, list) else trace_data.get("traces", [])

    edge_types: list[str] = []
    node_types: list[str] = []

    for entry in traces:
        if not entry.get("fired", False):
            continue

        # Collect contributing edge types
        for ec in entry.get("edge_contributions", []):
            edge_id = ec.get("edge_id")
            if edge_id is not None:
                # We'll resolve edge types in bulk later if needed;
                # for now use edge_id as placeholder
                pass

        # Node type from the entry (if available via label/node_type in trace)
        node_type = entry.get("node_type", "unknown")
        if node_type != "unknown":
            node_types.append(node_type)

    # The edge_type_sequence comes from the edge_contributions across hops.
    # Since trace_data stores edge_ids not edge_types, we build the sequence
    # from the hop structure: edges that connect hop N to hop N+1.
    # For now, use a simplified approach: group by hop and extract edge types
    # from the contribution data.
    fired_by_hop: dict[int, list[dict]] = defaultdict(list)
    for entry in traces:
        if entry.get("fired", False):
            fired_by_hop[entry.get("hop", 0)].append(entry)

    # Build edge sequence from hop transitions
    # Each contribution has an edge_id — we need edge_type from the DB.
    # Since we don't have it in the trace, we extract the structural pattern:
    # the node_type sequence of fired nodes, ordered by hop.
    node_type_seq = []
    for hop in sorted(fired_by_hop.keys()):
        for entry in fired_by_hop[hop]:
            nt = entry.get("node_type", "")
            if nt:
                node_type_seq.append(nt)

    # For edge_type_sequence, we need to query the DB. But to keep this
    # function pure, we use node_type transitions as the pattern key instead.
    # This is actually more generalizable — it captures "what kind of
    # reasoning path" rather than specific edge types.
    if len(node_type_seq) < 2:
        return [], []

    return node_type_seq, node_type_seq


async def _match_confirmed_predictions(
    pool, groups: list[PatternGroup], embedder
) -> None:
    """Cross-reference trace groups with confirmed predictions.

    For each group, check if any trace queries are semantically similar
    to confirmed prediction actions.
    """
    # Get recent confirmed predictions
    confirmed = await pool.fetch("""
        SELECT id, action_description, causal_path_nodes, causal_path_edges
        FROM symbol_predictions
        WHERE status = 'confirmed'
          AND resolved_at > NOW() - make_interval(hours => $1)
        LIMIT 100
    """, config.settings.procedure_trace_lookback_hours)

    if not confirmed:
        return

    # Embed prediction actions for comparison
    pred_texts = [r["action_description"] for r in confirmed]
    pred_embeddings = await asyncio.to_thread(embedder.embed_batch, pred_texts)

    for group in groups:
        # Embed one representative query from the group
        if not group.query_texts or not group.query_texts[0]:
            continue
        query_emb = await asyncio.to_thread(embedder.embed, group.query_texts[0])

        # Check similarity to each confirmed prediction
        for i, pred_emb in enumerate(pred_embeddings):
            sim = _cosine_similarity(query_emb, pred_emb)
            if sim >= 0.7:
                group.has_confirmed_prediction = True
                group.confirmed_prediction_ids.append(confirmed[i]["id"])


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(x * x for x in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


_ENRICH_PROMPT = """\
You are analyzing a compiled reasoning procedure extracted from a knowledge graph.
Given the structural pattern and example queries that triggered it, write a clear
description and predict its expected outcome.

Edge/node type sequence (the structural pattern):
{pattern}

Example queries that triggered this pattern (up to 5):
{queries}

Confirmed prediction outcomes linked to this pattern:
{outcomes}

Return a JSON object with this exact structure:
{{
  "description": "1-3 sentence description of what this procedure does and when to use it",
  "trigger_summary": "A concise phrase describing when this procedure should activate",
  "expected_outcome": "What typically results from following this procedure"
}}

Return ONLY valid JSON."""

_ENRICH_SCHEMA = {
    "type": "object",
    "properties": {
        "description": {"type": "string"},
        "trigger_summary": {"type": "string"},
        "expected_outcome": {"type": "string"},
    },
    "required": ["description", "trigger_summary", "expected_outcome"],
}


async def _enrich_via_llm(
    pool,
    group: PatternGroup,
) -> dict[str, str]:
    """Call LLM to generate description, trigger summary, and expected outcome.

    Returns dict with 'description', 'trigger_summary', 'expected_outcome'.
    Returns empty dict on failure (caller falls back to boilerplate).
    """
    backends = config.settings.vllm_backends
    if not backends:
        return {}

    # Fetch confirmed prediction outcomes for context
    outcome_lines = []
    if group.confirmed_prediction_ids:
        try:
            rows = await pool.fetch(
                """
                SELECT outcome_label, outcome_type, confidence
                FROM symbol_predictions
                WHERE id = ANY($1::bigint[])
                """,
                group.confirmed_prediction_ids[:10],
            )
            for r in rows:
                outcome_lines.append(
                    f"- {r['outcome_label']} ({r['outcome_type']}, "
                    f"confidence={r['confidence']:.2f})"
                )
        except Exception as e:
            log.warning("Failed to fetch prediction outcomes for enrichment: %s", e)

    pattern = " → ".join(group.edge_type_sequence)
    queries = "\n".join(f"- {q}" for q in group.query_texts[:5] if q)
    outcomes = "\n".join(outcome_lines) or "(none)"

    prompt = _ENRICH_PROMPT.format(
        pattern=pattern,
        queries=queries,
        outcomes=outcomes,
    )

    try:
        async with httpx.AsyncClient() as client:
            async with viz_llm("procedure_enrich", REGION_PREMOTOR, model=config.settings.vllm_model):
                resp = await client.post(
                    f"{backends[0]}/chat/completions",
                    json={
                        "model": config.settings.vllm_model,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.2,
                        "max_tokens": config.settings.procedural_enrich_max_tokens,
                        "chat_template_kwargs": {"enable_thinking": False},
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {
                                "name": "procedure_enrichment",
                                "schema": _ENRICH_SCHEMA,
                            },
                        },
                    },
                    timeout=config.settings.procedure_llm_timeout_ms / 1000,
                )
                resp.raise_for_status()
                await viz_record_usage(resp.json().get("usage"), model=config.settings.vllm_model)
    except Exception as e:
        log.warning("Procedure LLM enrichment failed: %s", e)
        return {}

    raw = resp.json()["choices"][0]["message"].get("content", "")
    text = raw.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        log.warning("Procedure enrichment JSON parse failed: %s", e)
        return {}


async def _extract_expected_outcome_fallback(
    pool,
    group: PatternGroup,
) -> str:
    """Extract expected outcome from confirmed predictions without LLM.

    Returns the highest-confidence confirmed prediction's outcome as a
    template string. Used when LLM enrichment is disabled or fails.
    """
    if not group.confirmed_prediction_ids:
        return ""

    try:
        row = await pool.fetchrow(
            """
            SELECT outcome_label, outcome_type, confidence
            FROM symbol_predictions
            WHERE id = ANY($1::bigint[])
            ORDER BY confidence DESC
            LIMIT 1
            """,
            group.confirmed_prediction_ids[:10],
        )
        if row:
            return (
                f"{row['outcome_label']} ({row['outcome_type']}, "
                f"confidence={row['confidence']:.2f})"
            )
    except Exception as e:
        log.warning("Failed to extract expected outcome: %s", e)

    return ""


async def _extract_preconditions(
    pool,
    group: PatternGroup,
) -> dict:
    """Extract structural preconditions from activation traces.

    Analyzes the entry points (hop 0) of the procedure's source traces
    to determine what graph state must exist for this procedure to apply.
    No LLM needed — purely structural analysis.

    Returns dict with:
      - required_node_types: node types present at hop 0 across traces
      - entry_node_count: typical number of entry nodes
    """
    if not group.trace_ids:
        return {}

    try:
        rows = await pool.fetch(
            """
            SELECT trace_data
            FROM activation_traces
            WHERE id = ANY($1::bigint[])
            LIMIT 20
            """,
            group.trace_ids[:20],
        )
    except Exception as e:
        log.warning("Failed to fetch traces for precondition extraction: %s", e)
        return {}

    if not rows:
        return {}

    # Collect node types at hop 0 across all traces
    entry_type_counts: Counter = Counter()
    entry_counts: list[int] = []

    for row in rows:
        trace_data = row["trace_data"]
        if isinstance(trace_data, str):
            trace_data = json.loads(trace_data)

        traces = (
            trace_data if isinstance(trace_data, list)
            else trace_data.get("traces", [])
        )

        hop0_types: list[str] = []
        for entry in traces:
            if entry.get("hop", -1) == 0 and entry.get("fired", False):
                nt = entry.get("node_type", "")
                if nt:
                    hop0_types.append(nt)

        if hop0_types:
            entry_counts.append(len(hop0_types))
            for nt in hop0_types:
                entry_type_counts[nt] += 1

    if not entry_type_counts:
        return {}

    # Keep node types that appear in >50% of traces
    threshold = len(rows) * 0.5
    required = [nt for nt, count in entry_type_counts.items() if count >= threshold]

    avg_entry = (
        round(sum(entry_counts) / len(entry_counts), 1)
        if entry_counts else 0
    )

    return {
        "required_node_types": sorted(required),
        "entry_node_count": avg_entry,
    }


def _as_id_list(v) -> list:
    """Parse a JSONB id-list column asyncpg may hand back as a JSON string OR an already-decoded
    list (depends on codec registration). Returns [] for NULL."""
    if v is None:
        return []
    return json.loads(v) if isinstance(v, str) else list(v)


async def _promote_to_procedure(
    pool, embedder, group: PatternGroup
) -> str:
    """Compile a pattern group into a procedure or reinforce an existing one.

    Returns: "compiled", "reinforced", or "skipped"
    """
    avg_conf = (
        sum(group.confidences) / len(group.confidences)
        if group.confidences else 0.0
    )
    if avg_conf < config.settings.procedure_min_confidence:
        return "skipped"

    # Check if a matching procedure already exists
    pattern_json = json.dumps(group.edge_type_sequence)
    existing = await pool.fetchrow("""
        SELECT id, success_count, trial_count, source_trace_ids, source_prediction_ids
        FROM symbol_procedures
        WHERE edge_type_sequence = $1::jsonb
          AND status = 'active'
    """, pattern_json)

    if existing:
        # T024: attribute per SOURCE, not per compile-cycle. `_scan_activation_traces` reads an
        # OVERLAPPING time window, so the same traces (and the same confirmed predictions) recur on
        # successive dreamstate cycles. Incrementing by the FULL group each time inflated trial/
        # success counts purely from dream frequency, not new experience. The source_*_ids columns
        # are the per-procedure dedup ledgers: credit ONLY traces/predictions not already recorded,
        # and merge them in. (success_count/trial_count ALSO carry execution-outcome increments from
        # reinforce_procedure, so we ADD the new-only delta rather than recomputing absolutely.)
        old_traces = _as_id_list(existing["source_trace_ids"])
        old_preds = _as_id_list(existing["source_prediction_ids"])
        old_trace_set, old_pred_set = set(old_traces), set(old_preds)
        new_traces = [t for t in group.trace_ids if t not in old_trace_set]
        new_preds = [p for p in group.confirmed_prediction_ids if p not in old_pred_set]
        merged_traces = old_traces + new_traces          # order-preserving; new_* already exclude old
        merged_preds = old_preds + new_preds

        await pool.execute("""
            UPDATE symbol_procedures
            SET success_count = success_count + $2,
                trial_count = trial_count + $3,
                source_trace_ids = $4::jsonb,
                source_prediction_ids = $5::jsonb,
                avg_confidence = $6,
                updated_at = NOW()
            WHERE id = $1
        """,
            existing["id"],
            len(new_preds),                              # only NEW confirmed predictions
            len(new_traces),                             # only NEW source traces
            json.dumps(merged_traces),
            json.dumps(merged_preds),
            avg_conf,
        )

        await viz_emit("procedure.compiled", {
            "procedure_id": existing["id"],
            "name": f"pattern:{pattern_json[:60]}",
            "edge_pattern": group.edge_type_sequence,
            "source_count": len(merged_traces),
            "confidence": round(avg_conf, 3),
            "action": "reinforced",
        })
        return "reinforced"

    # ── E3: Extract preconditions (structural, no LLM) ──
    preconditions = await _extract_preconditions(pool, group)

    # ── E1+E2: LLM enrichment (description + trigger + outcome) ──
    enrichment: dict[str, str] = {}
    if config.settings.procedure_llm_enrichment:
        enrichment = await _enrich_via_llm(pool, group)

    # Build a descriptive name from the pattern
    name = " → ".join(group.edge_type_sequence[:5])
    if len(group.edge_type_sequence) > 5:
        name += f" (+{len(group.edge_type_sequence) - 5} more)"

    # Description: LLM-generated or boilerplate fallback
    description = enrichment.get("description", "")
    if not description:
        description = (
            f"Compiled from {len(group.trace_ids)} activation traces. "
            f"Confirmed by {len(group.confirmed_prediction_ids)} predictions."
        )

    # Trigger description: LLM summary or first query text
    non_empty = [q for q in group.query_texts if q]
    trigger_desc = enrichment.get("trigger_summary", "")
    if not trigger_desc:
        trigger_desc = non_empty[0] if non_empty else ""

    # Expected outcome: LLM-generated or DB fallback
    expected_outcome = enrichment.get("expected_outcome", "")
    if not expected_outcome:
        expected_outcome = await _extract_expected_outcome_fallback(pool, group)

    # Trigger embedding: embed the LLM trigger summary if available,
    # otherwise fall back to centroid of raw query texts.
    # Voyager insight: embedding a clean semantic summary produces
    # far better retrieval than embedding raw query centroids.
    if trigger_desc and enrichment.get("trigger_summary"):
        trigger_embedding = await asyncio.to_thread(embedder.embed, trigger_desc)
    elif non_empty:
        embeddings = await asyncio.to_thread(embedder.embed_batch, non_empty[:10])
        dim = len(embeddings[0])
        trigger_embedding = [
            sum(e[d] for e in embeddings) / len(embeddings)
            for d in range(dim)
        ]
    else:
        trigger_embedding = None

    row = await pool.fetchrow("""
        INSERT INTO symbol_procedures
            (name, description, trigger_embedding, trigger_description,
             edge_type_sequence, node_type_sequence, preconditions,
             expected_outcome, success_count, trial_count,
             avg_confidence, source_trace_ids, source_prediction_ids)
        VALUES ($1, $2, $3, $4, $5::jsonb, $6::jsonb, $7::jsonb,
                $8, $9, $10, $11, $12::jsonb, $13::jsonb)
        RETURNING id
    """,
        name,
        description,
        json.dumps(trigger_embedding) if trigger_embedding else None,
        trigger_desc,
        json.dumps(group.edge_type_sequence),
        json.dumps(group.node_type_sequence),
        json.dumps(preconditions),
        expected_outcome,
        len(group.confirmed_prediction_ids),
        len(group.trace_ids),
        avg_conf,
        json.dumps(group.trace_ids),
        json.dumps(group.confirmed_prediction_ids),
    )

    # ── E4: Detect prerequisites (temporal co-occurrence) ──
    prereq_ids = await _detect_prerequisites(pool, row["id"], group)

    enriched_tag = " [LLM-enriched]" if enrichment else ""
    await viz_emit("procedure.compiled", {
        "procedure_id": row["id"],
        "name": name,
        "edge_pattern": group.edge_type_sequence,
        "source_count": len(group.trace_ids),
        "confidence": round(avg_conf, 3),
        "action": "new",
        "enriched": bool(enrichment),
        "has_preconditions": bool(preconditions),
    })

    log.info("Compiled new procedure #%d: %s (%d traces, %.2f confidence)%s",
             row["id"], name, len(group.trace_ids), avg_conf, enriched_tag)
    return "compiled"


# ── Utility-weighted reinforcement (A2) ────────────────────


async def reward_procedures(
    pool, procedure_ids: list[int], utility: float,
    *, success: bool = True, alpha: float | None = None,
) -> None:
    """Record a goal OUTCOME for procedures (A2 — utility-weighted plasticity).

    Called when a goal resolves: the procedures that were pursued toward it record
    a *trial*, and the achieved ``utility`` in [0, 1] blends into a ``reward`` EWMA.
    Critically this fires on BOTH outcomes — ``success=True, utility>0`` on
    achievement and ``success=False, utility=0`` on abandonment/failure — so the
    reward tracks the achieved-utility *RATE* over a procedure's goal outcomes, not
    cumulative credit. (Positive-only credit is non-discriminative: greedy
    retrieval would lock onto the first procedure ever rewarded, with no failure
    signal to correct it — this is what the A2 benchmark surfaced.) ``success_count``
    increments only on success; ``trial_count`` always increments. Procedure
    retrieval ranks by ``reward`` when ``UTILITY_PLASTICITY_ENABLED``. This *utility*
    signal complements the *epistemic* (prediction-correctness) reinforcement done
    at compile time.

    Best-effort and no-op on empty input. The caller gates on
    ``config.settings.utility_plasticity_enabled``; ``alpha`` defaults to
    ``config.settings.utility_reward_alpha``. Inputs are clamped to [0, 1].
    """
    if not procedure_ids:
        return
    a = config.settings.utility_reward_alpha if alpha is None else alpha
    a = max(0.0, min(1.0, a))
    u = max(0.0, min(1.0, utility))
    success_inc = 1 if success else 0
    try:
        await pool.execute(
            """
            UPDATE symbol_procedures
            SET success_count = success_count + $4,
                trial_count = trial_count + 1,
                -- Explicit float8 casts: without them Postgres infers $2/$3 as
                -- int4 from the `1 - $2` context and truncates alpha 0.3 -> 0, so
                -- the EWMA degenerates to `reward` (never moves). Only a live DB
                -- surfaces this — mock-pool tests don't execute SQL.
                reward = (1.0 - $2::float8) * reward + $2::float8 * $3::float8,
                updated_at = NOW()
            WHERE id = ANY($1) AND status = 'active'
            """,
            procedure_ids, a, u, success_inc,
        )
        await viz_emit("procedure.rewarded", {
            "procedure_ids": procedure_ids,
            "utility": round(u, 3),
            "success": success,
        })
    except Exception as e:
        log.warning("reward_procedures failed for %s: %s", procedure_ids, e)


# ── Retrieval ──────────────────────────────────────────────


async def find_matching_procedures(
    pool, query_embedding: list[float], *, limit: int = 3
) -> list[Procedure]:
    """Find procedures matching a query by trigger embedding similarity."""
    # A2: when utility-weighted plasticity is on, prefer higher-`reward`
    # procedures (those that have actually helped achieve goals). CRITICAL: in
    # this mode the similarity threshold is applied in SQL *before* LIMIT, so
    # reward-ordering can never fill the result set with sub-threshold rows that
    # the Python filter below would then discard — which would drop valid matches
    # the pre-A2 query returned (codex A2 review, P2). Off → the original
    # similarity-ordered query, byte-identical. The interpolated fragments are
    # fixed constants chosen by a bool (no user input) — no injection surface.
    # T026: the LTP/LTD plasticity balance (ltp_score - ltd_score ∈ [-1,1]) is
    # blended into the ranking key so explicit reinforce/penalize actually moves
    # retrieval order — previously only the `reward` EWMA did, so LTP/LTD were
    # invisible to rank unless they crossed the myelination threshold. Bounded by
    # `procedure_plasticity_rank_weight` and added as a MIDDLE sort tier (under
    # `myelinated`, above similarity), so a bad run demotes a procedure but never
    # removes it from the candidate set (Michelle's safety-floor: no paralysis). At
    # weight 0.0 both clauses are byte-identical to pre-T026 (`+ 0*·` / a constant
    # middle key that can't reorder). The coefficient is a bound $ parameter — no
    # interpolation, no injection surface.
    w_plast = config.settings.procedure_plasticity_rank_weight
    if config.settings.utility_plasticity_enabled:
        where_extra = "AND (1 - (trigger_embedding <=> $1::vector)) >= $3"
        order_clause = ("myelinated DESC, "
                        "(reward + $4::float8 * (ltp_score - ltd_score)) DESC, "
                        "(1 - (trigger_embedding <=> $1::vector)) DESC")
        query_args = (json.dumps(query_embedding), limit,
                      config.settings.procedure_similarity_threshold, w_plast)
    elif w_plast > 0.0:
        # Once plasticity can outrank similarity, the similarity threshold MUST be
        # applied in SQL *before* LIMIT — the same guard the utility-on branch
        # carries (codex four-eyes). Otherwise a high-plasticity but sub-threshold
        # procedure can fill the LIMIT ahead of a valid high-similarity match, which
        # the Python filter below then discards → the match is dropped entirely and
        # goal decomposition reports a false gap.
        where_extra = "AND (1 - (trigger_embedding <=> $1::vector)) >= $4"
        order_clause = ("myelinated DESC, "
                        "($3::float8 * (ltp_score - ltd_score)) DESC, "
                        "(1 - (trigger_embedding <=> $1::vector)) DESC")
        query_args = (json.dumps(query_embedding), limit, w_plast,
                      config.settings.procedure_similarity_threshold)
    else:
        # weight 0.0: byte-identical to pre-T026 — similarity-first ordering, so the
        # top-LIMIT rows are already the most similar and the Python-only threshold
        # filter is safe (no SQL threshold needed).
        where_extra = ""
        order_clause = "myelinated DESC, (1 - (trigger_embedding <=> $1::vector)) DESC"
        query_args = (json.dumps(query_embedding), limit)
    rows = await pool.fetch(f"""
        SELECT id, name, description, edge_type_sequence, node_type_sequence,
               preconditions, expected_outcome, success_count, trial_count,
               avg_confidence, ltp_score, ltd_score, myelinated, status,
               prerequisite_ids, depth,
               1 - (trigger_embedding <=> $1::vector) AS similarity
        FROM symbol_procedures
        WHERE status = 'active'
          AND trigger_embedding IS NOT NULL
          {where_extra}
        ORDER BY {order_clause}
        LIMIT $2
    """, *query_args)

    result = []
    for r in rows:
        sim = r["similarity"]
        if sim < config.settings.procedure_similarity_threshold:
            continue

        raw_preconditions = r["preconditions"]
        preconditions = (
            json.loads(raw_preconditions) if isinstance(raw_preconditions, str)
            else raw_preconditions if raw_preconditions
            else {}
        )

        proc = Procedure(
            id=r["id"],
            name=r["name"],
            description=r["description"],
            edge_type_sequence=json.loads(r["edge_type_sequence"])
                if isinstance(r["edge_type_sequence"], str)
                else r["edge_type_sequence"],
            node_type_sequence=json.loads(r["node_type_sequence"])
                if isinstance(r["node_type_sequence"], str)
                else r["node_type_sequence"],
            preconditions=preconditions,
            expected_outcome=r["expected_outcome"],
            success_count=r["success_count"],
            trial_count=r["trial_count"],
            avg_confidence=r["avg_confidence"],
            ltp_score=r["ltp_score"],
            ltd_score=r["ltd_score"],
            myelinated=r["myelinated"],
            status=r["status"],
            prerequisite_ids=(
                json.loads(r["prerequisite_ids"])
                if isinstance(r["prerequisite_ids"], str)
                else r["prerequisite_ids"] or []
            ),
            depth=r["depth"],
        )
        result.append(proc)

        await viz_emit("procedure.matched", {
            "procedure_id": proc.id,
            "name": proc.name,
            "similarity": round(sim, 3),
        })

    return result


def format_procedure_context(procedures: list[Procedure]) -> str:
    """Format procedures for LLM context injection."""
    if not procedures:
        return ""

    lines = ["## Relevant Procedures (compiled from past experience)\n"]
    for p in procedures:
        reliability = (
            f"{p.success_count}/{p.trial_count}"
            if p.trial_count > 0 else "untested"
        )
        myelinated_tag = " [RELIABLE]" if p.myelinated else ""
        lines.append(
            f"- **{p.name}**{myelinated_tag} "
            f"(reliability: {reliability}, confidence: {p.avg_confidence:.2f})"
        )
        if p.description:
            lines.append(f"  {p.description}")
        if p.expected_outcome:
            lines.append(f"  Expected: {p.expected_outcome}")
        if p.preconditions:
            req_types = p.preconditions.get("required_node_types", [])
            if req_types:
                lines.append(f"  Requires: {', '.join(req_types)} nodes present")
        if p.prerequisite_ids:
            lines.append(f"  Prerequisites: {len(p.prerequisite_ids)} procedure(s) "
                         f"(depth={p.depth})")
        lines.append(f"  Pattern: {' → '.join(p.edge_type_sequence[:8])}")
        lines.append("")

    return "\n".join(lines)


# ── Plasticity feedback ───────────────────────────────────


async def reinforce_procedure(
    pool, procedure_id: int, success: bool
) -> None:
    """Apply LTP or LTD to a procedure based on outcome."""
    if success:
        await pool.execute("""
            UPDATE symbol_procedures
            SET success_count = success_count + 1,
                trial_count = trial_count + 1,
                ltp_score = LEAST(ltp_score + $2, 1.0),
                ltd_score = GREATEST(ltd_score - $2 * 0.5, 0.0),
                myelinated = CASE
                    WHEN ltp_score + $2 >= $3 THEN TRUE
                    ELSE myelinated
                END,
                updated_at = NOW()
            WHERE id = $1
        """, procedure_id, config.LTP_INCREMENT, config.MYELINATION_THRESHOLD)

        # Check if just myelinated
        row = await pool.fetchrow(
            "SELECT myelinated, ltp_score FROM symbol_procedures WHERE id = $1",
            procedure_id,
        )
        if row and row["myelinated"]:
            await viz_emit("procedure.myelinated", {
                "procedure_id": procedure_id,
                "ltp_score": row["ltp_score"],
            })

        await viz_emit("procedure.applied", {
            "procedure_id": procedure_id,
            "success": True,
        })
    else:
        # T025: myelination must not be a one-way ratchet. Retrieval sorts
        # `myelinated DESC` FIRST, so a once-reliable procedure that now fails
        # every time would stay pinned atop retrieval forever. Mirror the
        # promotion: when accumulated LTD crosses MYELINATION_THRESHOLD, clear the
        # flag so the procedure drops out of the reliable tier (it stays active and
        # retrievable — demotion, not removal).
        await pool.execute("""
            UPDATE symbol_procedures
            SET trial_count = trial_count + 1,
                ltd_score = LEAST(ltd_score + $2, 1.0),
                ltp_score = GREATEST(ltp_score - $2 * 0.3, 0.0),
                myelinated = CASE
                    WHEN ltd_score + $2 >= $3 THEN FALSE
                    ELSE myelinated
                END,
                updated_at = NOW()
            WHERE id = $1
        """, procedure_id, config.LTD_INCREMENT, config.MYELINATION_THRESHOLD)

        await viz_emit("procedure.applied", {
            "procedure_id": procedure_id,
            "success": False,
        })


async def procedure_stats(pool) -> dict:
    """Get procedure statistics.

    ``match_rate`` (T002) is aggregate application reliability — the share of
    procedure *applications* that succeeded, Σsuccess_count / Σtrial_count over
    ACTIVE procedures that have actually been tried. It is the only ungameable
    procedural-competence signal available (you cannot inflate success/trial by
    abandoning), and it is what interoception's dominance/competence term wants.
    It is emitted ONLY when there is measured evidence: with zero trials the
    ratio is undefined, so the key is omitted and consumers keep their neutral
    default (interoception → 0.0) rather than reading a metrics artefact as a
    demonstrated failure — the same discipline collect_stats' prediction /
    hypothesis blocks apply.
    """
    rows = await pool.fetch("""
        SELECT status, COUNT(*) as cnt
        FROM symbol_procedures
        GROUP BY status
    """)
    by_status = {r["status"]: r["cnt"] for r in rows}

    myelinated = await pool.fetchval("""
        SELECT COUNT(*) FROM symbol_procedures
        WHERE status = 'active' AND myelinated = TRUE
    """)

    # Aggregate over ALL statuses, NOT active-only: abandon_skill()/retirement
    # flips a procedure to 'retired', so an active-only sum would let abandoning a
    # poor procedure drop its failures and INFLATE the competence signal — the very
    # gaming the dominance blend claims to resist. Historical outcomes count
    # regardless of whether the procedure is still eligible for retrieval.
    trials = await pool.fetchrow("""
        SELECT COALESCE(SUM(success_count), 0) AS successes,
               COALESCE(SUM(trial_count), 0)   AS trials
        FROM symbol_procedures
    """)

    out = {
        "total": sum(by_status.values()),
        "by_status": by_status,
        "myelinated": myelinated or 0,
    }
    if trials and trials["trials"] > 0:
        # Clamp to [0,1]. The compilation path (_promote_to_procedure) increments
        # success_count and trial_count INDEPENDENTLY (confirmed-prediction count
        # vs trace count), so Σsuccess can exceed Σtrial and the raw ratio can go
        # above 1.0 — the L13 / T024 counter-pollution. Left unbounded it would
        # saturate the dominance blend from a bookkeeping artefact. Bounding keeps
        # it a valid rate; de-polluting the counters themselves is T024's scope,
        # so until then match_rate is an UPPER-biased competence proxy, not a pure
        # application-reliability figure.
        out["match_rate"] = round(min(1.0, trials["successes"] / trials["trials"]), 3)
    return out


# ── E4: Composability ─────────────────────────────────────

COMPOSABILITY_MIGRATION_SQL = """\
ALTER TABLE symbol_procedures ADD COLUMN IF NOT EXISTS
    prerequisite_ids JSONB NOT NULL DEFAULT '[]';
ALTER TABLE symbol_procedures ADD COLUMN IF NOT EXISTS
    depth INTEGER NOT NULL DEFAULT 0;
"""

# A2 — utility-weighted plasticity: standalone-safe `reward` column (mirrors
# migration 013). CREATE TABLE IF NOT EXISTS won't add a column to an already-
# created table, so setup() applies this idempotent ALTER for standalone
# deployments that don't run the nmem.migrate runner.
REWARD_MIGRATION_SQL = """\
ALTER TABLE symbol_procedures ADD COLUMN IF NOT EXISTS
    reward FLOAT NOT NULL DEFAULT 0.0;
"""


async def _detect_prerequisites(
    pool,
    procedure_id: int,
    group: PatternGroup,
) -> list[int]:
    """Detect procedures that typically precede this one.

    Looks at activation traces that fired shortly BEFORE this procedure's
    source traces. If those earlier traces match an existing procedure's
    pattern, that procedure is a prerequisite.

    Returns list of prerequisite procedure IDs.
    """
    if not group.trace_ids:
        return []

    # Get timestamps of this procedure's source traces
    try:
        trace_rows = await pool.fetch(
            """
            SELECT id, created_at
            FROM activation_traces
            WHERE id = ANY($1::bigint[])
            """,
            group.trace_ids[:20],
        )
    except Exception as e:
        log.warning("Failed to fetch trace timestamps for prereq detection: %s", e)
        return []

    if not trace_rows:
        return []

    # For each trace, find traces that fired in the 5 minutes before
    prereq_pattern_counts: Counter = Counter()

    for trace_row in trace_rows:
        try:
            preceding = await pool.fetch(
                """
                SELECT trace_data
                FROM activation_traces
                WHERE created_at BETWEEN $1 - INTERVAL '5 minutes' AND $1
                  AND id != $2
                  AND hops_reached >= 2
                ORDER BY created_at DESC
                LIMIT 5
                """,
                trace_row["created_at"],
                trace_row["id"],
            )
        except Exception:
            continue

        for pred_row in preceding:
            trace_data = pred_row["trace_data"]
            if isinstance(trace_data, str):
                trace_data = json.loads(trace_data)
            edge_seq, _ = _extract_sequences(trace_data)
            if edge_seq:
                prereq_pattern_counts[tuple(edge_seq)] += 1

    if not prereq_pattern_counts:
        return []

    # Find existing procedures matching the prerequisite patterns
    # Only keep patterns appearing in >50% of traces
    threshold = len(trace_rows) * 0.5
    prerequisite_ids: list[int] = []

    for pattern_key, count in prereq_pattern_counts.items():
        if count < threshold:
            continue
        try:
            row = await pool.fetchrow(
                """
                SELECT id FROM symbol_procedures
                WHERE edge_type_sequence = $1::jsonb
                  AND status = 'active'
                  AND id != $2
                """,
                json.dumps(list(pattern_key)),
                procedure_id,
            )
            if row:
                prerequisite_ids.append(row["id"])
        except Exception:
            continue

    if prerequisite_ids:
        # Update the procedure with prerequisites and depth
        max_prereq_depth = 0
        try:
            depth_row = await pool.fetchval(
                """
                SELECT COALESCE(MAX(depth), 0)
                FROM symbol_procedures
                WHERE id = ANY($1::bigint[])
                """,
                prerequisite_ids,
            )
            max_prereq_depth = depth_row or 0
        except Exception:
            pass

        depth = min(max_prereq_depth + 1, config.settings.procedure_max_depth)

        try:
            await pool.execute(
                """
                UPDATE symbol_procedures
                SET prerequisite_ids = $2::jsonb,
                    depth = $3,
                    updated_at = NOW()
                WHERE id = $1
                """,
                procedure_id,
                json.dumps(prerequisite_ids),
                depth,
            )
            log.info(
                "Procedure #%d: detected %d prerequisites (depth=%d)",
                procedure_id, len(prerequisite_ids), depth,
            )
        except Exception as e:
            log.warning("Failed to update prerequisites for procedure #%d: %s",
                        procedure_id, e)

    return prerequisite_ids


# ── E5: Coverage gap detection ────────────────────────────


async def detect_coverage_gaps(pool) -> list[dict]:
    """Find graph regions with causal edges but no compiled procedures.

    Returns list of gap descriptors: {node_type, causal_edge_count, procedure_count}.
    These are regions where the graph has learned causal relationships but
    has not yet compiled procedures — the system "knows about" these areas
    but doesn't "know how to act" in them.
    """
    try:
        rows = await pool.fetch(
            """
            WITH causal_density AS (
                SELECT n.node_type, COUNT(DISTINCT e.id) AS causal_edge_count
                FROM symbol_nodes n
                JOIN symbol_edges e ON e.source_id = n.id
                WHERE e.edge_type IN (
                    'causes', 'prevents', 'triggers', 'resolves',
                    'increases_risk', 'decreases_risk', 'temporal_after'
                )
                AND NOT n.archived
                GROUP BY n.node_type
                HAVING COUNT(DISTINCT e.id) >= $1
            ),
            procedure_coverage AS (
                SELECT DISTINCT jsonb_array_elements_text(node_type_sequence) AS node_type
                FROM symbol_procedures
                WHERE status = 'active'
            )
            SELECT
                cd.node_type,
                cd.causal_edge_count,
                CASE WHEN pc.node_type IS NOT NULL THEN 1 ELSE 0 END AS procedure_count
            FROM causal_density cd
            LEFT JOIN procedure_coverage pc ON pc.node_type = cd.node_type
            WHERE pc.node_type IS NULL
            ORDER BY cd.causal_edge_count DESC
            LIMIT 20
            """,
            config.settings.procedure_coverage_gap_min_edges,
        )
    except Exception as e:
        log.warning("Coverage gap detection query failed: %s", e)
        return []

    gaps = [
        {
            "node_type": r["node_type"],
            "causal_edge_count": r["causal_edge_count"],
            "procedure_count": r["procedure_count"],
        }
        for r in rows
    ]

    if gaps:
        log.info(
            "Coverage gaps: %d node types with causal edges but no procedures "
            "(top: %s with %d edges)",
            len(gaps), gaps[0]["node_type"], gaps[0]["causal_edge_count"],
        )

    return gaps


# ── Plugin class ──────────────────────────────────────────


class ProceduralPlugin:
    """Procedural memory plugin for nmem-sym.

    Hooks into dreamstate to compile procedures from activation traces.
    Follows the SchemaInductionPlugin pattern.
    """

    def __init__(self, graph: "SymbolGraph"):
        self._graph = graph
        self._bridge: SymbolBridge | None = None

    async def setup(self):
        """Create tables and run migrations if needed (idempotent)."""
        await self._graph.pool.execute(PROCEDURES_TABLE_SQL)
        await self._graph.pool.execute(COMPOSABILITY_MIGRATION_SQL)
        await self._graph.pool.execute(REWARD_MIGRATION_SQL)
        log.info("Procedural memory: tables ready (with composability)")

    def register_dreamstate(self, bridge: "SymbolBridge"):
        """Register as post-dreamstate hooks.

        Two hooks:
        1. procedure_compile — compile new procedures (depends on prediction_ground)
        2. procedure_coverage — detect gaps and emit drive events (depends on compile)
        """
        self._bridge = bridge
        bridge.register_post_dreamstate(
            "procedure_compile",
            self._dreamstate_compile,
            depends_on="prediction_ground",
        )
        bridge.register_post_dreamstate(
            "procedure_coverage",
            self._dreamstate_coverage_gaps,
            depends_on="procedure_compile",
        )
        log.info("Procedural memory: registered dreamstate hooks "
                 "(compile → coverage)")

    async def _dreamstate_compile(self):
        """Run procedure compilation during dreamstate."""
        pool = self._graph.pool
        embedder = self._graph._embedder

        stats = await compile_procedures(pool, embedder)

        if stats.procedures_compiled > 0 or stats.procedures_reinforced > 0:
            log.info(
                "Procedural dreamstate: %d compiled, %d reinforced from %d traces",
                stats.procedures_compiled,
                stats.procedures_reinforced,
                stats.traces_scanned,
            )

    async def _dreamstate_coverage_gaps(self):
        """Detect procedure coverage gaps and emit drive events.

        Finds graph regions with causal density but no compiled procedures.
        Each gap emits a 'procedure.coverage_gap' event that increases
        novelty + competence drive pressure, directing the system to
        explore those areas and eventually compile procedures for them.
        """
        pool = self._graph.pool
        gaps = await detect_coverage_gaps(pool)

        if not gaps:
            return

        # Emit drive events for each gap (bridge feeds them to drives)
        if self._bridge:
            for gap in gaps[:5]:  # cap at 5 to avoid pressure flooding
                self._bridge.feed_event({
                    "type": "procedure.coverage_gap",
                    "data": gap,
                })

        await viz_emit("procedure.coverage_gaps", {
            "count": len(gaps),
            "top_gaps": gaps[:5],
        })

        log.info(
            "Procedure coverage: %d gaps detected, %d drive events emitted",
            len(gaps), min(len(gaps), 5),
        )
