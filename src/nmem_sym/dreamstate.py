"""
Dreamstate Cycle — Autonomous Graph Exploration

Explores under-visited graph regions, detects structural holes,
generates hypotheses, runs Hebbian shortcuts, and decays stale salience.

Follows nmem's consolidation patterns: convergence-gated multi-cycle
sessions, crash-safe error handling, diminishing returns detection.

Usage:
    # Background loop
    scheduler = DreamstateScheduler(pool, embedder)
    task = scheduler.start()

    # Manual / testing
    stats = await scheduler.run_once()
"""
import asyncio
import json
import logging
import math
import time
from dataclasses import dataclass
from datetime import datetime, date

import asyncpg
import httpx

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover — typing only; nmem may be absent at runtime
    from nmem.providers.embedding.base import EmbeddingProvider

from nmem_sym import config
from nmem_sym.activation import spread_activation, EXPLORATION_PARAMS
from nmem_sym.hypothesis import generate_hypotheses
from nmem_sym.plasticity import run_hebbian_pass
from nmem_sym.self_model import SELF_NODE_TYPES
from nmem_sym.viz_events import viz_emit, viz_llm, viz_record_usage, REGION_PARIETAL
from nmem_sym.drive_events import drive_emit

log = logging.getLogger(__name__)

# Sentinel source id for hole-bridge edges (Q3): a bridged hole has no originating LTM
# row, so upsert_edge's source_ref gets id 0; the honest provenance lives in the edge
# metadata ("source":"dreamstate:hole_bridge").
_HOLE_BRIDGE_SOURCE_ID = 0


@dataclass
class DreamstateStats:
    """Statistics from a single dreamstate exploration cycle."""
    # True when the expected-gain budget DECLINED to run hypothesis generation
    # this cycle. Distinguishes "we did not look" from "we looked and found
    # nothing", which the convergence and diminishing-returns signals must not
    # conflate — see _is_converged.
    hypothesis_generation_skipped: bool = False
    targets_budget: int = 0
    targets_selected: int = 0
    explorations_run: int = 0
    nodes_reached: int = 0
    max_hops_reached: int = 0
    edges_traversed: int = 0
    holes_detected: int = 0
    holes_bridged: int = 0        # holes turned into hypotheses (structural pointers)
    edges_bridged: int = 0        # holes turned into a real EDGE (DREAMSTATE_BRIDGE_HOLES)
    hypotheses_generated: int = 0
    hypotheses_stored: int = 0
    hypotheses_archived: int = 0
    hypotheses_grounded: int = 0  # 0.5.4: auto-grounded count per cycle
    hypotheses_disputed: int = 0  # 0.6.0: auto-disputed count per cycle
    hebbian_shortcuts_created: int = 0
    salience_decayed: int = 0
    disuse_decayed: int = 0       # curated plasticity Phase 2: edges LTD'd by disuse this cycle
    surfacing_credited: int = 0   # Phase 1: ledger rows credited this cycle
    surfacing_edges_ltp: int = 0  # Phase 1: edges reinforced by surfacing credit
    surfacing_edges_ltd: int = 0  # Phase 1: edges depressed by surfacing credit
    surfacing_diversity: float = 1.0  # Phase 1/M5: distinct-edge diversity of the credit cycle
    rows_pruned: int = 0  # 0.11.0: retention across hypotheses/predictions/analogies/coactivations
    predictions_explored: int = 0
    predictions_grounded: int = 0
    predictions_imagined: int = 0
    predictions_retrospective: int = 0
    duration_seconds: float = 0.0
    cycle_number: int = 0


# ── Target selection ────────────────────────────────────────

async def compute_budget(pool: asyncpg.Pool) -> int:
    """Exploration budget: ceil(log2(N)) targets per cycle."""
    node_count = await pool.fetchval(
        "SELECT COUNT(*) FROM symbol_nodes WHERE NOT archived"
    )
    if node_count < 2:
        return 0
    return math.ceil(math.log2(node_count))


async def select_exploration_targets(
    pool: asyncpg.Pool,
    budget: int,
    budget_multiplier: float = 1.0,
) -> list[dict]:
    """Select under-explored but well-grounded nodes.

    Score = groundedness / (1 + activation_count)
    High groundedness = real node. Low activation = unexplored.
    """
    effective = max(1, int(budget * budget_multiplier))
    rows = await pool.fetch(
        """
        SELECT id, label, node_type, groundedness, activation_count,
               salience, last_activated, embedding,
               groundedness::float / (1.0 + activation_count) AS exploration_score
        FROM symbol_nodes
        WHERE NOT archived
          AND groundedness >= 2
          AND embedding IS NOT NULL
        ORDER BY exploration_score DESC, last_activated ASC NULLS FIRST
        LIMIT $1
        """,
        effective,
    )
    return [dict(r) for r in rows]


# ── Structural hole detection ───────────────────────────────

async def detect_structural_holes(
    pool: asyncpg.Pool,
    sample_size: int = 50,
    limit: int = 20,
    min_similarity: float | None = None,
    max_similarity: float | None = None,
) -> list[dict]:
    """Sample-based: find semantically similar nodes with no direct edge.

    Scales to 50K+ nodes — each iteration is one pgvector ANN query.

    The similarity range is bounded on both sides:
      min_similarity (default DREAMSTATE_HOLE_MIN_SIMILARITY = 0.5) —
        below this, the nodes aren't similar enough to be an
        interesting hole.
      max_similarity (default DREAMSTATE_HOLE_MAX_SIMILARITY =
        MERGE_THRESHOLD = 0.90) — at or above this, the pair is
        clustering's turf (either a merge or an alias), not a hole
        worth bridging. Prior to this cap, ≥ 0.90 pairs that fell
        through cluster.py's dead zone got re-flagged as holes every
        cycle. See docs/issue-clustering-dead-zone.md.
    """
    sim_threshold = min_similarity or config.DREAMSTATE_HOLE_MIN_SIMILARITY
    sim_max = (
        max_similarity if max_similarity is not None
        else config.DREAMSTATE_HOLE_MAX_SIMILARITY
    )

    # Step 1: Sample under-explored nodes.
    # Exclude the agent's OWN self-model nodes (SELF_NODE_TYPES) — mirrors the clustering exclusion
    # (self_model.cluster_concept_nodes). Self-model nodes ("I have sparse coverage of X", "goal #N")
    # are META (observations ABOUT the graph), all mutually similar, AND under-explored (low
    # activation_count) — so this sample-by-activation_count preferentially draws them, then finds
    # them similar-but-unconnected to each other, manufacturing self-referential holes → curiosity
    # ("[goal #13] ~ [goal #6]", "[coverage X] ~ [coverage Y]") — the echo chamber's remaining engine.
    # Genuine inward curiosity is untouched: it flows through the self-model's own coverage-gap path,
    # not through hole-detection. Byte-identical for agents with no self-model nodes.
    sample = await pool.fetch(
        """
        SELECT id, label, node_type, embedding, groundedness
        FROM symbol_nodes
        WHERE NOT archived AND embedding IS NOT NULL AND groundedness >= 2
          AND node_type <> ALL($2::text[])
        ORDER BY activation_count ASC, groundedness DESC
        LIMIT $1
        """,
        sample_size, list(SELF_NODE_TYPES),
    )

    holes = []
    for node in sample:
        if not node["embedding"]:
            continue
        # Step 2: Find similar nodes with no direct edge
        # Use the node's own ID for a self-join approach (avoids vector serialization issues)
        neighbors = await pool.fetch(
            """
            SELECT n.id, n.label, n.node_type,
                   1 - (n.embedding <=> src.embedding) AS similarity
            FROM symbol_nodes n, symbol_nodes src
            WHERE src.id = $1
              AND n.id != $1 AND NOT n.archived AND n.embedding IS NOT NULL
              AND n.node_type <> ALL($4::text[])
              AND 1 - (n.embedding <=> src.embedding) > $2
              AND 1 - (n.embedding <=> src.embedding) < $3
              AND NOT EXISTS (
                  SELECT 1 FROM symbol_edges e
                  WHERE (e.source_id = $1 AND e.target_id = n.id)
                     OR (e.source_id = n.id AND e.target_id = $1)
              )
            ORDER BY n.embedding <=> src.embedding
            LIMIT 3
            """,
            node["id"],
            sim_threshold,
            sim_max,
            list(SELF_NODE_TYPES),
        )
        for nb in neighbors:
            holes.append({
                "id_a": node["id"], "label_a": node["label"], "type_a": node["node_type"],
                "id_b": nb["id"], "label_b": nb["label"], "type_b": nb["node_type"],
                "similarity": nb["similarity"],
            })

    # Deduplicate and sort
    seen: set[tuple[int, int]] = set()
    unique = []
    for h in sorted(holes, key=lambda x: -x["similarity"]):
        pair = (min(h["id_a"], h["id_b"]), max(h["id_a"], h["id_b"]))
        if pair not in seen:
            seen.add(pair)
            unique.append(h)
    return unique[:limit]


# ── Salience decay ──────────────────────────────────────────

async def archive_stale_hypotheses(pool: asyncpg.Pool, max_age_days: int = 30) -> int:
    """Archive hypotheses older than max_age_days.

    Hypotheses are a write-ahead log — nmem-sym generates them, the bridge
    emits them as curiosity signals to nmem, and nmem owns grounding.
    From nmem-sym's perspective they stay 'speculative' forever, so we
    archive them after a TTL to prevent unbounded growth.
    """
    result = await pool.execute(
        """
        DELETE FROM symbol_hypotheses
        WHERE created_at < NOW() - make_interval(days => $1)
        """,
        max_age_days,
    )
    count = int(result.split()[-1]) if result else 0
    if count:
        log.info("  Hypotheses archived: %d (older than %d days)", count, max_age_days)
    return count


async def decay_salience(pool: asyncpg.Pool) -> int:
    """Decay salience on nodes not activated recently.

    salience *= DECAY_FACTOR for nodes stale beyond STALE_DAYS.
    Floor at SALIENCE_FLOOR (never fully invisible, still reachable by dreamstate).
    """
    # Asymmetric mortality (a refinement from live testing): when armed, a NEGATIVE self-assessment becomes
    # decay-eligible after a SHORT grace ($5 — highly sensitive, stale negatives fade fast) and a POSITIVE
    # one after a LONG grace ($6 — inertia, a genuine strength isn't erased by a quiet spell). Neutral self
    # nodes + all world nodes keep the global grace ($3). When $4 is false the CASE always yields $3 →
    # byte-identical. Valence: self_limitation=neg / self_capability=pos by type; self_observation/coverage/
    # trend by label valence.
    result = await pool.execute(
        """
        UPDATE symbol_nodes
        SET salience = GREATEST(salience * $1, $2),
            updated_at = NOW()
        WHERE NOT archived
          AND NOT is_foundational   -- curated-plasticity guardrail: never decay identity/self-model/pinned (inert until marked)
          AND salience > $2
          AND (last_activated IS NULL OR last_activated < NOW() - make_interval(days =>
              CASE
                WHEN NOT $4 THEN $3::int                                 -- flag off → global grace (byte-identical)
                WHEN node_type = 'self_limitation' THEN $5::int          -- type takes precedence: negative
                WHEN node_type = 'self_capability' THEN $6::int          --                        positive
                -- self_observation / self_coverage / self_trend: classify by the ASSESSMENT TEMPLATE
                -- (anchored phrases, NOT bare valence words — so domain text like 'sparse matrix' or
                -- 'failure recovery' in the label can't flip the class).
                WHEN node_type LIKE 'self%'
                     AND label ~* '(are often wrong|are unreliable|struggle with|sparse coverage of|very few nodes|is degrading|degrades at)'
                     THEN $5::int
                WHEN node_type LIKE 'self%'
                     AND label ~* '(are reliable|good at|dense knowledge about|well.?calibrat|mostly sound|is improving|improves at)'
                     THEN $6::int
                ELSE $3::int
              END))
        """,
        config.DREAMSTATE_SALIENCE_DECAY_FACTOR,
        config.DREAMSTATE_SALIENCE_FLOOR,
        config.DREAMSTATE_SALIENCE_STALE_DAYS,
        bool(config.settings.self_model_asymmetric_mortality),
        int(config.settings.self_model_negative_stale_days),
        int(config.settings.self_model_positive_stale_days),
    )
    count = int(result.split()[-1]) if result else 0
    if count:
        log.info(f"  Salience decayed: {count} nodes")
    return count


# ── Generative-output retention ─────────────────────────────

async def _delete_batched(pool, table: str, where_sql: str, params: list, batch: int) -> int:
    """DELETE rows matching where_sql in bounded ctid batches.

    Keeps the first (backlog) cleanup off a single long-locking statement and
    from bursting WAL. table/where_sql are internal constants (no user input);
    all value predicates are parameterized. Returns total rows deleted.
    """
    total = 0
    while True:
        result = await pool.execute(
            f"DELETE FROM {table} WHERE ctid IN "
            f"(SELECT ctid FROM {table} WHERE {where_sql} LIMIT {int(batch)})",
            *params,
        )
        n = int(result.split()[-1]) if result else 0
        total += n
        if n < batch:
            break
    return total


async def run_retention(pool) -> dict:
    """Prune unbounded generative-cycle output (nightly TTL cleanup).

    The graph's generative subsystems — hypotheses, causal predictions,
    analogies, coactivations — grow without bound; on a shared multi-agent
    DB this reached 250k-780k rows/table and dominated per-turn surfacing cost.
    Retention is status/deadline-aware: grounded knowledge and confirmed rows
    survive far longer than raw speculative/candidate output. Thresholds come
    from config.RETENTION_* (env-overridable, "conservative" defaults). No-op
    when RETENTION_ENABLED is false; deletes are batched (RETENTION_BATCH).

    Returns a per-table breakdown dict (plus 'total'); the totals are logged.
    """
    if not config.settings.retention_enabled:
        return {"total": 0}

    b = config.settings.retention_batch
    counts: dict[str, int] = {}

    # ── Hypotheses: expire raw speculation, drop already-superseded, keep
    #    grounded knowledge far longer (but not forever). ──
    counts["hyp_speculative"] = await _delete_batched(
        pool, "symbol_hypotheses",
        "status = 'speculative' AND created_at < NOW() - make_interval(days => $1)",
        [config.settings.retention_speculative_ttl_days], b,
    )
    # 'unfalsified' (D4 give-up terminal, T063) rides this bucket: like disputed/superseded
    # it is a terminal, non-grounded outcome with no ongoing value, so it ages out on the same
    # (shorter-than-grounded) TTL rather than accumulating without bound.
    counts["hyp_superseded"] = await _delete_batched(
        pool, "symbol_hypotheses",
        "status IN ('superseded', 'disputed', 'unfalsified') "
        "AND created_at < NOW() - make_interval(days => $1)",
        [config.settings.retention_superseded_ttl_days], b,
    )
    counts["hyp_grounded"] = await _delete_batched(
        pool, "symbol_hypotheses",
        "status = 'grounded' AND created_at < NOW() - make_interval(days => $1)",
        [config.settings.retention_grounded_ttl_days], b,
    )

    # ── Predictions: outcome already known, or the prediction's own deadline
    #    passed unresolved (+ grace); deadline-less pending fall back to an age TTL. ──
    counts["pred_resolved"] = await _delete_batched(
        pool, "symbol_predictions",
        "status IN ('confirmed', 'refuted', 'expired') AND created_at < NOW() - make_interval(days => $1)",
        [config.settings.retention_prediction_resolved_ttl_days], b,
    )
    counts["pred_pending_pastdue"] = await _delete_batched(
        pool, "symbol_predictions",
        "status = 'pending' AND expected_by IS NOT NULL "
        "AND expected_by < NOW() - make_interval(days => $1)",
        [config.settings.retention_prediction_pending_grace_days], b,
    )
    counts["pred_pending_stale"] = await _delete_batched(
        pool, "symbol_predictions",
        "status = 'pending' AND expected_by IS NULL "
        "AND created_at < NOW() - make_interval(days => $1)",
        [config.settings.retention_prediction_pending_ttl_days], b,
    )

    # ── Analogies: unconfirmed candidates age out; confirmed are kept. ──
    counts["analogy_candidate"] = await _delete_batched(
        pool, "symbol_analogies",
        "status = 'candidate' AND created_at < NOW() - make_interval(days => $1)",
        [config.settings.retention_analogy_ttl_days], b,
    )

    # ── Coactivations below the hebbian shortcut threshold that haven't fired
    #    recently will never create an edge — inert weight. ──
    counts["coactivations"] = await _delete_batched(
        pool, "symbol_coactivations",
        "count < $1 AND last_seen < NOW() - make_interval(days => $2)",
        [config.HEBBIAN_MIN_COACTIVATIONS, config.settings.retention_coact_stale_days], b,
    )

    # ── Pending utterances (desire-to-communicate): a candidate never delivered within its
    #    TTL was never worth saying at the right moment → flip to 'dropped' (auditable, why
    #    the queue drained); a SHORTER TTL than delivered, like the orphan-hypothesis signal.
    #    Then hard-prune old delivered/dropped history. Gated on the feature flag so a
    #    disabled deployment doesn't run a doomed query every cycle; the try/except still
    #    guards the enabled-but-not-yet-created window. ──
    if config.settings.pending_utterances_enabled:
        try:
            res = await pool.execute(
                "UPDATE symbol_pending_utterances SET status = 'dropped' "
                "WHERE status = 'pending' AND created_at < NOW() - make_interval(days => $1)",
                config.settings.retention_pending_utterance_ttl_days,
            )
            counts["utterance_pending_dropped"] = int(res.split()[-1]) if res else 0
            counts["utterance_pruned"] = await _delete_batched(
                pool, "symbol_pending_utterances",
                "status IN ('delivered', 'dropped') AND created_at < NOW() - make_interval(days => $1)",
                [config.settings.retention_pending_utterance_delivered_ttl_days], b,
            )
        except Exception as e:
            log.debug("Retention: pending-utterance sweep skipped (%s)", e)

    # ── Drive history: append-only pressure telemetry (~35k rows/day, no in-band
    #    pruning). It only feeds the viz /api/affect endpoint and self-model's
    #    attention-pattern scan — never seeds runtime pressure — so a plain age TTL
    #    is safe. try/except guards the table-not-yet-created window (drives off). ──
    try:
        counts["drive_history"] = await _delete_batched(
            pool, "drive_history",
            "created_at < NOW() - make_interval(days => $1)",
            [config.settings.retention_drive_history_ttl_days], b,
        )
    except Exception as e:
        log.debug("Retention: drive_history sweep skipped (%s)", e)

    # ── NOT DONE: retiring the legacy metric-bearing self-model labels ──
    #
    # Labels used to inline a moving metric, which changed `normalized_label` —
    # half the upsert key — so each snapshot minted a row instead of deepening
    # one. The write path is fixed; ~28 rows written before that remain.
    #
    # An automated sweep for them was written and REMOVED after three review
    # rounds established it cannot be made sound. The guard has to answer "are
    # these two rows the same observation?", and there are only two ways to
    # answer it:
    #
    #   1. From the LABEL. Unsound, because the domain is an unconstrained
    #      interpolation. Prefix matching archived a different domain
    #      (`…about event` prefixes `…about event_sequence (3 total)`). A chain of
    #      anchored strips cascaded and ate domain text. Full-template matching
    #      fixed both, and still cannot separate the legacy row
    #      `…about thing` + "(3 total)" from a CURRENT row whose domain is
    #      literally `thing (3 total)` — node_type strings are arbitrary.
    #   2. From STRUCTURED identity. Impossible for these rows: the pre-fix writer
    #      persisted only `[{"tier": "self_model", "trigger": ...}]` — no domain,
    #      no data. The information needed to identify them was never written.
    #
    # So the cleanup is an OPERATIONAL step, not nightly hygiene: list the rows,
    # have a person confirm them, archive by explicit id. ~28 rows, once, on one
    # deployment. `stats['introspection']` keeps them visible in the meantime.
    # Since the structural-identity refactor these rows are trivially
    # IDENTIFIABLE — they are the self nodes whose `normalized_label` is not a
    # `self:` key, because the back-fill could not recover their subject. That is
    # the sound test three review rounds could not build from prose. Retiring them
    # is still the runbook's job: it needs a person to confirm each one, because a
    # replacement may not exist yet.

    # ── NOT DONE: retiring the goal-keyed assessments already written ──
    #
    # The clustering exclusion stops new ones being minted, but ~16 rows already
    # exist in a reference deployment and stay live in its prompt and hypothesis seeds. A sweep
    # for them was written and REMOVED after review, because it could not be made
    # sound: it matched the `domain` recorded in `source_ids` against the goal
    # pattern, and `domain` is only the representative CLUSTER LABEL — it says
    # nothing about where the underlying memory came from. A genuine external
    # project goal extracted as "Goal #7" receives exactly that domain through the
    # legitimate cluster path, so the sweep would archive a real assessment with
    # no replacement to fall back on.
    #
    # Under-excluding from CLUSTERING is a safe trade: a leaked phrasing merely
    # keeps minting an assessment, and `duplication` shows it. ARCHIVING on the
    # same ambiguous signal is not — it destroys a real assessment silently. The
    # discriminator this needs is PROVENANCE (did the node reach the graph from
    # the agent's own journal via LTM), which is this plan's root cause #2. Retire
    # these rows there, not here.

    # ── T072: symbol_goals backlog drain (run_retention never touched goals → unbounded growth).
    #    Gated on goal_retention_enabled (default off; destructive). First COLLAPSE open duplicates
    #    and ABANDON stale-unapproved acquisitions (both mark rows terminal), THEN TTL-prune terminal
    #    goals. Order is immaterial for correctness (the prune only removes rows terminal for
    #    > retention_goals_ttl_days, and freshly-abandoned rows are age-0), but collapse-then-prune
    #    reads cleanly. try/except so a goals-table hiccup can't wedge the rest of retention. ──
    if config.settings.goal_retention_enabled:
        try:
            from . import goals as _goals
            # T128: reap open children of already-terminal parents FIRST — before prune_terminal_goals
            # deletes a >TTL terminal parent (which would SET NULL the child's parent_id and hide it
            # from the reap's parent-join). Grace-windowed (protects T071 recovery). Inert unless
            # goal_reap_orphaned_enabled.
            counts["goals_reaped"] = await _goals.reap_orphaned_children(pool, batch=b)
            counts["goals_collapsed"] = await _goals.collapse_duplicate_goals(pool)
            counts["goals_stale_acq"] = await _goals.abandon_stale_acquisitions(pool)
            counts["goals_terminal"] = await _goals.prune_terminal_goals(pool, batch=b)
        except Exception as e:
            log.warning("Retention: goal backlog drain skipped (fail-open): %s", e)

    total = sum(counts.values())
    if total:
        log.info(
            "  Retention pruned %d rows: %s", total,
            ", ".join(f"{k}={v}" for k, v in counts.items() if v),
        )
    counts["total"] = total
    return counts


# ── Scheduler ───────────────────────────────────────────────

class DreamstateScheduler:
    """Background graph exploration engine.

    Runs its own async task with convergence-gated multi-cycle sessions,
    separate from nmem's consolidation loop.
    """

    def __init__(
        self,
        pool: asyncpg.Pool,
        embedder: "EmbeddingProvider",
        *,
        vllm_backends: list[str] | None = None,
        vllm_model: str | None = None,
        domain: str | None = None,
    ):
        self._pool = pool
        self._embedder = embedder
        self._vllm_backends = vllm_backends or config.settings.vllm_backends
        self._vllm_model = vllm_model or config.settings.vllm_model
        # 0.5.1: domain hint threaded into hypothesis generation. The
        # rewritten LLM prompt uses this to calibrate surprise level
        # and mechanism phrasing to the field. None falls back to
        # "general" in the prompt; existing callers pass it through
        # SymbolGraph.start_dreamstate / dreamstate_once / dreamstate_session.
        self._domain = domain

        self._running = False
        self._task: asyncio.Task | None = None
        self._last_session_date: date | None = None
        self._consecutive_empty: int = 0
        # F25: the hypothesis-generation budget decision for the CURRENT session.
        # None = no session open, so _run_cycle gates itself per cycle (the legacy
        # path, and what run_once did before sessions were introduced here).
        self._session_hypgen: bool | None = None
        self._pending_yield: float | None = None
        # Did generation actually execute this run? (Step 5 reached.)
        self._hypgen_executed: bool = False
        self._budget_multiplier: float = 1.0

    def start(self) -> asyncio.Task:
        """Start background dreamstate loop."""
        if self._task and not self._task.done():
            return self._task
        self._running = True
        self._task = asyncio.create_task(self._loop(), name="nmem-sym-dreamstate")
        log.info("Dreamstate scheduler started (interval=%dh, hour=%02d:00 UTC)",
                 config.DREAMSTATE_INTERVAL_HOURS, config.DREAMSTATE_HOUR_UTC)
        return self._task

    def stop(self):
        """Stop background dreamstate loop."""
        self._running = False
        if self._task:
            self._task.cancel()
            self._task = None
        log.info("Dreamstate scheduler stopped")

    # ── F25: budget hypothesis generation on what it RESOLVES, not what it emits ──
    #
    # The gate is decided once per invocation and consumed by every cycle, and the
    # yield is measured over a FIXED lookback rather than "since this op last ran".
    # Run-anchored windows were the trap: dreams are event-driven in production
    # (bridge._do_dreamstate -> graph.dreamstate_once(), one trigger evaluated on
    # node growth), so consecutive runs can be minutes apart, while a hypothesis
    # cannot be grounded until it is hypothesis_grounding_min_age_hours old. Every
    # run-anchored variant therefore measured a structurally-empty window, and the
    # guard against that made the op never throttle because each run re-anchored.
    HYPGEN_OP = "hypothesis_generation"

    async def _begin_budget(self) -> None:
        """Measure the recent harvest and decide whether to generate this run."""
        self._session_hypgen = True          # fail open until proven otherwise
        self._pending_yield = None
        self._hypgen_executed = False
        if not config.settings.dreamstate_gain_yield_from_verdicts:
            # Legacy per-cycle behaviour: leave the decision unset so _run_cycle
            # gates and records itself exactly as it did before this change.
            self._session_hypgen = None
            return
        try:
            from nmem_sym.gain_budget import should_run_op
            from nmem_sym.hypothesis import learning_yield_rate

            from nmem_sym.gain_budget import runs_in_window

            window = config.settings.dreamstate_gain_window_hours
            verdicts = await learning_yield_rate(
                self._pool, window_hours=window,
                hypothesis_types=["path_bridge"],
                seed_query_prefix="[dreamstate:")
            harvest = None
            if verdicts is not None:
                # VALUE PER COST, not value. The verdict count is a wall-clock
                # STOCK (verdicts resolved in the window) while the cost is per
                # RUN, so feeding the raw count let any non-zero harvest pin the
                # EWMA above the floor however often the op ran — F25 with a new
                # numerator. Normalising by runs-in-window makes the signal
                # "verdicts earned per generation pass", which is what a floor
                # shared with other ops can meaningfully compare.
                harvest = verdicts / await runs_in_window(
                    self._pool, self.HYPGEN_OP, window)
            # Decided on the EWMA as it stands BEFORE this run's harvest is folded
            # in. NOTE this delays recovery from a below-floor state by up to
            # _MAX_SKIPS runs after the evidence exists; the forced re-measurement
            # is exactly that bound, so the delay is capped rather than open-ended.
            if harvest is not None and not await self._verdicts_were_possible():
                # COLD START. The warm-up counts RUNS while this signal has a
                # ~24h latency, so a fresh deployment could satisfy a 3-run
                # warm-up in minutes and throttle before a verdict was physically
                # possible. Treat "nothing old enough to have resolved" as
                # unmeasurable rather than as a measured zero.
                harvest = None
            decision = await should_run_op(self._pool, self.HYPGEN_OP)
            self._session_hypgen = decision
            self._pending_yield = harvest
            if config.settings.dreamstate_gain_budget_enabled:
                log.info("Hypothesis budget: %s (%s verdict(s) resolved in the "
                         "last %dh)", "RUN" if decision else "SKIP",
                         "unmeasurable" if harvest is None else harvest,
                         config.settings.dreamstate_gain_window_hours)
        except Exception as e:  # noqa: BLE001 — budgeting must never break a run
            log.debug("hypothesis budget failed, running: %s", e)
            self._session_hypgen = True
            self._pending_yield = None

    async def _verdicts_were_possible(self) -> bool:
        """Could ANY of this producer's hypotheses have reached a verdict yet?

        A hypothesis is not eligible for grounding until it is
        `hypothesis_grounding_min_age_hours` old, so on a young deployment a zero
        harvest says nothing about productivity.
        """
        try:
            return bool(await self._pool.fetchval(
                """
                SELECT EXISTS (
                    SELECT 1 FROM symbol_hypotheses
                    WHERE seed_query LIKE '[dreamstate:%'
                      AND surprise_level IS DISTINCT FROM 'low'
                      AND created_at < NOW() - make_interval(
                              hours => $1)
                )
                """,
                int(config.settings.hypothesis_grounding_min_age_hours)))
        except Exception as e:  # noqa: BLE001
            log.debug("verdict-possibility probe failed: %s", e)
            return True          # assume measurable rather than stall the budget

    async def _end_budget(self) -> None:
        """Record the outcome ONCE, after the work actually happened.

        Booking `ran=True` up front (the earlier cut) credited a run that an
        empty-graph early return, a no-targets return or a mid-run stop() may never
        have performed.
        """
        if self._session_hypgen is None:
            return                            # legacy path records per cycle
        try:
            from nmem_sym.gain_budget import _YIELD_BASIS_VERDICTS, record_op_outcome
            # `ran` reflects whether generation ACTUALLY happened, not merely
            # whether it was permitted: an empty-graph or no-targets early return
            # never reaches Step 5, and booking those as runs let the warm-up be
            # satisfied by cycles that made no LLM call.
            really_ran = bool(self._session_hypgen) and self._hypgen_executed
            await record_op_outcome(
                self._pool, self.HYPGEN_OP, ran=really_ran,
                # The harvest is valid evidence about PREVIOUS runs whichever way
                # today's decision went, so it is folded on a skip too.
                yield_count=self._pending_yield,
                yield_basis=_YIELD_BASIS_VERDICTS)
        except Exception as e:  # noqa: BLE001
            log.debug("hypothesis budget record failed: %s", e)
        finally:
            self._session_hypgen = None
            self._pending_yield = None
            self._hypgen_executed = False

    async def run_once(self) -> DreamstateStats:
        """Run a single exploration cycle. For testing and manual invocation.

        A session of one, so the budget is decided the same way — otherwise a
        standalone cycle would sample the verdict signal over a window of
        seconds, which is the defect this structure exists to avoid.
        """
        await self._begin_budget()
        try:
            return await self._run_cycle(cycle_number=1)
        finally:
            await self._end_budget()

    async def run_session(self, max_cycles: int | None = None) -> list[DreamstateStats]:
        """Run a full dreamstate session with convergence gating.

        Stops when 2 consecutive cycles have material actions below threshold.
        """
        max_cycles = max_cycles or config.DREAMSTATE_MAX_SESSION_CYCLES
        all_stats: list[DreamstateStats] = []
        prev_stats: DreamstateStats | None = None

        # One budget decision for the whole session (F25). Cleared in the finally
        # so a later run_once cannot inherit a stale decision.
        await self._begin_budget()
        try:
            for i in range(max_cycles):
                stats = await self._run_cycle(cycle_number=i + 1)
                all_stats.append(stats)

                if self._is_converged(stats, prev_stats):
                    log.info("Dreamstate converged after %d cycle(s) (material=%d)",
                             i + 1, self._material_actions(stats))
                    break
                prev_stats = stats
        finally:
            await self._end_budget()

        return all_stats

    async def _loop(self):
        """Background loop. Checks every 5 minutes, runs session at configured hour."""
        await asyncio.sleep(60)  # startup delay

        while self._running:
            try:
                now = datetime.utcnow()
                if (now.hour == config.DREAMSTATE_HOUR_UTC
                        and self._last_session_date != now.date()):
                    self._last_session_date = now.date()
                    log.info("Starting dreamstate session")
                    session_stats = await self.run_session()
                    total_hyp = sum(s.hypotheses_stored for s in session_stats)
                    log.info("Dreamstate session complete: %d cycles, %d hypotheses",
                             len(session_stats), total_hyp)

                await asyncio.sleep(300)  # check every 5 minutes

            except asyncio.CancelledError:
                break
            except Exception as e:
                log.error("Dreamstate loop error: %s", e)
                await asyncio.sleep(60)  # backoff

    async def _run_cycle(self, cycle_number: int) -> DreamstateStats:
        """Execute one dreamstate exploration cycle.

        Steps (each wrapped in try-except for crash safety):
        1. Compute budget
        2. Select exploration targets
        3. Explore from each target (deep activation)
        4. Detect structural holes
        5. Generate hypotheses from explorations (novelty-only, no LLM)
        6. Generate hypotheses for structural holes
        7. Run Hebbian pass
        8. Salience decay
        """
        t0 = time.monotonic()
        stats = DreamstateStats(cycle_number=cycle_number)

        # Slice D (nightly + pressure-driven trigger): distil accumulated action episodes
        # into strategy + failure memory. Runs FIRST — independent of the graph-exploration
        # budget, so it still consolidates when the graph is empty/small (the budget==0
        # early return below must not skip it). Self-gating: a no-op unless
        # NMEM_SYM_CONSOLIDATION_ENABLED. This one call serves both triggers — the nightly
        # scheduler and the coherence→dreamstate drive both route through here.
        try:
            # T028: consolidate PER OWNER. The keeper's dreamstate is graph-global, but episodes
            # belong to different agents — an unscoped sweep attributed everyone's patterns to ''
            # (and on a hive let the keeper swallow peers' episodes). consolidate_all_owners
            # enumerates the owner partitions and consolidates each under its own key.
            from nmem_sym.consolidation import consolidate_all_owners
            cons = await consolidate_all_owners(self._pool)
            if cons.get("episodes"):
                log.info("  Episode consolidation: %d episodes → %d patterns "
                         "(%d strategy, %d failure) across %d owner(s)",
                         cons["episodes"], cons["patterns"],
                         cons.get("strategies", 0), cons.get("failures", 0),
                         cons.get("owners", 0))
        except Exception as e:
            log.warning("  Episode consolidation failed: %s", e)

        # Strategy induction (Slice D+): promote recurring procedure edge-type shapes into
        # portable strategies. Graph-independent (reads symbol_procedures), self-gating —
        # a no-op unless NMEM_SYM_STRATEGY_MEMORY. Runs here before the budget==0 return.
        try:
            from nmem_sym.strategy import induce_strategies
            strat = await induce_strategies(self._pool)
            if strat.get("strategies"):
                log.info("  Strategy induction: %d portable strategies", strat["strategies"])
        except Exception as e:
            log.warning("  Strategy induction failed: %s", e)

        # Edge-type auto-promotion (BL-1 / C.a): admit proposed world relations that recurred
        # across >= min_sources distinct entries into the canonical vocab (replays their held
        # triples into edges + accepts forward). Self-gating — no-op unless
        # NMEM_SYM_EXTRACT_AUTOPROMOTE_EDGE_TYPES_ENABLED. Lets the agent grow its own graph vocab.
        if config.settings.extract_autopromote_edge_types_enabled:
            try:
                from nmem_sym.proposals import auto_promote_edge_types
                n = await auto_promote_edge_types(
                    self._pool, self._embedder,
                    min_sources=config.settings.extract_autopromote_min_sources)
                if n:
                    log.info("  Edge-type auto-promotion: promoted %d recurring relation(s)", n)
            except Exception as e:  # noqa: BLE001
                log.warning("  Edge-type auto-promotion failed: %s", e)

        # Relational self (design §12/§13) — the ecological engagement producer +
        # RelationalConsolidator. Runs HERE, graph-independent and BEFORE the budget==0 /
        # no-targets early returns (codex code-review #2), so relationship evidence is
        # produced and folded into beliefs on every cycle even when the graph is quiet;
        # both read persisted rows (credited ledger / unconsumed events), not this
        # cycle's exploration. Self-gating (relational_self_enabled); best-effort.
        if config.settings.relational_self_enabled:
            try:
                from nmem_sym.relational_producers import record_engagement_from_ledger
                eng = await record_engagement_from_ledger(self._pool)
                if eng.get("events"):
                    log.info("  Relational engagement: %s events from %s credited rows",
                             eng["events"], eng.get("rows", 0))
            except Exception as e:  # noqa: BLE001
                log.warning("  Relational engagement producer failed: %s", e)
            try:
                from nmem_sym.relational_consolidator import consolidate
                con = await consolidate(self._pool)
                if con.get("beliefs"):
                    log.info("  Relational consolidation: %s beliefs from %s events",
                             con["beliefs"], con.get("consumed", 0))
            except Exception as e:  # noqa: BLE001
                log.warning("  Relational consolidator failed: %s", e)
            # Decay: cool beliefs that stopped being reinforced so the stance reflects the
            # CURRENT world (demote when they fall below grounding; expire the near-dead).
            try:
                from nmem_sym.relational_consolidator import decay_relational_edges
                dec = await decay_relational_edges(self._pool)
                if dec.get("decayed"):
                    log.info("  Relational decay: %s cooled (%s demoted, %s expired)",
                             dec["decayed"], dec["demoted"], dec["expired"])
            except Exception as e:  # noqa: BLE001
                log.warning("  Relational decay failed: %s", e)

        # Step 1: Compute budget
        budget = await compute_budget(self._pool)
        stats.targets_budget = budget
        if budget == 0:
            # T041: even a (near-)empty graph runs the maintenance tail. It's all no-ops there, but
            # keeps finalization/telemetry uniform and still prunes/reaps any stale prior-state rows.
            log.info("Dreamstate cycle %d: empty graph — maintenance passes only", cycle_number)
            return await self._finish_cycle(stats, cycle_number, t0, explored=False)

        effective_budget = max(1, int(budget * self._budget_multiplier))
        log.info("Dreamstate cycle %d: budget=%d (base=%d, multiplier=%.2f)",
                 cycle_number, effective_budget, budget, self._budget_multiplier)

        # Step 2: Select targets
        try:
            # T104: pass the ALREADY-multiplied effective_budget with the DEFAULT multiplier (1.0).
            # effective_budget = int(budget * multiplier) above; passing the multiplier again made
            # select_exploration_targets re-apply it (budget 16 × 0.5 → 8 → ×0.5 → 4 targets instead
            # of the intended 8) — the diminishing-return throttle compounded quadratically.
            targets = await select_exploration_targets(self._pool, effective_budget)
            stats.targets_selected = len(targets)
        except Exception as e:
            log.warning("  Target selection failed: %s", e)
            targets = []

        if not targets:
            # T041: no exploration targets does NOT mean nothing to do. The exploration-INDEPENDENT
            # maintenance passes (surfacing outcome-credit, salience decay, hypothesis grounding, TTL
            # retention, orphaned-goal reap) reinforce/maintain the graph from PRIOR work and must
            # still run — else on a young/low-groundedness graph (which routinely has no fresh targets)
            # completed-work feedback never lands and learning stalls. Skip only exploration.
            log.info("Dreamstate cycle %d: no exploration targets — running maintenance passes only",
                     cycle_number)
            return await self._finish_cycle(stats, cycle_number, t0, explored=False)

        # Step 3: Explore from each target
        for t in targets:
            await viz_emit('dreamstate.target', {
                'node_id': t['id'], 'label': t.get('label', ''),
                'exploration_score': float(t.get('salience', 0)),
            })
        all_results = []
        for target in targets:
            try:
                if not target.get("embedding"):
                    continue
                # Fetch embedding as proper float list via a clean query
                emb_row = await self._pool.fetchval(
                    "SELECT embedding::text FROM symbol_nodes WHERE id = $1",
                    target["id"],
                )
                if not emb_row:
                    continue
                # pgvector text format: "[0.1,0.2,...]" — parse it
                emb = json.loads(emb_row)
                result = await spread_activation(
                    self._pool, emb,
                    f"[dreamstate:{target['id']}:{target['label']}]",
                    params=EXPLORATION_PARAMS,
                )
                all_results.append(result)
                stats.explorations_run += 1
                stats.nodes_reached += result.total_nodes
                stats.edges_traversed += result.total_edges_traversed
                stats.max_hops_reached = max(stats.max_hops_reached, result.hops_reached)

                log.info("  Explored [%s]: %d nodes, %d hops, %.1fms",
                         target["label"], result.total_nodes,
                         result.hops_reached, result.elapsed_ms)
            except Exception as e:
                log.warning("  Exploration failed for node %d: %s", target["id"], e)

        # Step 4: Detect structural holes
        try:
            sample_size = effective_budget * config.DREAMSTATE_HOLE_SAMPLE_MULTIPLIER
            holes = await detect_structural_holes(self._pool, sample_size=sample_size)
            stats.holes_detected = len(holes)
            if holes:
                log.info("  Structural holes: %d detected", len(holes))
        except Exception as e:
            log.warning("  Structural hole detection failed: %s", e)
            holes = []

        # Step 5: Generate hypotheses from explorations.
        #         If LLM backends are configured, plausibility-score each
        #         hypothesis and only store ones above threshold. Otherwise
        #         fall back to novelty-only storage.
        llm_client: httpx.AsyncClient | None = None
        llm_backend: str | None = None
        if self._vllm_backends and self._vllm_model:
            llm_client = httpx.AsyncClient(
                limits=httpx.Limits(max_connections=6, max_keepalive_connections=6),
            )
            # Round-robin by cycle_number for load distribution
            llm_backend = self._vllm_backends[
                (cycle_number - 1) % len(self._vllm_backends)
            ]

        # The shared llm_client spans Step 5 (hypothesis generation) and the
        # 0.6.0 Stage D shape generators below; it is closed once in the finally
        # (even on cancellation). Closing it after Step 5 — as an earlier finally
        # here did — made Stage D fail with "client has been closed".
        try:
            # Expected-gain budgeting (Slice D+): hypothesis generation is the
            # dominant dreamstate cost (an LLM call per exploration).
            #
            # The DECISION is made once per invocation by _begin_budget and
            # consumed here unchanged — the verdict signal's period is a session,
            # so sampling it per cycle measured windows of seconds (F25). When the
            # verdict-yield flag is off, `_session_hypgen` is None and this falls
            # back to the original per-cycle gate, byte-identical.
            from nmem_sym.gain_budget import record_op_outcome, should_run_op
            _session_decision = self._session_hypgen
            if _session_decision is None:
                _run_hypgen = await should_run_op(self._pool, self.HYPGEN_OP)
            else:
                _run_hypgen = _session_decision
            if _run_hypgen:
                self._hypgen_executed = True
                _hyp_before = stats.hypotheses_generated
                for result in all_results:
                    try:
                        # 0.5.1 Item G: replace the pre-0.5.1 min_plausibility=0.0
                        # override (which made the 0.5 default decorative) with
                        # a surprise_level filter. The rewritten prompt asks the
                        # LLM to self-rate surprise; "low" means "I just narrated
                        # the path", which is exactly the topological output we
                        # were getting before. Drop those at storage time so
                        # symbol_hypotheses only collects moderately-or-highly
                        # surprising claims. Falls back to default plausibility
                        # threshold (HYPOTHESIS_MIN_PLAUSIBILITY=0.5) — no more
                        # "everything is stored" behaviour.
                        hypotheses = await generate_hypotheses(
                            self._pool, result,
                            client=llm_client,
                            backend_url=llm_backend,
                            model=self._vllm_model if llm_backend else None,
                            domain=self._domain,
                            min_surprise="moderate" if llm_backend else None,
                        )
                        stats.hypotheses_generated += len(hypotheses)
                        stats.hypotheses_stored += len(hypotheses)
                        for _h in hypotheses:
                            await viz_emit("dreamstate.hypothesis", {
                                "description": (getattr(_h, "description", "") or "")[:300],
                                "novelty": getattr(_h, "novelty_score", None),
                                "plausibility": getattr(_h, "plausibility", None),
                            })
                    except Exception as e:
                        log.warning("  Hypothesis generation failed: %s", e)
                # The EWMA update happens once in _end_budget, not
                # here: a per-cycle record folded a structurally-empty window into
                # the average once per cycle. Only the legacy path still records
                # per cycle, and it records what it always did.
                if _session_decision is None:
                    await record_op_outcome(
                        self._pool, self.HYPGEN_OP, ran=True,
                        yield_count=stats.hypotheses_generated - _hyp_before)
            else:
                if _session_decision is None:
                    await record_op_outcome(self._pool, self.HYPGEN_OP, ran=False)
                stats.hypothesis_generation_skipped = True
                log.info("  Hypothesis generation skipped (%s)",
                         "session budget" if _session_decision is not None
                         else "low expected gain this cycle")

            # Step 6: Hypotheses for structural holes (top 5)
            if holes:
                try:
                    bridged = await self._hypothesize_holes(holes[:5])
                    stats.holes_bridged += len(bridged)
                    stats.hypotheses_stored += len(bridged)
                except Exception as e:
                    log.warning("  Hole hypothesis generation failed: %s", e)

            # Step 6b: BRIDGE structural holes into real edges (DREAMSTATE_BRIDGE_HOLES).
            # The internal actuator for graph_hypothesis signals — self-organize the graph
            # instead of only pointing at the gap (which re-fires every cycle). LLM-judges
            # each pair, heuristic fallback when no backend. Best-effort; reuses the cycle's
            # llm_client. A bridged hole stops being re-detected next cycle (self-limiting).
            if holes and config.settings.dreamstate_bridge_holes:
                try:
                    n = await self._bridge_holes(
                        holes[:config.settings.dreamstate_bridge_max_per_cycle],
                        llm_client, llm_backend)
                    stats.edges_bridged += n
                    if n:
                        log.info("  Bridged %d structural hole(s) into edges", n)
                except Exception as e:
                    log.warning("  Hole bridging failed: %s", e)

            # 0.6.0 Stage D: autonomous shape generators. Both run after
            # path_bridge so the cascade's outputs are visible to them
            # (mechanistic in particular looks at causal edges, which
            # path_bridge can produce).
            if llm_client and llm_backend:
                if config.settings.hypothesis_mechanistic_enabled:
                    try:
                        from nmem_sym.hypothesis import generate_mechanistic_hypotheses
                        mech = await generate_mechanistic_hypotheses(
                            self._pool,
                            client=llm_client,
                            backend_url=llm_backend,
                            model=self._vllm_model,
                            domain=self._domain,
                        )
                        stats.hypotheses_stored += len(mech)
                    except Exception as e:
                        log.warning("  Mechanistic generation failed: %s", e)
                if config.settings.hypothesis_counterfactual_enabled:
                    try:
                        from nmem_sym.hypothesis import generate_counterfactual_hypotheses
                        counterf = await generate_counterfactual_hypotheses(
                            self._pool,
                            client=llm_client,
                            backend_url=llm_backend,
                            model=self._vllm_model,
                            domain=self._domain,
                        )
                        stats.hypotheses_stored += len(counterf)
                    except Exception as e:
                        log.warning("  Counterfactual generation failed: %s", e)
        finally:
            # Close the shared LLM client once all shape generators are done
            # (Step 5 + holes + Stage D), even on cancellation. Steps 7+ below
            # do not use it.
            if llm_client:
                try:
                    await llm_client.aclose()
                except Exception as e:
                    log.warning("  LLM client close failed: %s", e)

        # Step 7: Hebbian pass
        try:
            shortcuts = await run_hebbian_pass(self._pool)
            stats.hebbian_shortcuts_created = shortcuts
        except Exception as e:
            log.warning("  Hebbian pass failed: %s", e)

        # Steps 3-7 (exploration) done — hand off to the shared maintenance + finalization tail.
        return await self._finish_cycle(stats, cycle_number, t0, explored=True)

    async def _finish_cycle(
        self, stats: DreamstateStats, cycle_number: int, t0: float, *, explored: bool,
    ) -> DreamstateStats:
        """Exploration-INDEPENDENT maintenance + finalization for one dreamstate cycle (T041).

        These passes — salience decay, surfacing outcome-credit, hypothesis auto-grounding + temporal
        verdicts, TTL retention, and orphaned-goal reap — reinforce/maintain the graph from PRIOR work,
        not from this cycle's exploration, so they MUST run every cycle INCLUDING cycles that found no
        exploration targets (or an empty graph). Before T041 they sat inline after Step 7, so the
        no-targets / zero-budget early-returns skipped them and, on a young/low-groundedness graph,
        completed-work feedback never landed and learning stalled. Called from all three exit paths of
        _run_cycle so the tail runs exactly once per cycle.

        `explored` = did this cycle actually run exploration (Steps 3-7)? It gates the
        `dreamstate.complete` drive-relief emit (codex): that event is not just telemetry — the drive
        registry maps it to coherence/novelty/uncertainty RELIEF (i.e. "I did an exploration cycle").
        A maintenance-only cycle (no targets / empty graph) must NOT grant that exploration relief, or
        the agent suppresses pressure for further work without having explored anything. Maintenance
        passes emit their OWN targeted drive events (e.g. grounding → hypothesis.confirmed) when they
        actually do work, so real maintenance feedback is unaffected. Preserves pre-T041 behavior,
        where the no-targets early-return emitted no completion relief."""
        # Step 7.9 (curated plasticity): recompute the FOUNDATIONAL flag (identity/self-model + pins)
        # BEFORE the weakening passes below, so decay_salience + credit_surfacing LTD exempt freshly
        # marked nodes THIS cycle. Flag-gated (foundational_guard_enabled) → byte-identical when off.
        try:
            from nmem_sym import foundational as _foundational
            if _foundational.foundational_guard_enabled():
                await _foundational.recompute_foundational(self._pool)
        except Exception as e:
            log.warning("  Foundational recompute failed: %s", e)

        # Step 8: Salience decay
        try:
            stats.salience_decayed = await decay_salience(self._pool)
            if stats.salience_decayed:
                await viz_emit('dreamstate.salience_decay', {'count': stats.salience_decayed})
        except Exception as e:
            log.warning("  Salience decay failed: %s", e)

        # Step 8.1 (curated plasticity Phase 2): autonomous LTD-by-DISUSE — weaken rarely-used, long-idle
        # edges (traversal_count is bumped on every activation but was never fed into decay). Rides the
        # apply_ltd foundational exemption. Flag-gated (disuse_decay_enabled) → byte-identical when off.
        if config.settings.disuse_decay_enabled:
            try:
                from nmem_sym.foundational import decay_by_disuse
                stats.disuse_decayed = await decay_by_disuse(self._pool)
                if stats.disuse_decayed:
                    await viz_emit('dreamstate.disuse_decay', {'count': stats.disuse_decayed})
            except Exception as e:
                log.warning("  Disuse decay failed: %s", e)

        # Step 8.4 (Phase 1): Surfacing credit assignment — reinforce/depress the edges
        # that were SURFACED on a turn by that turn's resolved outcome (reusing LTP/LTD +
        # the somatic-marker EWMA). Reads the participation ledger; sits right beside the
        # other plasticity passes. Flag-gated (surfacing_credit_enabled) — a no-op cycle
        # when off, so behaviour is byte-identical until the loop is deliberately enabled.
        if config.settings.surfacing_credit_enabled:
            try:
                from nmem_sym.plasticity import credit_surfacing
                # M4: fill used_ids from produced_answer before crediting, so credit lands
                # on what the answer actually used (echo-back). Best-effort; when off or it
                # fails, credit falls back to the full surfaced edge set.
                if config.settings.surfacing_echo_enabled:
                    try:
                        from nmem_sym.surfacing_echo import attribute_used_ids
                        await attribute_used_ids(
                            self._pool,
                            vllm_backends=self._vllm_backends,
                            vllm_model=self._vllm_model,
                        )
                    except Exception as e:
                        log.warning("  Surfacing echo-back attribution failed: %s", e)
                credit_stats = await credit_surfacing(self._pool)
                stats.surfacing_credited = credit_stats.get("rows", 0)
                stats.surfacing_edges_ltp = credit_stats.get("edges_ltp", 0)
                stats.surfacing_edges_ltd = credit_stats.get("edges_ltd", 0)
                stats.surfacing_diversity = credit_stats.get("diversity", 1.0)
            except Exception as e:
                log.warning("  Surfacing credit assignment failed: %s", e)

        # Step 8.4b (T068): usage-grounded analogy confirmation. Analogies confirm by being
        # REFERENCED in the answer on a positively-graded turn — the echo pass reads the
        # 'analogy' ledger rows and promotes the used candidates to 'confirmed' so retention
        # keeps them (candidate-only analogies age out). Same echo LLM as the hypothesis path;
        # gated on surfacing_echo_enabled AND analogy_enabled. Best-effort, fail-open.
        if config.settings.surfacing_echo_enabled and config.settings.analogy_enabled:
            try:
                from nmem_sym.surfacing_echo import attribute_and_confirm_analogies
                await attribute_and_confirm_analogies(
                    self._pool,
                    vllm_backends=self._vllm_backends,
                    vllm_model=self._vllm_model,
                )
            except Exception as e:
                log.warning("  Analogy echo-back confirmation failed: %s", e)

        # Step 8.4c (circuit breaker): proactively re-evaluate HELD edges against
        # fresh high-similarity CONTRADICTING memory and NEUTRALISE (re-test) a held belief a
        # confident contradiction hits — the active "valve" so a myelinated/high-weight edge that's
        # been falsified doesn't linger until it happens to be traversed. Gated on
        # edge_circuit_breaker_enabled; LLM-judged; fail-open.
        if config.settings.edge_circuit_breaker_enabled:
            try:
                from nmem_sym.plasticity import revalidate_held_edges
                cb = await revalidate_held_edges(
                    self._pool, self._embedder,
                    vllm_backends=self._vllm_backends, vllm_model=self._vllm_model)
                if cb.get("neutralized"):
                    log.info("  Circuit breaker: neutralised %d held edge(s) for re-test",
                             cb["neutralized"])
            except Exception as e:  # noqa: BLE001
                log.warning("  Edge circuit breaker failed: %s", e)

        # Step 8.4d (T120, DEFAULT-OFF): the recovery mirror — re-open a SUPPRESSED edge that fresh
        # CONFIRMING memory re-supports (a regime-change "re-entry path"). Built but armed only once
        # the T119 falsification loop is confirmed stable. Fail-open.
        if config.settings.edge_recovery_enabled:
            try:
                from nmem_sym.plasticity import revalidate_suppressed_edges
                rc = await revalidate_suppressed_edges(
                    self._pool, self._embedder,
                    vllm_backends=self._vllm_backends, vllm_model=self._vllm_model)
                if rc.get("recovered"):
                    log.info("  Edge recovery: re-opened %d suppressed edge(s) for re-test",
                             rc["recovered"])
            except Exception as e:  # noqa: BLE001
                log.warning("  Edge recovery failed: %s", e)

        # Step 8.5 (0.5.4): Auto-ground pending hypotheses. Runs before
        # the TTL archival so newly-grounded hypotheses survive the
        # sweep. Looks for LTM evidence created after each pending
        # hypothesis and confirms matches above the similarity threshold.
        # Closes the feedback loop the audit flagged — until 0.5.4,
        # nothing in nmem-sym ever called update_hypothesis_status.
        if config.settings.hypothesis_auto_ground:
            try:
                from nmem_sym.hypothesis import auto_ground_hypotheses
                # 0.6.0 Stage B: wire drive_emit so hypothesis.confirmed
                # and hypothesis.disputed events reach the drive
                # accumulator. The emitter is None on standalone
                # SymbolGraph instances (no bridge); in that case the
                # closed loop still runs, just without drive feedback.
                ground_stats = await auto_ground_hypotheses(
                    self._pool, self._embedder,
                    event_emitter=drive_emit,
                    # Enhancement #1/#2: thread LLM access so the grounder can
                    # LLM-judge candidate evidence (no-op unless
                    # hypothesis_grounding_llm_enabled).
                    vllm_backends=self._vllm_backends,
                    vllm_model=self._vllm_model,
                )
                stats.hypotheses_grounded = ground_stats.confirmed
                stats.hypotheses_disputed = ground_stats.disputed
            except Exception as e:
                log.warning("  Hypothesis auto-grounding failed: %s", e)

            # ── Temporal verdicts, AFTER accumulation ──
            #
            # Order matters. The horizon sweep asks "did anything turn up by the
            # deadline", so it must run once this cycle's evidence has landed,
            # or a hypothesis confirmed moments ago would be refuted by a
            # silence that is no longer true.
            try:
                from nmem_sym.hypothesis import (
                    expire_hypotheses_past_horizon,
                    lapse_hypotheses_no_longer_holding,
                    revalidate_grounded_beliefs,
                )
                horizon = await expire_hypotheses_past_horizon(
                    self._pool, event_emitter=drive_emit)
                stats.hypotheses_disputed += horizon.get("expired", 0)
                # T058: re-check grounded-current beliefs for FRESH refuting evidence FIRST, so a
                # belief the world has moved past can accumulate enough to lapse in THIS cycle.
                # Accumulate-only (no status change, no plasticity); the lapse sweep below converts
                # the crossings. Without this, evidence_refuting on a grounded row is frozen and
                # lapse can never fire (regime-change detection is structurally dead).
                if config.settings.hypothesis_revalidate_grounded_enabled:
                    await revalidate_grounded_beliefs(
                        self._pool, self._embedder,
                        vllm_backends=self._vllm_backends, vllm_model=self._vllm_model)
                # Lapses are NOT counted as disputes. A belief that held and
                # then stopped holding was not an error, and folding it into the
                # dispute count would make the agent look wrong for having been
                # right at the time.
                await lapse_hypotheses_no_longer_holding(
                    self._pool, embedder=self._embedder,
                    event_emitter=drive_emit)
            except Exception as e:  # noqa: BLE001
                log.warning("  Temporal hypothesis sweeps failed: %s", e)

        # Step 9: Retention — prune unbounded generative output (TTL cleanup).
        # Supersedes the old blanket archive_stale_hypotheses (which deleted
        # every status at one 30d TTL): run_retention is status/deadline-aware
        # across hypotheses, predictions, analogies, and coactivations.
        try:
            pruned = await run_retention(self._pool)
            stats.rows_pruned = pruned.get("total", 0)
            stats.hypotheses_archived = (
                pruned.get("hyp_speculative", 0)
                + pruned.get("hyp_superseded", 0)
                + pruned.get("hyp_grounded", 0)
            )
        except Exception as e:
            log.warning("  Retention pruning failed: %s", e)

        # Step 9a: capability-canon consolidation — merge functional-identity duplicate canonicals
        # (drift-repair for canonicalize's per-mint tiering) so acquisition benefit aggregates across
        # a recurring need instead of fragmenting across verbose synonyms. LLM-arbitrated; inert unless
        # capability_acquisition_canon_consolidate. Fail-open.
        try:
            from nmem_sym import capability_canon
            await capability_canon.consolidate(
                self._pool, self._embedder,
                backends=self._vllm_backends, model=self._vllm_model)
        except Exception as e:  # noqa: BLE001
            log.warning("  Capability-canon consolidation failed: %s", e)

        # Step 9b: reap drive_intent verify goals orphaned by the step above (or by grounding)
        # — a prediction pruned/resolved out from under a verify goal leaves it un-actionable,
        # so the goal pool doesn't accumulate stale goals an actuator would thrash on.
        # B-ii D2: skipped when an external per-agent driver owns goal-lifecycle (run_goal_lifecycle
        # reaps owner-scoped); default False = today's dreamstate-embedded reap.
        # T100: also skip once an external run_goal_lifecycle has ticked in this process (self-guard,
        # regardless of the env flag) — the external driver reaps, so a dreamstate reap would be a
        # redundant second pass that could resolve a goal out from under the external tick's ordering.
        from nmem_sym.goals import external_lifecycle_active
        if not (config.settings.goal_lifecycle_external or external_lifecycle_active()):
            try:
                from nmem_sym.goals import reap_orphaned_drive_goals
                await reap_orphaned_drive_goals(self._pool)
            except Exception as e:
                log.warning("  Orphaned-goal reaping failed: %s", e)

        stats.duration_seconds = time.monotonic() - t0
        self._update_diminishing_returns(stats)

        # Emit drive-system events once per cycle. Batched rather than
        # per-hypothesis to avoid saturating uncertainty pressure (a typical
        # cycle stores 40-60 hypotheses; per-event +0.08 would pin pressure
        # at max after one cycle). Drivers wanting finer-grained pressure can
        # adjust EVENT_PRESSURE_MAP.
        if stats.hypotheses_stored > 0:
            await drive_emit('dreamstate.hypothesis', {
                'count': stats.hypotheses_stored,
            })
        if stats.hebbian_shortcuts_created > 0:
            await drive_emit('plasticity.hebbian', {
                'count': stats.hebbian_shortcuts_created,
            })
        # codex/T041: `dreamstate.complete` grants EXPLORATION drive relief (coherence/novelty/
        # uncertainty ↓). Only emit it when this cycle actually explored — a maintenance-only cycle
        # must not suppress the pressure to go explore. (hypothesis/hebbian emits above are already
        # 0-gated, so a maintenance-only cycle is silent there too.)
        if explored:
            await drive_emit('dreamstate.complete', {
                'cycle': cycle_number,
                'hypotheses': stats.hypotheses_stored,
                'holes_bridged': stats.holes_bridged,
                'hebbian': stats.hebbian_shortcuts_created,
                'duration_s': stats.duration_seconds,
            })

        log.info(
            "Dreamstate cycle %d complete: %d targets, %d nodes reached, "
            "%d hypotheses, %d holes bridged, %d hebbian, %.1fs",
            cycle_number, stats.targets_selected, stats.nodes_reached,
            stats.hypotheses_stored, stats.holes_bridged,
            stats.hebbian_shortcuts_created, stats.duration_seconds,
        )
        return stats

    async def _hypothesize_holes(self, holes: list[dict]) -> list[int]:
        """Store hypotheses for structural holes (high-value: similar nodes, no edge).

        0.5.5: these bypass `generate_hypotheses` (no LLM scoring, no
        mechanism / test_description / surprise rating), so they have
        no honest way to compete with cascade-produced hypotheses on
        the auto-grounding or hit_rate channels. Tag them with
        `surprise_level='low'` so hypothesis_stats can compute a
        useful hit_rate by excluding them, and the dreamstate's
        `min_surprise='moderate'` filter naturally treats them as
        what they are: structural pointers, not testable claims.
        """
        stored_ids = []
        for hole in holes:
            try:
                description = (
                    f"[{hole['label_a']}] ({hole['type_a']}) and "
                    f"[{hole['label_b']}] ({hole['type_b']}) "
                    f"have {hole['similarity']:.2f} semantic similarity but no graph connection."
                )
                # Plausibility = similarity: how likely these two nodes
                # actually are related concepts. Confidence stays as
                # similarity (the aggregate signal strength). Pre-fix
                # this row hardcoded plausibility=0.0 which made
                # `uncertainty_score = 1.0 - plausibility` collapse to
                # 1.0 for every hole hypothesis, so they all ranked
                # identically as "maximally uncertain" regardless of
                # merit. See docs/issue-clustering-dead-zone.md fix 3.
                similarity = float(hole["similarity"])
                row = await self._pool.fetchrow(
                    """
                    INSERT INTO symbol_hypotheses
                        (description, path_nodes, path_edges,
                         novelty_score, plausibility, confidence, status,
                         surprise_level, mechanism)
                    VALUES ($1, $2::jsonb, '[]'::jsonb, $3, $3, $3, 'speculative',
                            'low', $4)
                    RETURNING id
                    """,
                    description,
                    json.dumps([hole["id_a"], hole["id_b"]]),
                    similarity,
                    f"structural hole-bridge: cosine similarity "
                    f"{similarity:.2f} between disconnected nodes",
                )
                stored_ids.append(row["id"])
                log.info("  Hole hypothesis #%d: [%s] <-> [%s] (sim=%.2f)",
                         row["id"], hole["label_a"], hole["label_b"],
                         hole["similarity"])
            except Exception as e:
                log.warning("  Failed to store hole hypothesis: %s", e)
        return stored_ids

    async def _bridge_holes(self, holes: list[dict], client, backend) -> int:
        """Create an edge for each GENUINELY-related structural hole (Q1: LLM judge with a
        similarity-heuristic fallback). Only affirmed pairs are bridged, so similarity alone
        can't over-connect the graph. Edges carry honest low groundedness + a
        'dreamstate:hole_bridge' provenance (Q3: sentinel source id). Returns #edges created.
        See docs/graph-hole-bridging.md."""
        from nmem_sym.graph import upsert_edge
        heur = config.settings.dreamstate_bridge_heuristic_similarity
        created = 0
        for hole in holes:
            sim = float(hole.get("similarity", 0.0))
            verdict = None
            if client and backend and self._vllm_model:
                verdict = await self._judge_hole(hole, client, backend)
            if verdict is None:                       # no LLM / judge failed → heuristic
                if sim >= heur:
                    verdict = {"related": True, "edge_type": "related_to", "confidence": sim}
            if not verdict or not verdict.get("related"):
                continue
            edge_type = (str(verdict.get("edge_type") or "related_to").strip()
                         .replace(" ", "_").lower()[:60]) or "related_to"
            try:
                conf = max(0.0, min(1.0, float(verdict.get("confidence", sim))))
            except (TypeError, ValueError):
                conf = sim
            try:
                await upsert_edge(
                    self._pool, hole["id_a"], hole["id_b"],
                    edge_type=edge_type, confidence=conf,
                    source_ltm_id=_HOLE_BRIDGE_SOURCE_ID,
                    metadata={"source": "dreamstate:hole_bridge", "similarity": round(sim, 3),
                              "judge": "llm" if (client and backend and self._vllm_model) else "heuristic"})
                created += 1
                await viz_emit("hole.bridged", {
                    "source_id": hole["id_a"], "target_id": hole["id_b"],
                    "edge_type": edge_type, "accepted": True,
                })
                log.info("  Bridged hole: [%s] -%s-> [%s] (sim=%.2f, conf=%.2f)",
                         hole.get("label_a"), edge_type, hole.get("label_b"), sim, conf)
            except Exception as e:
                log.warning("  Hole-bridge upsert failed: %s", e)
        return created

    async def _judge_hole(self, hole: dict, client, backend) -> dict | None:
        """Ask the LLM whether two similar-but-unconnected nodes are genuinely related and,
        if so, with what edge type. Returns {related, edge_type, confidence} or None on any
        failure (caller then applies the similarity heuristic)."""
        system = (
            "You judge whether two concepts in a knowledge graph are GENUINELY related enough "
            "to warrant a directed knowledge edge A->B. Semantic similarity ALONE is not enough "
            "— many similar-sounding concepts are not actually related. If related, give a short "
            "snake_case edge type (e.g. is_a, part_of, relates_to, causes, used_by).")
        user = (
            f"A: [{hole.get('label_a')}] (type: {hole.get('type_a')})\n"
            f"B: [{hole.get('label_b')}] (type: {hole.get('type_b')})\n"
            f"Embedding similarity: {float(hole.get('similarity', 0)):.2f}\n\n"
            "Are A and B genuinely related enough to link?")
        schema = {"type": "object", "properties": {
            "related": {"type": "boolean"}, "edge_type": {"type": "string"},
            "confidence": {"type": "number"}},
            "required": ["related", "edge_type", "confidence"]}
        try:
            async with viz_llm("dreamstate_judge", REGION_PARIETAL, model=self._vllm_model):
                resp = await client.post(
                    f"{backend}/chat/completions",
                    json={"model": self._vllm_model,
                          "messages": [{"role": "system", "content": system},
                                       {"role": "user", "content": user}],
                          "temperature": 0.1, "max_tokens": 120,
                          "chat_template_kwargs": {"enable_thinking": False},
                          "response_format": {"type": "json_schema", "json_schema": {
                              "name": "hole_judgment", "schema": schema}}},
                    timeout=8.0)
                resp.raise_for_status()
                await viz_record_usage(resp.json().get("usage"), model=self._vllm_model)
            content = resp.json()["choices"][0]["message"].get("content", "").strip()
            if content.startswith("```"):
                content = content.strip("`")
                if content.startswith("json"):
                    content = content[4:]
            data = json.loads(content)
            return data if isinstance(data, dict) and "related" in data else None
        except Exception as e:  # noqa: BLE001
            log.debug("  hole judge failed: %s", e)
            return None

    # ── Convergence & diminishing returns ───────────────────

    @staticmethod
    def _material_actions(stats: DreamstateStats) -> int:
        return stats.hypotheses_stored + stats.hebbian_shortcuts_created + stats.holes_bridged

    def _is_converged(self, current: DreamstateStats, previous: DreamstateStats | None) -> bool:
        """Convergence: 2 consecutive low-action cycles.

        NOTE on budget-skipped cycles. An earlier version returned False for them,
        reasoning that a deliberate skip should not be read as an exhausted graph.
        That was right while the budget decided PER CYCLE — but the decision is now
        made once per session, so a skipped cycle means "this whole session is a
        light one", and ending it early is the intended saving rather than a
        misreading. Suppressing convergence instead made every throttled session
        run to its full max_cycles, buying extra exploration/hole/Hebbian passes to
        save the hypothesis op's LLM calls — a net cost regression.
        """
        threshold = config.DREAMSTATE_CONVERGENCE_THRESHOLD
        cur = self._material_actions(current)
        if previous is None:
            return cur < threshold
        prev = self._material_actions(previous)
        return cur < threshold and prev < threshold

    def _update_diminishing_returns(self, stats: DreamstateStats):
        """Reduce budget after K consecutive empty cycles. Reset on success.

        A budget-skipped cycle is excluded, unlike in `_is_converged`. The
        difference is lifetime: `_consecutive_empty` and `_budget_multiplier` are
        INSTANCE state that outlives a single run in the background loop, so a few
        throttled nights would floor the multiplier at 0.25 and quarter the
        exploration budget for ops that were never throttled. Converging one run
        early is a saving; permanently shrinking everyone else's budget is not.
        """
        material = self._material_actions(stats)
        # A budget-skipped cycle must not COUNT toward emptiness (one op's
        # throttle would shrink every other op's budget), but it must still be
        # able to RESET it — an earlier version returned early and so could pin
        # _budget_multiplier at 0.25 forever, the very outcome it claimed to avoid.
        if stats.hypothesis_generation_skipped and material == 0:
            return
        if material == 0:
            self._consecutive_empty += 1
            if self._consecutive_empty >= config.DREAMSTATE_EMPTY_CYCLE_PATIENCE:
                self._budget_multiplier = max(0.25, self._budget_multiplier * 0.5)
                log.info("Diminishing returns: %d consecutive empty, budget multiplier → %.2f",
                         self._consecutive_empty, self._budget_multiplier)
        else:
            if self._consecutive_empty > 0:
                log.info("Diminishing returns reset: %d material actions after %d empty",
                         material, self._consecutive_empty)
            self._consecutive_empty = 0
            self._budget_multiplier = 1.0
