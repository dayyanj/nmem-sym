"""
Interoception for nmem-sym.

Synthesizes all internal signals into a continuous PAD+energy+stability
state vector — the system's "body sense." Pure arithmetic, no LLM calls.

Inputs come from existing infrastructure:
- Drive pressures (5 floats from DriveAccumulator)
- Somatic marker average (from symbol_edges)
- Prediction accuracy + hypothesis hit rate (from self-model snapshot)
- Myelination ratio, error rate, dead-end rate, novelty rate, impasse rate

Output is an InteroceptiveState with 5 dimensions:
- arousal (0-1): overall activation level
- valence (-1 to +1): positive/negative balance
- dominance (0-1): control vs helplessness
- energy (0-1): resource availability
- stability (0-1): rate of change (low = turbulent)

All values EWMA-smoothed to prevent oscillation.

Opt-in via NMEM_SYM_EMOTION_ENABLED=1 (requires DRIVES_ENABLED=1).
"""
from __future__ import annotations

import logging
import math
import statistics
import time
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from . import config
from .viz_events import viz_emit

if TYPE_CHECKING:
    from .drives import DriveAccumulator

log = logging.getLogger(__name__)


# ── Table SQL (idempotent) ──────────────────────────────────

EMOTIONAL_STATES_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS emotional_states (
    id              BIGSERIAL PRIMARY KEY,
    arousal         FLOAT NOT NULL,
    valence         FLOAT NOT NULL,
    dominance       FLOAT NOT NULL,
    energy          FLOAT NOT NULL,
    stability       FLOAT NOT NULL,
    category        TEXT NOT NULL,
    intensity       FLOAT NOT NULL,
    action_tendency TEXT NOT NULL,
    appraisal       JSONB NOT NULL DEFAULT '{}',
    source_signals  JSONB NOT NULL DEFAULT '{}',
    created_at      TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_emotional_states_created
    ON emotional_states (created_at DESC);
"""


# ── Data types ──────────────────────────────────────────────

@dataclass
class InteroceptiveState:
    """Continuous multidimensional internal state vector."""
    arousal: float = 0.3        # 0-1
    valence: float = 0.0        # -1 to +1
    dominance: float = 0.5      # 0-1
    energy: float = 0.5         # 0-1
    stability: float = 0.8      # 0-1
    source_signals: dict = field(default_factory=dict)
    timestamp: float = 0.0


# ── Interoceptor ───────────────────────────────────────────

class Interoceptor:
    """Synthesizes internal signals into a continuous state vector.

    Reads from drives, somatic markers, self-model stats, and system
    metrics. All computation is pure arithmetic — no LLM, no network
    calls beyond 3-4 simple DB aggregates.
    """

    def __init__(self):
        self._history: deque[InteroceptiveState] = deque(maxlen=50)
        self._ewma: dict[str, float] = {
            'arousal': 0.3,
            'valence': 0.0,
            'dominance': 0.5,
            'energy': 0.5,
        }
        # Cached stats from self-model (refreshed on dreamstate, not per-tick)
        self._cached_stats: dict[str, Any] = {}

    def update_cached_stats(self, stats: dict) -> None:
        """Update cached self-model stats. Called after dreamstate."""
        self._cached_stats = stats

    async def sense(
        self,
        drives: "DriveAccumulator",
        pool,
        bridge_stats: Any = None,
        obligation_summary: dict | None = None,
        owner_agent: str | None = None,
    ) -> InteroceptiveState:
        """Compute interoceptive state from all internal signals.

        Args:
            drives: The drive accumulator with current pressures.
            pool: asyncpg connection pool for DB queries.
            bridge_stats: Optional BridgeStats for error rate.
            obligation_summary: Optional {obligation_pressure, reliability, ...}
                from the extrinsic ledger (0.9.0) — obligation load raises
                arousal; a reliability deficit becomes guilt in valence.

        Returns:
            InteroceptiveState with smoothed dimensional values.
        """
        signals = await self._collect_signals(drives, pool, bridge_stats, owner_agent)
        if obligation_summary:
            signals['obligation_pressure'] = obligation_summary.get('obligation_pressure', 0.0)
            signals['obligation_reliability'] = obligation_summary.get('reliability', 1.0)

        # Compute stability from history variance (before other dimensions need it)
        stability = self._compute_stability()

        # Compute raw dimensions
        raw_arousal = self._compute_arousal(signals, stability)
        raw_valence = self._compute_valence(signals)
        raw_dominance = self._compute_dominance(signals)
        raw_energy = self._compute_energy(signals)

        # EWMA smoothing (prevents oscillation)
        alpha = 1.0 - config.settings.emotion_inertia  # default 0.2
        self._ewma['arousal'] = alpha * raw_arousal + (1 - alpha) * self._ewma['arousal']
        self._ewma['valence'] = alpha * raw_valence + (1 - alpha) * self._ewma['valence']
        self._ewma['dominance'] = alpha * raw_dominance + (1 - alpha) * self._ewma['dominance']
        self._ewma['energy'] = alpha * raw_energy + (1 - alpha) * self._ewma['energy']

        state = InteroceptiveState(
            arousal=_clamp(self._ewma['arousal'], 0.0, 1.0),
            valence=_clamp(self._ewma['valence'], -1.0, 1.0),
            dominance=_clamp(self._ewma['dominance'], 0.0, 1.0),
            energy=_clamp(self._ewma['energy'], 0.0, 1.0),
            stability=_clamp(stability, 0.0, 1.0),
            source_signals=signals,
            timestamp=time.monotonic(),
        )

        self._history.append(state)
        await viz_emit("interoception.sensed", {"arousal": state.arousal, "valence": state.valence})
        return state

    async def _collect_signals(
        self, drives: "DriveAccumulator", pool, bridge_stats: Any,
        owner_agent: str | None = None,
    ) -> dict:
        """Gather all raw signals from existing infrastructure."""
        signals: dict[str, float] = {}

        # Drive pressures (in-memory, no DB)
        drive_pressures = {
            name: drive.pressure
            for name, drive in drives.drives.items()
        }
        signals['drive_pressures'] = drive_pressures
        # T077: drive.pressure is on a 0..max_pressure scale (default 3.0), but drive_pressure_mean
        # feeds [0,1]-expecting consumers (the arousal drives-weight in _compute_arousal, and appraisal
        # importance) — fed raw a pressured system pins arousal at max (same class as the dead_end_rate
        # saturation fix). Normalize each drive by its OWN cap, then take the mean, so the scalar is a
        # true [0,1] intensity. The raw per-drive pressures remain in drive_pressures (above) for
        # diagnosis, and the rich concern/total signals below are unaffected.
        signals['drive_pressure_mean'] = (
            sum(min(1.0, d.pressure / (d.params.max_pressure or 3.0))
                for d in drives.drives.values())
            / max(len(drives.drives), 1)
        )
        # RC3: a MAX (most-acute) drive-pressure scalar for arousal. The flat mean above STRUCTURALLY
        # dilutes a few maxed drives with many idle ones (e.g. one drive at 0.8 + six zeros → ~0.1),
        # pinning mood at low-arousal 'boredom' even when a drive is screaming. This tracks the single
        # most acute drive instead. It reuses _felt_pressure (genuine diffuse + arbitration-BOUNDED
        # concern, saturated at max_pressure): a genuinely-high diffuse drive (e.g. social chronically
        # near max) registers, while the always-on curiosity-mirror concern channel stays bounded
        # (novelty can't pin arousal at max). Normalized by max_pressure like the mean. Consumed by
        # _compute_arousal ONLY when emotion_arousal_peak is on; otherwise inert (diagnostic).
        # Fail-open: falls back to diffuse pressure if a caller passes a DriveAccumulator without
        # _felt_pressure (e.g. a lightweight test double).
        _felt_pressure = getattr(drives, '_felt_pressure', None)
        signals['drive_pressure_peak'] = max(
            (min(1.0, (_felt_pressure(name, d) if _felt_pressure is not None else d.pressure)
                       / (d.params.max_pressure or 3.0))
             for name, d in drives.drives.items()),
            default=0.0,
        )

        # §6.0: the diffuse scalar above STRUCTURALLY understates concern-backed drives (a drive's
        # pressure may live entirely in its concern aggregate — e.g. novelty via curiosity mirror —
        # while drive.pressure reads ~0). Additionally record the TOTAL STORED pressure (diffuse +
        # saturating concern aggregate, saturated at max_pressure) and the concern aggregate alone,
        # so homeostasis is observable. This is the STORED total: deliberately the RAW (uncapped)
        # value — under novelty_concern_cap it will read ABOVE the capped arbitration pressure the
        # arbiter fires on (e.g. novelty stored 3.0 vs arbitration 1.2), which is the point — the
        # gauge must reveal the saturated channel the cap is bounding, not hide it (drive_state's
        # `total` exposes the capped arbitration figure alongside for the stored-vs-arbitration view).
        # NB it also includes guarded/in-flight concerns — it is NOT the guard-excluding
        # _fire_pressure. Non-mutating: aggregate() WITHOUT exclude_guarded_timeout never touches
        # guards (unlike _fire_pressure's is_guarded path). NEVER folded into drive_pressure_mean
        # (that mean feeds arousal). Default on (observability); OFF restores the legacy signal set.
        if config.settings.interoception_rich_signals and getattr(drives, 'concerns', None) is not None:
            drive_total = {}
            drive_concern = {}
            for name, drive in drives.drives.items():
                maxp = drive.params.max_pressure
                agg = drives.concerns.aggregate(name, maxp)
                drive_concern[name] = agg
                drive_total[name] = min(maxp, drive.pressure + agg)
            signals['drive_total_pressures'] = drive_total
            signals['drive_concern_pressures'] = drive_concern

        # A7b: carried epistemic guilt lives in the 'papered_over' CONCERN aggregate (not the guilt
        # drive's diffuse scalar, which is ~0), normalised over the guilt drive's max_pressure.
        # Feeds valence (guilt hurts) and dominance (chronic guilt → shame, loss of agency).
        signals['guilt_pressure'] = 0.0
        if getattr(drives, 'concerns', None) is not None and 'guilt' in drives.drives:
            gmax = drives.drives['guilt'].params.max_pressure
            if gmax > 0:
                signals['guilt_pressure'] = min(
                    1.0, drives.concerns.aggregate('guilt', gmax) / gmax)

        # Somatic marker average (single aggregate query)
        try:
            marker_avg = await pool.fetchval("""
                SELECT COALESCE(AVG(somatic_marker), 0.0)
                FROM symbol_edges
                WHERE ABS(somatic_marker) > 0.01
            """)
            signals['somatic_marker_avg'] = float(marker_avg or 0.0)
        except Exception:
            signals['somatic_marker_avg'] = 0.0

        # Myelination ratio (single aggregate query)
        try:
            myel = await pool.fetchrow("""
                SELECT
                    COUNT(*) FILTER (WHERE myelinated) AS myelinated,
                    GREATEST(COUNT(*), 1) AS total
                FROM symbol_edges
            """)
            signals['myelination_ratio'] = (
                myel['myelinated'] / myel['total'] if myel else 0.0
            )
        except Exception:
            signals['myelination_ratio'] = 0.0

        # Dead-end rate (single aggregate, last hour)
        try:
            dead_end = await pool.fetchval("""
                SELECT COALESCE(AVG(dead_end_ratio), 0.0) FROM (
                    SELECT dead_end_count::float / GREATEST(hops_reached, 1)
                        AS dead_end_ratio
                    FROM activation_traces
                    WHERE created_at > NOW() - INTERVAL '1 hour'
                    ORDER BY created_at DESC
                    LIMIT 20
                ) sub
            """)
            signals['dead_end_rate'] = float(dead_end or 0.0)
        except Exception:
            signals['dead_end_rate'] = 0.0

        # Novelty rate (recent new nodes, normalized)
        try:
            recent_nodes = await pool.fetchval("""
                SELECT COUNT(*) FROM symbol_nodes
                WHERE created_at > NOW() - INTERVAL '10 minutes'
            """)
            total_nodes = await pool.fetchval(
                "SELECT GREATEST(COUNT(*), 1) FROM symbol_nodes"
            )
            signals['novelty_rate'] = min(
                1.0, (recent_nodes or 0) / max(total_nodes / 100, 1)
            )
        except Exception:
            signals['novelty_rate'] = 0.0

        # Impasse rate (from goals). Owner-scoped (codex P2): on a SHARED graph one agent's stuck
        # pursuits must not lower ANOTHER agent's valence/dominance (or dilute its own tension via a
        # cross-owner active-goal denominator). owner_agent=None (isolated/legacy) counts all —
        # byte-identical. Mirrors the verified_advancement_events scoping below.
        try:
            impasse_count = await pool.fetchval("""
                SELECT COUNT(*) FROM symbol_goals
                WHERE impasse_cycles > 0
                  AND status IN ('active', 'decomposed', 'pursuing')
                  AND ($1::text IS NULL OR owner_agent = $1)
            """, owner_agent)
            active_goals = await pool.fetchval("""
                SELECT GREATEST(COUNT(*), 1) FROM symbol_goals
                WHERE status IN ('active', 'decomposed', 'pursuing')
                  AND ($1::text IS NULL OR owner_agent = $1)
            """, owner_agent)
            signals['impasse_rate'] = (impasse_count or 0) / (active_goals or 1)
        except Exception:
            signals['impasse_rate'] = 0.0

        # Follow-up A: a single bounded [0,1] "unresolved problem tension" scalar for the valence/
        # dominance drag — the WORSE of stuck pursuits (impasse_rate) and concern-backed dissonance on
        # the DEFICIT drives (coherence/uncertainty/competence). EXCLUDES novelty (appetitive curiosity
        # — not a 'problem'), social (relational), and guilt (already handled by guilt_pressure — no
        # double-count). max (not sum) avoids double-counting when an impasse co-mints a concern and
        # keeps it bounded. drive_concern_pressures is present under the default-on
        # interoception_rich_signals; absent → falls back to impasse-only. Always recorded (diagnostic);
        # consumed by _compute_valence/_compute_dominance only when emotion_concern_affect is on.
        _concern = signals.get('drive_concern_pressures', {})
        _problem_concern_peak = max(
            (min(1.0, _concern.get(d, 0.0) / (drives.drives[d].params.max_pressure or 3.0))
             for d in ('coherence', 'uncertainty', 'competence') if d in drives.drives),
            default=0.0,
        )
        signals['problem_tension'] = max(
            min(1.0, signals.get('impasse_rate', 0.0)), _problem_concern_peak)

        # Error rate (from bridge stats, in-memory)
        if bridge_stats is not None:
            triggered = getattr(bridge_stats, 'extractions_triggered', 0)
            errors = getattr(bridge_stats, 'errors', 0)
            signals['error_rate'] = errors / max(triggered, 1)
        else:
            signals['error_rate'] = 0.0

        # Verified-advancement events (G1 §23.3): ABSOLUTE count of earned advancement in a
        # trailing window — goals ACHIEVED + plan-steps VERIFIED-done — the ungameable anchor for
        # dominance (abandon/defer produce NO event). Flag-gated (no cost when off). goal_plan_steps
        # is a G2 table; absent in G1 → 0 (guarded), so on a zero-actuator agent this is
        # achievements-only, honestly ~0.
        if config.settings.goal_planning_enabled:
            try:
                win_h = config.settings.dominance_advancement_window_h
                # Owner-scoped (§23.3 / codex P2): on a SHARED graph one agent's achievements must
                # not raise another agent's dominance. owner_agent=None (isolated/legacy) counts all,
                # unchanged. plan-step scoping lands with the G2 goal_plan_steps table.
                achieved = await pool.fetchval("""
                    SELECT COUNT(*) FROM symbol_goals
                    WHERE status = 'achieved'
                      AND resolved_at > NOW() - (INTERVAL '1 hour' * $1)
                      AND ($2::text IS NULL OR owner_agent = $2)
                """, win_h, owner_agent)
                steps = 0
                try:
                    # Owner-scoped via goal_plans→symbol_goals (codex P2): on a shared graph one
                    # agent's done steps must not raise another's dominance. (Dormant until per-step
                    # completion exists, but scoped now to pre-empt the leak.)
                    steps = await pool.fetchval("""
                        SELECT COUNT(*) FROM goal_plan_steps s
                        JOIN goal_plans p ON p.id = s.plan_id
                        JOIN symbol_goals g ON g.id = p.goal_id
                        WHERE s.state = 'done'
                          AND s.updated_at > NOW() - (INTERVAL '1 hour' * $1)
                          AND ($2::text IS NULL OR g.owner_agent = $2)
                    """, win_h, owner_agent)
                except Exception:
                    steps = 0  # G2 tables absent in G1
                signals['verified_advancement_events'] = float((achieved or 0) + (steps or 0))
            except Exception:
                signals['verified_advancement_events'] = 0.0
        else:
            signals['verified_advancement_events'] = 0.0

        # Cached self-model stats (refreshed on dreamstate, not per-tick)
        signals['prediction_accuracy'] = self._cached_stats.get(
            'predictions', {}
        ).get('accuracy', 0.5)
        signals['hypothesis_hit_rate'] = self._cached_stats.get(
            'hypotheses', {}
        ).get('hit_rate', 0.2)
        _procs = self._cached_stats.get('procedures', {})
        signals['procedure_match_rate'] = _procs.get('match_rate', 0.0)
        # T002: distinguish "no procedure has been tried" (match_rate key absent
        # → the 0.0 above is an absence-default, NOT a measurement) from "tried,
        # 0% reliable" (key present with value 0.0). The G1 dominance blend uses
        # this so a metrics gap never lowers dominance, while a genuine 0% still
        # counts. Existing consumers keep reading the 0.0-defaulted rate.
        signals['procedure_match_measured'] = 'match_rate' in _procs

        return signals

    def _compute_arousal(self, signals: dict, stability: float) -> float:
        """Arousal = how activated is the system overall.

        Every term is a [0,1] rate weighted into a bounded sum — EXCEPT dead_end_rate, which is an
        UNBOUNDED ratio (dead-ends per hop reached; easily ≫1 on a fragmented/sparse graph, e.g. ~5.9
        observed on one deployment). Fed raw it single-handedly pinned arousal near max whenever traversal
        dead-ended, producing a chronic spurious 'overwhelm'. Saturate it to [0,1] here so it behaves
        like the other rates; the raw value stays in source_signals for diagnosis (it's a real graph-
        fragmentation signal, just not a [0,1] arousal input)."""
        dead_ends = min(1.0, max(0.0, signals.get('dead_end_rate', 0.0)))
        # T077: drive_pressure_* is normalized to [0,1] at source (build_signals), but clamp here too
        # — defense-in-depth so a raw 0..max_pressure value passed directly can't pin arousal (same
        # class as dead_end_rate). In the live flow this is already [0,1], so the clamp is a no-op.
        # RC3: with emotion_arousal_peak on, arousal tracks the MOST ACUTE drive (concern-inclusive,
        # cap-aware max) instead of the flat all-drives mean that washed out a maxed drive with idle
        # ones. Default off → reads drive_pressure_mean → byte-identical to prior behaviour.
        drive_key = ('drive_pressure_peak' if config.settings.emotion_arousal_peak
                     else 'drive_pressure_mean')
        drive_pressure = min(1.0, max(0.0, signals.get(drive_key, 0.3)))
        return (
            config.settings.emotion_arousal_weight_drives * drive_pressure
            + config.settings.emotion_arousal_weight_errors * signals.get('error_rate', 0.0)
            + config.settings.emotion_arousal_weight_dead_ends * dead_ends
            + config.settings.emotion_arousal_weight_instability * (1.0 - stability)
            # Pressing obligations are activating (0.9.0).
            + config.settings.emotion_arousal_weight_obligation
              * min(1.0, signals.get('obligation_pressure', 0.0))
        )

    def _compute_valence(self, signals: dict) -> float:
        """Valence = positive/negative balance. Normalized to [-1, +1]."""
        # Raw range: ~-0.5 to ~0.8 → normalize to full [-1, +1]
        raw = (
            0.3 * signals.get('somatic_marker_avg', 0.0)
            + 0.25 * signals.get('prediction_accuracy', 0.5)
            + 0.25 * signals.get('hypothesis_hit_rate', 0.2)
            - 0.2 * signals.get('error_rate', 0.0)
        )
        # Guilt (0.9.0): letting requestors down (low reliability) drags valence
        # down, scaled by temperament — a `detached` system (low conscientiousness)
        # barely feels it; an `anxious_pleaser`/`burnout_prone` one feels it keenly.
        reliability_deficit = 1.0 - signals.get('obligation_reliability', 1.0)
        raw -= (config.settings.emotion_valence_weight_guilt
                * config.settings.conscientiousness * config.settings.failure_valence_cost
                * reliability_deficit)
        # A7b epistemic guilt: carrying papered-over contradictions drags valence down (it hurts),
        # scaled by conscientiousness. Distinct from the obligation-reliability guilt above.
        # Reckoning discharges the guilt → guilt_pressure falls → valence recovers (catharsis).
        raw -= (config.settings.emotion_valence_weight_epistemic_guilt
                * config.settings.conscientiousness * signals.get('guilt_pressure', 0.0))
        # Follow-up A: unresolved problem tension (stuck pursuits + deficit-drive dissonance) drags
        # valence DOWN — the "sting of a failed pursuit" that makes her an agent WITH STAKES, not a
        # curious observer of her own failures. Flat weight (this is frustration, not letting-others-
        # down guilt, so NOT scaled by conscientiousness). Default-off flag → byte-identical.
        if config.settings.emotion_concern_affect:
            raw -= (config.settings.emotion_valence_weight_tension
                    * signals.get('problem_tension', 0.0))
        # Center at 0.15 (neutral with default inputs), scale to [-1, +1]
        return (raw - 0.15) / 0.65  # maps ~-0.5→-1.0, ~0.8→+1.0

    def _compute_dominance(self, signals: dict) -> float:
        """Dominance = control vs helplessness. Normalized to [0, 1]."""
        if config.settings.goal_planning_enabled:
            # G1 (§23.3 REDESIGN): anchor on ABSOLUTE verified-advancement events, NOT an active-
            # goal ratio. The old `-0.35·impasse_rate` term punished valid long plans AND rewarded
            # abandonment/deferral (both lower an active-goal ratio with zero execution). Here
            # dominance rises ONLY with EARNED advancement (a saturating fn of achievements +
            # verified plan-steps in a trailing window); abandon/defer produce no event → cannot
            # move it. Helplessness = the ABSENCE of advancement while goals exist. Weights sum to
            # 1.0 so `raw` is already in [0, 1] (no shift, unlike the legacy formula).
            events = signals.get('verified_advancement_events', 0.0)
            advancement = 1.0 - math.exp(-config.settings.dominance_advancement_k * events)
            myel = signals.get('myelination_ratio', 0.0)
            w_myel = config.settings.emotion_dominance_weight_myelination
            w_adv = config.settings.emotion_dominance_weight_advancement
            if signals.get('procedure_match_measured'):
                # T002: demonstrated procedural reliability joins as a competence
                # term alongside structural myelination. Its weight is carved out
                # of the existing pair (scaled by 1-w_match, preserving the
                # myelination:advancement RATIO so advancement stays the dominant
                # ungameable anchor) → the three weights still sum to 1.0. Only
                # when a procedure has actually been tried; otherwise the original
                # two-term formula stands so a metrics gap can't lower dominance.
                w_match = config.settings.emotion_dominance_weight_procedure_match
                scale = 1.0 - w_match
                raw = (
                    w_myel * scale * myel
                    + w_match * signals.get('procedure_match_rate', 0.0)
                    + w_adv * scale * advancement
                )
            else:
                raw = w_myel * myel + w_adv * advancement
            dom = raw
        else:
            # Legacy formula. Raw range: -0.35 to +0.65 → normalize to [0, 1].
            raw = (
                0.35 * signals.get('myelination_ratio', 0.0)
                + 0.30 * signals.get('procedure_match_rate', 0.0)
                - 0.35 * signals.get('impasse_rate', 0.0)
            )
            # Shift and scale: -0.35→0.0, +0.65→1.0
            dom = (raw + 0.35) / 1.0
        # A7b: chronic carried guilt is a loss of agency — it drags dominance down so the state
        # moves toward the SHAME region (low valence + low dominance), distinct from guilt's
        # moderate dominance. Clamped to [0, 1].
        dom -= config.settings.emotion_dominance_weight_guilt * signals.get('guilt_pressure', 0.0)
        # Follow-up A: the same unresolved tension modestly lowers agency — but the weight is SMALL
        # relative to the valence drag, so a stuck pursuit lands in FRUSTRATION (negative valence +
        # RETAINED dominance → action 'persist' = the productive 'agent with stakes' state) rather than
        # anxiety/withdraw (which needs low dominance). Only severe, sustained tension craters dominance
        # toward anxiety. Default-off → byte-identical.
        if config.settings.emotion_concern_affect:
            dom -= (config.settings.emotion_dominance_weight_tension
                    * signals.get('problem_tension', 0.0))
        return max(0.0, min(1.0, dom))

    def _compute_energy(self, signals: dict) -> float:
        """Energy = resource availability."""
        return (
            0.5 * (1.0 - signals.get('error_rate', 0.0))
            + 0.5 * signals.get('novelty_rate', 0.0)
        )

    def _compute_stability(self) -> float:
        """Stability = inverse of recent state variance.

        High stability = calm (state hasn't been changing).
        Low stability = turbulent (state has been oscillating).
        """
        if len(self._history) < 3:
            return 0.8  # default calm until enough data

        recent = list(self._history)[-10:]
        try:
            variances = [
                statistics.variance([s.arousal for s in recent]),
                statistics.variance([s.valence for s in recent]),
                statistics.variance([s.dominance for s in recent]),
            ]
            avg_variance = sum(variances) / len(variances)
            # Scale: variance of 0.1 → stability 0.0 (very turbulent)
            return max(0.0, 1.0 - min(avg_variance * 10, 1.0))
        except statistics.StatisticsError:
            return 0.8


def _clamp(value: float, lo: float, hi: float) -> float:
    """Clamp value to [lo, hi]."""
    return max(lo, min(hi, value))
