"""
Emotional regulation for nmem-sym.

Active strategies to manage emotional states. Self-improving via LTP/LTD —
the system learns which regulation strategies work for which emotional states.

Six strategies:
- approach:    Lower thresholds, increase exploration (curiosity, excitement)
- avoid:       Raise thresholds, prefer myelinated paths (anxiety)
- suppress:    Temporarily dampen drive pressures (overwhelm)
- reappraise:  Broaden context — more hops, lower thresholds (frustration)
- seek_safety: Fall back to reliable procedures (resignation)
- none:        No intervention needed (calm, satisfaction, flow)

Strategy selection:
1. If calm/satisfied with low intensity → none
2. Query learned preferences from regulation_history (LTP/LTD scores)
3. Fallback to action_tendency → default strategy mapping

Opt-in via NMEM_SYM_EMOTION_ENABLED=1.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from . import config
from .appraisal import AppraisalResult
from .viz_events import viz_emit

if TYPE_CHECKING:
    from .drives import DriveAccumulator

log = logging.getLogger(__name__)


# ── Table SQL (idempotent) ──────────────────────────────────

REGULATION_HISTORY_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS regulation_history (
    id                  BIGSERIAL PRIMARY KEY,
    strategy            TEXT NOT NULL,
    emotion_category    TEXT NOT NULL,
    state_before        JSONB NOT NULL,
    state_after         JSONB,
    effectiveness       FLOAT,
    ltp_score           FLOAT NOT NULL DEFAULT 0.0,
    ltd_score           FLOAT NOT NULL DEFAULT 0.0,
    params_modified     JSONB NOT NULL DEFAULT '{}',
    created_at          TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_regulation_history_created
    ON regulation_history (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_regulation_history_strategy
    ON regulation_history (strategy, emotion_category);
"""


# ── Data types ──────────────────────────────────────────────

@dataclass
class RegulationAction:
    """Record of a regulation strategy application."""
    strategy: str = "none"
    params_modified: dict = field(default_factory=dict)
    state_before: dict = field(default_factory=dict)
    record_id: int | None = None


# Default mapping from action_tendency to regulation strategy
DEFAULT_STRATEGIES: dict[str, str] = {
    "avoid": "avoid",
    "approach": "approach",
    "persist": "reappraise",
    "consolidate": "none",
    "continue": "none",
    "seek": "seek_safety",
    "freeze": "suppress",
    # Guilt (0.9.0): make amends → broaden context and put in more effort to
    # set things right (dedicated expedite/renegotiate strategies are a follow-on).
    "make_amends": "reappraise",
    # Shame (A7b): withdraw → RAISE thresholds (act less, be more cautious — the behavioural
    # correlate of shame's low dominance) via the 'avoid' strategy. Its small coherence nudge
    # surfaces the very contradictions that were papered over, which the A7b conscience brake then
    # steers toward honest reckoning rather than fresh self-deception.
    "withdraw": "avoid",
}

# Categories where no regulation is needed (low intervention threshold)
CALM_CATEGORIES = frozenset({"calm", "satisfaction", "neutral"})

# Effectiveness lookback — ticks to wait before scoring strategy outcome
EFFECTIVENESS_LOOKBACK = 5


# ── Regulator ──────────────────────────────────────────────

class Regulator:
    """Selects and applies regulation strategies based on emotional state.

    Self-improving: tracks strategy outcomes via LTP/LTD scores.
    Over time, effective strategies strengthen and ineffective ones weaken.
    """

    def __init__(self):
        # The recorded action awaiting effectiveness scoring, and the tick it was taken on.
        # T005: this is a DEDICATED slot, held until its EFFECTIVENESS_LOOKBACK window elapses
        # (then scored + freed) — NOT overwritten by each tick's new action. The old code reset
        # `_last_action`/`_last_action_tick` to the current tick on EVERY call, so the measured
        # age was always 1 (< LOOKBACK=5) and `_score_previous` never fired: 114k rows recorded,
        # 0 ever scored in a reference deployment. Single slot = we score one action per matured window (a
        # sampled, un-confounded measurement) rather than tracking overlapping windows.
        self._pending: RegulationAction | None = None
        self._pending_tick: int = 0
        self._tick_counter: int = 0
        self._suppress_until: int = 0  # tick counter for suppress duration

    async def setup(self, pool) -> None:
        """Create tables if needed (idempotent)."""
        await pool.execute(REGULATION_HISTORY_TABLE_SQL)
        log.info("Emotion regulation: tables ready")

    async def regulate(
        self,
        emotion: AppraisalResult,
        drives: "DriveAccumulator",
        activation_params: dict,
        pool,
    ) -> RegulationAction:
        """Select and apply a regulation strategy.

        Args:
            emotion: Current emotional state from appraiser.
            drives: Drive accumulator for pressure injection.
            activation_params: Mutable dict that regulation modifies
                (threshold_scale, max_hops, etc.)
            pool: DB connection for learned preferences.

        Returns:
            RegulationAction describing what was done.
        """
        self._tick_counter += 1

        # Score the PENDING action once its lookback window has fully elapsed, then free the
        # slot so the next action can be tracked. (Pre-T005 the age was measured against a tick
        # reset every call → always 1, never >= LOOKBACK → nothing ever scored.) Scoring runs
        # regardless of the current category — a strategy that calmed the agent is exactly the
        # improvement we want to credit.
        if (
            self._pending is not None
            and (self._tick_counter - self._pending_tick) >= EFFECTIVENESS_LOOKBACK
        ):
            await self._score_previous(emotion, pool)
            self._pending = None

        # Handle active suppress — continue dampening each tick
        if self._suppress_until > self._tick_counter:
            for drive in drives.drives.values():
                drive.pressure = max(0.0, drive.pressure * 0.8)
            # Object-bound pressure must be dampened too, else suppress can
            # never calm concerns (0.8.0 Phase 3).
            if getattr(drives, "concerns", None) is not None:
                drives.concerns.scale_all(0.8)

        # Check if regulation is needed
        if (
            emotion.category in CALM_CATEGORIES
            and emotion.intensity < 0.3
        ):
            # A 'none' tick is not a scorable action and must NOT disturb a maturing pending
            # action (pre-T005 it clobbered `_last_action`, so any calm tick during the window
            # silently cancelled that action's scoring). Leave `_pending` intact.
            return RegulationAction(
                strategy="none",
                state_before=emotion.as_dict(),
            )

        # Select strategy
        strategy = await self._select_strategy(emotion, pool)

        # Apply strategy
        params_modified = self._apply_strategy(
            strategy, emotion, drives, activation_params,
        )

        # Record
        action = RegulationAction(
            strategy=strategy,
            params_modified=params_modified,
            state_before=emotion.as_dict(),
        )

        if strategy != "none" and config.settings.emotion_regulation_learning:
            record_id = await self._record_action(action, emotion, pool)
            action.record_id = record_id
            # Begin a scoring window ONLY when the slot is free — don't clobber a still-maturing
            # action (the T005 bug). The prior action keeps its full LOOKBACK window; this one is
            # tracked once that one has scored and freed the slot.
            if record_id is not None and self._pending is None:
                self._pending = action
                self._pending_tick = self._tick_counter

        if strategy != "none":
            await viz_emit("emotion.regulation", {
                "strategy": strategy,
                "params_modified": params_modified,
                "category_before": emotion.category,
                "intensity": round(emotion.intensity, 3),
            })

        return action

    async def _select_strategy(
        self, emotion: AppraisalResult, pool,
    ) -> str:
        """Select the best regulation strategy.

        1. Query learned preferences (LTP/LTD scores)
        2. Fallback to default mapping
        """
        if config.settings.emotion_regulation_learning:
            try:
                learned = await pool.fetch("""
                    SELECT strategy,
                           AVG(COALESCE(effectiveness, 0)) AS avg_eff,
                           SUM(ltp_score) - SUM(ltd_score) AS net_strength,
                           COUNT(*) AS uses
                    FROM regulation_history
                    WHERE emotion_category = $1
                      AND created_at > NOW() - INTERVAL '7 days'
                    GROUP BY strategy
                    ORDER BY (SUM(ltp_score) - SUM(ltd_score)) DESC
                    LIMIT 5
                """, emotion.category)

                for row in learned:
                    if (
                        row['net_strength'] is not None
                        and row['net_strength'] > 0.3
                        and row['uses'] >= 3
                    ):
                        log.debug(
                            "Regulation: learned strategy '%s' for %s "
                            "(net_strength=%.2f, uses=%d)",
                            row['strategy'], emotion.category,
                            row['net_strength'], row['uses'],
                        )
                        return row['strategy']
            except Exception:
                pass  # fallback to default

        # Default mapping
        return DEFAULT_STRATEGIES.get(emotion.action_tendency, "none")

    def _apply_strategy(
        self,
        strategy: str,
        emotion: AppraisalResult,
        drives: "DriveAccumulator",
        activation_params: dict,
    ) -> dict:
        """Apply the selected strategy. Returns dict of what was modified."""
        modified: dict[str, Any] = {}

        if strategy == "approach":
            # Lower thresholds → fire more eagerly, explore more
            old_scale = activation_params.get('threshold_scale', 1.0)
            activation_params['threshold_scale'] = old_scale * 0.8
            modified['threshold_scale'] = {
                'from': round(old_scale, 3),
                'to': round(activation_params['threshold_scale'], 3),
            }
            # Raise novelty TOWARD a bounded setpoint, not unconditionally. A flat +0.1/tick
            # outpaces decay AND the learning-discharge events (new info / journal → −novelty), so
            # novelty pinned at max_pressure (~4× threshold) and dominated arbitration while the
            # graph was too young to explore — it never relaxed. Injecting only the headroom up to
            # the setpoint keeps novelty dominant early (setpoint > threshold, the newborn prior)
            # yet lets real learning pull it back down. setpoint ≥ max_pressure ⇒ legacy pump.
            nov = drives.drives.get("novelty")
            headroom = (config.settings.approach_novelty_setpoint - nov.pressure) if nov else 0.1
            inject = max(0.0, min(0.1, headroom))
            if inject > 0.0:
                drives.inject_pressure("novelty", inject, "emotion: approach mode")
            modified['novelty_injection'] = round(inject, 3)

        elif strategy == "avoid":
            # Raise thresholds → be more selective, prefer known paths
            old_scale = activation_params.get('threshold_scale', 1.0)
            activation_params['threshold_scale'] = old_scale * 1.3
            modified['threshold_scale'] = {
                'from': round(old_scale, 3),
                'to': round(activation_params['threshold_scale'], 3),
            }
            drives.inject_pressure("coherence", 0.1, "emotion: avoid mode")
            modified['coherence_injection'] = 0.1

        elif strategy == "suppress":
            # Temporarily dampen all drive pressures
            self._suppress_until = self._tick_counter + 5
            for name, drive in drives.drives.items():
                old_p = drive.pressure
                drive.pressure = max(0.0, drive.pressure * 0.5)
                modified[f'drive_{name}_suppressed'] = {
                    'from': round(old_p, 3),
                    'to': round(drive.pressure, 3),
                }
            # Dampen object-bound pressure too (0.8.0 Phase 3).
            if getattr(drives, "concerns", None) is not None:
                drives.concerns.scale_all(0.5)
                modified['concerns_suppressed'] = True

        elif strategy == "reappraise":
            # Broaden context — more hops, lower thresholds (one-shot)
            old_hops = activation_params.get('max_hops', 3)
            old_scale = activation_params.get('threshold_scale', 1.0)
            activation_params['max_hops'] = old_hops + 1
            activation_params['threshold_scale'] = old_scale * 0.7
            modified['max_hops'] = {'from': old_hops, 'to': old_hops + 1}
            modified['threshold_scale'] = {
                'from': round(old_scale, 3),
                'to': round(activation_params['threshold_scale'], 3),
            }

        elif strategy == "seek_safety":
            # Prefer myelinated, reduce complexity
            old_scale = activation_params.get('threshold_scale', 1.0)
            activation_params['threshold_scale'] = old_scale * 1.5
            modified['threshold_scale'] = {
                'from': round(old_scale, 3),
                'to': round(activation_params['threshold_scale'], 3),
            }
            # Reduce goal decomposition complexity
            modified['goal_simplification'] = True

        # strategy == "none" → no modifications

        return modified

    async def _score_previous(
        self, current_emotion: AppraisalResult, pool,
    ) -> None:
        """Score the effectiveness of the pending regulation action (its lookback window has
        elapsed). Compares the current emotional state to the state captured when the strategy
        was applied and writes effectiveness + an LTP/LTD nudge onto its regulation_history row,
        which `_select_strategy` then reads to prefer strategies that have worked."""
        if self._pending is None or self._pending.record_id is None:
            return

        before = self._pending.state_before
        # Effectiveness: did valence improve? Did arousal move toward 0.5?
        valence_diff = current_emotion.valence - before.get('valence', 0.0)
        arousal_target_diff = (
            abs(current_emotion.arousal - 0.5) - abs(before.get('arousal', 0.5) - 0.5)
        )
        dominance_diff = current_emotion.dominance - before.get('dominance', 0.5)

        # Positive effectiveness = things improved
        effectiveness = (
            0.4 * valence_diff        # valence went up = good
            - 0.3 * arousal_target_diff  # arousal moved toward 0.5 = good (negative diff = improvement)
            + 0.3 * dominance_diff    # dominance went up = good
        )

        try:
            # Update the record
            await pool.execute("""
                UPDATE regulation_history
                SET state_after = $2::jsonb,
                    effectiveness = $3
                WHERE id = $1
            """,
                self._pending.record_id,
                json.dumps(current_emotion.as_dict()),
                effectiveness,
            )

            # Apply LTP/LTD
            if effectiveness > 0.3:
                await pool.execute("""
                    UPDATE regulation_history
                    SET ltp_score = ltp_score + 0.1
                    WHERE id = $1
                """, self._pending.record_id)
            elif effectiveness < -0.1:
                await pool.execute("""
                    UPDATE regulation_history
                    SET ltd_score = ltd_score + 0.1
                    WHERE id = $1
                """, self._pending.record_id)

        except Exception as e:
            log.warning("Regulation scoring failed: %s", e)

    async def _record_action(
        self, action: RegulationAction, emotion: AppraisalResult, pool,
    ) -> int | None:
        """Store regulation action for future learning."""
        try:
            row = await pool.fetchrow("""
                INSERT INTO regulation_history
                    (strategy, emotion_category, state_before, params_modified)
                VALUES ($1, $2, $3::jsonb, $4::jsonb)
                RETURNING id
            """,
                action.strategy,
                emotion.category,
                json.dumps(action.state_before),
                json.dumps(action.params_modified),
            )
            return row['id'] if row else None
        except Exception as e:
            log.warning("Regulation recording failed: %s", e)
            return None
