"""Temporal awareness — making time a first-class pressure source.

Humans don't just track time; they feel it. The passage of time itself
creates urgency, unease, and anticipation. This module gives the drive
system temporal perception:

  T1: Event silence — "it's too quiet"
  T2: Prediction deadlines — "this should have happened by now"
  T3: Knowledge staleness — "I haven't checked on X in a while"
  T4: Processing backlog — "events are piling up faster than I can integrate"

Hooks into the drive tick loop. Runs checks periodically (default every
30s, not every tick) to stay fast. Emits drive events that the accumulator
processes like any other event.

Opt-in via NMEM_SYM_TEMPORAL_AWARENESS_ENABLED=1.
"""
from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

from . import config
from .viz_events import viz_emit

log = logging.getLogger(__name__)


@dataclass
class TemporalState:
    """Observable state for diagnostics and viz."""
    event_rate_per_min: float = 0.0
    avg_event_rate_per_min: float = 0.0
    silence_active: bool = False
    overdue_predictions: int = 0
    approaching_predictions: int = 0
    stale_regions: int = 0
    speculation_backlog: int = 0
    backlog_size: int = 0
    last_check: float = 0.0


class TemporalAwareness:
    """Temporal perception for the drive system.

    Call `on_event()` for every event (tracks event rate).
    Call `tick(pool, drives)` periodically (checks temporal signals).
    """

    def __init__(self):
        # T1: Event rate tracking (rolling window)
        self._event_times: deque[float] = deque(maxlen=200)
        self._rate_history: deque[float] = deque(maxlen=30)
        self._silence_emitted = False

        # Tick throttle — only check DB every N seconds
        self._last_check: float = 0.0
        self._check_interval = config.settings.temporal_check_interval_s

        # Observable state
        self.state = TemporalState()

    def on_event(self, event: dict) -> None:
        """Record an event timestamp for rate tracking."""
        self._event_times.append(time.monotonic())

    async def tick(self, pool: Any, drives: Any) -> None:
        """Run temporal checks and emit drive pressure.

        Called from bridge.tick_drives(). Throttled to run actual DB
        checks only every TEMPORAL_CHECK_INTERVAL_S seconds.
        """
        now = time.monotonic()

        # Always update event rate (cheap, no DB)
        self._update_event_rate(now)

        # Throttle DB checks
        if now - self._last_check < self._check_interval:
            return
        self._last_check = now
        self.state.last_check = now

        # Run all temporal signals
        await self._check_silence(drives)
        await self._check_prediction_deadlines(pool, drives)
        await self._check_speculation_backlog(pool, drives)
        await self._check_staleness(pool, drives)
        await self._check_backlog(pool, drives)

        # Emit viz event
        await viz_emit("temporal.state", {
            "event_rate": round(self.state.event_rate_per_min, 2),
            "avg_rate": round(self.state.avg_event_rate_per_min, 2),
            "silence": self.state.silence_active,
            "overdue_predictions": self.state.overdue_predictions,
            "approaching_predictions": self.state.approaching_predictions,
            "stale_regions": self.state.stale_regions,
            "backlog": self.state.backlog_size,
        })

    # ── T1: Event silence ─────────────────────────────────

    def _update_event_rate(self, now: float) -> None:
        """Compute current events/minute from rolling window."""
        window = config.settings.temporal_silence_window_s
        cutoff = now - window

        # Count events in window
        recent = sum(1 for t in self._event_times if t > cutoff)
        rate = recent / (window / 60.0)  # events per minute

        self.state.event_rate_per_min = round(rate, 2)

        # Update moving average
        self._rate_history.append(rate)
        if self._rate_history:
            avg = sum(self._rate_history) / len(self._rate_history)
            self.state.avg_event_rate_per_min = round(avg, 2)

    async def _check_silence(self, drives: Any) -> None:
        """T1: Detect unusual event silence."""
        avg = self.state.avg_event_rate_per_min
        current = self.state.event_rate_per_min
        threshold = config.settings.temporal_silence_threshold

        if avg <= 0:
            # Not enough history to judge
            self.state.silence_active = False
            return

        ratio = current / avg if avg > 0 else 1.0

        if ratio < threshold:
            if not self._silence_emitted:
                # Emit once per silence period
                drives.on_event({
                    "type": "temporal.silence",
                    "data": {
                        "current_rate": current,
                        "avg_rate": avg,
                        "ratio": round(ratio, 3),
                        # T079: deeper silence (lower ratio vs the running average) is more activating.
                        "magnitude": round(min(3.0, 1.0 + max(0.0, 1.0 - ratio)), 3),
                    },
                })
                self._silence_emitted = True
                self.state.silence_active = True
                log.info(
                    "Temporal: silence detected (%.1f events/min vs %.1f avg, ratio=%.2f)",
                    current, avg, ratio,
                )
        else:
            if self._silence_emitted:
                # Silence ended — emit recovery
                drives.on_event({
                    "type": "temporal.silence_ended",
                    "data": {"current_rate": current, "avg_rate": avg},
                })
                log.info("Temporal: silence ended (%.1f events/min)", current)
            self._silence_emitted = False
            self.state.silence_active = False

    # ── T2: Prediction deadlines ──────────────────────────

    async def _check_prediction_deadlines(self, pool: Any, drives: Any) -> None:
        """T2: Check for predictions approaching or past their expected resolution."""
        try:
            rows = await pool.fetch("""
                SELECT id, action_description, expected_by, created_at,
                       EXTRACT(EPOCH FROM (NOW() - created_at)) AS age_seconds,
                       EXTRACT(EPOCH FROM (expected_by - NOW())) AS remaining_seconds
                FROM symbol_predictions
                WHERE status = 'pending'
                  AND expected_by IS NOT NULL
                ORDER BY expected_by ASC
                LIMIT 20
            """)
        except Exception as e:
            log.debug("Temporal: prediction deadline check failed: %s", e)
            return

        overdue = 0
        approaching = 0

        for row in rows:
            # Postgres returns these as Decimal; coerce to float so downstream
            # float arithmetic (e.g. 0.05 * (1 + overdue_factor)) doesn't raise
            # TypeError: unsupported operand type(s) for *: 'float' and 'Decimal'.
            remaining = float(row["remaining_seconds"] or 0)
            age = float(row["age_seconds"] or 0)

            if remaining < 0:
                # Past deadline
                overdue += 1
                overdue_factor = min(abs(remaining) / max(age, 1), 3.0)
                pressure = 0.05 * (1 + overdue_factor)
                drives.on_event({
                    "type": "temporal.prediction_overdue",
                    "data": {
                        "prediction_id": row["id"],
                        "overdue_seconds": abs(remaining),
                        "pressure": round(pressure, 3),
                        # T079: urgency scales with lateness (1× on-time → 4× at 3× overdue).
                        "magnitude": round(1.0 + overdue_factor, 3),
                    },
                })
            elif age > 0:
                # Check if approaching (past 50% of expected window)
                total_window = age + remaining
                progress = age / total_window if total_window > 0 else 0
                if progress > 0.5:
                    approaching += 1

        self.state.overdue_predictions = overdue
        self.state.approaching_predictions = approaching

        if overdue:
            log.info("Temporal: %d overdue predictions, %d approaching", overdue, approaching)

    # ── T2b: Speculation backlog (Phase-1 Uncertainty intake, §8.4) ──────

    async def _check_speculation_backlog(self, pool: Any, drives: Any) -> None:
        """Convert the standing low-confidence speculative-hypothesis reservoir into TARGETED
        `speculation` concerns so diffuse verify becomes targeted verify.

        The reservoir (design §5: 6,000+ speculative hypotheses) otherwise only ever fed uncertainty
        diffuse pressure that a diffuse verify honest-0s — pressure with no dischargeable target. This
        sweep surfaces the most-uncertain (lowest-confidence) speculative hypotheses as object-bound
        concerns keyed on `hypothesis_id`, which route to a targeted verify (deterministic grounding).
        Bounded to `uncertainty_speculation_max_concerns` per tick so the reservoir is metered into
        pressure rather than flooding arbitration in one pass (the setpoint is the aggregate ceiling).

        OFF by default (`uncertainty_speculation_backlog`) → no emission, byte-identical."""
        if not config.settings.uncertainty_speculation_backlog:
            return
        limit = max(0, int(config.settings.uncertainty_speculation_max_concerns))
        if limit == 0:
            return
        max_conf = float(config.settings.uncertainty_speculation_max_confidence)
        try:
            rows = await pool.fetch(
                """
                SELECT id, description, confidence
                FROM symbol_hypotheses
                WHERE status = 'speculative'
                  AND COALESCE(confidence, 0.0) < $1
                ORDER BY COALESCE(confidence, 0.0) ASC, id ASC
                LIMIT $2
                """,
                max_conf, limit,
            )
        except Exception as e:
            log.debug("Temporal: speculation backlog check failed: %s", e)
            return

        self.state.speculation_backlog = len(rows)
        for row in rows:
            desc = row["description"] or f"speculative hypothesis #{row['id']}"
            drives.on_event({
                "type": "temporal.speculation_backlog",
                "data": {
                    "hypothesis_id": row["id"],
                    "description": desc,
                    "confidence": round(float(row["confidence"] or 0.0), 3),
                },
            })
        if rows:
            log.info("Temporal: surfaced %d speculative hypotheses as verify targets "
                     "(most-uncertain first)", len(rows))

    # ── T3: Knowledge staleness ───────────────────────────

    async def _check_staleness(self, pool: Any, drives: Any) -> None:
        """T3: Find well-grounded knowledge regions that haven't been activated recently."""
        hours = config.settings.temporal_staleness_hours
        min_groundedness = config.settings.temporal_staleness_min_groundedness

        try:
            rows = await pool.fetch("""
                SELECT node_type,
                       MAX(last_activated) AS latest_activation,
                       AVG(groundedness) AS avg_groundedness,
                       COUNT(*) AS node_count
                FROM symbol_nodes
                WHERE NOT archived
                  AND groundedness >= $1
                GROUP BY node_type
                HAVING MAX(last_activated) < NOW() - make_interval(hours => $2)
                   AND COUNT(*) >= 3
                ORDER BY MAX(last_activated) ASC
                LIMIT 10
            """, min_groundedness, hours)
        except Exception as e:
            log.debug("Temporal: staleness check failed: %s", e)
            return

        self.state.stale_regions = len(rows)

        if rows:
            # T080: carry the stalest NODE_TYPE so this event mints an object-bound novelty region
            # concern that routes to the `explore` actuator — which re-activates the actual stalest
            # NODES of that type (not the type-word), advancing their last_activated so the region
            # genuinely refreshes. One concern/tick (the stalest type); as it refreshes, the
            # next-stalest becomes top next tick, so the stale backlog drains one type at a time
            # without minting 5 concerns (and 5× the coherence diffuse delta) at once.
            top = rows[0]
            drives.on_event({
                "type": "temporal.knowledge_stale",
                "data": {
                    "node_type": top["node_type"],
                    "stale_region_count": len(rows),
                    # T079: more stale regions ⇒ more activating (1× at 1 → 4× at 15+).
                    "magnitude": round(min(4.0, 1.0 + len(rows) / 5.0), 3),
                    "regions": [
                        {
                            "node_type": r["node_type"],
                            "node_count": r["node_count"],
                            "avg_groundedness": round(float(r["avg_groundedness"]), 2),
                        }
                        for r in rows[:5]
                    ],
                },
            })
            log.info(
                "Temporal: %d stale knowledge regions (top: %s, %d nodes)",
                len(rows), rows[0]["node_type"], rows[0]["node_count"],
            )

    # ── T4: Processing backlog ────────────────────────────

    async def _check_backlog(self, pool: Any, drives: Any) -> None:
        """T4: Detect gap between received events and integrated knowledge."""
        try:
            # Count LTM entries not yet extracted into triples
            backlog = await pool.fetchval("""
                SELECT COUNT(*)
                FROM nmem_long_term_memory ltm
                WHERE NOT EXISTS (
                    SELECT 1 FROM symbol_extraction_log sel
                    WHERE sel.entry_id = ltm.id
                )
            """)
        except Exception as e:
            log.debug("Temporal: backlog check failed: %s", e)
            return

        backlog = backlog or 0
        self.state.backlog_size = backlog

        if backlog > 0:
            pressure = min(
                backlog * config.settings.temporal_backlog_pressure_per_entry,
                0.5,  # cap
            )
            drives.on_event({
                "type": "temporal.processing_backlog",
                "data": {
                    "unextracted_count": backlog,
                    "pressure": round(pressure, 3),
                    # T079: a larger backlog is more activating (1× at ~none → 4× at ~60+ unextracted).
                    # Stays DIFFUSE by design — a backlog is a bulk state with no per-object concern
                    # target (the actuator would be the extraction pipeline, not a drive handler);
                    # magnitude scaling is the honest improvement here (T080 diffuse-by-design note).
                    "magnitude": round(min(4.0, 1.0 + backlog / 20.0), 3),
                },
            })
            if backlog >= 10:
                log.info("Temporal: processing backlog of %d unextracted entries", backlog)
