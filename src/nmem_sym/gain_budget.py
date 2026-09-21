"""Dreamstate expected-gain budgeting (Slice D+) — attention allocation over offline cognition.

Nearly every dreamstate op runs unconditionally each cycle, even the ones that reliably
produce nothing (e.g. LLM hypothesis generation on a graph region that never yields a
keeper). This tracks each op's ROLLING YIELD and lets the scheduler skip a consistently
low-return op — spending the cycle's compute where the expected gain is highest.

Per op it keeps an EWMA of yield (``gain_ewma``). ``should_run_op`` runs an op when its gain
is at/above a floor, and — so a starved op can recover if the graph changes — also during a
warm-up and after ``max_skips`` consecutive skips (a forced re-measurement). Deterministic
(no RNG) so it's replayable and testable. ``record_op_outcome`` folds the observed yield back
in (ran) or counts a skip.

Opt-in via ``NMEM_SYM_DREAMSTATE_GAIN_BUDGET`` (default off → ``should_run_op`` always True,
nothing recorded → byte-identical). Best-effort: any error fails OPEN (op runs), never
starving cognition on a storage glitch.
"""
from __future__ import annotations

import logging

from nmem_sym import config

log = logging.getLogger(__name__)

_table_ready = False

_ALPHA = 0.3            # EWMA weight on the newest yield observation
_GAIN_FLOOR = 0.5       # run an op whose rolling yield is >= this (else consider skipping)
#
# WHAT "YIELD" MUST MEAN. The floor only works if yield tracks VALUE. Feeding it a
# volume count makes the budget reward whichever op emits the most rows, and then
# protects that op from ever being throttled. Observed live on Michelle 2026-09-21:
# hypothesis_generation was fed its raw stored-row count and sat at gain_ewma 24.26
# — 48x this floor, rated her most productive activity by 4x — while 93% of those
# hypotheses were self-confirmed and 56% unfalsifiable. She reported "burning cycles
# on hypothesis" and was right; the mechanism built to prevent that was causing it.
# A caller passing yield_count MUST pass something that degrades when the op stops
# producing value, not when it stops producing rows.
_WARMUP_RUNS = 3        # always run until we have this many measurements
_MAX_SKIPS = 5          # force a re-measurement run after this many consecutive skips

OP_GAIN_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS dreamstate_op_gain (
    op_name           TEXT PRIMARY KEY,
    gain_ewma         FLOAT NOT NULL DEFAULT 0.0,
    runs              INT NOT NULL DEFAULT 0,
    consecutive_skips INT NOT NULL DEFAULT 0,
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""

# `updated_at` moves on EVERY touch, including a skip. A lagging yield windowed on
# it would therefore measure "since last CONSIDERED", which collapses to roughly
# one cycle after a skip — and because the forced re-measurement fires only after
# _MAX_SKIPS consecutive skips, it would then measure a ~1-cycle window, see ~0
# yield, fold that into the EWMA and re-skip. The one escape hatch from starvation
# would defeat itself. `last_ran_at` is written ONLY by _RAN_SQL.
OP_GAIN_LAST_RAN_SQL = """
ALTER TABLE dreamstate_op_gain
    ADD COLUMN IF NOT EXISTS last_ran_at TIMESTAMPTZ;
"""

_RAN_SQL = """
INSERT INTO dreamstate_op_gain (op_name, gain_ewma, runs, consecutive_skips, last_ran_at)
VALUES ($1, $2, 1, 0, NOW())
ON CONFLICT (op_name) DO UPDATE SET
    gain_ewma = $3 * $2 + (1 - $3) * dreamstate_op_gain.gain_ewma,
    runs = dreamstate_op_gain.runs + 1,
    consecutive_skips = 0,
    updated_at = NOW(),
    last_ran_at = NOW()
"""

# Ran, but the yield could not be MEASURED (no window yet, or the ledger read
# failed). Advance the run bookkeeping and the window, but leave gain_ewma alone:
# folding in a fabricated number is how a single transient error becomes a
# permanent distortion. A missing measurement is not a measurement of zero — and
# it is not a measurement of the stored-row count either, which is the signal this
# change exists to stop trusting.
_RAN_UNMEASURED_SQL = """
INSERT INTO dreamstate_op_gain (op_name, gain_ewma, runs, consecutive_skips, last_ran_at)
VALUES ($1, 0.0, 1, 0, NOW())
ON CONFLICT (op_name) DO UPDATE SET
    runs = dreamstate_op_gain.runs + 1,
    consecutive_skips = 0,
    updated_at = NOW(),
    last_ran_at = NOW()
"""

_SKIP_SQL = """
INSERT INTO dreamstate_op_gain (op_name, consecutive_skips)
VALUES ($1, 1)
ON CONFLICT (op_name) DO UPDATE SET
    consecutive_skips = dreamstate_op_gain.consecutive_skips + 1,
    updated_at = NOW()
"""


async def _ensure_table(pool) -> bool:
    global _table_ready
    if _table_ready:
        return True
    try:
        await pool.execute(OP_GAIN_TABLE_SQL)
        await pool.execute(OP_GAIN_LAST_RAN_SQL)   # additive; pre-existing tables
        _table_ready = True
    except Exception as e:  # noqa: BLE001
        log.warning("dreamstate_op_gain table ensure failed: %s", e)
        return False
    return True


async def last_run_at(pool, op_name: str):
    """When this op last RAN — NOT when it was last considered.

    `updated_at` moves on every touch including a skip, so windowing a lagging
    yield on it collapses the window to ~1 cycle after any skip, and the forced
    re-measurement then measures that 1-cycle window, sees ~0, and re-skips. The
    escape hatch from starvation would defeat itself. `last_ran_at` is written
    only by a real run.

    Returns None before the first run, when budgeting is off, or on any failure.
    Callers must treat None as "no window" rather than inventing one.
    """
    if not getattr(config.settings, "dreamstate_gain_budget_enabled", False):
        return None                                  # byte-identical when off
    try:
        if not await _ensure_table(pool):
            return None
        return await pool.fetchval(
            "SELECT last_ran_at FROM dreamstate_op_gain "
            "WHERE op_name = $1 AND runs > 0",
            op_name)
    except Exception as e:  # noqa: BLE001 — budgeting must never break a cycle
        log.debug("last_run_at(%s) failed: %s", op_name, e)
        return None


async def should_run_op(pool, op_name: str, *, floor: float = _GAIN_FLOOR,
                        warmup: int = _WARMUP_RUNS, max_skips: int = _MAX_SKIPS) -> bool:
    """True if ``op_name`` should run this cycle. Always True when the feature is off (→
    byte-identical). When on: run during warm-up, after too many consecutive skips (forced
    re-measurement), or when the rolling yield is at/above ``floor``. Fails OPEN on any error
    — a storage glitch must never starve cognition."""
    if not getattr(config.settings, "dreamstate_gain_budget_enabled", False):
        return True
    try:
        if not await _ensure_table(pool):
            return True
        row = await pool.fetchrow(
            "SELECT gain_ewma, runs, consecutive_skips FROM dreamstate_op_gain "
            "WHERE op_name = $1", op_name)
        if row is None or row["runs"] < warmup:
            return True                                  # never seen / still measuring
        if row["consecutive_skips"] >= max_skips:
            return True                                  # forced re-measurement
        return row["gain_ewma"] >= floor
    except Exception as e:  # noqa: BLE001 — fail open (run) rather than starve
        log.debug("should_run_op(%s) failed, running: %s", op_name, e)
        return True


async def record_op_outcome(pool, op_name: str, *, ran: bool,
                            yield_count: float | None = 0.0) -> None:
    """Fold an op's result into its rolling gain.

    ``ran`` False       → count a skip.
    ``ran`` True, yield → EWMA update with ``yield_count``.
    ``ran`` True, None  → RAN BUT UNMEASURED: advance runs and the window,
                          leave gain_ewma untouched.

    The None case matters. A caller whose yield measurement failed must not
    substitute a different number — a zero would throttle a healthy op toward
    silence, and the stored-row count is precisely the volume signal this
    budgeting was changed to stop trusting. One transient error should cost a
    measurement, not distort the average.

    No-op unless the feature is on; best-effort, never raises.
    """
    if not getattr(config.settings, "dreamstate_gain_budget_enabled", False):
        return
    try:
        if not await _ensure_table(pool):
            return
        if not ran:
            await pool.execute(_SKIP_SQL, op_name)
        elif yield_count is None:
            await pool.execute(_RAN_UNMEASURED_SQL, op_name)
        else:
            await pool.execute(_RAN_SQL, op_name, float(yield_count), _ALPHA)
    except Exception as e:  # noqa: BLE001
        log.debug("record_op_outcome(%s) failed: %s", op_name, e)
