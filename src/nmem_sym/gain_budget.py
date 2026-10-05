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

Gated by ``NMEM_SYM_DREAMSTATE_GAIN_BUDGET``, which now DEFAULTS ON (config.py) — this is
live on every deployment at upgrade, not opt-in. Setting it to 0 restores ``should_run_op``
always True with nothing recorded.

FAILS OPEN, and that is load-bearing rather than merely defensive: any error runs the op, an
unmeasurable yield runs the op, and a yield expressed in stale units is replaced rather than
blended. Throttling on a signal we cannot read turns a storage glitch into a permanent
cognitive deficit — a defect twice as bad as the low-return work the budget exists to trim.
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
# protects that op from ever being throttled. Observed live in a reference deployment:
# hypothesis_generation was fed its raw stored-row count and sat at gain_ewma 24.26
# — 48x this floor, rated the most productive activity by 4x — while 93% of those
# hypotheses were self-confirmed and 56% unfalsifiable. The agent reported "burning cycles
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
# would defeat itself. `last_ran_at` is advanced only by a RUN (_RAN_SQL or
# _RAN_UNMEASURED_SQL) — never by _SKIP_SQL.
OP_GAIN_LAST_RAN_SQL = """
ALTER TABLE dreamstate_op_gain
    ADD COLUMN IF NOT EXISTS last_ran_at TIMESTAMPTZ;
"""

# How many consecutive UNMEASURED runs before the budget gives up on measuring and
# lets the op run unconditionally. Without this, persistent unmeasurability pins
# gain_ewma at its seed and the op is throttled forever with no recovery path —
# strictly worse than the volume signal this change replaced, and a direct
# contradiction of this module's fail-open contract.
OP_GAIN_UNMEASURED_SQL = """
ALTER TABLE dreamstate_op_gain
    ADD COLUMN IF NOT EXISTS consecutive_unmeasured INT NOT NULL DEFAULT 0;
"""
# Fail open on the FIRST unmeasured run. `consecutive_unmeasured` only advances on
# a RUN, and a below-floor op runs once per _MAX_SKIPS+1 cycles — so a threshold of
# 2 took ~12 cycles to engage, holding the op at 1-in-6 for ~12 nights on a daily
# cadence. Waiting to stop throttling on a signal we already know we cannot read
# buys nothing: running an extra cycle is exactly what the op did before.
_MAX_UNMEASURED = 1

# Distinguishes "the caller supplied no yield" from "the caller measured zero".
# Needed because the skip path folds an already-measured harvest: with a plain
# 0.0 default, a legacy `record_op_outcome(..., ran=False)` would fold a zero it
# was never given and depress the average of an op that simply was not measured.
class _Unset:
    def __repr__(self):  # pragma: no cover - debugging aid
        return "<unset>"


_UNSET = _Unset()

# What the persisted gain_ewma is denominated in. When a caller changes how yield
# is computed the old average is meaningless, and ON CONFLICT deliberately blends
# rather than replaces — so the reference deployment's 24.26 (stored ROWS per cycle) would have
# needed ~11 measured zero-yield runs, about 12 nights, to decay below the floor.
# The fix would have been inert for a fortnight on the exact deployment that
# motivated it. A basis change now REPLACES the average instead of blending.
_YIELD_BASIS_ROWS = "stored_rows"
_YIELD_BASIS_VERDICTS = "terminal_verdicts"

OP_GAIN_BASIS_SQL = """
ALTER TABLE dreamstate_op_gain
    ADD COLUMN IF NOT EXISTS yield_basis TEXT;
"""

# `runs` counts every run, measured or not, so it could satisfy the warm-up while
# the EWMA had seen fewer than _WARMUP_RUNS actual observations — letting a
# throttle be decided on too little evidence, which is the very thing the warm-up
# exists to prevent (and which the basis-change `runs` reset was written to avoid).
# The warm-up gate now counts MEASURED runs.
OP_GAIN_MEASURED_SQL = """
ALTER TABLE dreamstate_op_gain
    ADD COLUMN IF NOT EXISTS measured_runs INT NOT NULL DEFAULT 0;
"""

# Timestamps of recent runs, pruned to the caller's window. Needed because a
# verdict-based yield has to be expressed PER RUN: the verdict count is a
# wall-clock stock (verdicts resolved in the last N hours) while the COST is per
# run, so feeding the raw count made any non-zero harvest pin the EWMA above the
# floor forever no matter how often the op ran — F25 with a new numerator.
# value-per-cost = verdicts_in_window / runs_in_window.
OP_GAIN_RUNTIMES_SQL = """
ALTER TABLE dreamstate_op_gain
    ADD COLUMN IF NOT EXISTS run_times JSONB NOT NULL DEFAULT '[]'::jsonb;
"""

_RAN_SQL = """
INSERT INTO dreamstate_op_gain
    (op_name, gain_ewma, runs, consecutive_skips, last_ran_at, yield_basis,
     measured_runs, run_times)
VALUES ($1, $2, 1, 0, NOW(), $4, 1, jsonb_build_array(to_jsonb(NOW())))
ON CONFLICT (op_name) DO UPDATE SET
    -- Blend only when the stored average is in the SAME units. A basis change
    -- makes the old value meaningless, and blending would let it dominate for
    -- ~1/alpha runs.
    -- COALESCE, because a pre-upgrade row has yield_basis NULL and that means
    -- LEGACY stored-row units, not "unknown". Treating NULL as merely different
    -- would replace the EWMA of every other op on upgrade too — postmortem
    -- distillation has always fed a row count and its average is still valid.
    gain_ewma = CASE
        WHEN COALESCE(dreamstate_op_gain.yield_basis, $5) IS DISTINCT FROM $4
            THEN $2
        ELSE $3 * $2 + (1 - $3) * dreamstate_op_gain.gain_ewma
    END,
    runs = CASE
        -- A basis change restarts the warm-up too: `measured_runs` gates
        -- should_run_op's "still measuring" branch, and carrying it forward would
        -- let a single fresh sample in new units decide a throttle.
        WHEN COALESCE(dreamstate_op_gain.yield_basis, $5) IS DISTINCT FROM $4
            THEN 1
        ELSE dreamstate_op_gain.runs + 1
    END,
    measured_runs = CASE
        WHEN COALESCE(dreamstate_op_gain.yield_basis, $5) IS DISTINCT FROM $4
            THEN 1
        ELSE COALESCE(dreamstate_op_gain.measured_runs, 0) + 1
    END,
    consecutive_skips = 0,
    consecutive_unmeasured = 0,
    updated_at = NOW(),
    last_ran_at = NOW(),
    yield_basis = $4,
    -- Append this run and prune anything older than the retention horizon. Kept
    -- generous (30d) so a caller may ask about any window it likes.
    run_times = (
        SELECT COALESCE(jsonb_agg(ts), '[]'::jsonb)
        FROM (
            SELECT ts FROM jsonb_array_elements_text(
                     COALESCE(dreamstate_op_gain.run_times, '[]'::jsonb)
                   ) AS old(ts)
            WHERE ts::timestamptz > NOW() - interval '30 days'
            UNION ALL
            SELECT to_jsonb(NOW())::text
        ) kept
    )
"""

# Ran, but the yield could not be MEASURED (no window yet, or the ledger read
# failed). Advance the run bookkeeping and the window, but leave gain_ewma alone:
# folding in a fabricated number is how a single transient error becomes a
# permanent distortion. A missing measurement is not a measurement of zero — and
# it is not a measurement of the stored-row count either, which is the signal this
# change exists to stop trusting.
# Seeded at the FLOOR, not 0.0. A never-measured op must be presumed adequate:
# seeding 0.0 meant the very first unmeasured run wrote a below-floor average that
# nothing would ever raise, throttling the op to 1 cycle in _MAX_SKIPS+1 forever.
# Reproduced over 30 cycles: runs=7, gain_ewma=0.0, no recovery.
_RAN_UNMEASURED_SQL = """
INSERT INTO dreamstate_op_gain
    (op_name, gain_ewma, runs, consecutive_skips, consecutive_unmeasured,
     last_ran_at, run_times)
VALUES ($1, $2, 1, 0, 1, NOW(), jsonb_build_array(to_jsonb(NOW())))
ON CONFLICT (op_name) DO UPDATE SET
    runs = dreamstate_op_gain.runs + 1,
    consecutive_skips = 0,
    consecutive_unmeasured = dreamstate_op_gain.consecutive_unmeasured + 1,
    updated_at = NOW(),
    last_ran_at = NOW(),
    -- T103: an unmeasured run is STILL a real run — record it in run_times so the value-per-cost
    -- denominator (runs_in_window) counts it, not just measured runs. Append NOW() + prune >30d,
    -- mirroring _RAN_SQL; only a SKIP (never ran) is excluded.
    run_times = (
        SELECT COALESCE(jsonb_agg(ts), '[]'::jsonb)
        FROM (
            SELECT ts FROM jsonb_array_elements_text(
                     COALESCE(dreamstate_op_gain.run_times, '[]'::jsonb)
                   ) AS old(ts)
            WHERE ts::timestamptz > NOW() - interval '30 days'
            UNION ALL
            SELECT to_jsonb(NOW())::text
        ) kept
    )
    -- DELIBERATELY does not touch yield_basis. Stamping the new units here while
    -- leaving gain_ewma alone defeated the basis-change replace outright: one
    -- unmeasured run relabelled the stale 24.26 as the new basis, so the
    -- next MEASURED run took the blend branch (24.26 -> 16.982) and needed ~12
    -- measured zeros to cross the floor — the fortnight-inert failure the
    -- mechanism exists to prevent. The basis is recorded only alongside a real
    -- measurement, by _RAN_SQL.
"""

# A skip still folds an ALREADY-MEASURED harvest when the caller has one. The
# measurement describes work the op did on a previous run and is valid evidence
# regardless of today's decision; discarding it delayed recovery from a below-floor
# state by up to _MAX_SKIPS runs after the evidence existed. $2 NULL = no
# measurement, in which case the average is untouched as before.
_SKIP_SQL = """
INSERT INTO dreamstate_op_gain (op_name, consecutive_skips, gain_ewma)
VALUES ($1, 1, COALESCE($2, 0.0))
ON CONFLICT (op_name) DO UPDATE SET
    consecutive_skips = dreamstate_op_gain.consecutive_skips + 1,
    gain_ewma = CASE
        WHEN $2 IS NULL THEN dreamstate_op_gain.gain_ewma
        ELSE $3 * $2 + (1 - $3) * dreamstate_op_gain.gain_ewma
    END,
    measured_runs = CASE
        WHEN $2 IS NULL THEN COALESCE(dreamstate_op_gain.measured_runs, 0)
        ELSE COALESCE(dreamstate_op_gain.measured_runs, 0) + 1
    END,
    updated_at = NOW()
"""


async def _ensure_table(pool) -> bool:
    global _table_ready
    if _table_ready:
        return True
    try:
        await pool.execute(OP_GAIN_TABLE_SQL)
        await pool.execute(OP_GAIN_LAST_RAN_SQL)    # additive; pre-existing tables
        await pool.execute(OP_GAIN_UNMEASURED_SQL)  # additive; pre-existing tables
        await pool.execute(OP_GAIN_BASIS_SQL)       # additive; pre-existing tables
        await pool.execute(OP_GAIN_MEASURED_SQL)    # additive; pre-existing tables
        await pool.execute(OP_GAIN_RUNTIMES_SQL)    # additive; pre-existing tables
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
        return None                                  # no work when disabled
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


async def runs_in_window(pool, op_name: str, window_hours: int) -> int:
    """How many times this op has RUN inside the window. Minimum 1.

    The denominator of value-per-cost. Returns 1 rather than 0 on any failure or
    before the first recorded run, so a caller dividing by it degrades to the raw
    count instead of raising or inflating.
    """
    try:
        if not await _ensure_table(pool):
            return 1
        n = await pool.fetchval(
            """
            SELECT COUNT(*) FROM dreamstate_op_gain g,
                 LATERAL jsonb_array_elements_text(g.run_times) AS rt(ts)
            WHERE g.op_name = $1
              AND rt.ts::timestamptz > NOW() - make_interval(hours => $2)
            """,
            op_name, int(window_hours))
        return max(int(n or 0), 1)
    except Exception as e:  # noqa: BLE001 — budgeting must never break a cycle
        log.debug("runs_in_window(%s) failed: %s", op_name, e)
        return 1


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
            "SELECT gain_ewma, runs, consecutive_skips, "
            "COALESCE(consecutive_unmeasured, 0) AS consecutive_unmeasured, "
            # Pre-upgrade rows have measured_runs 0 but a real `runs` history, so
            # fall back to `runs` rather than forcing a fresh warm-up on upgrade.
            "GREATEST(COALESCE(measured_runs, 0), 0) AS measured_runs "
            "FROM dreamstate_op_gain WHERE op_name = $1", op_name)
        if row is None:
            return True                                  # never seen
        # Warm-up counts MEASURED runs: an unmeasured run advances `runs` without
        # contributing an observation, so gating on `runs` could decide a throttle
        # on fewer than `warmup` actual samples.
        measured = row["measured_runs"] or row["runs"]
        if measured < warmup:
            return True                                  # still measuring
        if row["consecutive_skips"] >= max_skips:
            return True                                  # forced re-measurement
        if row["consecutive_unmeasured"] >= _MAX_UNMEASURED:
            # FAIL OPEN. We have lost the ability to measure this op, so we have
            # no basis to throttle it. Throttling on an absent signal is how a
            # storage glitch becomes a permanent cognitive deficit — the thing
            # this module's header promises not to do.
            log.info("gain budget: %s unmeasured %dx — running unconditionally",
                     op_name, row["consecutive_unmeasured"])
            return True
        return row["gain_ewma"] >= floor
    except Exception as e:  # noqa: BLE001 — fail open (run) rather than starve
        log.debug("should_run_op(%s) failed, running: %s", op_name, e)
        return True


async def record_op_outcome(pool, op_name: str, *, ran: bool,
                            yield_count=_UNSET,
                            yield_basis: str = _YIELD_BASIS_ROWS,
                            floor: float = _GAIN_FLOOR) -> None:
    """Fold an op's result into its rolling gain.

    ``ran`` False        → count a skip; an EXPLICIT ``yield_count`` is still
                           folded, because a measurement describes work earlier
                           runs did and is valid evidence whichever way today's
                           decision went. Omit it and the average is untouched.
    ``ran`` True, yield  → EWMA update with ``yield_count``.
    ``ran`` True, None   → RAN BUT UNMEASURED: advance runs and the window,
                           leave gain_ewma untouched.

    ``yield_basis`` names the UNITS of ``yield_count``. Changing how a caller
    computes yield invalidates the stored average, so a basis change replaces it
    and restarts the warm-up rather than blending — otherwise the old value
    dominates for ~1/alpha runs, and the change is inert for days.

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
            # Fold only a measurement the caller actually supplied.
            _y = (None if yield_count is _UNSET or yield_count is None
                  else float(yield_count))
            await pool.execute(_SKIP_SQL, op_name, _y, _ALPHA)
        elif yield_count is _UNSET:
            # Legacy signature: `ran=True` with no yield meant zero.
            await pool.execute(_RAN_SQL, op_name, 0.0, _ALPHA,
                               yield_basis, _YIELD_BASIS_ROWS)
        elif yield_count is None:
            # Seeded at the CALLER's floor, not the module default: should_run_op
            # compares against its own `floor=` argument, so a non-default floor
            # would otherwise get a below-floor seed and the bug returns.
            await pool.execute(_RAN_UNMEASURED_SQL, op_name, float(floor))
        else:
            await pool.execute(_RAN_SQL, op_name, float(yield_count), _ALPHA,
                               yield_basis, _YIELD_BASIS_ROWS)
    except Exception as e:  # noqa: BLE001
        log.debug("record_op_outcome(%s) failed: %s", op_name, e)
