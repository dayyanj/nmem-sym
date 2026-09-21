"""Phase 0.1 — make the two signals honest before Phase 1 is judged against them.

Two defects, both of the same shape as things this work already fixed once:

  A. `ledger_rates` filtered nothing while `hit_rate_v06` filtered to the gradable
     subset, so the two surfaces reported the same-named quantity over different
     populations (live: 0.958 vs 0.857, unreconcilable by an operator). That is
     the duplicate-metric class the slice removed from collect_stats, reappearing.

  B. The expected-gain budget was fed hypothesis generation's STORED-ROW COUNT as
     its yield, so it rewarded volume and shielded the op from throttling —
     gain_ewma 24.26 against a 0.5 floor. Michelle independently reported
     "burning cycles on hypothesis"; the throttle built to prevent that caused it.
"""
from datetime import datetime, timezone

import pytest

from nmem_sym import config
from nmem_sym.hypothesis import ledger_rates, learning_yield_since

_WHEN = datetime(2026, 9, 20, tzinfo=timezone.utc)


class _Pool:
    def __init__(self, *, row=None, val=None, fail=False):
        self._row, self._val, self._fail = row, val, fail
        self.sql = []

    async def fetchrow(self, sql, *args):
        if self._fail:
            raise RuntimeError("relation does not exist")
        self.sql.append(sql)
        return self._row

    async def fetchval(self, sql, *args):
        if self._fail:
            raise RuntimeError("relation does not exist")
        self.sql.append(sql)
        return self._val


def _ledger_row(**kw):
    base = {"grounded": 0, "disputed": 0, "unfalsified": 0, "superseded": 0,
            "ledger_rows": 0, "nongradable": 0}
    base.update(kw)
    return base


# ── A: one population, or the rates cannot be compared ──

@pytest.mark.asyncio
async def test_ledger_rates_filter_to_the_gradable_subset():
    pool = _Pool(row=_ledger_row(grounded=18, disputed=3, ledger_rows=95, nongradable=74))
    out = await ledger_rates(pool)
    sql = pool.sql[0]
    # Same predicate hit_rate_v06 uses, so the two are directly comparable.
    assert "surprise_level IS DISTINCT FROM 'low'" in sql
    assert out["ledger_resolved"] == 21
    assert out["ledger_hit_rate"] == pytest.approx(round(18 / 21, 3))
    assert out["ledger_refutation_rate"] == pytest.approx(round(3 / 21, 3))


@pytest.mark.asyncio
async def test_excluded_rows_are_reported_not_dropped():
    """Nothing may silently vanish — ledger_rows must still reconcile."""
    pool = _Pool(row=_ledger_row(grounded=18, disputed=3, ledger_rows=95, nongradable=74))
    out = await ledger_rates(pool)
    assert out["ledger_rows"] == 95
    assert out["ledger_nongradable"] == 74
    # 95 total - 74 non-gradable = 21 gradable = grounded + disputed, no reversals.
    assert out["ledger_reversals"] == 0


@pytest.mark.asyncio
async def test_hole_pointers_are_not_miscounted_as_reversals():
    """Reversals are computed over the gradable rows the rates use.

    Subtracting gradable verdicts from the WHOLE row count would read every
    hole-bridge row as a reversal and invent belief revision that never happened.
    """
    pool = _Pool(row=_ledger_row(grounded=10, disputed=1, ledger_rows=500, nongradable=489))
    out = await ledger_rates(pool)
    assert out["ledger_reversals"] == 0


@pytest.mark.asyncio
async def test_genuine_reversals_still_counted():
    # 30 gradable rows, 27 distinct latest verdicts -> 3 hypotheses were revised.
    pool = _Pool(row=_ledger_row(grounded=20, disputed=4, superseded=3,
                                 ledger_rows=100, nongradable=70))
    out = await ledger_rates(pool)
    assert out["ledger_reversals"] == 3


# ── B: yield must track value, not volume ──

@pytest.mark.asyncio
async def test_yield_counts_gradable_terminal_verdicts():
    pool = _Pool(val=4)
    assert await learning_yield_since(pool, _WHEN) == 4
    sql = pool.sql[0]
    assert "verdict IN ('grounded', 'disputed')" in sql
    assert "surprise_level IS DISTINCT FROM 'low'" in sql


@pytest.mark.asyncio
async def test_superseded_and_unfalsified_are_excluded_from_yield():
    """Neither is evidence the generator earned its cycles.

    `superseded` is belief arbitration — counting it would let a burst of
    near-duplicates inflate the score. `unfalsified` (Phase 3) is the ABSENCE of
    learning; paying the generator for unresolvable work is the exact incentive
    this function removes.
    """
    pool = _Pool(val=0)
    await learning_yield_since(pool, _WHEN)
    assert "superseded" not in pool.sql[0]
    assert "unfalsified" not in pool.sql[0]


@pytest.mark.asyncio
async def test_yield_is_attributed_to_one_producer():
    """Without attribution, another generator's verdicts (abductive,
    mechanistic, counterfactual, analogical, host-driven) keep this op
    unthrottled — F25 surviving under a new name."""
    pool = _Pool(val=2)
    await learning_yield_since(pool, _WHEN, hypothesis_types=["path_bridge"])
    assert "hypothesis_type = ANY" in pool.sql[0]


@pytest.mark.asyncio
async def test_window_is_clamped_so_an_outage_cannot_spike_the_ewma():
    """`since` is persisted, so re-enabling after a month would otherwise make
    the first measurement a month of verdicts, spiking gain_ewma into the
    hundreds and restoring the unthrottleable state the fix exists to end."""
    pool = _Pool(val=1)
    await learning_yield_since(pool, _WHEN, max_lookback_hours=48)
    assert "GREATEST(" in pool.sql[0] and "make_interval(hours =>" in pool.sql[0]


@pytest.mark.asyncio
async def test_unmeasurable_yield_is_none_not_zero():
    """A measurement failure must not read as "this op produced nothing" and
    throttle a healthy op into silence. The caller records ran-but-unmeasured."""
    assert await learning_yield_since(_Pool(val=1), None) is None      # no window
    assert await learning_yield_since(_Pool(fail=True), _WHEN) is None


# ── the wiring — this is what was missing, and why the starvation bug shipped ──

class _RecordingPool(_Pool):
    """Captures what dreamstate hands record_op_outcome."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.executed = []

    async def execute(self, sql, *args):
        self.executed.append((sql, args))
        return "INSERT 0 1"


@pytest.mark.asyncio
async def test_record_op_outcome_none_leaves_the_ewma_untouched():
    """RAN-BUT-UNMEASURED must advance bookkeeping without folding a number in.

    The first cut fell back to the stored-row count here, so one transient error
    on a 24-row cycle lifted gain_ewma by ~7 — reintroducing the volume signal
    through the error path.
    """
    from nmem_sym.gain_budget import record_op_outcome
    pool = _RecordingPool()
    await record_op_outcome(pool, "hypothesis_generation", ran=True, yield_count=None)
    sql = [s for s, _ in pool.executed if "dreamstate_op_gain" in s][-1]
    assert "gain_ewma =" not in sql, "an unmeasured run must not update the average"
    assert "runs = dreamstate_op_gain.runs + 1" in sql
    assert "last_ran_at = NOW()" in sql


@pytest.mark.asyncio
async def test_a_measured_run_does_update_the_ewma():
    from nmem_sym.gain_budget import record_op_outcome
    pool = _RecordingPool()
    await record_op_outcome(pool, "hypothesis_generation", ran=True, yield_count=3)
    sql = [s for s, _ in pool.executed if "dreamstate_op_gain" in s][-1]
    # The blend now sits inside a CASE that replaces instead of blending when the
    # yield BASIS changed — otherwise a stored average in stale units (rows per
    # cycle) dominates for ~1/alpha runs and the fix is inert for days.
    assert "$3 * $2 + (1 - $3) * dreamstate_op_gain.gain_ewma" in sql
    assert "yield_basis IS DISTINCT FROM $4" in sql
    assert "last_ran_at = NOW()" in sql


@pytest.mark.asyncio
async def test_a_skip_does_not_move_the_run_window():
    """THE STARVATION BUG. `updated_at` moves on every touch including a skip, so
    windowing the yield on it collapses to ~1 cycle after any skip. The forced
    re-measurement (_MAX_SKIPS) would then measure that 1-cycle window, see ~0,
    fold it in and re-skip — the only escape hatch defeating itself.
    """
    from nmem_sym.gain_budget import record_op_outcome
    pool = _RecordingPool()
    await record_op_outcome(pool, "hypothesis_generation", ran=False)
    sql = [s for s, _ in pool.executed if "dreamstate_op_gain" in s][-1]
    assert "consecutive_skips = dreamstate_op_gain.consecutive_skips + 1" in sql
    assert "last_ran_at" not in sql, "a skip must not advance the run window"


@pytest.mark.asyncio
async def test_last_run_at_reads_the_run_column_not_updated_at():
    from nmem_sym.gain_budget import last_run_at
    pool = _RecordingPool(val="2026-09-21T00:00:00+00:00")
    await last_run_at(pool, "hypothesis_generation")
    sel = [s for s in pool.sql if "SELECT" in s][-1]
    assert "last_ran_at" in sel and "updated_at" not in sel


@pytest.mark.asyncio
async def test_last_run_at_is_inert_when_budgeting_is_off(monkeypatch):
    """The module's contract is byte-identical when disabled — no table DDL, no
    query."""
    from nmem_sym import config as _c
    from nmem_sym.gain_budget import last_run_at
    monkeypatch.setattr(_c.settings, "dreamstate_gain_budget_enabled", False)
    pool = _RecordingPool(val=1)
    assert await last_run_at(pool, "hypothesis_generation") is None
    assert pool.sql == [] and pool.executed == []


def test_flag_defaults_on_and_is_reversible():
    assert config.settings.dreamstate_gain_yield_from_verdicts is True
