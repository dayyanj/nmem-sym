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
from nmem_sym.hypothesis import ledger_rates, learning_yield_rate

# A tz-aware datetime, deliberately: asyncpg binds timestamptz from datetime and
# raises DataError on a str (swallowed into None), so a fake that accepts a str
# would document a call shape that cannot work. See the real-execution test in
# test_phase0_sql_is_valid.py.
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

    @property
    def yield_sql(self) -> str:
        return [s for s in self.sql if "symbol_hypothesis_verdicts" in s][-1]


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
    assert await learning_yield_rate(pool) == 4
    sql = pool.yield_sql
    assert "verdict IN ('grounded', 'disputed')" in sql
    assert "surprise_level IS DISTINCT FROM 'low'" in sql


@pytest.mark.asyncio
async def test_window_is_a_FIXED_lookback_not_since_last_run():
    """The coupling that defeated four earlier attempts.

    Anchoring on the last run ties the measurement to run FREQUENCY. Dreams are
    event-driven (bridge._do_dreamstate -> graph.dreamstate_once(), one trigger on
    node growth), so runs can be minutes apart, while a hypothesis cannot be
    grounded until it is hypothesis_grounding_min_age_hours old. Every run-anchored
    window was therefore structurally empty, and guarding against that made the op
    never throttle because each run re-anchored the window.
    """
    pool = _Pool(val=2)
    await learning_yield_rate(pool, window_hours=48)
    sql = pool.yield_sql
    assert "NOW() - make_interval(hours => $1)" in sql
    # no parameter for a caller-supplied anchor at all
    assert "$1::timestamptz" not in sql
    assert "GREATEST" not in sql and "LEAST" not in sql


@pytest.mark.asyncio
async def test_superseded_and_unfalsified_are_excluded_from_yield():
    pool = _Pool(val=0)
    await learning_yield_rate(pool)
    assert "superseded" not in pool.yield_sql
    assert "unfalsified" not in pool.yield_sql


@pytest.mark.asyncio
async def test_yield_is_attributed_to_one_producer():
    pool = _Pool(val=2)
    await learning_yield_rate(pool, hypothesis_types=["path_bridge"],
                              seed_query_prefix="[dreamstate:")
    sql = pool.yield_sql
    assert "hypothesis_type = ANY" in sql
    assert "h.seed_query LIKE" in sql


@pytest.mark.asyncio
async def test_unreadable_ledger_is_none_not_zero():
    """A read failure must not read as "produced nothing" and throttle a healthy op."""
    assert await learning_yield_rate(_Pool(fail=True)) is None


def _enable_verdict_yield(monkeypatch):
    """The flag is OFF by default (see the config note), so a test exercising the
    verdict path must opt in explicitly — otherwise _begin_budget short-circuits
    and the test silently measures the legacy path instead."""
    from nmem_sym import config as _c
    monkeypatch.setattr(_c.settings, "dreamstate_gain_yield_from_verdicts", True)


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
    assert "COALESCE(dreamstate_op_gain.yield_basis, $5) IS DISTINCT FROM $4" in sql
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


def test_flag_defaults_off_pending_correct_per_run_accounting():
    """Off while the sampling point was wrong; on now that it is a session.

    F25 is real, but a verdict-based yield is only meaningful at SESSION
    granularity: a hypothesis cannot be grounded until it is
    hypothesis_grounding_min_age_hours old, so a per-cycle window inside a
    multi-cycle session is structurally empty and reads as "learned nothing".
    Three patches at the per-cycle layer each produced a new failure mode — the
    last made the budget never throttle at all — before the sampling point moved
    to dreamstate._begin_budget.
    """
    assert config.settings.dreamstate_gain_yield_from_verdicts is False, (
        'OFF pending correct per-run accounting — see the config note. F25 is real '
        'and open; the machinery is reviewed but the denominator undercounts.')


# ── the session-scoped decision: one measurement, one EWMA update ──

class _FakeScheduler:
    """Drives the real _begin_budget / _run_cycle gate logic."""

    def __init__(self, *, decision=True, harvest=3, since="anchor"):
        from nmem_sym.dreamstate import DreamstateScheduler
        self.HYPGEN_OP = DreamstateScheduler.HYPGEN_OP
        self._begin_budget = DreamstateScheduler._begin_budget.__get__(self)
        self._pool = object()
        self._session_hypgen = None
        self.recorded = []
        self._decision, self._harvest, self._since = decision, harvest, since


@pytest.mark.asyncio
async def test_session_budget_records_exactly_once(monkeypatch):
    """One EWMA update per session, not one per cycle.

    Per-cycle recording folded a structurally-empty window into the average on
    every cycle: 3.0 * 0.7^9 = 0.12, so a session ended below the floor whether
    the loop resolved fifty verdicts or none.
    """
    _enable_verdict_yield(monkeypatch)
    from nmem_sym import dreamstate as D

    calls = {"harvest": 0, "should": 0, "record": []}

    async def _harvest(pool, **kw):
        calls["harvest"] += 1
        # attribution must be requested — shape AND producer
        assert kw.get("hypothesis_types") == ["path_bridge"]
        assert kw.get("seed_query_prefix") == "[dreamstate:"
        return 4

    async def _should(pool, op):
        calls["should"] += 1
        return True

    async def _record(pool, op, *, ran, yield_count=0.0, **kw):
        calls["record"].append((op, ran, yield_count))

    monkeypatch.setattr("nmem_sym.gain_budget.should_run_op", _should)
    monkeypatch.setattr("nmem_sym.gain_budget.record_op_outcome", _record)
    monkeypatch.setattr("nmem_sym.hypothesis.learning_yield_rate", _harvest)

    sched = D.DreamstateScheduler.__new__(D.DreamstateScheduler)
    sched._pool = object()
    sched._session_hypgen = None
    sched._pending_yield = None
    sched._hypgen_executed = False
    await sched._begin_budget()

    assert sched._session_hypgen is True
    assert sched._pending_yield == 4
    # measured + decided once; RECORDING happens in _end_budget, after the work
    assert calls["harvest"] == 1 and calls["should"] == 1
    assert calls["record"] == [], "must not book a run before it has happened"

    sched._hypgen_executed = True          # Step 5 reached
    await sched._end_budget()
    assert calls["record"] == [("hypothesis_generation", True, 4)]
    assert sched._session_hypgen is None


@pytest.mark.asyncio
async def test_unmeasurable_harvest_records_none_and_runs(monkeypatch):
    """First ever session, or an unreadable ledger: run, and leave the average."""
    _enable_verdict_yield(monkeypatch)
    from nmem_sym import dreamstate as D

    recorded = []

    async def _none(*a, **k):
        return None

    async def _should(pool, op):
        return True

    async def _record(pool, op, *, ran, yield_count=0.0, **kw):
        recorded.append((ran, yield_count))

    monkeypatch.setattr("nmem_sym.gain_budget.should_run_op", _should)
    monkeypatch.setattr("nmem_sym.gain_budget.record_op_outcome", _record)
    monkeypatch.setattr("nmem_sym.hypothesis.learning_yield_rate", _none)

    sched = D.DreamstateScheduler.__new__(D.DreamstateScheduler)
    sched._pool = object()
    sched._session_hypgen = None
    sched._pending_yield = None
    sched._hypgen_executed = False
    await sched._begin_budget()

    assert sched._session_hypgen is True
    sched._hypgen_executed = True
    await sched._end_budget()
    assert recorded == [(True, None)]


@pytest.mark.asyncio
async def test_a_skip_records_a_skip_and_still_folds_the_harvest(monkeypatch):
    _enable_verdict_yield(monkeypatch)
    from nmem_sym import dreamstate as D

    recorded = []

    async def _harvest(pool, **kw):
        return 0

    async def _should(pool, op):
        return False

    async def _record(pool, op, *, ran, yield_count=0.0, **kw):
        recorded.append((ran, yield_count))

    monkeypatch.setattr("nmem_sym.gain_budget.should_run_op", _should)
    monkeypatch.setattr("nmem_sym.gain_budget.record_op_outcome", _record)
    monkeypatch.setattr("nmem_sym.hypothesis.learning_yield_rate", _harvest)

    sched = D.DreamstateScheduler.__new__(D.DreamstateScheduler)
    sched._pool = object()
    sched._session_hypgen = None
    sched._pending_yield = None
    sched._hypgen_executed = False
    await sched._begin_budget()

    assert sched._session_hypgen is False
    await sched._end_budget()
    # ran=False, but the harvest IS folded: it describes work earlier runs did and
    # is valid evidence whichever way today's decision went. Discarding it (the
    # earlier behaviour) delayed recovery from a below-floor state by up to
    # _MAX_SKIPS runs after the evidence already existed.
    assert recorded == [(False, 0.0)]


@pytest.mark.asyncio
async def test_legacy_flag_leaves_the_decision_unset(monkeypatch):
    """Flag off must be byte-identical: no session decision, no extra queries."""
    from nmem_sym import config as _c
    from nmem_sym import dreamstate as D

    monkeypatch.setattr(_c.settings, "dreamstate_gain_yield_from_verdicts", False)

    async def _boom(*a, **k):
        raise AssertionError("must not touch the budget when the flag is off")

    monkeypatch.setattr("nmem_sym.gain_budget.last_run_at", _boom)
    monkeypatch.setattr("nmem_sym.gain_budget.record_op_outcome", _boom)

    sched = D.DreamstateScheduler.__new__(D.DreamstateScheduler)
    sched._pool = object()
    sched._session_hypgen = True
    sched._pending_yield = None
    sched._hypgen_executed = False
    await sched._begin_budget()
    assert sched._session_hypgen is None      # _run_cycle gates itself


@pytest.mark.asyncio
async def test_budget_failure_fails_open(monkeypatch):
    _enable_verdict_yield(monkeypatch)
    from nmem_sym import dreamstate as D

    async def _boom(*a, **k):
        raise RuntimeError("relation does not exist")

    # Must patch something _begin_budget ACTUALLY calls. The earlier version
    # patched last_run_at, which the fixed-window design no longer uses, so the
    # test passed for an unrelated reason and left the except branch uncovered.
    monkeypatch.setattr("nmem_sym.hypothesis.learning_yield_rate", _boom)

    sched = D.DreamstateScheduler.__new__(D.DreamstateScheduler)
    sched._pool = object()
    sched._session_hypgen = None
    sched._pending_yield = None
    sched._hypgen_executed = False
    await sched._begin_budget()
    assert sched._session_hypgen is True      # run, never starve on a glitch


@pytest.mark.asyncio
async def test_run_session_decides_once_for_all_its_cycles(monkeypatch):
    """THE acceptance test for F25's fix.

    run_session executes up to DREAMSTATE_MAX_SESSION_CYCLES cycles back to back.
    The budget must be measured and recorded ONCE for the session and consumed
    unchanged by every cycle — not sampled per cycle, where the window is seconds
    long and structurally cannot contain a verdict.
    """
    from nmem_sym import dreamstate as D

    begins = []
    cycles = []

    async def _begin(self):
        begins.append(True)
        self._session_hypgen = True

    async def _cycle(self, cycle_number):
        cycles.append(cycle_number)
        # every cycle must see the SAME session decision
        assert self._session_hypgen is True
        return D.DreamstateStats()

    monkeypatch.setattr(D.DreamstateScheduler, "_begin_budget", _begin)
    monkeypatch.setattr(D.DreamstateScheduler, "_run_cycle", _cycle)
    # never converge, so we see the full cycle count
    monkeypatch.setattr(D.DreamstateScheduler, "_is_converged",
                        lambda self, cur, prev: False)

    ends = []

    async def _end(self):
        ends.append(True)
        self._session_hypgen = None

    monkeypatch.setattr(D.DreamstateScheduler, "_end_budget", _end)

    sched = D.DreamstateScheduler.__new__(D.DreamstateScheduler)
    sched._pool = object()
    sched._session_hypgen = None
    sched._pending_yield = None
    sched._hypgen_executed = False

    await sched.run_session(max_cycles=6)
    assert len(ends) == 1, "recorded once, after the work"

    assert len(begins) == 1, "the budget must be decided once per SESSION"
    assert cycles == [1, 2, 3, 4, 5, 6]
    assert sched._session_hypgen is None, (
        "the decision must be cleared so a later run_once cannot inherit it")


@pytest.mark.asyncio
async def test_run_once_is_a_session_of_one(monkeypatch):
    """A standalone cycle must not sample the verdict signal over seconds."""
    from nmem_sym import dreamstate as D

    begins = []

    async def _begin(self):
        begins.append(True)
        self._session_hypgen = False

    async def _cycle(self, cycle_number):
        assert self._session_hypgen is False
        return D.DreamstateStats()

    monkeypatch.setattr(D.DreamstateScheduler, "_begin_budget", _begin)
    monkeypatch.setattr(D.DreamstateScheduler, "_run_cycle", _cycle)

    async def _end(self):
        self._session_hypgen = None

    monkeypatch.setattr(D.DreamstateScheduler, "_end_budget", _end)

    sched = D.DreamstateScheduler.__new__(D.DreamstateScheduler)
    sched._pool = object()
    sched._session_hypgen = None
    sched._pending_yield = None
    sched._hypgen_executed = False

    await sched.run_once()
    assert len(begins) == 1
    assert sched._session_hypgen is None


# ── value per COST: the fix for "a fixed window is a stock, not a rate" ──

@pytest.mark.asyncio
async def test_harvest_is_normalised_per_run(monkeypatch):
    """A verdict count is a wall-clock STOCK while the cost is per RUN.

    Feeding the raw count let ANY non-zero harvest pin the EWMA above the floor
    however often the op ran — 2 verdicts in 48h gave gain_ewma 2.000 against a
    0.5 floor, forever. That is F25 with a new numerator. The signal must be
    verdicts earned PER generation pass.
    """
    _enable_verdict_yield(monkeypatch)
    from nmem_sym import dreamstate as D

    async def _verdicts(pool, **kw):
        return 6

    async def _runs(pool, op, window):
        return 12

    async def _should(pool, op):
        return True

    async def _possible(self):
        return True

    monkeypatch.setattr("nmem_sym.hypothesis.learning_yield_rate", _verdicts)
    monkeypatch.setattr("nmem_sym.gain_budget.runs_in_window", _runs)
    monkeypatch.setattr("nmem_sym.gain_budget.should_run_op", _should)
    monkeypatch.setattr(D.DreamstateScheduler, "_verdicts_were_possible", _possible)

    sched = D.DreamstateScheduler.__new__(D.DreamstateScheduler)
    sched._pool = object()
    sched._session_hypgen = None
    sched._pending_yield = None
    sched._hypgen_executed = False
    await sched._begin_budget()

    assert sched._pending_yield == pytest.approx(0.5)   # 6 verdicts / 12 runs


@pytest.mark.asyncio
async def test_cold_start_is_unmeasurable_not_zero(monkeypatch):
    """The warm-up counts RUNS; this signal has a ~24h latency.

    A fresh deployment could satisfy a 3-run warm-up in minutes and throttle
    before any verdict was physically possible.
    """
    _enable_verdict_yield(monkeypatch)
    from nmem_sym import dreamstate as D

    async def _verdicts(pool, **kw):
        return 0

    async def _runs(pool, op, window):
        return 3

    async def _should(pool, op):
        return True

    async def _not_possible(self):
        return False

    monkeypatch.setattr("nmem_sym.hypothesis.learning_yield_rate", _verdicts)
    monkeypatch.setattr("nmem_sym.gain_budget.runs_in_window", _runs)
    monkeypatch.setattr("nmem_sym.gain_budget.should_run_op", _should)
    monkeypatch.setattr(D.DreamstateScheduler, "_verdicts_were_possible", _not_possible)

    sched = D.DreamstateScheduler.__new__(D.DreamstateScheduler)
    sched._pool = object()
    sched._session_hypgen = None
    sched._pending_yield = None
    sched._hypgen_executed = False
    await sched._begin_budget()

    assert sched._pending_yield is None, (
        "a zero harvest before any verdict could exist is not a measurement")


@pytest.mark.asyncio
async def test_early_return_is_not_booked_as_a_run(monkeypatch):
    """`ran` must mean generation HAPPENED, not that it was permitted.

    An empty-graph or no-targets early return never reaches Step 5, and booking
    those let the warm-up be satisfied by cycles that made no LLM call.
    """
    from nmem_sym import dreamstate as D

    recorded = []

    async def _record(pool, op, *, ran, yield_count=0.0, **kw):
        recorded.append((ran, yield_count))

    monkeypatch.setattr("nmem_sym.gain_budget.record_op_outcome", _record)

    sched = D.DreamstateScheduler.__new__(D.DreamstateScheduler)
    sched._pool = object()
    sched._session_hypgen = True
    sched._pending_yield = 0.4
    sched._hypgen_executed = False          # Step 5 never reached
    await sched._end_budget()

    assert recorded == [(False, 0.4)], (
        "permitted-but-not-executed must not book a run, and the harvest is still "
        "valid evidence about earlier runs")


@pytest.mark.asyncio
async def test_a_skip_still_folds_an_already_measured_harvest(monkeypatch):
    """Discarding it delayed recovery by up to _MAX_SKIPS runs after the evidence
    existed."""
    from nmem_sym.gain_budget import record_op_outcome

    class _P:
        def __init__(self):
            self.args = []

        async def execute(self, sql, *a):
            self.args.append((sql, a))
            return "INSERT 0 1"

    pool = _P()
    await record_op_outcome(pool, "op", ran=False, yield_count=0.8)
    sql, args = [x for x in pool.args if "consecutive_skips" in x[0]][-1]
    assert "gain_ewma = CASE" in sql
    assert 0.8 in args
