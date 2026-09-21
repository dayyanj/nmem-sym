"""Dreamstate expected-gain budgeting (Slice D+) — should_run_op / record_op_outcome.

Mock-pool tests. Opt-in; default off → should_run_op always True, nothing recorded.
"""
import pytest

from nmem_sym import config as gcfg
from nmem_sym import gain_budget
from nmem_sym.gain_budget import record_op_outcome, should_run_op


class _Pool:
    def __init__(self, row=None, raise_on=None):
        self.row = row
        self._raise_on = raise_on
        self.execs = []

    async def execute(self, sql, *args):
        if self._raise_on == "execute":
            raise RuntimeError("execute boom")
        self.execs.append((sql, args))

    async def fetchrow(self, sql, *args):
        if self._raise_on == "fetchrow":
            raise RuntimeError("fetchrow boom")
        return self.row


def _row(gain=0.0, runs=10, skips=0, unmeasured=0, measured=None):
    # `consecutive_unmeasured` gates the fail-open path: should_run_op runs the op
    # unconditionally once measurement has broken down _MAX_UNMEASURED times in a
    # row, because throttling on an absent signal turns a storage glitch into a
    # permanent cognitive deficit. A fake row omitting it makes the KeyError hit
    # the broad except and fail open, which silently defeats every floor test here.
    return {"gain_ewma": gain, "runs": runs, "consecutive_skips": skips,
            "consecutive_unmeasured": unmeasured,
            # The warm-up gates on MEASURED runs, not all runs: an unmeasured run
            # advances `runs` without adding an observation.
            "measured_runs": runs if measured is None else measured}


@pytest.fixture(autouse=True)
def _reset_table(monkeypatch):
    monkeypatch.setattr(gain_budget, "_table_ready", False)


# ── should_run_op ────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_disabled_always_runs_without_querying(monkeypatch):
    monkeypatch.setattr(gcfg.settings, "dreamstate_gain_budget_enabled", False)
    pool = _Pool(row=_row(gain=0.0))
    assert await should_run_op(pool, "op") is True
    assert pool.execs == []                              # gated before any DDL/query


@pytest.mark.asyncio
async def test_never_seen_and_warmup_run(monkeypatch):
    monkeypatch.setattr(gcfg.settings, "dreamstate_gain_budget_enabled", True)
    assert await should_run_op(_Pool(row=None), "op") is True          # never seen
    assert await should_run_op(_Pool(row=_row(runs=1)), "op", warmup=3) is True  # warming up


@pytest.mark.asyncio
async def test_forced_remeasure_after_max_skips(monkeypatch):
    monkeypatch.setattr(gcfg.settings, "dreamstate_gain_budget_enabled", True)
    # low gain but too many consecutive skips → forced re-measurement run
    assert await should_run_op(_Pool(row=_row(gain=0.0, skips=5)), "op", max_skips=5) is True


@pytest.mark.asyncio
async def test_gain_floor_decides(monkeypatch):
    monkeypatch.setattr(gcfg.settings, "dreamstate_gain_budget_enabled", True)
    assert await should_run_op(_Pool(row=_row(gain=1.0)), "op", floor=0.5) is True
    assert await should_run_op(_Pool(row=_row(gain=0.1)), "op", floor=0.5) is False


@pytest.mark.asyncio
async def test_should_run_fails_open(monkeypatch):
    monkeypatch.setattr(gcfg.settings, "dreamstate_gain_budget_enabled", True)
    assert await should_run_op(_Pool(raise_on="fetchrow"), "op") is True   # error → run


# ── record_op_outcome ────────────────────────────────────────────

@pytest.mark.asyncio
async def test_record_disabled_is_noop(monkeypatch):
    monkeypatch.setattr(gcfg.settings, "dreamstate_gain_budget_enabled", False)
    pool = _Pool()
    await record_op_outcome(pool, "op", ran=True, yield_count=3)
    assert pool.execs == []


@pytest.mark.asyncio
async def test_record_ran_updates_ewma_with_yield_and_alpha(monkeypatch):
    monkeypatch.setattr(gcfg.settings, "dreamstate_gain_budget_enabled", True)
    pool = _Pool()
    await record_op_outcome(pool, "hypgen", ran=True, yield_count=4)
    ins = [c for c in pool.execs if "INSERT INTO dreamstate_op_gain" in c[0]]
    # op, yield, ALPHA, yield_basis. The basis is what lets a caller that changes
    # how yield is computed discard the stored average instead of blending with it.
    assert ins[0][1] == ("hypgen", 4.0, gain_budget._ALPHA,
                         gain_budget._YIELD_BASIS_ROWS,
                         gain_budget._YIELD_BASIS_ROWS)
    assert "consecutive_skips = 0" in ins[0][0]               # a run resets the skip counter


@pytest.mark.asyncio
async def test_record_skip_increments_counter(monkeypatch):
    monkeypatch.setattr(gcfg.settings, "dreamstate_gain_budget_enabled", True)
    pool = _Pool()
    await record_op_outcome(pool, "hypgen", ran=False)
    ins = [c for c in pool.execs if "INSERT INTO dreamstate_op_gain" in c[0]]
    # A skip now also carries (yield_or_None, ALPHA): an already-measured harvest
    # is valid evidence about earlier runs and is folded rather than discarded.
    assert ins[0][1][0] == "hypgen"
    assert ins[0][1][1] is None          # no measurement supplied here
    assert "consecutive_skips + 1" in ins[0][0]


@pytest.mark.asyncio
async def test_record_fails_open(monkeypatch):
    monkeypatch.setattr(gcfg.settings, "dreamstate_gain_budget_enabled", True)
    await record_op_outcome(_Pool(raise_on="execute"), "op", ran=True, yield_count=1)  # no raise


@pytest.mark.asyncio
async def test_persistent_unmeasurability_fails_open(monkeypatch):
    """Throttling on an ABSENT signal is worse than not throttling at all.

    A verdict-based yield can become unmeasurable (ledger gone, transient error).
    Seeding a below-floor average in that state pinned the op at 1 run in
    _MAX_SKIPS+1 forever with no recovery — reproduced over 30 cycles as runs=7,
    gain_ewma=0.0 — which contradicts this module's fail-open contract and is
    strictly worse than the volume signal it replaced.
    """
    monkeypatch.setattr(gcfg.settings, "dreamstate_gain_budget_enabled", True)
    # Below the floor, but measurement itself has broken down -> run anyway.
    assert await should_run_op(
        _Pool(row=_row(gain=0.0, unmeasured=gain_budget._MAX_UNMEASURED)),
        "op", floor=0.5) is True
    # Fail-open engages on the FIRST unmeasured run. It deliberately does NOT
    # wait: consecutive_unmeasured only advances on a RUN, and a below-floor op
    # runs once per _MAX_SKIPS+1 cycles, so a threshold of 2 held the op at
    # 1-in-6 for ~12 nights on a daily cadence before relief arrived. Waiting to
    # stop throttling on a signal already known to be unreadable buys nothing.
    assert gain_budget._MAX_UNMEASURED == 1
    # A measured below-floor yield still throttles — the floor is not abandoned.
    assert await should_run_op(
        _Pool(row=_row(gain=0.0, unmeasured=0)), "op", floor=0.5) is False


@pytest.mark.asyncio
async def test_unmeasured_run_seeds_at_the_floor_not_zero(monkeypatch):
    """A never-measured op is presumed adequate, not presumed worthless."""
    monkeypatch.setattr(gcfg.settings, "dreamstate_gain_budget_enabled", True)

    class _P:
        def __init__(self):
            self.args = []

        async def execute(self, sql, *a):
            self.args.append((sql, a))
            return "INSERT 0 1"

    pool = _P()
    await record_op_outcome(pool, "op", ran=True, yield_count=None)
    ins = [(s, a) for s, a in pool.args if "INSERT INTO dreamstate_op_gain" in s][-1]
    assert gain_budget._GAIN_FLOOR in ins[1]
