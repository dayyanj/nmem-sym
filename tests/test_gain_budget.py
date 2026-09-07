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


def _row(gain=0.0, runs=10, skips=0):
    return {"gain_ewma": gain, "runs": runs, "consecutive_skips": skips}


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
    assert ins[0][1] == ("hypgen", 4.0, gain_budget._ALPHA)   # op, yield, ALPHA
    assert "consecutive_skips = 0" in ins[0][0]               # a run resets the skip counter


@pytest.mark.asyncio
async def test_record_skip_increments_counter(monkeypatch):
    monkeypatch.setattr(gcfg.settings, "dreamstate_gain_budget_enabled", True)
    pool = _Pool()
    await record_op_outcome(pool, "hypgen", ran=False)
    ins = [c for c in pool.execs if "INSERT INTO dreamstate_op_gain" in c[0]]
    assert ins[0][1] == ("hypgen",)
    assert "consecutive_skips + 1" in ins[0][0]


@pytest.mark.asyncio
async def test_record_fails_open(monkeypatch):
    monkeypatch.setattr(gcfg.settings, "dreamstate_gain_budget_enabled", True)
    await record_op_outcome(_Pool(raise_on="execute"), "op", ran=True, yield_count=1)  # no raise
