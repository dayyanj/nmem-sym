"""
Slice C2 — symbol_episodes + record_action_outcome.

The loop's return path: an executor runs an action and calls record_action_outcome,
which persists a first-class Episode and feeds the achieved utility into procedure
plasticity (A2). Utility is passed as a plain dict so nmem-sym never imports the
executor package. Mock-pool tests (the house style).
"""
import pytest
from unittest.mock import AsyncMock

from nmem_sym import config as sym_config
from nmem_sym.episodes import record_action_outcome
from nmem_sym.bridge import SymbolBridge

from tests.test_bridge import make_mock_graph


class _Pool:
    def __init__(self, fetchval_ret=1):
        self.fetchvals = []
        self.executes = []
        self._fv = fetchval_ret

    async def fetchval(self, sql, *args):
        self.fetchvals.append((sql, args))
        return self._fv

    async def execute(self, sql, *args):
        self.executes.append((sql, args))


# ── persistence ──────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_record_inserts_and_returns_id(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "utility_plasticity_enabled", False)
    pool = _Pool(fetchval_ret=42)
    eid = await record_action_outcome(
        pool, proposal_id="p1", status="success", action_type="verify",
        source="drive:uncertainty", utility={"task_success": 1.0})
    assert eid == 42
    sql, args = pool.fetchvals[0]
    assert "INSERT INTO symbol_episodes" in sql
    assert "p1" in args
    assert "success" in args


@pytest.mark.asyncio
async def test_record_returns_none_on_persist_failure():
    class BadPool:
        async def fetchval(self, sql, *a):
            raise RuntimeError("db down")

    eid = await record_action_outcome(BadPool(), proposal_id="p", status="success")
    assert eid is None


# ── utility -> plasticity feed (A2) ──────────────────────────────

@pytest.mark.asyncio
async def test_record_rewards_procedures_on_success_when_enabled(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "utility_plasticity_enabled", True)
    rp = AsyncMock()
    monkeypatch.setattr("nmem_sym.procedural.reward_procedures", rp)
    pool = _Pool()
    await record_action_outcome(
        pool, proposal_id="p", status="success",
        procedure_ids=[5, 6], utility={"task_success": 0.8})
    rp.assert_awaited_once()
    args = rp.await_args.args
    assert args[1] == [5, 6]
    assert args[2] == pytest.approx(0.8)
    assert rp.await_args.kwargs["success"] is True


@pytest.mark.asyncio
async def test_record_records_failed_trial_on_failure(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "utility_plasticity_enabled", True)
    rp = AsyncMock()
    monkeypatch.setattr("nmem_sym.procedural.reward_procedures", rp)
    pool = _Pool()
    await record_action_outcome(
        pool, proposal_id="p", status="failure", procedure_ids=[5], utility={})
    args = rp.await_args.args
    assert args[2] == 0.0                      # no task_success + failure → 0
    assert rp.await_args.kwargs["success"] is False


@pytest.mark.asyncio
async def test_record_failure_ignores_positive_task_success(monkeypatch):
    """A non-success status forces utility 0.0 even if the caller reports a positive
    task_success — a failed action must never raise a procedure's reward. (Codex P2.)"""
    monkeypatch.setattr(sym_config.settings, "utility_plasticity_enabled", True)
    rp = AsyncMock()
    monkeypatch.setattr("nmem_sym.procedural.reward_procedures", rp)
    await record_action_outcome(
        _Pool(), proposal_id="p", status="blocked",
        procedure_ids=[5], utility={"task_success": 0.9})
    assert rp.await_args.args[2] == 0.0
    assert rp.await_args.kwargs["success"] is False


@pytest.mark.asyncio
async def test_record_no_reward_without_procedures(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "utility_plasticity_enabled", True)
    rp = AsyncMock()
    monkeypatch.setattr("nmem_sym.procedural.reward_procedures", rp)
    await record_action_outcome(_Pool(), proposal_id="p", status="success",
                                utility={"task_success": 1.0})
    rp.assert_not_awaited()


@pytest.mark.asyncio
async def test_record_no_reward_when_flag_off(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "utility_plasticity_enabled", False)
    rp = AsyncMock()
    monkeypatch.setattr("nmem_sym.procedural.reward_procedures", rp)
    await record_action_outcome(_Pool(), proposal_id="p", status="success",
                                procedure_ids=[5], utility={"task_success": 1.0})
    rp.assert_not_awaited()                    # byte-identical when off


# ── bridge wrapper ───────────────────────────────────────────────

@pytest.mark.asyncio
async def test_bridge_record_none_without_graph():
    b = SymbolBridge(make_mock_graph())
    b._graph = None
    assert await b.record_action_outcome(proposal_id="p", status="success") is None


@pytest.mark.asyncio
async def test_bridge_record_ensures_table_and_delegates(monkeypatch):
    import nmem_sym.episodes as episodes
    rao = AsyncMock(return_value=7)
    monkeypatch.setattr(episodes, "record_action_outcome", rao)
    b = SymbolBridge(make_mock_graph())
    eid = await b.record_action_outcome(proposal_id="p", status="success")
    assert eid == 7

    def _episodes_ddls():
        return [c.args[0] for c in b._graph.pool.execute.await_args_list
                if c.args and "symbol_episodes" in c.args[0]]

    # ensured the episodes table exactly once (CREATE TABLE IF NOT EXISTS)
    assert len(_episodes_ddls()) == 1
    assert "CREATE TABLE IF NOT EXISTS symbol_episodes" in _episodes_ddls()[0]
    rao.assert_awaited_once()

    # Second call must not re-run the EPISODES DDL (the ensured flag).
    #
    # Previously this asserted on the TOTAL execute count, which made it
    # depend on what else the bridge happens to do — and status="failure"
    # legitimately ensures symbol_failures via the failures path. That made
    # the test pass only when an earlier test in the session had left global
    # state disabling that path: it failed whenever test_episodes.py ran in
    # isolation, on this tree and before it. Assert the actual contract (the
    # episodes DDL is not repeated) instead of a count that is not it.
    await b.record_action_outcome(proposal_id="p2", status="failure")
    assert len(_episodes_ddls()) == 1


@pytest.mark.asyncio
async def test_bridge_record_fails_open_on_bad_payload():
    """The bridge boundary is fail-open: a malformed payload (missing required
    kwarg) returns None rather than propagating. (Codex P2.)"""
    b = SymbolBridge(make_mock_graph())
    result = await b.record_action_outcome(proposal_id="p")   # missing 'status'
    assert result is None
