"""
A2 — utility-weighted plasticity.

Before A2, procedures were reinforced only by prediction-correctness (epistemic).
A2 adds a *utility* signal: when a goal is achieved, the procedures that achieved
it are credited a successful trial and the achieved utility (the goal's progress)
is blended into a `reward` EWMA; procedure retrieval factors `reward` into ranking.
All gated by NMEM_SYM_UTILITY_PLASTICITY (default off → byte-identical to pre-A2).

Tests use recording/mock pools (the house style — see test_0_6_0_b_closed_loop) to
assert the SQL and dispatch logic without a live Postgres.
"""
import pytest
from unittest.mock import AsyncMock

from nmem_sym import config as sym_config
from nmem_sym.procedural import reward_procedures, find_matching_procedures
from nmem_sym.goals import resolve_goal


class RecordingPool:
    """Records execute/fetch calls; returns configured values for fetchrow/fetchval."""

    def __init__(self, *, fetchrow_ret=None, fetchval_ret=None, fetch_ret=None):
        self.execute_calls = []
        self.fetch_calls = []
        self.last_fetch_sql = None
        self._fetchrow_ret = fetchrow_ret
        self._fetchval_ret = fetchval_ret
        self._fetch_ret = fetch_ret if fetch_ret is not None else []

    async def execute(self, sql, *args):
        self.execute_calls.append((sql, args))

    async def fetch(self, sql, *args):
        self.last_fetch_sql = sql
        self.fetch_calls.append((sql, args))
        return self._fetch_ret

    async def fetchrow(self, sql, *args):
        # resolve_goal's B-i parent-propagation probe is the only fetchrow whose SQL mentions
        # parent_id; these unit tests model "no parent goal" (fetchval_ret=None), so answer that
        # probe with a no-parent row → `parent["parent_id"] is None` → no upward propagation.
        if "parent_id" in sql:
            return {"parent_id": None, "parent_owner": None}
        return self._fetchrow_ret

    async def fetchval(self, sql, *args):
        return self._fetchval_ret


# ── reward_procedures: EWMA update + counts, clamping, no-op ──────

@pytest.mark.asyncio
async def test_reward_procedures_success_credits_and_records_trial():
    pool = RecordingPool()
    await reward_procedures(pool, [1, 2], utility=0.8, alpha=0.3)   # success default
    assert len(pool.execute_calls) == 1
    sql, args = pool.execute_calls[0]
    assert "success_count = success_count + $4" in sql
    assert "trial_count = trial_count + 1" in sql
    # float8 casts required — see reward_procedures (int-inference bug the bench caught)
    assert "reward = (1.0 - $2::float8) * reward + $2::float8 * $3::float8" in sql
    assert args == ([1, 2], 0.3, 0.8, 1)          # $4 = 1 (success)


@pytest.mark.asyncio
async def test_reward_procedures_failure_records_trial_not_success():
    """A failed goal records a trial (utility 0) without a success — this is the
    failure signal that makes `reward` a rate, not cumulative credit."""
    pool = RecordingPool()
    await reward_procedures(pool, [3], utility=0.0, success=False, alpha=0.3)
    _, args = pool.execute_calls[0]
    assert args == ([3], 0.3, 0.0, 0)             # $4 = 0 (no success), utility 0


@pytest.mark.asyncio
async def test_reward_procedures_clamps_inputs():
    pool = RecordingPool()
    await reward_procedures(pool, [5], utility=9.0, alpha=2.0)
    _, args = pool.execute_calls[0]
    assert args[1] == 1.0     # alpha clamped high
    assert args[2] == 1.0     # utility clamped high

    pool2 = RecordingPool()
    await reward_procedures(pool2, [5], utility=-3.0, alpha=-1.0)
    _, args2 = pool2.execute_calls[0]
    assert args2[1] == 0.0    # alpha clamped low
    assert args2[2] == 0.0    # utility clamped low


@pytest.mark.asyncio
async def test_reward_procedures_noop_on_empty():
    pool = RecordingPool()
    await reward_procedures(pool, [], utility=1.0)
    assert pool.execute_calls == []


@pytest.mark.asyncio
async def test_reward_procedures_uses_config_alpha_default(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "utility_reward_alpha", 0.42)
    pool = RecordingPool()
    await reward_procedures(pool, [1], utility=0.5)
    _, args = pool.execute_calls[0]
    assert args[1] == pytest.approx(0.42)


# ── resolve_goal("achieved") hook: gated on the flag ─────────────

@pytest.mark.asyncio
async def test_resolve_goal_rewards_procedures_when_flag_on(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "utility_plasticity_enabled", True)
    rp = AsyncMock()
    monkeypatch.setattr("nmem_sym.procedural.reward_procedures", rp)
    pool = RecordingPool(
        fetchrow_ret={"procedure_ids": [7, 8], "progress": 1.0},
        fetchval_ret=None,   # no parent goal
    )
    await resolve_goal(pool, goal_id=1, status="achieved")
    rp.assert_awaited_once()
    args = rp.await_args.args
    assert args[0] is pool
    assert args[1] == [7, 8]
    assert args[2] == pytest.approx(1.0)   # utility from progress
    assert rp.await_args.kwargs.get("success") is True


@pytest.mark.asyncio
async def test_resolve_goal_no_reward_when_flag_off(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "utility_plasticity_enabled", False)
    rp = AsyncMock()
    monkeypatch.setattr("nmem_sym.procedural.reward_procedures", rp)
    pool = RecordingPool(
        fetchrow_ret={"procedure_ids": [7, 8], "progress": 1.0},
        fetchval_ret=None,
    )
    await resolve_goal(pool, goal_id=1, status="achieved")
    rp.assert_not_awaited()   # byte-identical to pre-A2


@pytest.mark.asyncio
async def test_resolve_goal_no_reward_without_procedures(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "utility_plasticity_enabled", True)
    rp = AsyncMock()
    monkeypatch.setattr("nmem_sym.procedural.reward_procedures", rp)
    pool = RecordingPool(
        fetchrow_ret={"procedure_ids": [], "progress": 1.0},
        fetchval_ret=None,
    )
    await resolve_goal(pool, goal_id=1, status="achieved")
    rp.assert_not_awaited()


@pytest.mark.asyncio
async def test_resolve_goal_utility_defaults_to_full_when_no_progress(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "utility_plasticity_enabled", True)
    rp = AsyncMock()
    monkeypatch.setattr("nmem_sym.procedural.reward_procedures", rp)
    pool = RecordingPool(
        fetchrow_ret={"procedure_ids": [3], "progress": 0.0},
        fetchval_ret=None,
    )
    await resolve_goal(pool, goal_id=1, status="achieved")
    assert rp.await_args.args[2] == pytest.approx(1.0)   # progress 0 → full credit


@pytest.mark.asyncio
async def test_resolve_goal_abandoned_penalizes_when_flag_on(monkeypatch):
    """Abandonment records a FAILED trial (success=False, utility=0) for the goal's
    procedures — the failure signal that makes reward a rate."""
    monkeypatch.setattr(sym_config.settings, "utility_plasticity_enabled", True)
    rp = AsyncMock()
    monkeypatch.setattr("nmem_sym.procedural.reward_procedures", rp)
    pool = RecordingPool(
        fetchrow_ret={"procedure_ids": [7, 8], "progress": 0.5},
        fetchval_ret=None,
    )
    await resolve_goal(pool, goal_id=1, status="abandoned")
    rp.assert_awaited_once()
    args = rp.await_args.args
    assert args[1] == [7, 8]
    assert args[2] == 0.0                          # failed trial → utility 0
    assert rp.await_args.kwargs.get("success") is False


@pytest.mark.asyncio
async def test_resolve_goal_failed_penalizes_when_flag_on(monkeypatch):
    """A pursued-but-FAILED goal (an actuator ran and did not achieve it) records a FAILED
    trial for its procedures too — same A2 signal as abandonment. Closes the actuation-bridge
    failure path (codex P2): 'failed' must reinforce achieved-utility RATE, not silently store
    procedure_ids with no learning."""
    monkeypatch.setattr(sym_config.settings, "utility_plasticity_enabled", True)
    rp = AsyncMock()
    monkeypatch.setattr("nmem_sym.procedural.reward_procedures", rp)
    pool = RecordingPool(
        fetchrow_ret={"procedure_ids": [7, 8], "progress": 0.3},
        fetchval_ret=None,
    )
    await resolve_goal(pool, goal_id=1, status="failed")
    rp.assert_awaited_once()
    args = rp.await_args.args
    assert args[1] == [7, 8]
    assert args[2] == 0.0                           # failed trial → utility 0
    assert rp.await_args.kwargs.get("success") is False


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["achieved", "abandoned"])
async def test_resolve_goal_credit_procedures_false_suppresses_a2(monkeypatch, status):
    """credit_procedures=False resolves the goal WITHOUT any A2 trial, even with the flag on
    and procedure_ids stored on the row (codex P2). The orphan reaper needs this: a goal
    resolved because its target prediction was pruned/ground elsewhere is a retention outcome,
    not an actuator trial — crediting/penalising its stored procedures would train A2 on
    retention, not on what a procedure did. procedure_ids=None PRESERVES the row's IDs, so the
    flag is the only safe suppressor."""
    monkeypatch.setattr(sym_config.settings, "utility_plasticity_enabled", True)
    rp = AsyncMock()
    monkeypatch.setattr("nmem_sym.procedural.reward_procedures", rp)
    pool = RecordingPool(
        fetchrow_ret={"procedure_ids": [7, 8], "progress": 1.0},   # stored IDs that WOULD be credited
        fetchval_ret=None,
    )
    await resolve_goal(pool, goal_id=1, status=status, credit_procedures=False)
    rp.assert_not_awaited()   # no reward and no penalty — A2 untouched


@pytest.mark.asyncio
async def test_resolve_goal_abandoned_no_reward_when_flag_off(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "utility_plasticity_enabled", False)
    rp = AsyncMock()
    monkeypatch.setattr("nmem_sym.procedural.reward_procedures", rp)
    pool = RecordingPool(
        fetchrow_ret={"procedure_ids": [7, 8], "progress": 0.5},
        fetchval_ret=None,
    )
    await resolve_goal(pool, goal_id=1, status="abandoned")
    rp.assert_not_awaited()                        # byte-identical to pre-A2


# ── find_matching_procedures ranking: gated on the flag ──────────

_EMB = [0.1] * 384


@pytest.mark.asyncio
async def test_find_orders_by_reward_and_filters_threshold_when_flag_on(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "utility_plasticity_enabled", True)
    monkeypatch.setattr(sym_config.settings, "procedure_similarity_threshold", 0.55)
    monkeypatch.setattr(sym_config.settings, "procedure_plasticity_rank_weight", 0.25)
    pool = RecordingPool(fetch_ret=[])
    await find_matching_procedures(pool, _EMB, limit=3)
    sql, args = pool.fetch_calls[0]
    # T026: reward is now blended with the LTP/LTD plasticity balance as the
    # middle sort tier, so explicit reinforce/penalize moves order.
    assert "(reward + $4::float8 * (ltp_score - ltd_score)) DESC" in sql
    assert "myelinated DESC" in sql
    # P2 fix: similarity threshold applied in SQL *before* LIMIT, not only in Python
    assert ">= $3" in sql
    assert len(args) == 4            # embedding, limit, threshold, plasticity weight
    assert args[1] == 3             # limit
    assert args[2] == pytest.approx(0.55)   # threshold passed to SQL
    assert args[3] == pytest.approx(0.25)   # T026 plasticity rank weight


@pytest.mark.asyncio
async def test_find_ignores_reward_when_flag_off(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "utility_plasticity_enabled", False)
    monkeypatch.setattr(sym_config.settings, "procedure_plasticity_rank_weight", 0.25)
    pool = RecordingPool(fetch_ret=[])
    await find_matching_procedures(pool, _EMB, limit=3)
    sql, args = pool.fetch_calls[0]
    assert "reward DESC" not in sql   # no utility EWMA in the order
    assert "myelinated DESC" in sql   # top tier unchanged
    # T026: even without utility plasticity, LTP/LTD now moves rank — the whole
    # point of the finding (reinforcement was invisible to ranking).
    assert "($3::float8 * (ltp_score - ltd_score)) DESC" in sql
    # codex four-eyes: because plasticity can now outrank similarity, the threshold
    # is applied in SQL before LIMIT on this branch too (was Python-only pre-T026).
    assert ">= $4" in sql
    assert len(args) == 4             # embedding, limit, plasticity weight, threshold
    assert args[2] == pytest.approx(0.25)
