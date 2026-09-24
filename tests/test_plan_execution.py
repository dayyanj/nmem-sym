"""T033 slice 1 — the sym plan-step STATE MACHINE (nmem_sym.plan_execution).

`plan_outcome` is pure (always runs). The lifecycle (advance/claim/complete/block + depends_on
gating + plan-state) is SQL over goal_plans/goal_plan_steps and needs a real Postgres — gated on
NMEM_SYM_TEST_DSN (run under `make test-db`).
"""
import json
import os

import pytest
import pytest_asyncio

from nmem_sym.plan_execution import (
    advance_ready_steps, block_step, claim_step, complete_step, mark_plan_executing,
    mark_plan_terminal, next_ready_step, plan_for_goal, plan_outcome, plan_progress,
)

asyncpg = pytest.importorskip("asyncpg")
_DSN = os.environ.get("NMEM_SYM_TEST_DSN")
requires_db = pytest.mark.skipif(not _DSN, reason="set NMEM_SYM_TEST_DSN to a throwaway Postgres")


# ── pure: plan_outcome ────────────────────────────────────────────────────────

def test_plan_outcome_done_when_all_done():
    assert plan_outcome({"done": 3, "total": 3}) == "done"


def test_plan_outcome_failed_when_no_progress_possible():
    # nothing pending/ready/running left AND a step is failed/blocked ⇒ the plan can't finish
    assert plan_outcome({"done": 1, "failed": 1, "blocked": 1, "total": 3}) == "failed"


def test_plan_outcome_none_while_still_runnable():
    assert plan_outcome({"done": 1, "running": 1, "failed": 1, "total": 3}) is None   # in flight
    assert plan_outcome({"pending": 2, "done": 1, "total": 3}) is None                # deps pending


def test_plan_outcome_none_for_empty_plan():
    assert plan_outcome({"total": 0}) is None


# ── DB: the step lifecycle + depends_on gating ────────────────────────────────

@pytest_asyncio.fixture
async def plan():
    from nmem_sym.goals import GOALS_TABLE_SQL
    from nmem_sym import planning
    conn = await asyncpg.connect(_DSN)
    await conn.execute(GOALS_TABLE_SQL)
    await planning.ensure_tables(conn)
    goal_id = await conn.fetchval(
        "INSERT INTO symbol_goals (objective) VALUES ('g2b test goal') RETURNING id")
    plan_id = await conn.fetchval(
        "INSERT INTO goal_plans (goal_id, agent_id, state, accepted_at) "
        "VALUES ($1, '', 'accepted', NOW()) RETURNING id", goal_id)
    try:
        yield conn, goal_id, plan_id
    finally:
        await conn.execute("DELETE FROM goal_plan_steps WHERE plan_id = $1", plan_id)
        await conn.execute("DELETE FROM goal_plans WHERE id = $1", plan_id)
        await conn.execute("DELETE FROM symbol_goals WHERE id = $1", goal_id)
        await conn.close()


async def _add_step(conn, plan_id, idx, deps, eff="did it"):
    await conn.execute(
        "INSERT INTO goal_plan_steps "
        "(plan_id, step_index, requirement, actuator, invocation, expected_hash, depends_on) "
        "VALUES ($1, $2, $3, 'act', $4::jsonb, 'h', $5)",
        plan_id, idx, f"requirement {idx}", json.dumps({"args": {}, "expected_effect": eff}), deps)


async def _state(conn, plan_id, idx):
    return await conn.fetchval(
        "SELECT state FROM goal_plan_steps WHERE plan_id = $1 AND step_index = $2", plan_id, idx)


@requires_db
@pytest.mark.asyncio
async def test_advance_readies_root_steps_and_gates_dependents(plan):
    conn, _goal, pid = plan
    await _add_step(conn, pid, 0, [])          # root
    await _add_step(conn, pid, 1, [0])         # waits on 0
    await _add_step(conn, pid, 2, [1])         # waits on 1
    await advance_ready_steps(conn, pid)
    assert await _state(conn, pid, 0) == "ready"     # no deps → ready
    assert await _state(conn, pid, 1) == "pending"   # dep 0 not done yet
    assert await _state(conn, pid, 2) == "pending"
    step = await next_ready_step(conn, pid)
    assert step is not None and step.step_index == 0
    assert step.expected_effect == "did it"          # invocation JSONB parsed


@requires_db
@pytest.mark.asyncio
async def test_completing_a_dep_readies_the_next(plan):
    conn, _goal, pid = plan
    await _add_step(conn, pid, 0, [])
    await _add_step(conn, pid, 1, [0])
    await advance_ready_steps(conn, pid)
    s0 = await next_ready_step(conn, pid)
    assert await claim_step(conn, s0.id) is True     # ready → running
    assert await claim_step(conn, s0.id) is False    # atomic: not claimable twice
    await complete_step(conn, s0.id, ok=True)        # → done
    await advance_ready_steps(conn, pid)
    assert await _state(conn, pid, 1) == "ready"     # dep satisfied → now dispatchable


@requires_db
@pytest.mark.asyncio
async def test_failed_dep_blocks_dependent_and_fails_plan(plan):
    conn, _goal, pid = plan
    await _add_step(conn, pid, 0, [])
    await _add_step(conn, pid, 1, [0])
    await advance_ready_steps(conn, pid)
    s0 = await next_ready_step(conn, pid)
    await claim_step(conn, s0.id)
    await complete_step(conn, s0.id, ok=False)       # → failed
    await advance_ready_steps(conn, pid)
    assert await _state(conn, pid, 1) == "blocked"   # dep failed → can never run
    prog = await plan_progress(conn, pid)
    assert prog["failed"] == 1 and prog["blocked"] == 1 and prog["total"] == 2
    assert plan_outcome(prog) == "failed"            # nothing runnable + a dead step


@requires_db
@pytest.mark.asyncio
async def test_failed_root_blocks_whole_chain_transitively(plan):
    # A → B → C: A fails ⇒ ONE advance must block BOTH B and C (fixpoint), else the plan looks
    # non-terminal forever (codex). C's block can't be seen in the same statement that blocks B.
    conn, _goal, pid = plan
    await _add_step(conn, pid, 0, [])
    await _add_step(conn, pid, 1, [0])
    await _add_step(conn, pid, 2, [1])
    await advance_ready_steps(conn, pid)
    s0 = await next_ready_step(conn, pid)
    await claim_step(conn, s0.id)
    await complete_step(conn, s0.id, ok=False)       # A fails
    await advance_ready_steps(conn, pid)             # one pass must propagate through the chain
    assert await _state(conn, pid, 1) == "blocked"
    assert await _state(conn, pid, 2) == "blocked"   # transitively blocked (not left pending)
    prog = await plan_progress(conn, pid)
    assert plan_outcome(prog) == "failed"            # whole plan is now unrunnable → terminal


@requires_db
@pytest.mark.asyncio
async def test_full_walk_to_done_and_plan_state(plan):
    conn, goal_id, pid = plan
    await _add_step(conn, pid, 0, [])
    await _add_step(conn, pid, 1, [0])
    assert await plan_for_goal(conn, goal_id) == pid
    await mark_plan_executing(conn, pid)
    assert await conn.fetchval("SELECT state FROM goal_plans WHERE id=$1", pid) == "executing"
    # walk both steps to done
    for _ in range(2):
        await advance_ready_steps(conn, pid)
        step = await next_ready_step(conn, pid)
        assert step is not None
        assert await claim_step(conn, step.id)
        await complete_step(conn, step.id, ok=True)
    prog = await plan_progress(conn, pid)
    assert prog["done"] == 2 and plan_outcome(prog) == "done"
    await mark_plan_terminal(conn, pid, ok=True)
    assert await conn.fetchval("SELECT state FROM goal_plans WHERE id=$1", pid) == "done"


@requires_db
@pytest.mark.asyncio
async def test_block_step_moves_active_to_blocked(plan):
    conn, _goal, pid = plan
    await _add_step(conn, pid, 0, [])
    await advance_ready_steps(conn, pid)
    s0 = await next_ready_step(conn, pid)
    await block_step(conn, s0.id)
    assert await _state(conn, pid, 0) == "blocked"
