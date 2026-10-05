"""Phase-B boundary / feasibility override verbs (docs/plasticity-deliberate-inhibit-scope.md §B).

Orchestration over the giveup + feasibility stores. Load-bearing assertions: lift_boundary reports
``no_such_boundary`` when nothing is walled and otherwise delegates to ``giveup.clear_boundary``;
list_boundaries surfaces the live walls; reopen_goal FAIL-CLOSES on a PROTECT/obligation goal, is
owner-scoped, and re-activates the row via the superseding-assessment + status-flip path.
"""
import pytest

from nmem_sym import boundary_verbs as bv
from nmem_sym.boundary_verbs import ProtectedGoalRefusal

pytestmark = pytest.mark.asyncio


class Pool:
    """Routes reopen_goal / inhibit_pursuit direct SQL by substring."""
    def __init__(self, *, goal=None, latest_assessment=7, claim=True):
        self.goal = goal
        self.latest_assessment = latest_assessment
        self.claim = claim          # does the terminalize UPDATE ... RETURNING id claim the row?
        self.execute_calls = []

    async def fetchrow(self, sql, *args):
        if "UPDATE symbol_goals SET status='abandoned'" in sql and "RETURNING id" in sql:
            return {"id": args[0]} if self.claim else None
        if "FROM symbol_goals WHERE id" in sql:
            return self.goal
        return None

    async def fetchval(self, sql, *args):
        if "goal_feasibility_assessments" in sql:
            return self.latest_assessment
        if "SELECT status FROM symbol_goals" in sql:
            return "abandoned"
        return None

    async def execute(self, sql, *args):
        self.execute_calls.append((sql, args))
        return "UPDATE 1"


# ── lift_boundary ────────────────────────────────────────────────────────────────────

async def test_lift_boundary_no_such(monkeypatch):
    from nmem_sym import giveup
    monkeypatch.setattr(giveup, "boundary_failure_count", lambda *a, **k: _co(0))
    monkeypatch.setattr(giveup, "active_giveups", lambda *a, **k: _co([]))
    r = await bv.lift_boundary(Pool(), owner="agent_t", boundary_key="auth:web_fetch")
    assert not r["ok"] and r["reason"] == "no_such_boundary"


async def test_lift_boundary_clears(monkeypatch):
    from nmem_sym import giveup
    cleared = {}

    async def _clear(pool, *, owner, boundary_key):
        cleared["k"] = boundary_key

    monkeypatch.setattr(giveup, "boundary_failure_count", lambda *a, **k: _co(3))
    monkeypatch.setattr(giveup, "active_giveups",
                        lambda *a, **k: _co([{"boundary_key": "auth:web_fetch", "seen_count": 2}]))
    monkeypatch.setattr(giveup, "clear_boundary", _clear)
    r = await bv.lift_boundary(Pool(), owner="agent_t", boundary_key="auth:web_fetch")
    assert r["ok"] and r["cleared_failure_count"] == 3 and r["lifted_topics"] == 1
    assert cleared["k"] == "auth:web_fetch"


async def test_lift_boundary_needs_key():
    r = await bv.lift_boundary(Pool(), owner="agent_t", boundary_key="  ")
    assert not r["ok"] and r["reason"] == "no_boundary_key"


# ── list_boundaries ──────────────────────────────────────────────────────────────────

async def test_list_boundaries(monkeypatch):
    from nmem_sym import giveup
    monkeypatch.setattr(giveup, "active_giveups", lambda *a, **k: _co([
        {"boundary_key": "net:unreachable", "representative_objective": "fetch x",
         "seen_count": 4, "expires_at": None}]))
    r = await bv.list_boundaries(Pool(), owner="agent_t")
    assert r["count"] == 1 and r["boundaries"][0]["boundary_key"] == "net:unreachable"


# ── reopen_goal ──────────────────────────────────────────────────────────────────────

async def test_reopen_goal_fail_closed_on_protected():
    goal = {"id": 5, "status": "failed", "owner_agent": "agent_t", "source_type": "obligation",
            "source_ref": {}, "objective": "held"}
    with pytest.raises(ProtectedGoalRefusal):
        await bv.reopen_goal(Pool(goal=goal), owner="agent_t", goal_id=5)


async def test_reopen_goal_fail_closed_on_protect_frame():
    goal = {"id": 6, "status": "failed", "owner_agent": "agent_t", "source_type": "external",
            "source_ref": {"frame": "PROTECT"}, "objective": "held"}
    with pytest.raises(ProtectedGoalRefusal):
        await bv.reopen_goal(Pool(goal=goal), owner="agent_t", goal_id=6)


async def test_reopen_goal_not_owner():
    goal = {"id": 5, "status": "failed", "owner_agent": "agent_m", "source_type": "external",
            "source_ref": {}, "objective": "x"}
    r = await bv.reopen_goal(Pool(goal=goal), owner="agent_t", goal_id=5)
    assert not r["ok"] and r["reason"] == "not_owner"


async def test_reopen_goal_reactivates(monkeypatch):
    from nmem_sym import goals

    async def _fp(pool, owner):
        return "fp"

    async def _write(pool, **k):
        _write.kw = k

    monkeypatch.setattr(goals, "_feasibility_fingerprint", _fp)
    monkeypatch.setattr(goals, "_write_assessment", _write)
    goal = {"id": 5, "status": "failed", "owner_agent": "agent_t", "source_type": "external",
            "source_ref": {}, "objective": "fetch the paper"}
    pool = Pool(goal=goal)
    r = await bv.reopen_goal(pool, owner="agent_t", goal_id=5, reason="web_fetch works")
    assert r["ok"] and r["reactivated"] == 1
    # superseding 'unknown' assessment written, chained off the latest id
    assert _write.kw["verdict"] == "unknown" and _write.kw["supersedes_id"] == 7
    assert _write.kw["assessor_version"] == "agent-override"
    # the row flipped back to actionable
    assert any("UPDATE symbol_goals" in c[0] and "status='pending'" in c[0] for c in pool.execute_calls)


async def test_reopen_goal_missing():
    r = await bv.reopen_goal(Pool(goal=None), owner="agent_t", goal_id=99)
    assert not r["ok"] and r["reason"] == "no_such_goal"


# ── inhibit_pursuit (Phase C1+C2) ────────────────────────────────────────────────────

async def test_inhibit_pursuit_terminalizes_and_walls(monkeypatch):
    from nmem_sym import giveup
    walled = {}

    async def _rec(pool, *, owner, boundary_key, topic_emb, objective, ttl_days, **k):
        walled["key"] = boundary_key
        walled["ttl"] = ttl_days
        return True

    monkeypatch.setattr(giveup, "record_giveup_topic", _rec)
    goal = {"id": 449, "status": "pursuing", "owner_agent": "agent_m", "source_type": "drive_intent",
            "source_ref": {"target_emb": [0.1, 0.2]}, "objective": "verify claims", "parent_id": None}
    pool = Pool(goal=goal)
    r = await bv.inhibit_pursuit(pool, owner="agent_m", goal_id=449, hours=48)
    assert r["ok"] and r["walled"] and r["boundary_key"] == "inhibit_pursuit:449" and r["ttl_days"] == 2
    assert walled["key"] == "inhibit_pursuit:449" and walled["ttl"] == 2
    assert any("parent_id=$1" in c[0] for c in pool.execute_calls)   # cascade to children ran


async def test_inhibit_pursuit_fail_closed_on_protected():
    goal = {"id": 5, "status": "pursuing", "owner_agent": "agent_m", "source_type": "obligation",
            "source_ref": {}, "objective": "held", "parent_id": None}
    with pytest.raises(ProtectedGoalRefusal):
        await bv.inhibit_pursuit(Pool(goal=goal), owner="agent_m", goal_id=5)


async def test_inhibit_pursuit_not_open():
    goal = {"id": 5, "status": "achieved", "owner_agent": "agent_m", "source_type": "drive_intent",
            "source_ref": {}, "objective": "done", "parent_id": None}
    pool = Pool(goal=goal, claim=False)   # the terminalize claim finds no still-open row
    r = await bv.inhibit_pursuit(pool, owner="agent_m", goal_id=5)
    assert not r["ok"] and r["reason"] == "not_open"


async def test_inhibit_pursuit_not_owner():
    goal = {"id": 5, "status": "pursuing", "owner_agent": "agent_t", "source_type": "drive_intent",
            "source_ref": {}, "objective": "x", "parent_id": None}
    r = await bv.inhibit_pursuit(Pool(goal=goal), owner="agent_m", goal_id=5)
    assert not r["ok"] and r["reason"] == "not_owner"


async def _co(v):
    return v
