"""
T128 — bridge.manage_goal: the WRITE half of the goal tool. Owner-scoped, provenance-routed,
protected-set guarded. Fake pool + monkeypatched resolve_goal/record_giveup_topic.
"""
import json
import pytest
from unittest.mock import AsyncMock

import nmem_sym.goals as goals
import nmem_sym.giveup as giveup
from nmem_sym.bridge import SymbolBridge
from tests.test_bridge import make_mock_graph


def _bridge(goal_row):
    b = SymbolBridge(make_mock_graph())
    b.effective_owner = lambda: "agent_m"
    b._graph.pool.fetchrow = AsyncMock(return_value=goal_row)
    b._graph.pool.execute = AsyncMock(return_value="UPDATE 3")
    # the abandon/give_up path re-fetches status to CONFIRM the transition before walling/cascading
    b._graph.pool.fetchval = AsyncMock(return_value="abandoned")
    return b


def _row(**kw):
    base = {"id": 736, "objective": "locate the AGENT_A config", "status": "decomposed",
            "source_type": "drive_intent", "parent_id": None, "source_ref": {}}
    base.update(kw)
    return base


@pytest.mark.asyncio
async def test_abandon_claims_and_cascades():
    # abandon is an atomic claim (fetchrow RETURNING id) + a cascade UPDATE; _bridge's fetchrow
    # returns a truthy row (claim succeeds) and execute returns 'UPDATE 3'.
    b = _bridge(_row())
    r = await b.manage_goal(action="abandon", goal_id=736, reason="obsolete")
    assert r["ok"] is True
    assert "+3 open attempts" in r["message"]           # cascade UPDATE 3


@pytest.mark.asyncio
async def test_abandon_bails_if_claim_finds_nothing():
    from unittest.mock import AsyncMock as _AM
    b = _bridge(_row())
    b._graph.pool.fetchrow = _AM(side_effect=[_row(), None])   # lookup ok, claim changed 0 rows
    b._graph.pool.fetchval = _AM(return_value="abandoned")     # another path abandoned it
    r = await b.manage_goal(action="abandon", goal_id=736)
    assert r["ok"] is False and "concurrently" in r["message"]


@pytest.mark.asyncio
async def test_give_up_walls_topic(monkeypatch):
    b = _bridge(_row(source_ref={"target_emb": [0.1, 0.2, 0.3]}))
    monkeypatch.setattr(goals, "resolve_goal", AsyncMock())
    rec = AsyncMock(return_value=True)
    monkeypatch.setattr(giveup, "record_giveup_topic", rec)
    r = await b.manage_goal(action="give_up", goal_id=736, reason="unreachable")
    assert r["ok"] is True
    rec.assert_awaited_once()
    assert rec.await_args.kwargs["boundary_key"] == "manual_giveup:736"
    assert "give-up on the topic" in r["message"]


@pytest.mark.asyncio
async def test_give_up_without_anchor_still_abandons(monkeypatch):
    b = _bridge(_row(source_ref={}))                    # no target_emb
    monkeypatch.setattr(goals, "resolve_goal", AsyncMock())
    rec = AsyncMock(return_value=True)
    monkeypatch.setattr(giveup, "record_giveup_topic", rec)
    r = await b.manage_goal(action="give_up", goal_id=736)
    assert r["ok"] is True
    rec.assert_not_awaited()
    assert "no topic anchor" in r["message"]


@pytest.mark.asyncio
async def test_terminal_goal_refused(monkeypatch):
    b = _bridge(_row(status="abandoned"))
    rg = AsyncMock()
    monkeypatch.setattr(goals, "resolve_goal", rg)
    r = await b.manage_goal(action="abandon", goal_id=736)
    assert r["ok"] is False and "already abandoned" in r["message"]
    rg.assert_not_awaited()             # no cascade/wall behind a no-op


@pytest.mark.asyncio
async def test_concurrent_terminalization_no_wall_no_cascade(monkeypatch):
    """Codex P2: if the goal is terminalized concurrently (resolve no-ops), don't wall the topic,
    abandon children, or report success."""
    b = _bridge(_row(source_ref={"target_emb": [0.1, 0.2]}))
    b._graph.pool.fetchrow = AsyncMock(side_effect=[_row(source_ref={"target_emb": [0.1, 0.2]}), None])
    b._graph.pool.fetchval = AsyncMock(return_value="achieved")   # raced to achieved after lookup
    rec = AsyncMock(return_value=True)
    monkeypatch.setattr(giveup, "record_giveup_topic", rec)
    r = await b.manage_goal(action="give_up", goal_id=736)
    assert r["ok"] is False and "concurrently" in r["message"]
    rec.assert_not_awaited()                                       # no wall behind a no-op


@pytest.mark.asyncio
async def test_empty_owner_refused():
    b = _bridge(_row())
    b.effective_owner = lambda: ""      # unscoped → must never mutate (shared-graph isolation)
    r = await b.manage_goal(action="abandon", goal_id=736)
    assert r["ok"] is False and "owner scope" in r["message"]


@pytest.mark.asyncio
async def test_protected_hold_goal_refuses_abandon(monkeypatch):
    b = _bridge(_row(source_ref={"frame": "PROTECT"}))
    rg = AsyncMock()
    monkeypatch.setattr(goals, "resolve_goal", rg)
    r = await b.manage_goal(action="abandon", goal_id=736)
    assert r["ok"] is False and "protected" in r["message"]
    rg.assert_not_awaited()


@pytest.mark.asyncio
async def test_protected_obligation_refuses_abandon(monkeypatch):
    b = _bridge(_row(source_type="obligation"))
    rg = AsyncMock()
    monkeypatch.setattr(goals, "resolve_goal", rg)
    r = await b.manage_goal(action="abandon", goal_id=736)
    assert r["ok"] is False and "protected" in r["message"]
    rg.assert_not_awaited()


@pytest.mark.asyncio
async def test_mark_done_is_not_offered():
    b = _bridge(_row())
    r = await b.manage_goal(action="mark_done", goal_id=736)   # deferred (ancestor reward-credit hole)
    assert r["ok"] is False and "unknown action" in r["message"]


@pytest.mark.asyncio
async def test_non_object_source_ref_is_safe(monkeypatch):
    b = _bridge(_row(source_ref=[1, 2, 3]))                    # a bare JSONB list, not an object
    monkeypatch.setattr(goals, "resolve_goal", AsyncMock())
    r = await b.manage_goal(action="abandon", goal_id=736)     # must not raise (AttributeError)
    assert r["ok"] is True


@pytest.mark.asyncio
async def test_reprioritize_and_annotate_allowed_on_protected(monkeypatch):
    b = _bridge(_row(source_ref={"frame": "PROTECT"}))
    r1 = await b.manage_goal(action="reprioritize", goal_id=736, priority=0.9)
    assert r1["ok"] is True and "0.90" in r1["message"]
    r2 = await b.manage_goal(action="annotate", goal_id=736, note="revisit after Q3")
    assert r2["ok"] is True


@pytest.mark.asyncio
async def test_owner_scoped_not_found():
    b = _bridge(None)                                    # fetchrow → not this owner's goal
    r = await b.manage_goal(action="abandon", goal_id=999)
    assert r["ok"] is False and "not found" in r["message"]


@pytest.mark.asyncio
async def test_unknown_action():
    b = _bridge(_row())
    r = await b.manage_goal(action="explode", goal_id=736)
    assert r["ok"] is False and "unknown action" in r["message"]


@pytest.mark.asyncio
async def test_fail_open_on_claim_error():
    from unittest.mock import AsyncMock as _AM
    b = _bridge(_row())
    b._graph.pool.fetchrow = _AM(side_effect=[_row(), RuntimeError("db down")])   # lookup ok, claim errors
    r = await b.manage_goal(action="abandon", goal_id=736)   # must not raise
    assert r["ok"] is False and "couldn't abandon" in r["message"]
