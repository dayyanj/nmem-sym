"""
T128 — bridge.goal_map: the read substrate for the my_goals tool + the goal-admission gate.
Owner-scoped, READ-ONLY, fail-open. Fake pool proves the shape + the fail-open contract.
"""
import pytest
from unittest.mock import AsyncMock

from nmem_sym.bridge import SymbolBridge
from tests.test_bridge import make_mock_graph


def _bridge():
    b = SymbolBridge(make_mock_graph())
    b.effective_owner = lambda: "agent_m"
    return b


@pytest.mark.asyncio
async def test_goal_map_shapes_quests_and_graveyard(monkeypatch):
    b = _bridge()
    b._graph.pool.fetch = AsyncMock(return_value=[
        {"id": 736, "objective": "locate the AGENT_A config", "status": "decomposed",
         "plan_state": "planned", "priority": 1.2, "is_quest_root": True, "age_days": 11.5,
         "attempts": 40, "failed": 28},
    ])
    b._graph.pool.fetchrow = AsyncMock(return_value={"active": 200, "quests": 84})
    import nmem_sym.giveup as giveup
    monkeypatch.setattr(giveup, "active_giveups", AsyncMock(return_value=[
        {"boundary_key": "github-403", "representative_objective": "grep GitHub for AGENT_A",
         "seen_count": 6}]))
    m = await b.goal_map(limit=10)
    assert m["quests"][0]["id"] == 736
    assert m["quests"][0]["attempts"] == 40 and m["quests"][0]["failed"] == 28
    assert m["quests"][0]["is_quest_root"] is True
    assert m["graveyard"][0]["boundary"] == "github-403"
    assert m["graveyard"][0]["seen"] == 6
    assert m["totals"]["active_goals"] == 200
    assert m["totals"]["open_quests"] == 84
    assert m["totals"]["given_up_topics"] == 1


@pytest.mark.asyncio
async def test_goal_map_fail_open_no_graph():
    b = SymbolBridge(make_mock_graph())
    b._graph = None
    assert await b.goal_map() == {}


@pytest.mark.asyncio
async def test_goal_map_fail_open_on_query_error(monkeypatch):
    b = _bridge()
    b._graph.pool.fetch = AsyncMock(side_effect=RuntimeError("db down"))
    b._graph.pool.fetchrow = AsyncMock(side_effect=RuntimeError("db down"))
    import nmem_sym.giveup as giveup
    monkeypatch.setattr(giveup, "active_giveups", AsyncMock(side_effect=RuntimeError("db down")))
    m = await b.goal_map()                 # never raises
    assert m == {"quests": [], "graveyard": [], "totals": {}}
