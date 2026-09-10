"""
A5 — revive drives -> goals.

`create_goal_from_intent` existed but was dead code; `bridge.inject_goal()` was
referenced in goals.py but never implemented. A5 wires them up: a fired drive intent
that carries a specific (targeted) concern becomes a durable, decomposable goal
(source_type='drive_intent'), deduped per concern, gated by DRIVES_CREATE_GOALS
(off → no goals created from intents). Diffuse (untargeted) pressure keeps
discharging into internal ops.
"""
import pytest
from unittest.mock import AsyncMock, MagicMock

import nmem_sym.goals as goals
from nmem_sym import config as sym_config
from nmem_sym.bridge import SymbolBridge
from nmem_sym.drives import Intent

from tests.test_bridge import make_mock_graph


def _targeted_intent():
    return Intent(
        drive_name="coherence", action="dreamstate", pressure=1.5,
        context={"reason": "resolve contradiction",
                 "target": {"key": "coherence:hypothesis:1", "description": "h1"}},
    )


# ── create_goal_from_intent (revived) ────────────────────────────

@pytest.mark.asyncio
async def test_create_goal_from_intent_sets_drive_source_and_target_key(monkeypatch):
    cg = AsyncMock(return_value=42)
    monkeypatch.setattr(goals, "create_goal", cg)
    gid = await goals.create_goal_from_intent(
        MagicMock(), MagicMock(), _targeted_intent())
    assert gid == 42
    kwargs = cg.await_args.kwargs
    assert kwargs["source_type"] == "drive_intent"
    assert kwargs["priority"] == 1.5
    assert kwargs["source_ref"]["drive"] == "coherence"
    assert kwargs["source_ref"]["target_key"] == "coherence:hypothesis:1"
    assert "resolve contradiction" in kwargs["objective"]


@pytest.mark.asyncio
async def test_create_goal_from_intent_without_target_has_no_target_key(monkeypatch):
    cg = AsyncMock(return_value=1)
    monkeypatch.setattr(goals, "create_goal", cg)
    intent = Intent(drive_name="novelty", action="explore", pressure=0.9, context={})
    await goals.create_goal_from_intent(MagicMock(), MagicMock(), intent)
    assert "target_key" not in cg.await_args.kwargs["source_ref"]


# ── bridge._maybe_create_goal_from_intent (gated + deduped) ──────

@pytest.mark.asyncio
async def test_no_goal_when_flag_off(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "drives_create_goals", False)
    cgfi = AsyncMock()
    monkeypatch.setattr(goals, "create_goal_from_intent", cgfi)
    b = SymbolBridge(make_mock_graph())
    await b._maybe_create_goal_from_intent(_targeted_intent())
    cgfi.assert_not_awaited()


@pytest.mark.asyncio
async def test_no_goal_without_target(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "drives_create_goals", True)
    monkeypatch.setattr(sym_config.settings, "goals_enabled", True)
    cgfi = AsyncMock()
    monkeypatch.setattr(goals, "create_goal_from_intent", cgfi)
    b = SymbolBridge(make_mock_graph())
    intent = Intent(drive_name="novelty", action="explore", pressure=1.0, context={})
    await b._maybe_create_goal_from_intent(intent)
    cgfi.assert_not_awaited()   # diffuse pressure doesn't spawn goals


@pytest.mark.asyncio
async def test_creates_goal_when_targeted_and_no_duplicate(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "drives_create_goals", True)
    monkeypatch.setattr(sym_config.settings, "goals_enabled", True)
    cgfi = AsyncMock()
    monkeypatch.setattr(goals, "create_goal_from_intent", cgfi)
    b = SymbolBridge(make_mock_graph())
    b._graph.pool.fetchval = AsyncMock(return_value=None)   # no existing goal
    await b._maybe_create_goal_from_intent(_targeted_intent())
    cgfi.assert_awaited_once()


@pytest.mark.asyncio
async def test_dedup_skips_when_goal_exists(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "drives_create_goals", True)
    monkeypatch.setattr(sym_config.settings, "goals_enabled", True)
    cgfi = AsyncMock()
    monkeypatch.setattr(goals, "create_goal_from_intent", cgfi)
    b = SymbolBridge(make_mock_graph())
    b._graph.pool.fetchval = AsyncMock(return_value=1)      # existing goal for concern
    await b._maybe_create_goal_from_intent(_targeted_intent())
    cgfi.assert_not_awaited()


@pytest.mark.asyncio
async def test_no_goal_when_goals_subsystem_disabled(monkeypatch):
    """Requires the goals subsystem — with GOALS_ENABLED off, no drive goal is
    created (it would be an orphan row nothing pursues, and the table may be
    absent). (Codex A5 review, P2.)"""
    monkeypatch.setattr(sym_config.settings, "drives_create_goals", True)
    monkeypatch.setattr(sym_config.settings, "goals_enabled", False)
    cgfi = AsyncMock()
    monkeypatch.setattr(goals, "create_goal_from_intent", cgfi)
    b = SymbolBridge(make_mock_graph())
    await b._maybe_create_goal_from_intent(_targeted_intent())
    cgfi.assert_not_awaited()


@pytest.mark.asyncio
async def test_handle_intent_invokes_goal_creation(monkeypatch):
    """The arbiter path (_handle_drive_intent) runs the goal-creation step."""
    b = SymbolBridge(make_mock_graph())
    seen = []

    async def fake_maybe(intent):
        seen.append(intent)

    monkeypatch.setattr(b, "_maybe_create_goal_from_intent", fake_maybe)
    # An unknown action hits the else branch (no dispatch) but still runs the
    # goal-creation step, which is invoked before action dispatch.
    intent = Intent(drive_name="coherence", action="__noop__", pressure=1.0, context={})
    await b._handle_drive_intent(intent)
    assert len(seen) == 1


# ── bridge.inject_goal (the missing public method) ───────────────

@pytest.mark.asyncio
async def test_inject_goal_none_without_graph():
    b = SymbolBridge(make_mock_graph())
    b._graph = None
    assert await b.inject_goal("do the thing") is None


@pytest.mark.asyncio
async def test_inject_goal_delegates_to_create_goal(monkeypatch):
    cg = AsyncMock(return_value=99)
    monkeypatch.setattr(goals, "create_goal", cg)
    b = SymbolBridge(make_mock_graph())
    gid = await b.inject_goal("investigate outage", priority=0.8)
    assert gid == 99
    assert cg.await_args.kwargs["objective"] == "investigate outage"
    assert cg.await_args.kwargs["priority"] == 0.8


# ── R1: recall goal-creation gated by the recall contract (design §10) ──

def _recall_intent():
    return Intent(
        drive_name="recall", action="recall", pressure=1.0,
        context={"reason": "surface memory about deploys",
                 "target": {"key": "recall:recall_query:q=deploys", "description": "deploys"}},
    )


@pytest.mark.asyncio
async def test_recall_goal_gated_when_contract_on(monkeypatch):
    """R1: with the recall contract on, a recall intent does NOT spawn a goal (its
    internal _do_recall handler is its complete path) — and the gate returns before
    any pool access, so nothing touches the DB."""
    monkeypatch.setattr(sym_config.settings, "drives_create_goals", True)
    monkeypatch.setattr(sym_config.settings, "goals_enabled", True)
    monkeypatch.setattr(sym_config.settings, "drives_contract_recall", True)
    cgfi = AsyncMock()
    monkeypatch.setattr(goals, "create_goal_from_intent", cgfi)
    b = SymbolBridge(make_mock_graph())
    b._graph.pool.fetchval = AsyncMock(side_effect=AssertionError("pool touched before gate"))
    await b._maybe_create_goal_from_intent(_recall_intent())
    cgfi.assert_not_awaited()


@pytest.mark.asyncio
async def test_recall_goal_created_when_contract_off(monkeypatch):
    """OFF = byte-identical: recall still spawns a goal (today's behaviour)."""
    monkeypatch.setattr(sym_config.settings, "drives_create_goals", True)
    monkeypatch.setattr(sym_config.settings, "goals_enabled", True)
    monkeypatch.setattr(sym_config.settings, "drives_contract_recall", False)
    cgfi = AsyncMock()
    monkeypatch.setattr(goals, "create_goal_from_intent", cgfi)
    b = SymbolBridge(make_mock_graph())
    b._graph.pool.fetchval = AsyncMock(return_value=None)   # no existing goal
    await b._maybe_create_goal_from_intent(_recall_intent())
    cgfi.assert_awaited_once()


@pytest.mark.asyncio
async def test_non_recall_goal_still_created_when_contract_on(monkeypatch):
    """The gate is recall-specific: a novelty/explore intent still spawns a goal even
    with the recall contract on."""
    monkeypatch.setattr(sym_config.settings, "drives_create_goals", True)
    monkeypatch.setattr(sym_config.settings, "goals_enabled", True)
    monkeypatch.setattr(sym_config.settings, "drives_contract_recall", True)
    cgfi = AsyncMock()
    monkeypatch.setattr(goals, "create_goal_from_intent", cgfi)
    b = SymbolBridge(make_mock_graph())
    b._graph.pool.fetchval = AsyncMock(return_value=None)
    await b._maybe_create_goal_from_intent(_targeted_intent())   # coherence/dreamstate
    cgfi.assert_awaited_once()
