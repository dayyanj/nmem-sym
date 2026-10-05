"""
T131 — stop the peer social-drive fixation loop.

② `drives_comms_intent_no_goal`: an outward comms intent (socialize/communicate) must not degrade
   into an (undischarging) goal — the comms lane owns it.
④ `drives_social_thread_cooldown_hours`: after the social drive acts on a relational_thread concern,
   suspend it for a cooldown so it can't re-fire every tick (the ~15min re-fire spam).
Both default-off → byte-identical.
"""
import time
import pytest
from unittest.mock import AsyncMock

import nmem_sym.goals as goals
from nmem_sym import config as sym_config
from nmem_sym.bridge import SymbolBridge
from nmem_sym.concerns import ConcernStore, concern_key
from nmem_sym.drives import Intent

from tests.test_bridge import make_mock_graph


def _social_intent(kind="relational_thread"):
    ref = {"thread_id": "matter:abc", "person_ref": "person:Operator"}
    key = concern_key("social", kind, ref)
    return Intent(drive_name="social", action="socialize", pressure=1.0,
                  context={"reason": "follow up on AI safety",
                           "target": {"key": key, "kind": kind, "description": "AI safety",
                                      "ref": ref}}), key


# ── ② goal-degrade gate ──────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_socialize_does_not_degrade_to_goal_when_gated(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "drives_create_goals", True)
    monkeypatch.setattr(sym_config.settings, "goals_enabled", True)
    monkeypatch.setattr(sym_config.settings, "drives_comms_intent_no_goal", True)
    cgfi = AsyncMock()
    monkeypatch.setattr(goals, "create_goal_from_intent", cgfi)
    b = SymbolBridge(make_mock_graph())
    b._graph.pool.fetchval = AsyncMock(return_value=None)
    intent, _ = _social_intent()
    await b._maybe_create_goal_from_intent(intent)
    cgfi.assert_not_awaited()          # the comms lane owns it — no undischarging goal spawned


@pytest.mark.asyncio
async def test_communicate_gated_too(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "drives_create_goals", True)
    monkeypatch.setattr(sym_config.settings, "goals_enabled", True)
    monkeypatch.setattr(sym_config.settings, "drives_comms_intent_no_goal", True)
    cgfi = AsyncMock()
    monkeypatch.setattr(goals, "create_goal_from_intent", cgfi)
    b = SymbolBridge(make_mock_graph())
    intent = Intent(drive_name="social", action="communicate", pressure=1.0,
                    context={"reason": "x", "target": {"key": "k", "kind": "relational_thread"}})
    await b._maybe_create_goal_from_intent(intent)
    cgfi.assert_not_awaited()


@pytest.mark.asyncio
async def test_socialize_still_degrades_when_flag_off(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "drives_create_goals", True)
    monkeypatch.setattr(sym_config.settings, "goals_enabled", True)
    monkeypatch.setattr(sym_config.settings, "drives_comms_intent_no_goal", False)
    monkeypatch.setattr(sym_config.settings, "drives_goal_llm_enrich", False)
    monkeypatch.setattr(sym_config.settings, "goal_admission_gate", False)
    cgfi = AsyncMock()
    monkeypatch.setattr(goals, "create_goal_from_intent", cgfi)
    b = SymbolBridge(make_mock_graph())
    b._graph.pool.fetchval = AsyncMock(return_value=None)
    b._graph.pool.fetch = AsyncMock(return_value=[])
    intent, _ = _social_intent(kind="curiosity_signal")   # a topic-kind so it reaches create
    await b._maybe_create_goal_from_intent(intent)
    cgfi.assert_awaited_once()          # byte-identical: still degrades when off


@pytest.mark.asyncio
async def test_non_comms_intent_still_creates_when_gated(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "drives_create_goals", True)
    monkeypatch.setattr(sym_config.settings, "goals_enabled", True)
    monkeypatch.setattr(sym_config.settings, "drives_comms_intent_no_goal", True)
    monkeypatch.setattr(sym_config.settings, "drives_goal_llm_enrich", False)
    monkeypatch.setattr(sym_config.settings, "goal_admission_gate", False)
    cgfi = AsyncMock()
    monkeypatch.setattr(goals, "create_goal_from_intent", cgfi)
    b = SymbolBridge(make_mock_graph())
    b._graph.pool.fetchval = AsyncMock(return_value=None)
    b._graph.pool.fetch = AsyncMock(return_value=[])
    # a coherence/recall intent (not comms) is unaffected by the gate
    intent = Intent(drive_name="recall", action="recall", pressure=1.0,
                    context={"reason": "x", "target": {"key": "recall:curiosity_signal:1",
                                                        "kind": "curiosity_signal", "description": "y"}})
    await b._maybe_create_goal_from_intent(intent)
    cgfi.assert_awaited_once()


# ── ④ relational-thread cooldown ───────────────────────────────────────────────────

def _bridge_with_social_concern(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "drives_create_goals", False)  # skip the goal path
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    b = SymbolBridge(make_mock_graph())
    store = ConcernStore(floor=0.05, max_per_drive=50, decay_rate=0.1)
    ref = {"thread_id": "matter:abc", "person_ref": "person:Operator"}
    store.reinforce("social", "relational_thread", ref, 1.0, "AI safety", 3.0)
    key = concern_key("social", "relational_thread", ref)
    # a minimal drives stub carrying the real concern store; _do_social is mocked to a no-op
    from types import SimpleNamespace

    async def _discharge(*a, **k):
        return True
    b._drives = SimpleNamespace(concerns=store, discharge=_discharge)
    b._do_social = AsyncMock(return_value=True)
    return b, store, key


@pytest.mark.asyncio
async def test_socialize_suspends_relational_thread_when_cooldown_on(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "drives_social_thread_cooldown_hours", 6.0)
    b, store, key = _bridge_with_social_concern(monkeypatch)
    intent, _ = _social_intent()
    assert store.get(key).suspended_until == 0.0
    await b._handle_drive_intent(intent)
    su = store.get(key).suspended_until
    assert su > time.time() + 5.5 * 3600      # suspended ~6h out
    assert su < time.time() + 6.5 * 3600


@pytest.mark.asyncio
async def test_socialize_no_suspend_when_cooldown_off(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "drives_social_thread_cooldown_hours", 0.0)
    b, store, key = _bridge_with_social_concern(monkeypatch)
    intent, _ = _social_intent()
    await b._handle_drive_intent(intent)
    assert store.get(key).suspended_until == 0.0     # byte-identical when off
