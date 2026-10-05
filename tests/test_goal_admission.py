"""
T128 admission gate: reason about whether a new drive-intent goal is warranted BEFORE minting.
Tests the DECISION WIRING in _maybe_create_goal_from_intent (mint / reinforce / suppress / defer)
and _admit_goal's safety properties (no-backend, hallucinated-id fallback, fail-open).
"""
import pytest
from unittest.mock import AsyncMock, MagicMock

import nmem_sym.goals as goals
from nmem_sym import config as sym_config
from nmem_sym.bridge import SymbolBridge
from nmem_sym.drives import Intent

from tests.test_bridge import make_mock_graph
from tests.test_goal_lineage import _topic_intent, _mock_embedder


def _gate_bridge(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "drives_create_goals", True)
    monkeypatch.setattr(sym_config.settings, "goals_enabled", True)
    monkeypatch.setattr(sym_config.settings, "drives_goal_llm_enrich", False)
    monkeypatch.setattr(sym_config.settings, "capability_giveup_enabled", False)
    monkeypatch.setattr(sym_config.settings, "goal_admission_gate", True)
    monkeypatch.setattr(sym_config.settings, "goal_lineage_enabled", False)  # isolate the gate
    b = SymbolBridge(make_mock_graph())
    b._graph._embedder = _mock_embedder([1.0, 0.0])
    b._graph.pool.fetchval = AsyncMock(return_value=None)   # no exact target_key dup
    b._graph.pool.fetch = AsyncMock(return_value=[])         # no semantic-reinforce candidates
    b._graph.pool.execute = AsyncMock()
    b.effective_owner = lambda: "agent_m"
    return b


# ── decision wiring ──────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_gate_mint_creates_with_gate_objective(monkeypatch):
    b = _gate_bridge(monkeypatch)
    cgfi = AsyncMock(return_value=1)
    monkeypatch.setattr(goals, "create_goal_from_intent", cgfi)
    b._admit_goal = AsyncMock(return_value={"decision": "mint", "objective": "measure TTFT once"})
    await b._maybe_create_goal_from_intent(_topic_intent())
    cgfi.assert_awaited_once()
    assert cgfi.await_args.kwargs["objective"] == "measure TTFT once"


@pytest.mark.asyncio
async def test_gate_reinforce_bumps_and_skips_create(monkeypatch):
    b = _gate_bridge(monkeypatch)
    cgfi = AsyncMock(return_value=1)
    monkeypatch.setattr(goals, "create_goal_from_intent", cgfi)
    b._admit_goal = AsyncMock(return_value={"decision": "reinforce", "reinforce_goal_id": 42})
    await b._maybe_create_goal_from_intent(_topic_intent())
    cgfi.assert_not_awaited()                       # no duplicate minted
    # the reinforce bump UPDATE fired against #42
    assert any("GREATEST(priority" in str(c.args[0]) and 42 in c.args
               for c in b._graph.pool.execute.await_args_list)


@pytest.mark.asyncio
async def test_gate_suppress_skips_create(monkeypatch):
    b = _gate_bridge(monkeypatch)
    cgfi = AsyncMock(return_value=1)
    monkeypatch.setattr(goals, "create_goal_from_intent", cgfi)
    b._admit_goal = AsyncMock(return_value={"decision": "suppress", "reason": "given up"})
    b._resolve_quest_root = AsyncMock(return_value=None)   # no root → pressure just persists
    await b._maybe_create_goal_from_intent(_topic_intent())
    cgfi.assert_not_awaited()


@pytest.mark.asyncio
async def test_gate_suppress_gives_pressure_a_home(monkeypatch):
    b = _gate_bridge(monkeypatch)
    monkeypatch.setattr(goals, "create_goal_from_intent", AsyncMock(return_value=1))
    b._admit_goal = AsyncMock(return_value={"decision": "suppress"})
    b._resolve_quest_root = AsyncMock(return_value=99)     # a root exists → reinforce it
    await b._maybe_create_goal_from_intent(_topic_intent())
    assert any("GREATEST(priority" in str(c.args[0]) and 99 in c.args
               for c in b._graph.pool.execute.await_args_list)


@pytest.mark.asyncio
async def test_gate_unknown_decision_folds_to_mint(monkeypatch):
    # 'defer' was removed; any unexpected decision must fold to MINT, never silently drop the need.
    b = _gate_bridge(monkeypatch)
    cgfi = AsyncMock(return_value=1)
    monkeypatch.setattr(goals, "create_goal_from_intent", cgfi)
    b._admit_goal = AsyncMock(return_value={"decision": "defer", "objective": None})
    await b._maybe_create_goal_from_intent(_topic_intent())
    cgfi.assert_awaited_once()


@pytest.mark.asyncio
async def test_gate_failopen_to_mint(monkeypatch):
    b = _gate_bridge(monkeypatch)
    cgfi = AsyncMock(return_value=1)
    monkeypatch.setattr(goals, "create_goal_from_intent", cgfi)
    b._admit_goal = AsyncMock(side_effect=RuntimeError("llm down"))
    await b._maybe_create_goal_from_intent(_topic_intent())
    cgfi.assert_awaited_once()                       # a gate error never blocks creation


@pytest.mark.asyncio
async def test_gate_off_does_not_call_gate(monkeypatch):
    b = _gate_bridge(monkeypatch)
    monkeypatch.setattr(sym_config.settings, "goal_admission_gate", False)
    cgfi = AsyncMock(return_value=1)
    monkeypatch.setattr(goals, "create_goal_from_intent", cgfi)
    b._admit_goal = AsyncMock()
    await b._maybe_create_goal_from_intent(_topic_intent())
    b._admit_goal.assert_not_awaited()               # byte-identical when off
    cgfi.assert_awaited_once()


@pytest.mark.asyncio
async def test_gate_skipped_for_non_topic_kind(monkeypatch):
    b = _gate_bridge(monkeypatch)
    cgfi = AsyncMock(return_value=1)
    monkeypatch.setattr(goals, "create_goal_from_intent", cgfi)
    b._admit_goal = AsyncMock()
    intent = Intent(drive_name="coherence", action="dreamstate", pressure=1.0,
                    context={"reason": "resolve", "target": {"key": "coherence:hypothesis:1",
                                                             "kind": "prediction", "activation": "h1"}})
    await b._maybe_create_goal_from_intent(intent)
    b._admit_goal.assert_not_awaited()               # identity-bound intents aren't gated


# ── _admit_goal safety ─────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_admit_no_backend_mints(monkeypatch):
    b = _gate_bridge(monkeypatch)
    b._graph.vllm_backends = []
    monkeypatch.setattr(sym_config.settings, "vllm_backends", [])
    r = await b._admit_goal(_topic_intent(), "measure my latency")
    assert r == {"decision": "mint", "objective": None}


class _NoopCM:
    async def __aenter__(self): return None
    async def __aexit__(self, *a): return False


def _stub_viz(monkeypatch):
    import nmem_sym.bridge as _b
    monkeypatch.setattr(_b, "viz_llm", lambda *a, **k: _NoopCM())
    monkeypatch.setattr(_b, "viz_record_usage", AsyncMock())


@pytest.mark.asyncio
async def test_admit_hallucinated_reinforce_id_falls_back_to_mint(monkeypatch):
    import httpx
    b = _gate_bridge(monkeypatch)
    b._graph.vllm_backends = ["http://x"]
    b._graph.vllm_model = "m"
    b._graph.pool.fetch = AsyncMock(return_value=[])   # → no quests in context → valid_ids empty
    _stub_viz(monkeypatch)
    _bogus = {"choices": [{"message": {"content":
        '{"decision":"reinforce","reinforce_goal_id":999,"reason":"x"}'}}], "usage": {}}

    class _Resp:
        def raise_for_status(self): pass
        def json(self): return _bogus

    class _Client:
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        async def post(self, *a, **k): return _Resp()

    monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **k: _Client())
    r = await b._admit_goal(_topic_intent(), "grep for AGENT_A")
    assert r["decision"] == "mint"      # bogus id (not among shown quests) → mint, never a bad bump
    assert r["reinforce_goal_id"] is None


@pytest.mark.asyncio
async def test_admit_coerces_non_string_objective(monkeypatch):
    import httpx
    b = _gate_bridge(monkeypatch)
    b._graph.vllm_backends = ["http://x"]
    b._graph.vllm_model = "m"
    b._graph.pool.fetch = AsyncMock(return_value=[])
    _stub_viz(monkeypatch)
    _bad = {"choices": [{"message": {"content":
        '{"decision":"mint","objective":123}'}}], "usage": {}}   # non-string objective

    class _Resp:
        def raise_for_status(self): pass
        def json(self): return _bad

    class _Client:
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        async def post(self, *a, **k): return _Resp()

    monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **k: _Client())
    r = await b._admit_goal(_topic_intent(), "measure latency")
    assert r["decision"] == "mint"
    assert r["objective"] is None       # coerced (won't crash create; falls back to template)


@pytest.mark.asyncio
async def test_admit_failopen_on_llm_error(monkeypatch):
    import httpx
    b = _gate_bridge(monkeypatch)
    b._graph.vllm_backends = ["http://x"]
    b._graph.vllm_model = "m"
    b._graph.pool.fetch = AsyncMock(return_value=[])
    _stub_viz(monkeypatch)

    class _Client:
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        async def post(self, *a, **k): raise RuntimeError("timeout")

    monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **k: _Client())
    r = await b._admit_goal(_topic_intent(), "grep for AGENT_A")
    assert r == {"decision": "mint", "objective": None}
