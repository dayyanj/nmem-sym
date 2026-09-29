"""Phase 2.6 — SymbolBridge.reflection_step_propositions: compose the step-carrying rungs (Guard 2.4a →
thrash gate 2.4b → Modulate) into one compact block for the AUTONOMOUS pursuit path. Mock-graph house style;
the three underlying rung methods are patched so this exercises the PRECEDENCE + formatting + flag gate
without a live Postgres."""
from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from nmem_sym import config
from nmem_sym.bridge import SymbolBridge


def _bridge():
    graph = AsyncMock()
    graph.pool = AsyncMock()
    return SymbolBridge(graph, agent_id="m")


@pytest.mark.asyncio
async def test_off_by_default(monkeypatch):
    monkeypatch.setattr(config.settings, "reflection_autonomous_injection_enabled", False)
    b = _bridge()
    b.guard_for_decision = AsyncMock(return_value=[{"kind": "bias", "subject": "x", "observation": "o",
                                                    "strategy": "[verify] s"}])
    assert await b.reflection_step_propositions("some goal", action_ref="p") == ""


@pytest.mark.asyncio
async def test_guard_supersedes_and_modulate_excludes_it(monkeypatch):
    monkeypatch.setattr(config.settings, "reflection_autonomous_injection_enabled", True)
    b = _bridge()
    b.guard_for_decision = AsyncMock(return_value=[{"kind": "bias", "subject": "repeats a dead-end",
                                                    "observation": "I repeat dead-ends",
                                                    "strategy": "[try-alternative] pivot"}])
    b.thrash_gate_for_decision = AsyncMock(return_value=[])   # must NOT be consulted (guard fired)
    b.modulate_for_decision = AsyncMock(return_value=[])
    block = await b.reflection_step_propositions("retry the repo", action_ref="p")
    assert "pause & verify" in block and "[try-alternative] pivot" in block
    b.thrash_gate_for_decision.assert_not_awaited()          # guard precedence: thrash skipped
    # Modulate is called with the guarded hunch excluded (one voice)
    _, kwargs = b.modulate_for_decision.await_args
    assert ("bias", "repeats a dead-end") in kwargs["exclude"]


@pytest.mark.asyncio
async def test_thrash_gate_fires_when_guard_silent(monkeypatch):
    monkeypatch.setattr(config.settings, "reflection_autonomous_injection_enabled", True)
    b = _bridge()
    b.guard_for_decision = AsyncMock(return_value=[])        # 2.4a silent
    b.thrash_gate_for_decision = AsyncMock(return_value=[{"trigger": "scoped", "kind": "bias",
                                                          "subject": "loops", "strategy": "[try-alternative] x"}])
    b.modulate_for_decision = AsyncMock(return_value=[])
    block = await b.reflection_step_propositions("the thing I keep circling", action_ref="p")
    assert "going in circles" in block and "[try-alternative] x" in block
    _, kwargs = b.modulate_for_decision.await_args
    assert ("bias", "loops") in kwargs["exclude"]            # thrash's hunch excluded from Modulate


@pytest.mark.asyncio
async def test_modulate_only(monkeypatch):
    monkeypatch.setattr(config.settings, "reflection_autonomous_injection_enabled", True)
    b = _bridge()
    b.guard_for_decision = AsyncMock(return_value=[])
    b.thrash_gate_for_decision = AsyncMock(return_value=[])
    b.modulate_for_decision = AsyncMock(return_value=[{"observation": "I under-plan",
                                                       "strategy": "[decompose] break it down"}])
    block = await b.reflection_step_propositions("a fresh task", action_ref="p")
    assert block.startswith("Your own patterns")
    assert "when I under-plan: [decompose] break it down" in block
    assert "pause" not in block                              # no gate fired → advisory step only


@pytest.mark.asyncio
async def test_nothing_fires_returns_empty(monkeypatch):
    monkeypatch.setattr(config.settings, "reflection_autonomous_injection_enabled", True)
    b = _bridge()
    b.guard_for_decision = AsyncMock(return_value=[])
    b.thrash_gate_for_decision = AsyncMock(return_value=[])
    b.modulate_for_decision = AsyncMock(return_value=[])
    assert await b.reflection_step_propositions("ctx", action_ref="p") == ""


@pytest.mark.asyncio
async def test_empty_context_short_circuits(monkeypatch):
    monkeypatch.setattr(config.settings, "reflection_autonomous_injection_enabled", True)
    b = _bridge()
    b.guard_for_decision = AsyncMock(return_value=[{"kind": "bias", "subject": "x", "strategy": "s"}])
    assert await b.reflection_step_propositions("   ", action_ref="p") == ""
    b.guard_for_decision.assert_not_awaited()
