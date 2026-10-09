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


@pytest.mark.asyncio
async def test_operating_rule_elevates_nonnegative_guard_step(monkeypatch):
    # 2.7: with the operating-rule tier on, a well-established step that is NOT net-negative is ELEVATED to a
    # prominent goal-scoped RULE (with the reasoned-deviation escape) — not buried as propositional advice.
    monkeypatch.setattr(config.settings, "reflection_autonomous_injection_enabled", True)
    monkeypatch.setattr(config.settings, "reflection_operating_rule_enabled", True)
    b = _bridge()
    b.consolidated_steps_for_decision = AsyncMock(return_value=[])
    b.guard_for_decision = AsyncMock(return_value=[{"kind": "calibration", "subject": "repetitive thrashing",
                                                    "observation": "I thrash", "strategy": "use project_grep locally",
                                                    "efficacy_trials": 3, "efficacy_score": 0}])  # not net-negative
    b.thrash_gate_for_decision = AsyncMock(return_value=[])
    b.modulate_for_decision = AsyncMock(return_value=[])
    block = await b.reflection_step_propositions("explore the repo", action_ref="p")
    assert "Operating rules for this task" in block
    assert "use project_grep locally" in block
    assert "unless you can say why" in block                 # the agency-preserving escape
    assert "pause & verify" not in block                     # NOT the propositional framing


@pytest.mark.asyncio
async def test_operating_rule_does_not_elevate_net_negative_step(monkeypatch):
    # 2.7 guardrail: a step PROVEN net-negative (>= min_trials AND score<0) must NOT be mandated — it stays the
    # propositional pause-&-verify gate, never an operating rule.
    monkeypatch.setattr(config.settings, "reflection_autonomous_injection_enabled", True)
    monkeypatch.setattr(config.settings, "reflection_operating_rule_enabled", True)
    monkeypatch.setattr(config.settings, "reflection_consolidate_min_trials", 5)
    b = _bridge()
    b.consolidated_steps_for_decision = AsyncMock(return_value=[])
    b.guard_for_decision = AsyncMock(return_value=[{"kind": "calibration", "subject": "auth-driven dead-ends",
                                                    "observation": "I wall on auth", "strategy": "switch tool",
                                                    "efficacy_trials": 5, "efficacy_score": -4}])  # net-negative
    b.thrash_gate_for_decision = AsyncMock(return_value=[])
    b.modulate_for_decision = AsyncMock(return_value=[])
    block = await b.reflection_step_propositions("fetch from github", action_ref="p")
    assert "Operating rules for this task" not in block
    assert "pause & verify" in block                         # stays the propositional gate


@pytest.mark.asyncio
async def test_operating_rule_off_keeps_propositional(monkeypatch):
    # flag OFF → byte-identical to the propositional tier (no operating-rule block).
    monkeypatch.setattr(config.settings, "reflection_autonomous_injection_enabled", True)
    monkeypatch.setattr(config.settings, "reflection_operating_rule_enabled", False)
    b = _bridge()
    b.consolidated_steps_for_decision = AsyncMock(return_value=[])
    b.guard_for_decision = AsyncMock(return_value=[{"kind": "calibration", "subject": "repetitive thrashing",
                                                    "observation": "I thrash", "strategy": "use project_grep locally",
                                                    "efficacy_trials": 3, "efficacy_score": 0}])
    b.thrash_gate_for_decision = AsyncMock(return_value=[])
    b.modulate_for_decision = AsyncMock(return_value=[])
    block = await b.reflection_step_propositions("explore the repo", action_ref="p")
    assert "Operating rules for this task" not in block
    assert "pause & verify" in block and "use project_grep locally" in block


# ── Phase 2.8 Slice B: the pre-outcome adherence probe (guard paths) ───────────
@pytest.mark.asyncio
async def test_adherence_probe_off_by_default(monkeypatch):
    monkeypatch.setattr(config.settings, "reflection_adherence_probe_enabled", False)
    b = _bridge()
    # gated OFF → returns "" before any backend/LLM touch (even with real-looking inputs)
    assert await b.reflection_adherence_probe("do the task", "- a step") == ""


@pytest.mark.asyncio
async def test_adherence_probe_empty_inputs_short_circuit(monkeypatch):
    monkeypatch.setattr(config.settings, "reflection_adherence_probe_enabled", True)
    b = _bridge()
    assert await b.reflection_adherence_probe("", "- a step") == ""       # no objective
    assert await b.reflection_adherence_probe("obj", "   ") == ""          # no steps


@pytest.mark.asyncio
async def test_adherence_probe_no_backends_is_fail_open(monkeypatch):
    monkeypatch.setattr(config.settings, "reflection_adherence_probe_enabled", True)
    monkeypatch.setattr(config.settings, "vllm_backends", [])
    b = _bridge()
    b._graph.vllm_backends = []                                           # no backend wired → no LLM, "" not crash
    assert await b.reflection_adherence_probe("obj", "- a step") == ""


def test_efficacy_prompt_carries_axb_crosscheck():
    # The A×B guard must live in the judge prompt: the objective trace arbitrates the stated intent, and a
    # contradicted self-report is never 'helped' (defeats self-grading bias + semantic drift).
    from nmem_sym import reflection as _refl
    p = _refl._EFFICACY_SYSTEM
    assert "[said:" in p and "[did:" in p
    assert "trace" in p and "NEVER 'helped'" in p
