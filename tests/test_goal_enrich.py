"""DRIVES_GOAL_LLM_ENRICH — enrich a drive intent's goal objective via the LLM."""
import json

import pytest
from unittest.mock import AsyncMock, MagicMock

import nmem_sym.goals as goals
from nmem_sym import config as sym_config
from nmem_sym.bridge import SymbolBridge
from nmem_sym.drives import Intent

from tests.test_bridge import make_mock_graph


def _intent():
    return Intent(
        drive_name="novelty", action="explore", pressure=1.2,
        context={"reason": "unexplored area",
                 "target": {"key": "novelty:node:1",
                            "description": "[Spwig] and [research Spwig] similar but unconnected"}},
    )


# ── create_goal_from_intent objective override ───────────────────

@pytest.mark.asyncio
async def test_objective_override_is_used(monkeypatch):
    cg = AsyncMock(return_value=7)
    monkeypatch.setattr(goals, "create_goal", cg)
    await goals.create_goal_from_intent(MagicMock(), MagicMock(), _intent(),
                                        objective="What components does Spwig offer?")
    assert cg.await_args.kwargs["objective"] == "What components does Spwig offer?"
    assert cg.await_args.kwargs["source_type"] == "drive_intent"   # unchanged


@pytest.mark.asyncio
async def test_template_used_when_no_override(monkeypatch):
    cg = AsyncMock(return_value=7)
    monkeypatch.setattr(goals, "create_goal", cg)
    await goals.create_goal_from_intent(MagicMock(), MagicMock(), _intent())
    assert cg.await_args.kwargs["objective"].startswith("Satisfy novelty drive:")


# ── _enrich_goal_objective ───────────────────────────────────────

class _Resp:
    def __init__(self, content): self._c = content
    def raise_for_status(self): pass
    def json(self): return {"choices": [{"message": {"content": self._c}}]}


class _Client:
    last_payload = None
    def __init__(self, content): self._c = content
    async def __aenter__(self): return self
    async def __aexit__(self, *a): return False
    async def post(self, url, json=None, timeout=None):
        _Client.last_payload = json
        return _Resp(self._c)


def _bridge():
    b = SymbolBridge(make_mock_graph())
    b._graph.vllm_backends = ["http://fake:8000/v1"]
    b._graph.vllm_model = "m"
    return b


@pytest.mark.asyncio
async def test_enrich_returns_none_without_backend(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "vllm_backends", [], raising=False)
    b = SymbolBridge(make_mock_graph())
    b._graph.vllm_backends = []
    assert await b._enrich_goal_objective(_intent()) is None


@pytest.mark.asyncio
async def test_enrich_parses_objective_and_grounds_prompt(monkeypatch):
    content = json.dumps({"objective": "What product categories does Spwig's marketplace offer?"})
    monkeypatch.setattr("httpx.AsyncClient", lambda *a, **k: _Client(content))
    b = _bridge()

    async def _findings():
        return "Spwig is an AGPL e-commerce platform."
    b.set_goal_enrichment_context(objectives="learn your world",
                                  world_entities="Spwig, CocosBotanica",
                                  findings_provider=_findings)

    out = await b._enrich_goal_objective(_intent())
    assert out == "What product categories does Spwig's marketplace offer?"
    # richer grounding actually reached the prompt
    user_msg = _Client.last_payload["messages"][-1]["content"]
    assert "Spwig, CocosBotanica" in user_msg
    assert "AGPL e-commerce" in user_msg
    assert "similar but unconnected" in user_msg   # the concern (trigger)


@pytest.mark.asyncio
async def test_enrich_fallback_on_bad_reply(monkeypatch):
    monkeypatch.setattr("httpx.AsyncClient", lambda *a, **k: _Client("not json at all"))
    b = _bridge()
    assert await b._enrich_goal_objective(_intent()) is None   # → caller uses template
