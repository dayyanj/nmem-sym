"""DREAMSTATE_BRIDGE_HOLES — bridge structural holes into edges (LLM judge + heuristic fallback)."""
import json

import pytest
from unittest.mock import AsyncMock, MagicMock

from nmem_sym.dreamstate import DreamstateScheduler


def _sched():
    return DreamstateScheduler(AsyncMock(), MagicMock(),
                               vllm_backends=["http://fake/v1"], vllm_model="m")


def _hole(sim, a="A", b="B", ida=1, idb=2):
    return {"id_a": ida, "label_a": a, "type_a": "concept",
            "id_b": idb, "label_b": b, "type_b": "concept", "similarity": sim}


class _Resp:
    def __init__(self, content): self._c = content
    def raise_for_status(self): pass
    def json(self): return {"choices": [{"message": {"content": self._c}}]}


class _Client:
    def __init__(self, content): self._c = content
    async def post(self, url, json=None, timeout=None): return _Resp(self._c)


@pytest.mark.asyncio
async def test_heuristic_bridges_high_similarity_without_llm(monkeypatch):
    up = AsyncMock(return_value=1)
    monkeypatch.setattr("nmem_sym.graph.upsert_edge", up)
    n = await _sched()._bridge_holes([_hole(0.90, ida=1, idb=2),
                                      _hole(0.60, ida=3, idb=4)], client=None, backend=None)
    assert n == 1                                   # only the 0.90 pair (>= 0.85 default)
    assert up.await_count == 1
    assert up.await_args.kwargs["edge_type"] == "related_to"
    assert up.await_args.kwargs["metadata"]["judge"] == "heuristic"


@pytest.mark.asyncio
async def test_llm_affirmation_creates_judged_edge(monkeypatch):
    up = AsyncMock(return_value=1)
    monkeypatch.setattr("nmem_sym.graph.upsert_edge", up)
    client = _Client(json.dumps({"related": True, "edge_type": "is_a", "confidence": 0.8}))
    n = await _sched()._bridge_holes([_hole(0.62)], client=client, backend="http://fake/v1")
    assert n == 1
    assert up.await_args.kwargs["edge_type"] == "is_a"
    assert up.await_args.kwargs["confidence"] == 0.8
    assert up.await_args.kwargs["metadata"]["judge"] == "llm"


@pytest.mark.asyncio
async def test_llm_decline_blocks_edge_even_when_similar(monkeypatch):
    up = AsyncMock(return_value=1)
    monkeypatch.setattr("nmem_sym.graph.upsert_edge", up)
    client = _Client(json.dumps({"related": False, "edge_type": "", "confidence": 0.0}))
    # sim 0.95 would pass the heuristic, but an explicit LLM 'no' is authoritative.
    n = await _sched()._bridge_holes([_hole(0.95)], client=client, backend="http://fake/v1")
    assert n == 0 and up.await_count == 0


@pytest.mark.asyncio
async def test_malformed_llm_reply_falls_back_to_heuristic(monkeypatch):
    up = AsyncMock(return_value=1)
    monkeypatch.setattr("nmem_sym.graph.upsert_edge", up)
    client = _Client("not json at all")
    n = await _sched()._bridge_holes([_hole(0.90)], client=client, backend="http://fake/v1")
    assert n == 1                                    # judge → None → heuristic bridges 0.90
    assert up.await_args.kwargs["edge_type"] == "related_to"
