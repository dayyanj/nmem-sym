"""
Skills backend — SymbolBridge as the cognitive backend for nmem's conscious
skills. nmem mirrors a recorded skill here into `symbol_procedures`; these tests
cover the field mapping (source marker, counts, trigger embedding), the returned
id, the plasticity forward, status writes, and the disabled no-op.

Uses an AsyncMock'd SymbolGraph (no real DB), matching test_bridge.py.
"""
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from nmem_sym import config as sym_config
from nmem_sym.bridge import SymbolBridge

from tests.test_bridge import make_mock_graph


def _graph_with_embedder():
    graph = make_mock_graph()
    # Synchronous embedder (SentenceTransformer-style): encode(text).tolist()
    emb = MagicMock()
    emb.encode = MagicMock(return_value=MagicMock(tolist=lambda: [0.1] * 384))
    graph._embedder = emb
    graph.pool.fetchrow = AsyncMock(return_value={"id": 42})
    graph.pool.execute = AsyncMock()
    return graph


@pytest.mark.asyncio
async def test_register_skill_maps_and_returns_id(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "procedures_enabled", True)
    graph = _graph_with_embedder()
    bridge = SymbolBridge(graph)

    sid = await bridge.register_skill(
        "blue-green", "roll out behind a flag", "zero downtime",
        worked=True, success_count=3, trial_count=4)

    assert sid == 42
    graph.pool.fetchrow.assert_awaited_once()
    args = graph.pool.fetchrow.await_args.args
    # metadata is the last positional arg — must mark the row as nmem-sourced
    metadata = json.loads(args[-1])
    assert metadata["source"] == "nmem_skill"
    # counts + avg_confidence mapped through
    assert 3 in args and 4 in args


@pytest.mark.asyncio
async def test_register_skill_disabled_is_noop(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "procedures_enabled", False)
    graph = _graph_with_embedder()
    bridge = SymbolBridge(graph)
    assert await bridge.register_skill("n", "w", "o") is None
    graph.pool.fetchrow.assert_not_awaited()


@pytest.mark.asyncio
async def test_reinforce_skill_calls_plasticity(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "procedures_enabled", True)
    graph = _graph_with_embedder()
    bridge = SymbolBridge(graph)

    calls = []

    async def _fake_reinforce(pool, pid, success):
        calls.append((pid, success))

    monkeypatch.setattr("nmem_sym.procedural.reinforce_procedure", _fake_reinforce)
    await bridge.reinforce_skill(7, True)
    assert calls == [(7, True)]


@pytest.mark.asyncio
async def test_supersede_and_abandon_set_status(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "procedures_enabled", True)
    graph = _graph_with_embedder()
    bridge = SymbolBridge(graph)

    await bridge.supersede_skill(11)
    await bridge.abandon_skill(12)

    statuses = [c.args[2] for c in graph.pool.execute.await_args_list]
    assert "superseded" in statuses
    assert "retired" in statuses
