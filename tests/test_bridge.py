"""
Tests for SymbolBridge — the nmem ↔ nmem-sym adapter.

Uses MockMemory (no real nmem) and AsyncMock'd SymbolGraph.
"""
import asyncio
import pytest
from dataclasses import dataclass
from unittest.mock import AsyncMock, MagicMock, patch

from nmem_sym.bridge import SymbolBridge, BridgeConfig, BridgeStats
from nmem_sym.dreamstate import DreamstateStats


# ── MockMemory ──────────────────────────────────────────────

class MockMemory:
    """Minimal mock satisfying SymbolBridge.connect() duck-typing."""

    def __init__(self):
        self._handlers: dict[str, list] = {}
        self._full_cycle_steps: list = []
        self._nightly_steps: list = []
        self.consolidation = self._Consolidation(self)
        self.cognitive = self._Cognitive()

    def on(self, event: str):
        def decorator(fn):
            self._handlers.setdefault(event, []).append(fn)
            return fn
        return decorator

    async def emit(self, event: str, data: dict):
        for handler in self._handlers.get(event, []):
            await handler(data)

    class _Consolidation:
        def __init__(self, parent):
            self._parent = parent

        def register_full_cycle_step(self, name, fn):
            self._parent._full_cycle_steps.append((name, fn))

        def register_nightly_step(self, name, fn):
            self._parent._nightly_steps.append((name, fn))

    class _Cognitive:
        def __init__(self):
            self.signals = []

        async def emit_curiosity(self, **kwargs):
            self.signals.append(kwargs)
            return MagicMock(id=len(self.signals))


def make_mock_graph():
    """Create an AsyncMock'd SymbolGraph with sensible defaults."""
    graph = AsyncMock()
    graph.extract = AsyncMock()
    graph.cluster = AsyncMock()
    graph.activate = AsyncMock(return_value=MagicMock(
        activated_nodes=[], total_nodes=0, elapsed_ms=1.0,
    ))
    graph.format_context = MagicMock(return_value="")
    graph.dreamstate_once = AsyncMock(return_value=DreamstateStats())
    graph.pool = AsyncMock()
    graph.pool.fetch = AsyncMock(return_value=[])
    return graph


# ── Tests ───────────────────────────────────────────────────

class TestBridgeConnect:
    def test_connect_registers_handlers(self):
        graph = make_mock_graph()
        mem = MockMemory()
        bridge = SymbolBridge(graph)
        bridge.connect(mem)

        assert bridge._connected
        assert "ltm.saved" in mem._handlers
        assert len(mem._full_cycle_steps) == 1
        assert len(mem._nightly_steps) == 1
        assert bridge.stats.errors == 0

    def test_connect_rejects_bad_object(self):
        graph = make_mock_graph()
        with pytest.raises(TypeError, match="must have an .on"):
            SymbolBridge(graph).connect({})

        with pytest.raises(TypeError, match="must have a .consolidation"):
            obj = MagicMock(spec=[])
            obj.on = MagicMock()
            del obj.consolidation
            SymbolBridge(graph).connect(obj)

    def test_config_flags_disable_handlers(self):
        graph = make_mock_graph()
        mem = MockMemory()
        config = BridgeConfig(
            extract_on_ltm_saved=False,
            cluster_on_full_cycle=False,
            dreamstate_on_nightly=False,
        )
        bridge = SymbolBridge(graph, config=config)
        bridge.connect(mem)

        assert "ltm.saved" not in mem._handlers
        assert len(mem._full_cycle_steps) == 0
        assert len(mem._nightly_steps) == 0


class TestBridgeExtraction:
    @pytest.mark.asyncio
    async def test_ltm_saved_triggers_extraction(self):
        graph = make_mock_graph()
        mem = MockMemory()
        bridge = SymbolBridge(graph)
        bridge.connect(mem)

        await mem.emit("ltm.saved", {"id": 42, "agent_id": "triage", "key": "test", "category": "fact", "version": 1})
        graph.extract.assert_awaited_once_with(entry_ids=[42])
        assert bridge.stats.extractions_triggered == 1
        assert bridge.stats.extractions_completed == 1

    @pytest.mark.asyncio
    async def test_extraction_failure_isolated(self):
        graph = make_mock_graph()
        graph.extract = AsyncMock(side_effect=RuntimeError("DB down"))
        mem = MockMemory()
        bridge = SymbolBridge(graph)
        bridge.connect(mem)

        # Should NOT raise
        await mem.emit("ltm.saved", {"id": 99, "agent_id": "x", "key": "y", "category": "z", "version": 1})
        assert bridge.stats.errors == 1
        assert bridge.stats.extractions_triggered == 1
        assert bridge.stats.extractions_completed == 0


class TestBridgeConsolidation:
    @pytest.mark.asyncio
    async def test_full_cycle_runs_clustering(self):
        graph = make_mock_graph()
        mem = MockMemory()
        bridge = SymbolBridge(graph)
        bridge.connect(mem)

        # Invoke the registered hook
        name, fn = mem._full_cycle_steps[0]
        assert name == "symbol_clustering"
        await fn()
        graph.cluster.assert_awaited_once()
        assert bridge.stats.clusters_run == 1

    @pytest.mark.asyncio
    async def test_clustering_failure_isolated(self):
        graph = make_mock_graph()
        graph.cluster = AsyncMock(side_effect=RuntimeError("fail"))
        mem = MockMemory()
        bridge = SymbolBridge(graph)
        bridge.connect(mem)

        name, fn = mem._full_cycle_steps[0]
        await fn()  # Should NOT raise
        assert bridge.stats.errors == 1

    @pytest.mark.asyncio
    async def test_nightly_runs_dreamstate(self):
        graph = make_mock_graph()
        mem = MockMemory()
        bridge = SymbolBridge(graph)
        bridge.connect(mem)

        name, fn = mem._nightly_steps[0]
        assert name == "symbol_dreamstate"
        await fn()
        graph.dreamstate_once.assert_awaited_once()
        assert bridge.stats.dreamstate_runs == 1

    @pytest.mark.asyncio
    async def test_dreamstate_failure_isolated(self):
        graph = make_mock_graph()
        graph.dreamstate_once = AsyncMock(side_effect=RuntimeError("fail"))
        mem = MockMemory()
        bridge = SymbolBridge(graph)
        bridge.connect(mem)

        name, fn = mem._nightly_steps[0]
        await fn()  # Should NOT raise
        assert bridge.stats.errors == 1


class TestBridgeCuriosity:
    @pytest.mark.asyncio
    async def test_nightly_emits_curiosity(self):
        graph = make_mock_graph()
        # Dreamstate returns stats with hypotheses
        graph.dreamstate_once = AsyncMock(return_value=DreamstateStats(hypotheses_stored=2))
        # Pool returns mock hypotheses
        graph.pool.fetch = AsyncMock(return_value=[
            {"id": 1, "description": "A may relate to B", "novelty_score": 0.7, "plausibility": 0.6, "confidence": 0.42},
            {"id": 2, "description": "C may relate to D", "novelty_score": 0.5, "plausibility": 0.4, "confidence": 0.20},
        ])

        mem = MockMemory()
        bridge = SymbolBridge(graph, BridgeConfig(curiosity_min_confidence=0.3))
        bridge.connect(mem)

        name, fn = mem._nightly_steps[0]
        await fn()

        # Only hypothesis #1 should emit (confidence 0.42 > 0.3)
        # Hypothesis #2 should be skipped (confidence 0.20 < 0.3)
        assert len(mem.cognitive.signals) == 1
        assert mem.cognitive.signals[0]["source_agent"] == "nmem-sym"
        assert mem.cognitive.signals[0]["trigger_type"] == "graph_hypothesis"
        assert bridge.stats.curiosity_signals_emitted == 1


class TestBridgeSearch:
    @pytest.mark.asyncio
    async def test_search_augmentation(self):
        graph = make_mock_graph()
        graph.activate = AsyncMock(return_value=MagicMock(
            activated_nodes=[MagicMock()], total_nodes=3,
        ))
        graph.format_context = MagicMock(return_value="[Symbols]\n- Concept A")

        bridge = SymbolBridge(graph)
        result = await bridge.augment_search("test query")
        assert result == "[Symbols]\n- Concept A"
        assert bridge.stats.search_augmentations == 1

    @pytest.mark.asyncio
    async def test_search_returns_empty_on_failure(self):
        graph = make_mock_graph()
        graph.activate = AsyncMock(side_effect=RuntimeError("fail"))

        bridge = SymbolBridge(graph)
        result = await bridge.augment_search("test query")
        assert result == ""

    @pytest.mark.asyncio
    async def test_search_disabled_by_config(self):
        graph = make_mock_graph()
        bridge = SymbolBridge(graph, BridgeConfig(search_augmentation=False))
        result = await bridge.augment_search("test query")
        assert result == ""
        graph.activate.assert_not_awaited()


class TestBridgeStats:
    @pytest.mark.asyncio
    async def test_stats_tracking(self):
        graph = make_mock_graph()
        graph.dreamstate_once = AsyncMock(return_value=DreamstateStats())
        graph.pool.fetch = AsyncMock(return_value=[])

        mem = MockMemory()
        bridge = SymbolBridge(graph)
        bridge.connect(mem)

        # Trigger extraction
        await mem.emit("ltm.saved", {"id": 1, "agent_id": "a", "key": "k", "category": "c", "version": 1})
        # Trigger clustering
        _, full_fn = mem._full_cycle_steps[0]
        await full_fn()
        # Trigger dreamstate
        _, night_fn = mem._nightly_steps[0]
        await night_fn()
        # Search augmentation
        await bridge.augment_search("test")

        s = bridge.stats
        assert s.extractions_triggered == 1
        assert s.extractions_completed == 1
        assert s.clusters_run == 1
        assert s.dreamstate_runs == 1
        assert s.errors == 0
