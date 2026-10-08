"""
Tests for SymbolBridge — the nmem ↔ nmem-sym adapter.

Uses MockMemory (no real nmem) and AsyncMock'd SymbolGraph.
"""
import asyncio
import pytest
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from nmem_sym import config as sym_config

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
        self.cognitive_backend = None       # set by register_cognitive_backend
        self.obligation_events: list = []    # reverse-channel calls

    def register_cognitive_backend(self, backend):
        self.cognitive_backend = backend

    async def record_obligation_event(self, kind, sym_obligation_id, data=None):
        self.obligation_events.append((kind, sym_obligation_id, data))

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
            self.pending = []    # SimpleNamespace signals for list_pending_curiosity
            self.resolved = []   # ids passed to resolve_curiosity

        async def emit_curiosity(self, **kwargs):
            self.signals.append(kwargs)
            return MagicMock(id=len(self.signals))

        async def list_pending_curiosity(self, *, min_composite=0.0, limit=20):
            return [s for s in self.pending
                    if s.composite_score >= min_composite][:limit]

        async def resolve_curiosity(self, signal_id, *, outcome="addressed",
                                    resolved_by="nmem"):
            self.resolved.append(signal_id)
            return True


class FakePool:
    """In-memory asyncpg stand-in for symbol_concerns + hypothesis validation."""

    def __init__(self):
        self.rows: dict = {}          # key -> row dict
        self.hypo_status: dict = {}   # hypothesis_id -> status

    async def execute(self, sql, *args):
        s = sql.strip().lower()
        if s.startswith("create"):
            return
        if s.startswith("insert into symbol_concerns"):
            # T055: owner-scoped composite identity — row keyed by (owner_agent, key),
            # owner is the last bound arg.
            owner = args[11]
            self.rows[(owner, args[0])] = {
                "key": args[0], "drive": args[1], "target_kind": args[2],
                "target_ref": args[3], "description": args[4], "pressure": args[5],
                "times_reinforced": args[6], "times_acted": args[7],
                "created_at": args[8], "last_reinforced": args[9],
                "activation_hint": args[10], "owner_agent": owner,
                "pressure_saved_at": args[12],   # T040: flush-moment snapshot
            }
            return
        if s.startswith("delete from symbol_concerns"):
            # T055: DELETE … WHERE owner_agent = $1 AND key = ANY($2)
            owner, keys = args[0], (args[1] or [])
            for k in keys:
                self.rows.pop((owner, k), None)
            return

    async def fetch(self, sql, *args):
        if "from symbol_concerns" in sql.lower():
            # T055: SELECT … WHERE owner_agent = $1 — filter to the requested owner.
            owner = args[0] if args else None
            return [dict(r) for r in self.rows.values()
                    if owner is None or r.get("owner_agent") == owner]
        return []

    async def fetchrow(self, sql, *args):
        if "symbol_hypotheses" in sql.lower():
            st = self.hypo_status.get(args[0])
            return {"status": st} if st is not None else None
        return None

    async def fetchval(self, sql, *args):
        return 0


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
    graph.pool.fetchval = AsyncMock(return_value=None)   # default: no dedup dup, no scalar hit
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

        # ltm.saved is still flag-gated AT REGISTRATION (unchanged).
        assert "ltm.saved" not in mem._handlers
        # B-ii: the graph-global consolidation hooks are now registered UNCONDITIONALLY (so a keeper
        # election/failover can start them LIVE), but with the flags off + is_keeper=None the hook
        # body early-returns → NO work. Byte-identical BEHAVIOR to the old "not registered" path.
        assert len(mem._full_cycle_steps) == 1
        assert len(mem._nightly_steps) == 1
        import asyncio
        asyncio.run(bridge._handle_full_cycle())
        asyncio.run(bridge._handle_nightly())
        graph.cluster.assert_not_awaited()
        graph.dreamstate_once.assert_not_awaited()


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
        # Attributed to THE AGENT (its recall identity, 'default' in tests), not to a generic
        # "nmem-sym" — nmem-sym is this agent's inference layer, not a second correspondent.
        # See api.memory_agent_id / tests/test_memory_attribution.py.
        assert mem.cognitive.signals[0]["source_agent"] == sym_config.settings.recall_agent_id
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


class TestCuriosityConcernSync:
    """Phase 2: nmem curiosity signals ↔ nmem-sym concerns."""

    @pytest.fixture(autouse=True)
    def _legacy_winner_take_all(self, monkeypatch):
        # These tests assert the winner-take-all mapping (one concern per signal on the
        # trigger_type drive). Multi-axis mirroring is now the DEFAULT, so pin it off here;
        # test_sync_multiaxis_mirrors_each_axis below re-enables it explicitly.
        monkeypatch.setattr(sym_config.settings, "curiosity_multiaxis_mirror", False)

    @pytest.mark.asyncio
    async def test_sync_mirrors_signal_then_action_writes_back(self, monkeypatch):
        monkeypatch.setattr(sym_config.settings, "drives_enabled", True)
        monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
        monkeypatch.setattr(sym_config.settings, "curiosity_concerns_enabled", True)
        monkeypatch.setattr(sym_config.settings, "curiosity_sync_interval", 0.0)

        graph = make_mock_graph()
        mem = MockMemory()
        mem.cognitive.pending = [SimpleNamespace(
            id=7, trigger_type="missing_information",
            summary="explore chemistry", composite_score=0.9,
        )]

        bridge = SymbolBridge(graph)
        bridge.connect(mem)
        assert bridge._drives is not None and bridge._drives.concerns is not None

        # Sync mirrors the pending signal into a novelty concern.
        await bridge._sync_curiosity_concerns()
        c = bridge._drives.concerns.top("novelty")
        assert c is not None
        assert c.target_ref == {"curiosity_signal_id": 7}
        assert c.pressure == pytest.approx(0.9)
        assert c.resolve_on_action is True

        # A tick fires novelty (0.9 ≥ 0.7), the action runs, the concern is
        # resolved outright, and the resolution is written back to nmem.
        intents = await bridge._drives.tick(0.0)
        assert intents and intents[0].drive_name == "novelty"
        # Targeted explore activates the signal's own text, not a random node.
        assert intents[0].context["target"]["activation"] == "explore chemistry"
        graph.activate.assert_awaited_with("explore chemistry")
        assert bridge._drives.concerns.count() == 0
        assert mem.cognitive.resolved == [7]

    @pytest.mark.asyncio
    async def test_sync_reconciles_removed_signals(self, monkeypatch):
        monkeypatch.setattr(sym_config.settings, "drives_enabled", True)
        monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
        monkeypatch.setattr(sym_config.settings, "curiosity_concerns_enabled", True)
        monkeypatch.setattr(sym_config.settings, "curiosity_sync_interval", 0.0)

        graph = make_mock_graph()
        mem = MockMemory()
        mem.cognitive.pending = [SimpleNamespace(
            id=1, trigger_type="unusual_pattern", summary="odd", composite_score=0.8)]

        bridge = SymbolBridge(graph)
        bridge.connect(mem)
        await bridge._sync_curiosity_concerns()
        assert bridge._drives.concerns.count() == 1

        # Signal gone from nmem's pending set → mirrored concern removed on sync.
        mem.cognitive.pending = []
        await bridge._sync_curiosity_concerns()
        assert bridge._drives.concerns.count() == 0

    @pytest.mark.asyncio
    async def test_sync_noop_when_disabled(self, monkeypatch):
        monkeypatch.setattr(sym_config.settings, "drives_enabled", True)
        monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
        monkeypatch.setattr(sym_config.settings, "curiosity_concerns_enabled", False)  # off

        graph = make_mock_graph()
        mem = MockMemory()
        mem.cognitive.pending = [SimpleNamespace(
            id=1, trigger_type="gap", summary="x", composite_score=0.9)]

        bridge = SymbolBridge(graph)
        bridge.connect(mem)
        await bridge._sync_curiosity_concerns()
        assert bridge._drives.concerns.count() == 0

    @pytest.mark.asyncio
    async def test_sync_multiaxis_mirrors_each_axis(self, monkeypatch):
        # DEFAULT behaviour: a novelty-dominant signal that ALSO carries uncertainty surfaces
        # BOTH — a novelty concern AND an uncertainty concern — instead of only novelty
        # (winner-take-all discarded the sub-dominant axis). This is the flat-uncertainty fix.
        monkeypatch.setattr(sym_config.settings, "drives_enabled", True)
        monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
        monkeypatch.setattr(sym_config.settings, "curiosity_concerns_enabled", True)
        monkeypatch.setattr(sym_config.settings, "curiosity_sync_interval", 0.0)
        monkeypatch.setattr(sym_config.settings, "curiosity_multiaxis_mirror", True)
        monkeypatch.setattr(sym_config.settings, "curiosity_axis_min_score", 0.15)
        monkeypatch.setattr(sym_config.settings, "curiosity_concern_scale", 1.0)

        graph = make_mock_graph()
        mem = MockMemory()
        mem.cognitive.pending = [SimpleNamespace(
            id=42, trigger_type="missing_information", summary="explore chemistry",
            composite_score=0.8, novelty_score=0.75, uncertainty_score=0.30,
            conflict_score=0.0)]                       # conflict below the floor → no coherence concern

        bridge = SymbolBridge(graph)
        bridge.connect(mem)
        await bridge._sync_curiosity_concerns()

        nov = bridge._drives.concerns.top("novelty")
        unc = bridge._drives.concerns.top("uncertainty")
        assert nov is not None and nov.pressure == pytest.approx(0.75)   # from novelty_score
        assert unc is not None and unc.pressure == pytest.approx(0.30)   # the previously-discarded axis
        assert bridge._drives.concerns.top("coherence") is None          # conflict 0.0 < 0.15 floor
        # distinct per-axis keys off the one signal
        assert nov.target_ref == {"curiosity_signal_id": 42, "axis": "novelty"}
        assert unc.target_ref == {"curiosity_signal_id": 42, "axis": "uncertainty"}

    @pytest.mark.asyncio
    async def test_sync_tags_uncertainty_outward_when_ask_enabled(self, monkeypatch):
        """Slice 3a: an uncertainty concern whose signal can't be resolved alone (high uncertainty)
        is tagged needs_outward when ask_human_enabled — so relief routes it to communicate (ask a
        person). Only the uncertainty axis carries the ASK (§8); novelty stays internal explore."""
        monkeypatch.setattr(sym_config.settings, "drives_enabled", True)
        monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
        monkeypatch.setattr(sym_config.settings, "curiosity_concerns_enabled", True)
        monkeypatch.setattr(sym_config.settings, "curiosity_sync_interval", 0.0)
        monkeypatch.setattr(sym_config.settings, "curiosity_multiaxis_mirror", True)
        monkeypatch.setattr(sym_config.settings, "ask_human_enabled", True)
        monkeypatch.setattr(sym_config.settings, "ask_uncertainty_threshold", 0.6)

        graph = make_mock_graph()
        mem = MockMemory()
        mem.cognitive.pending = [SimpleNamespace(
            id=9, trigger_type="missing_information", summary="how refunds clear",
            composite_score=0.8, novelty_score=0.7, uncertainty_score=0.8, conflict_score=0.0)]
        bridge = SymbolBridge(graph)
        bridge.connect(mem)
        await bridge._sync_curiosity_concerns()

        unc = bridge._drives.concerns.top("uncertainty")
        nov = bridge._drives.concerns.top("novelty")
        assert unc is not None and unc.needs_outward is True     # high uncertainty → ask outward
        assert nov is not None and nov.needs_outward is False    # novelty is never the ASK carrier

    @pytest.mark.asyncio
    async def test_sync_no_outward_below_threshold_or_flag_off(self, monkeypatch):
        """needs_outward is re-derived each sync: off (default) OR below the uncertainty gate → the
        concern stays internal explore (byte-identical when off)."""
        monkeypatch.setattr(sym_config.settings, "drives_enabled", True)
        monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
        monkeypatch.setattr(sym_config.settings, "curiosity_concerns_enabled", True)
        monkeypatch.setattr(sym_config.settings, "curiosity_sync_interval", 0.0)
        monkeypatch.setattr(sym_config.settings, "curiosity_multiaxis_mirror", True)

        graph = make_mock_graph()
        mem = MockMemory()
        mem.cognitive.pending = [SimpleNamespace(
            id=10, trigger_type="missing_information", summary="minor gap",
            composite_score=0.7, novelty_score=0.7, uncertainty_score=0.65, conflict_score=0.0)]
        bridge = SymbolBridge(graph)
        bridge.connect(mem)

        # Flag OFF (default): even high uncertainty stays internal.
        monkeypatch.setattr(sym_config.settings, "ask_human_enabled", False)
        monkeypatch.setattr(sym_config.settings, "ask_uncertainty_threshold", 0.6)
        await bridge._sync_curiosity_concerns()
        assert bridge._drives.concerns.top("uncertainty").needs_outward is False

        # Flag ON but uncertainty below the (raised) threshold → re-derived back to internal.
        monkeypatch.setattr(sym_config.settings, "ask_human_enabled", True)
        monkeypatch.setattr(sym_config.settings, "ask_uncertainty_threshold", 0.9)
        await bridge._sync_curiosity_concerns()
        assert bridge._drives.concerns.top("uncertainty").needs_outward is False


class TestConcernPersistence:
    """Phase 3 #3: persist native concerns, reload with validate-on-load."""

    @staticmethod
    def _enable(monkeypatch):
        monkeypatch.setattr(sym_config.settings, "drives_enabled", True)
        monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
        monkeypatch.setattr(sym_config.settings, "concern_persistence_enabled", True)
        monkeypatch.setattr(sym_config.settings, "concern_persist_interval", 0.0)

    @pytest.mark.asyncio
    async def test_persist_then_reload_round_trip(self, monkeypatch):
        self._enable(monkeypatch)
        pool = FakePool()
        pool.hypo_status[5] = "disputed"

        b1 = SymbolBridge(make_mock_graph())
        b1.connect(MockMemory())
        b1._graph.pool = pool
        b1._drives.on_event({"type": "hypothesis.disputed",
                             "data": {"hypothesis_id": 5, "description": "A causes B"}})
        assert b1._drives.concerns.count() == 1
        await b1._maybe_flush_concerns()
        assert len(pool.rows) == 1

        # "restart": a fresh bridge over the same DB rehydrates the concern.
        b2 = SymbolBridge(make_mock_graph())
        b2.connect(MockMemory())
        b2._graph.pool = pool
        assert b2._drives.concerns.count() == 0
        await b2._maybe_load_concerns()
        c = b2._drives.concerns.top("coherence")
        assert c is not None and c.target_ref == {"hypothesis_id": 5}

    @pytest.mark.asyncio
    async def test_validate_on_load_drops_resolved_hypothesis(self, monkeypatch):
        self._enable(monkeypatch)
        pool = FakePool()
        pool.hypo_status[5] = "disputed"

        b1 = SymbolBridge(make_mock_graph())
        b1.connect(MockMemory())
        b1._graph.pool = pool
        b1._drives.on_event({"type": "hypothesis.disputed",
                             "data": {"hypothesis_id": 5, "description": "A"}})
        await b1._maybe_flush_concerns()
        assert len(pool.rows) == 1

        # Hypothesis got grounded while down → stale concern dropped + pruned.
        pool.hypo_status[5] = "grounded"
        b2 = SymbolBridge(make_mock_graph())
        b2.connect(MockMemory())
        b2._graph.pool = pool
        await b2._maybe_load_concerns()
        assert b2._drives.concerns.count() == 0
        assert len(pool.rows) == 0

    @pytest.mark.asyncio
    async def test_failure_and_world_model_use_effective_owner(self, monkeypatch):
        """T035/T019: the raw outcome path writes AND reads failure memory + world-model
        transitions under effective_owner(). The old '' calls split failure memory (distilled
        lessons under the owner never reached the '' recall) and blended hive world models."""
        import nmem_sym.failures as failures_mod
        import nmem_sym.world_model as wm_mod
        cap: dict = {}

        async def fake_record_failure(pool, embedder, **kw):
            cap["failure_write"] = kw.get("agent_id")
            return True

        async def fake_find_analogous(pool, embedder, query, *, agent_id="", limit=5):
            cap["failure_read"] = agent_id
            return []

        async def fake_record_transition(pool, *, state, action, next_state, agent_id=""):
            cap["wm_write"] = agent_id
            return True

        async def fake_predict(pool, state, action, *, agent_id=""):
            cap["wm_read"] = agent_id
            return None

        monkeypatch.setattr(failures_mod, "record_failure", fake_record_failure)
        monkeypatch.setattr(failures_mod, "find_analogous_failures", fake_find_analogous)
        monkeypatch.setattr(wm_mod, "record_transition", fake_record_transition)
        monkeypatch.setattr(wm_mod, "predict_next_state", fake_predict)
        monkeypatch.setattr(sym_config.settings, "failure_memory_enabled", True)
        monkeypatch.setattr(sym_config.settings, "world_model_enabled", True)

        b = SymbolBridge(make_mock_graph())
        b.connect(MockMemory())
        b._agent_id = "owner-x"

        await b._record_failure_from_outcome(
            {"action_type": "search", "goal_id": 1, "actual_outcome": "boom"})
        await b._surface_analogous_failures("search failed")
        await b._record_transition_from_outcome(
            {"source": "idle", "action_type": "search"}, "failure")
        await b.predict_transition("idle", "search")

        assert cap == {"failure_write": "owner-x", "failure_read": "owner-x",
                       "wm_write": "owner-x", "wm_read": "owner-x"}

    @pytest.mark.asyncio
    async def test_flush_does_not_wipe_another_agents_concerns(self, monkeypatch):
        """T055: on a shared graph, agent B's flush must NOT prune agent A's concerns. The old
        unscoped prune (`SELECT/DELETE … WHERE key = ANY(...)`, no owner) meant every agent's
        flush deleted every other agent's rows (their keys weren't in this store's keep-set)."""
        self._enable(monkeypatch)
        pool = FakePool()
        pool.hypo_status[5] = "disputed"
        pool.hypo_status[7] = "disputed"

        # Agent A persists a concern.
        a = SymbolBridge(make_mock_graph())
        a.connect(MockMemory())
        a._graph.pool = pool
        a._agent_id = "agent-A"
        a._drives.on_event({"type": "hypothesis.disputed",
                            "data": {"hypothesis_id": 5, "description": "A owns this"}})
        await a._maybe_flush_concerns()
        assert len(pool.rows) == 1

        # Agent B — a DIFFERENT owner on the SAME pool — forms its own concern and flushes.
        b = SymbolBridge(make_mock_graph())
        b.connect(MockMemory())
        b._graph.pool = pool
        b._agent_id = "agent-B"
        b._drives.on_event({"type": "hypothesis.disputed",
                            "data": {"hypothesis_id": 7, "description": "B owns this"}})
        await b._maybe_flush_concerns()

        # Both rows coexist, each under its own owner — B's flush left A's concern intact.
        assert len(pool.rows) == 2
        assert ("agent-A", "coherence:hypothesis:hypothesis_id=5") in pool.rows
        assert ("agent-B", "coherence:hypothesis:hypothesis_id=7") in pool.rows

        # And A, reloading, still sees ONLY its own concern (not B's).
        a2 = SymbolBridge(make_mock_graph())
        a2.connect(MockMemory())
        a2._graph.pool = pool
        a2._agent_id = "agent-A"
        await a2._maybe_load_concerns()
        assert a2._drives.concerns.count() == 1
        c = a2._drives.concerns.top("coherence")
        assert c is not None and c.target_ref == {"hypothesis_id": 5}

    @pytest.mark.asyncio
    async def test_mirrored_concerns_are_not_persisted(self, monkeypatch):
        self._enable(monkeypatch)
        monkeypatch.setattr(sym_config.settings, "curiosity_concerns_enabled", True)
        monkeypatch.setattr(sym_config.settings, "curiosity_sync_interval", 0.0)
        monkeypatch.setattr(sym_config.settings, "curiosity_multiaxis_mirror", False)  # legacy signal shape

        mem = MockMemory()
        mem.cognitive.pending = [SimpleNamespace(
            id=1, trigger_type="gap", summary="x", composite_score=0.9)]
        b = SymbolBridge(make_mock_graph())
        b.connect(mem)
        b._graph.pool = FakePool()
        await b._sync_curiosity_concerns()
        assert b._drives.concerns.count() == 1        # mirrored concern exists
        await b._maybe_flush_concerns()
        assert len(b._graph.pool.rows) == 0           # ...but not persisted


class TestDriveActionRelief:
    """Codex P2 regression: a bridge drive action that raises must NOT relieve
    pressure/concerns. _safe() isolates the crash but _handle_drive_intent
    re-raises so the accumulator's deferred relief holds in real wiring."""

    @pytest.mark.asyncio
    async def test_failed_action_does_not_relieve_concern(self, monkeypatch):
        monkeypatch.setattr(sym_config.settings, "drives_enabled", True)
        monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
        # This asserts the LEGACY coherence→dreamstate routing (the mocked failing action).
        # v1.0.0 defaults the relief engine on (coherence→reconcile), so pin it + the affective
        # coercer off to keep the failing-dreamstate path under test.
        monkeypatch.setattr(sym_config.settings, "drives_affective_integrity", False)
        monkeypatch.setattr(sym_config.settings, "drives_relief_engine", False)

        graph = make_mock_graph()
        graph.dreamstate_once = AsyncMock(side_effect=RuntimeError("boom"))
        bridge = SymbolBridge(graph)
        bridge.connect(MockMemory())

        for _ in range(6):
            bridge._drives.on_event({"type": "hypothesis.disputed",
                                     "data": {"hypothesis_id": 5, "description": "A"}})
        before = bridge._drives.concerns.top("coherence").pressure
        errs = bridge.stats.errors

        await bridge._drives.tick(0.0)  # coherence→dreamstate raises inside _safe

        top = bridge._drives.concerns.top("coherence")
        assert top is not None and top.pressure == before   # not relieved
        assert top.times_acted == 0                          # not counted as acted
        assert bridge.stats.errors > errs                    # failure still recorded


class TestObligationMetaArbiter:
    """0.9.0 Phase 2: extrinsic obligations competing with the intrinsic drives."""

    @staticmethod
    def _enable(monkeypatch):
        monkeypatch.setattr(sym_config.settings, "drives_enabled", True)
        monkeypatch.setattr(sym_config.settings, "obligations_enabled", True)

    @staticmethod
    def _soon():
        return datetime.now(timezone.utc) + timedelta(hours=1)

    @pytest.mark.asyncio
    async def test_critical_obligation_preempts_intrinsic(self, monkeypatch):
        self._enable(monkeypatch)
        b = SymbolBridge(make_mock_graph())
        b.connect(MockMemory())
        acted = []

        async def h(intent):
            acted.append(intent.obligation.id)

        b.on_obligation(h)
        r = await b.register_requestor("founder", authority=1.0)
        o = await b.impose_obligation(r.id, "ship", deadline=self._soon())

        intents = await b.tick_drives(1.0)
        assert acted == [o.id]          # obligation acted...
        assert intents == []            # ...and the intrinsic drives did NOT fire

    @pytest.mark.asyncio
    async def test_weak_obligation_yields_to_intrinsic(self, monkeypatch):
        self._enable(monkeypatch)
        b = SymbolBridge(make_mock_graph())
        b.connect(MockMemory())
        acted = []

        async def h(intent):
            acted.append(intent.obligation.id)

        b.on_obligation(h)
        r = await b.register_requestor("random", authority=0.3)
        await b.impose_obligation(r.id, "someday",
                            deadline=datetime.now(timezone.utc) + timedelta(days=30))
        b._drives.drives["coherence"].pressure = 2.0   # a strong intrinsic drive

        intents = await b.tick_drives(1.0)
        assert acted == []                              # far-off obligation is too weak
        assert len(intents) == 1 and intents[0].drive_name == "coherence"

    @pytest.mark.asyncio
    async def test_self_care_floor_protects_intrinsic(self, monkeypatch):
        self._enable(monkeypatch)
        monkeypatch.setattr(sym_config.settings, "self_care_floor", 0.9)
        b = SymbolBridge(make_mock_graph())
        b.connect(MockMemory())
        acted = []

        async def h(intent):
            acted.append(intent.obligation.id)

        b.on_obligation(h)
        r = await b.register_requestor("founder", authority=1.0)
        await b.impose_obligation(r.id, "ship", deadline=self._soon())
        for _ in range(10):             # obligation has been dominating recently
            b._winners.append(False)

        await b.tick_drives(1.0)
        assert acted == []              # floor forces a self-maintenance cycle

    @pytest.mark.asyncio
    async def test_action_cooldown_prevents_immediate_refire(self, monkeypatch):
        self._enable(monkeypatch)
        b = SymbolBridge(make_mock_graph())
        b.connect(MockMemory())
        acted = []

        async def h(intent):
            acted.append(intent.obligation.id)

        b.on_obligation(h)
        r = await b.register_requestor("founder", authority=1.0)
        await b.impose_obligation(r.id, "ship", deadline=self._soon())

        await b.tick_drives(1.0)        # acts → cooldown
        await b.tick_drives(1.0)        # excluded by cooldown
        assert acted == [1]             # exactly once

    @pytest.mark.asyncio
    async def test_acting_relays_to_nmem(self, monkeypatch):
        self._enable(monkeypatch)
        mem = MockMemory()
        b = SymbolBridge(make_mock_graph())
        b.connect(mem)
        r = await b.register_requestor("founder", authority=1.0)
        o = await b.impose_obligation(r.id, "ship", deadline=self._soon())
        await b.tick_drives(1.0)                 # obligation preempts + acts
        assert ("acting" in [e[0] for e in mem.obligation_events]
                and mem.obligation_events[-1][1] == o.id)

    @pytest.mark.asyncio
    async def test_confirm_fulfills_obligation(self, monkeypatch):
        self._enable(monkeypatch)
        b = SymbolBridge(make_mock_graph())
        b.connect(MockMemory())
        r = await b.register_requestor("r", authority=1.0)
        o = await b.impose_obligation(r.id, "x", deadline=self._soon())
        assert b._obligations.live_count() == 1
        await b.confirm_obligation(o.id)
        assert b._obligations.live_count() == 0

    @pytest.mark.asyncio
    async def test_api_noop_without_obligations_enabled(self, monkeypatch):
        monkeypatch.setattr(sym_config.settings, "drives_enabled", True)
        monkeypatch.setattr(sym_config.settings, "obligations_enabled", False)
        b = SymbolBridge(make_mock_graph())
        b.connect(MockMemory())
        assert b._obligations is None
        assert await b.register_requestor("x") is None
        assert await b.obligation_state() == {}


class ObligationFakePool:
    """In-memory asyncpg stand-in for symbol_requestors + symbol_obligations."""

    def __init__(self):
        self.requestors: dict = {}
        self.obligations: dict = {}

    async def execute(self, sql, *args):
        s = sql.strip().lower()
        if s.startswith("create"):
            return
        if s.startswith("insert into symbol_requestors"):
            self.requestors[args[0]] = {
                "id": args[0], "name": args[1], "authority": args[2],
                "obligations_fulfilled": args[3], "obligations_missed": args[4]}
            return
        if s.startswith("insert into symbol_obligations"):
            cols = ["id", "requester_id", "description", "deadline",
                    "authority_weight", "status", "goal_id", "created_at",
                    "fulfilled_at", "missed_at", "grace_until", "last_acted"]
            self.obligations[args[0]] = dict(zip(cols, args))
            return

    async def fetch(self, sql, *args):
        s = sql.lower()
        if "from symbol_requestors" in s:
            return [dict(r) for r in self.requestors.values()]
        if "from symbol_obligations" in s:
            return [dict(o) for o in self.obligations.values()]
        return []

    async def fetchrow(self, sql, *args):
        return None

    async def fetchval(self, sql, *args):
        return 0


class TestObligationPersistence:
    """0.9.0 Phase 2b: commitments + track record survive a restart."""

    @staticmethod
    def _enable(monkeypatch):
        monkeypatch.setattr(sym_config.settings, "drives_enabled", True)
        monkeypatch.setattr(sym_config.settings, "obligations_enabled", True)
        monkeypatch.setattr(sym_config.settings, "obligation_persistence_enabled", True)
        monkeypatch.setattr(sym_config.settings, "obligation_persist_interval", 0.0)

    @pytest.mark.asyncio
    async def test_persist_then_reload_round_trip(self, monkeypatch):
        self._enable(monkeypatch)
        pool = ObligationFakePool()

        b1 = SymbolBridge(make_mock_graph())
        b1.connect(MockMemory())
        b1._graph.pool = pool
        r = await b1.register_requestor("founder", authority=0.9)
        o = await b1.impose_obligation(
            r.id, "ship", deadline=datetime.now(timezone.utc) + timedelta(days=2))
        r.obligations_missed = 1                    # a prior miss on record
        await b1._maybe_flush_obligations()
        assert len(pool.obligations) == 1 and len(pool.requestors) == 1

        # "restart": fresh bridge over the same DB
        b2 = SymbolBridge(make_mock_graph())
        b2.connect(MockMemory())
        b2._graph.pool = pool
        await b2._maybe_load_obligations()

        assert b2._obligations.live_count() == 1
        loaded = b2._obligations.get(o.id)
        assert loaded is not None and loaded.description == "ship"
        assert b2._obligations.reliability_of(r.id) < 1.0      # the miss survived
        # a newly imposed obligation doesn't collide with the loaded id
        o2 = await b2.impose_obligation(
            r.id, "again", deadline=datetime.now(timezone.utc) + timedelta(days=3))
        assert o2.id > o.id

    @pytest.mark.asyncio
    async def test_impose_before_first_tick_not_clobbered_by_load(self, monkeypatch):
        """Codex P2: the async API ensure-loads, so an impose before the first
        tick restores the id counter first and doesn't collide with a persisted id."""
        self._enable(monkeypatch)
        pool = ObligationFakePool()
        dl = datetime.now(timezone.utc) + timedelta(days=5)
        pool.requestors[1] = {"id": 1, "name": "old", "authority": 0.5,
                              "obligations_fulfilled": 0, "obligations_missed": 0}
        pool.obligations[1] = {
            "id": 1, "requester_id": 1, "description": "prior", "deadline": dl,
            "authority_weight": 0.5, "status": "active", "goal_id": None,
            "created_at": dl, "fulfilled_at": None, "missed_at": None,
            "grace_until": None, "last_acted": None}

        b = SymbolBridge(make_mock_graph())
        b.connect(MockMemory())
        b._graph.pool = pool
        # impose BEFORE any tick — must ensure-load first
        r = await b.register_requestor("new", authority=1.0)
        o = await b.impose_obligation(r.id, "fresh", deadline=dl)

        assert b._obligations.get(1).description == "prior"   # persisted one survives
        assert o.id != 1 and o.description == "fresh"          # new one got a fresh id
        assert b._obligations.live_count() == 2

    @staticmethod
    def _seed_pool(pool):
        dl = datetime.now(timezone.utc) + timedelta(days=2)
        pool.requestors[1] = {"id": 1, "name": "r", "authority": 1.0,
                              "obligations_fulfilled": 0, "obligations_missed": 0}
        pool.obligations[1] = {
            "id": 1, "requester_id": 1, "description": "prior", "deadline": dl,
            "authority_weight": 1.0, "status": "active", "goal_id": None,
            "created_at": dl, "fulfilled_at": None, "missed_at": None,
            "grace_until": None, "last_acted": None}

    @pytest.mark.asyncio
    async def test_load_retries_after_transient_failure(self, monkeypatch):
        """Codex P2: a transient load failure must not permanently skip loading."""
        self._enable(monkeypatch)
        pool = ObligationFakePool()
        self._seed_pool(pool)
        b = SymbolBridge(make_mock_graph())
        b.connect(MockMemory())

        # first attempt: DB down
        b._graph.pool = AsyncMock()
        b._graph.pool.execute = AsyncMock(side_effect=RuntimeError("db down"))
        await b._maybe_load_obligations()
        assert b._obligations.live_count() == 0
        assert b._obligations_loaded is False          # not marked → will retry

        # DB recovers → retry loads
        b._graph.pool = pool
        await b._maybe_load_obligations()
        assert b._obligations_loaded is True
        assert b._obligations.get(1) is not None

    @pytest.mark.asyncio
    async def test_obligation_state_loads_after_restart(self, monkeypatch):
        """Codex P2: obligation_state() ensure-loads, so it never reports
        stale-empty before the first tick."""
        self._enable(monkeypatch)
        pool = ObligationFakePool()
        self._seed_pool(pool)
        b = SymbolBridge(make_mock_graph())
        b.connect(MockMemory())
        b._graph.pool = pool

        state = await b.obligation_state()             # before any tick
        assert len(state["obligations"]) == 1

    @pytest.mark.asyncio
    async def test_flush_noop_when_persistence_disabled(self, monkeypatch):
        monkeypatch.setattr(sym_config.settings, "drives_enabled", True)
        monkeypatch.setattr(sym_config.settings, "obligations_enabled", True)
        monkeypatch.setattr(sym_config.settings, "obligation_persistence_enabled", False)
        pool = ObligationFakePool()
        b = SymbolBridge(make_mock_graph())
        b.connect(MockMemory())
        b._graph.pool = pool
        r = await b.register_requestor("r", authority=1.0)
        await b.impose_obligation(r.id, "x", deadline=datetime.now(timezone.utc) + timedelta(days=1))
        await b._maybe_flush_obligations()
        assert len(pool.obligations) == 0            # nothing persisted


class TestObligationGoalsUnification:
    """0.9.0 Phase 3: obligation ↔ goal unification."""

    @staticmethod
    def _enable(monkeypatch):
        monkeypatch.setattr(sym_config.settings, "drives_enabled", True)
        monkeypatch.setattr(sym_config.settings, "obligations_enabled", True)
        monkeypatch.setattr(sym_config.settings, "goals_enabled", True)

    @staticmethod
    def _goal_graph(goal_id=7):
        graph = make_mock_graph()
        graph._embedder = MagicMock()
        graph._embedder.embed.return_value = [0.0] * 384
        graph.pool.fetchrow = AsyncMock(return_value={"id": goal_id})   # create_goal INSERT
        return graph

    @pytest.mark.asyncio
    async def test_create_goal_wires_deadline(self, monkeypatch):
        """Dedup is pinned OFF here: this test asserts the INSERT's column/value wiring, and a
        blanket `fetchrow` mock answers the dedup SELECT too — so with dedup on, create_goal
        legitimately short-circuits and never reaches the INSERT under test. (A real pool returns
        no duplicate row; only the blanket mock does.) Dedup itself is covered by
        tests/test_goal_dedup.py against real SQL."""
        from nmem_sym import config as _cfg
        monkeypatch.setattr(_cfg.settings, "goal_dedup_enabled", False)
        from nmem_sym.goals import create_goal
        pool = AsyncMock()
        pool.fetchrow = AsyncMock(return_value={"id": 3})
        embedder = MagicMock()
        embedder.embed.return_value = [0.0]
        dl = datetime(2026, 6, 1, tzinfo=timezone.utc)
        gid = await create_goal(pool, embedder, "obj", deadline=dl, source_type="obligation")
        assert gid == 3
        sql, *params = pool.fetchrow.call_args.args
        assert "deadline" in sql and dl in params      # column + value wired

    @pytest.mark.asyncio
    async def test_impose_spawns_linked_goal(self, monkeypatch):
        self._enable(monkeypatch)
        b = SymbolBridge(self._goal_graph(goal_id=7))
        b.connect(MockMemory())
        r = await b.register_requestor("founder", authority=1.0)
        o = await b.impose_obligation(
            r.id, "ship", deadline=datetime.now(timezone.utc) + timedelta(days=2))
        assert o.goal_id == 7                          # obligation linked to its goal

    @pytest.mark.asyncio
    async def test_goal_completion_fulfills_obligation(self, monkeypatch):
        self._enable(monkeypatch)
        graph = self._goal_graph(goal_id=7)
        b = SymbolBridge(graph)
        b.connect(MockMemory())
        r = await b.register_requestor("f", authority=1.0)
        o = await b.impose_obligation(
            r.id, "x", deadline=datetime.now(timezone.utc) + timedelta(days=2))
        assert o.goal_id == 7

        graph.pool.fetch = AsyncMock(return_value=[
            {"id": 7, "status": "achieved", "impasse_cycles": 0}])
        await b._sync_obligation_goals(datetime.now(timezone.utc))
        assert b._obligations.get(o.id).status == "fulfilled"   # satisfaction gate

    @pytest.mark.asyncio
    async def test_goal_impasse_boosts_pressure(self, monkeypatch):
        self._enable(monkeypatch)
        graph = self._goal_graph(goal_id=7)
        b = SymbolBridge(graph)
        b.connect(MockMemory())
        r = await b.register_requestor("f", authority=1.0)
        o = await b.impose_obligation(
            r.id, "x", deadline=datetime.now(timezone.utc) + timedelta(days=5))
        now = datetime.now(timezone.utc)
        before = b._obligations.pressure(o, now)

        graph.pool.fetch = AsyncMock(return_value=[
            {"id": 7, "status": "active", "impasse_cycles": 3}])
        await b._sync_obligation_goals(now)
        assert o.impasse is True
        assert b._obligations.pressure(o, now) > before   # "can't progress on what I owe"

    @pytest.mark.asyncio
    async def test_achieved_goal_fulfils_even_past_grace(self, monkeypatch):
        """Codex P2: goal-completion is synced before the breach lifecycle, so an
        obligation past deadline+grace whose goal already finished fulfils rather
        than breaching (restart/downtime case)."""
        self._enable(monkeypatch)
        graph = self._goal_graph(goal_id=7)
        b = SymbolBridge(graph)
        b.connect(MockMemory())
        r = await b.register_requestor("f", authority=1.0)
        past = datetime.now(timezone.utc) - timedelta(hours=100)   # deadline+grace long gone
        o = await b.impose_obligation(r.id, "x", deadline=past)
        assert o.goal_id == 7
        graph.pool.fetch = AsyncMock(return_value=[
            {"id": 7, "status": "achieved", "impasse_cycles": 0}])

        await b._run_meta_arbiter(1.0)                     # full cycle: sync then lifecycle

        assert b._obligations.get(o.id).status == "fulfilled"   # not breached
        assert r.obligations_missed == 0 and r.obligations_fulfilled == 1


class TestCognitiveBackendRegistration:
    """nmem-sym registers as nmem's cognitive backend; reports lifecycle back."""

    def test_bridge_registers_itself_as_backend_on_connect(self):
        mem = MockMemory()
        bridge = SymbolBridge(make_mock_graph())
        bridge.connect(mem)
        assert mem.cognitive_backend is bridge

    def test_connect_still_works_without_the_hook(self, monkeypatch):
        # older nmem without register_cognitive_backend must not break connect
        mem = MockMemory()
        monkeypatch.delattr(type(mem), "register_cognitive_backend", raising=False)
        bridge = SymbolBridge(make_mock_graph())
        bridge.connect(mem)                     # should not raise
        assert bridge._connected and mem.cognitive_backend is None

    @pytest.mark.asyncio
    async def test_obligation_event_reports_up_to_nmem(self, monkeypatch):
        monkeypatch.setattr(sym_config.settings, "drives_enabled", True)
        monkeypatch.setattr(sym_config.settings, "obligations_enabled", True)
        mem = MockMemory()
        bridge = SymbolBridge(make_mock_graph())
        bridge.connect(mem)

        from nmem_sym.extrinsic import Obligation, ObligationEvent
        obl = Obligation(id=7, requester_id=1, description="x",
                         deadline=datetime.now(timezone.utc), authority_weight=1.0)
        await bridge._emit_obligation_event(ObligationEvent("breached", obl))

        assert mem.obligation_events == [("breached", 7, {"description": "x"})]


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


# ── Ambient activation-gate CANARY instrumentation (design §19, build step 1) ──
# Observation-only: the targeted-explore activate() call stays byte-identical; the gate
# records the directive it WOULD apply without applying it.

import logging
from nmem_sym import metacog as _metacog


def _ok_directive(delib=0.6):
    return _metacog.ControlDirective(
        deliberation=delib, decision_confidence=0.4,
        input_state=_metacog.InputState.OK, provenance={"uncertainty_pressure": delib})


def _canary_on(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "metacog_enabled", True, raising=False)
    monkeypatch.setattr(sym_config.settings, "metacog_activation_mode", "canary", raising=False)


def _decision_records(caplog):
    return [r for r in caplog.records if "[metacog decision]" in r.getMessage()]


class TestAmbientActivationCanary:
    @pytest.mark.asyncio
    async def test_ambient_directive_master_off_skips_self_state_read(self, monkeypatch):
        """Master switch off → activation_mode 'off' → None with NO directive_for/DB read."""
        monkeypatch.setattr(sym_config.settings, "metacog_enabled", False, raising=False)
        spy = AsyncMock()
        monkeypatch.setattr(_metacog, "directive_for", spy)
        graph = make_mock_graph()
        bridge = SymbolBridge(graph)
        d, _m = await bridge._ambient_directive()
        assert d is None
        spy.assert_not_awaited()
        graph.pool.fetch.assert_not_called()

    @pytest.mark.asyncio
    async def test_ambient_directive_master_on_actuator_off_skips_read(self, monkeypatch):
        """THE P2-8 regression: master ON (e.g. for reasoning_effort) but the activation
        actuator OFF must still short-circuit — no directive_for, no pool read. A
        master-switch-only off-check (the bug) would gather here."""
        monkeypatch.setattr(sym_config.settings, "metacog_enabled", True, raising=False)
        monkeypatch.setattr(sym_config.settings, "metacog_activation_mode", "off", raising=False)
        spy = AsyncMock()
        monkeypatch.setattr(_metacog, "directive_for", spy)
        graph = make_mock_graph()
        bridge = SymbolBridge(graph)
        d, _m = await bridge._ambient_directive()
        assert d is None
        spy.assert_not_awaited()
        graph.pool.fetch.assert_not_called()

    @pytest.mark.asyncio
    async def test_ambient_directive_canary_computes_with_real_ctx(self, monkeypatch):
        """Canary → directive_for is called with the bridge's agent_id ctx + live_concerns."""
        _canary_on(monkeypatch)
        d = _ok_directive()
        spy = AsyncMock(return_value=d)
        monkeypatch.setattr(_metacog, "directive_for", spy)
        graph = make_mock_graph()
        bridge = SymbolBridge(graph)
        d0, _m = await bridge._ambient_directive()
        assert d0 is d
        _, kwargs = spy.call_args
        assert spy.call_args.args[0] is graph.pool
        assert isinstance(spy.call_args.args[1], _metacog.ControlContext)
        assert "live_concerns" in kwargs and "novelty_pressure" in kwargs

    @pytest.mark.asyncio
    async def test_ambient_directive_failopen_on_error(self, monkeypatch):
        _canary_on(monkeypatch)
        monkeypatch.setattr(_metacog, "directive_for", AsyncMock(side_effect=RuntimeError("boom")))
        bridge = SymbolBridge(make_mock_graph())
        d, _m = await bridge._ambient_directive()
        assert d is None      # fail-open, no raise

    @pytest.mark.asyncio
    async def test_ambient_directive_deadline_on_stall(self, monkeypatch):
        """A stalled self-state read hits the deadline and falls open to None (codex P2-1)."""
        _canary_on(monkeypatch)

        async def _hang(*a, **k):
            await asyncio.sleep(5)
        monkeypatch.setattr(_metacog, "directive_for", _hang)
        bridge = SymbolBridge(make_mock_graph())
        monkeypatch.setattr(bridge, "_AMBIENT_DIRECTIVE_DEADLINE_S", 0.02)
        d, _m = await bridge._ambient_directive()
        assert d is None

    def test_record_decision_emits_every_call_no_dedup(self, monkeypatch, caplog):
        """No dedup: the replay eval needs multiplicity (codex P2-2)."""
        _canary_on(monkeypatch)
        bridge = SymbolBridge(make_mock_graph())
        d = _ok_directive()
        with caplog.at_level(logging.INFO, logger="nmem_sym.bridge"):
            bridge._record_activation_decision("targeted_explore", "widget", d)
            bridge._record_activation_decision("targeted_explore", "widget", d)
        assert len(_decision_records(caplog)) == 2

    def test_record_decision_is_faithful_json(self, monkeypatch, caplog):
        """Record parses as JSON and carries full params + applied:false + query (codex P2-3/P3-6)."""
        _canary_on(monkeypatch)
        bridge = SymbolBridge(make_mock_graph())
        with caplog.at_level(logging.INFO, logger="nmem_sym.bridge"):
            bridge._record_activation_decision("targeted_explore", "a-long-query", _ok_directive(0.6))
        import json
        recs = _decision_records(caplog)
        assert len(recs) == 1
        payload = json.loads(recs[0].getMessage().split("[metacog decision] ", 1)[1])
        assert payload["applied"] is False
        assert payload["site"] == "targeted_explore"
        assert payload["query"] == "a-long-query"
        assert payload["input_state"] == "ok"
        assert set(("max_hops", "threshold_scale", "timeout_ms")).issubset(payload["would_params"])
        # deliberation 0.6 lowers threshold_scale but adds no hop (round(2*0.6)=1 → +1 hop here)
        assert payload["would_change_params"] is True

    def test_record_decision_records_non_ok_but_not_none(self, monkeypatch, caplog):
        """None (gate off) → nothing; a MISSING/ERROR directive IS a datum → recorded."""
        _canary_on(monkeypatch)
        bridge = SymbolBridge(make_mock_graph())
        with caplog.at_level(logging.INFO, logger="nmem_sym.bridge"):
            bridge._record_activation_decision("targeted_explore", "q", None)
            bridge._record_activation_decision(
                "targeted_explore", "q",
                _metacog.ControlDirective.neutral(_metacog.InputState.MISSING))
        recs = _decision_records(caplog)
        assert len(recs) == 1
        assert '"input_state": "missing"' in recs[0].getMessage()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("enabled,mode", [(False, "off"), (True, "off"),
                                              (True, "canary"), (True, "active")])
    async def test_targeted_exploration_activate_is_byte_identical(self, monkeypatch, enabled, mode):
        """Across EVERY mode incl. active, the targeted-explore activate() call is
        unchanged — only the label, no directive kwarg (application is step 4)."""
        monkeypatch.setattr(sym_config.settings, "metacog_enabled", enabled, raising=False)
        monkeypatch.setattr(sym_config.settings, "metacog_activation_mode", mode, raising=False)
        graph = make_mock_graph()
        bridge = SymbolBridge(graph)
        monkeypatch.setattr(bridge, "_ambient_directive", AsyncMock(return_value=(_ok_directive(), {})))
        await bridge._do_exploration({"kind": "node", "ref": {"node_label": "widget"}})
        graph.activate.assert_awaited_once_with("widget")   # no directive= in any mode
        assert bridge.stats.explorations_run == 1

    @pytest.mark.asyncio
    async def test_targeted_exploration_records_in_canary(self, monkeypatch, caplog):
        _canary_on(monkeypatch)
        graph = make_mock_graph()
        bridge = SymbolBridge(graph)
        monkeypatch.setattr(bridge, "_ambient_directive", AsyncMock(return_value=(_ok_directive(), {})))
        with caplog.at_level(logging.INFO, logger="nmem_sym.bridge"):
            await bridge._do_exploration({"kind": "node", "ref": {"node_label": "widget"}})
        assert _decision_records(caplog)

    @pytest.mark.asyncio
    async def test_targeted_exploration_off_records_nothing(self, monkeypatch, caplog):
        monkeypatch.setattr(sym_config.settings, "metacog_enabled", False, raising=False)
        graph = make_mock_graph()
        bridge = SymbolBridge(graph)
        with caplog.at_level(logging.INFO, logger="nmem_sym.bridge"):
            await bridge._do_exploration({"kind": "node", "ref": {"node_label": "widget"}})
        graph.activate.assert_awaited_once_with("widget")
        assert not _decision_records(caplog)

    @pytest.mark.asyncio
    async def test_targeted_exploration_survives_instrumentation_error(self, monkeypatch, caplog):
        """Even if the (already fail-open) helpers raise, exploration still activates +
        increments stats (codex P3-5 wrapper)."""
        _canary_on(monkeypatch)
        graph = make_mock_graph()
        bridge = SymbolBridge(graph)
        monkeypatch.setattr(bridge, "_ambient_directive",
                            AsyncMock(side_effect=RuntimeError("unexpected")))
        await bridge._do_exploration({"kind": "node", "ref": {"node_label": "widget"}})
        graph.activate.assert_awaited_once_with("widget")
        assert bridge.stats.explorations_run == 1

    @pytest.mark.asyncio
    async def test_target_novelty_threads_into_breadth_and_record(self, monkeypatch, caplog):
        """§21: a curiosity target's RAW novelty_score (fetched via signal id) → exploration_breadth
        + is captured in the decision record with novelty meta + expansion_driver (P1-1/P2-6)."""
        _canary_on(monkeypatch)
        graph = make_mock_graph()
        graph.pool.fetchrow = AsyncMock(return_value={
            "novelty_score": 0.9, "uncertainty_score": 0.2, "composite_score": 0.8,
            "trigger_type": "graph_hypothesis", "status": "pending",
            "created_at": "2026-09-12T00:00:00+00:00"})
        graph.pool.fetch = AsyncMock(return_value=[])
        bridge = SymbolBridge(graph)
        target = {"kind": "node", "ref": {"node_label": "widget", "curiosity_signal_id": 75},
                  "pressure": 0.38}
        with caplog.at_level(logging.INFO, logger="nmem_sym.bridge"):
            await bridge._do_exploration(target)
        graph.activate.assert_awaited_once_with("widget")     # activate() still unchanged
        import json
        recs = _decision_records(caplog)
        assert len(recs) == 1
        payload = json.loads(recs[0].getMessage().split("[metacog decision] ", 1)[1])
        assert payload["exploration_breadth"] == pytest.approx(0.9)
        assert payload["deliberation"] == 0.0                 # novelty does not touch deliberation
        assert payload["expansion_driver"] == "breadth"
        assert payload["novelty"]["curiosity_signal_id"] == 75
        assert payload["novelty"]["novelty_score"] == pytest.approx(0.9)
        assert payload["novelty"]["trigger_type"] == "graph_hypothesis"
        assert payload["would_change_params"] is True

    @pytest.mark.asyncio
    async def test_target_novelty_absent_when_no_signal_id(self, monkeypatch):
        """A non-curiosity target (no signal id) → novelty None (never substitute pressure)."""
        _canary_on(monkeypatch)
        graph = make_mock_graph()
        graph.pool.fetchrow = AsyncMock(return_value=None)
        bridge = SymbolBridge(graph)
        nov, meta = await bridge._target_novelty({"kind": "node", "ref": {"node_label": "x"},
                                                  "pressure": 0.38})
        assert nov is None and meta == {}

    @pytest.mark.asyncio
    async def test_ambient_directive_deadline_covers_novelty_fetch(self, monkeypatch):
        """A stalled NOVELTY fetch (not just directive_for) must also hit the deadline →
        (None, {}); the whole gather is under wait_for (codex build-1 P2-1)."""
        _canary_on(monkeypatch)
        graph = make_mock_graph()

        async def _hang_fetchrow(*a, **k):
            await asyncio.sleep(5)
        graph.pool.fetchrow = _hang_fetchrow
        bridge = SymbolBridge(graph)
        monkeypatch.setattr(bridge, "_AMBIENT_DIRECTIVE_DEADLINE_S", 0.02)
        d, m = await bridge._ambient_directive(
            {"kind": "node", "ref": {"curiosity_signal_id": 7, "node_label": "x"}})
        assert d is None and m == {}


# ── T008: control_recommendations resolves the scope node so the scoped-competence READ fires ──
class TestControlRecScopeWiring:
    """T008 (close the read loop): control_recommendations must thread a scope_node_id into the
    ControlContext so gather_signals actually reads self_capability_scoped. Precedence: explicit
    host scope > goal's anchored node (goal_id) > the decision's task text; gated by
    metacog_scope_source_enabled; fail-open."""

    def _active(self, monkeypatch):
        monkeypatch.setattr(sym_config.settings, "metacog_enabled", True, raising=False)
        monkeypatch.setattr(sym_config.settings, "metacog_recommend_mode", "active", raising=False)
        monkeypatch.setattr(sym_config.settings, "metacog_scope_source_enabled", True, raising=False)

    def _spy_directive(self, monkeypatch):
        spy = AsyncMock(return_value=_ok_directive())
        monkeypatch.setattr(_metacog, "directive_for", spy)
        return spy

    async def _run(self, bridge, context):
        ctx = dict(context); ctx.setdefault("actuators", ["reasoning_effort"])
        await bridge.control_recommendations(ctx)

    @pytest.mark.asyncio
    async def test_explicit_scope_wins(self, monkeypatch):
        self._active(monkeypatch)
        spy = self._spy_directive(monkeypatch)
        bridge = SymbolBridge(make_mock_graph())
        goal_res = AsyncMock(return_value=111); text_res = AsyncMock(return_value=222)
        monkeypatch.setattr(bridge, "_resolve_goal_scope", goal_res)
        monkeypatch.setattr(bridge, "_resolve_scope_from_text", text_res)
        await self._run(bridge, {"scope_node_id": 7, "goal_id": 5, "task": "x"})
        assert spy.call_args.args[1].scope_node_id == 7
        goal_res.assert_not_awaited(); text_res.assert_not_awaited()   # explicit short-circuits

    @pytest.mark.asyncio
    async def test_goal_id_beats_text(self, monkeypatch):
        self._active(monkeypatch)
        spy = self._spy_directive(monkeypatch)
        bridge = SymbolBridge(make_mock_graph())
        monkeypatch.setattr(bridge, "_resolve_goal_scope", AsyncMock(return_value=111))
        text_res = AsyncMock(return_value=222)
        monkeypatch.setattr(bridge, "_resolve_scope_from_text", text_res)
        await self._run(bridge, {"goal_id": 5, "task": "x"})
        assert spy.call_args.args[1].scope_node_id == 111
        text_res.assert_not_awaited()                                  # goal anchor found → no text fallback

    @pytest.mark.asyncio
    async def test_text_fallback_when_no_goal(self, monkeypatch):
        self._active(monkeypatch)
        spy = self._spy_directive(monkeypatch)
        bridge = SymbolBridge(make_mock_graph())
        monkeypatch.setattr(bridge, "_resolve_goal_scope", AsyncMock(return_value=None))
        monkeypatch.setattr(bridge, "_resolve_scope_from_text", AsyncMock(return_value=222))
        await self._run(bridge, {"task": "how do I x"})
        assert spy.call_args.args[1].scope_node_id == 222              # chat turn (no goal) → task-text seed

    @pytest.mark.asyncio
    async def test_scope_source_off_no_resolution(self, monkeypatch):
        self._active(monkeypatch)
        monkeypatch.setattr(sym_config.settings, "metacog_scope_source_enabled", False, raising=False)
        spy = self._spy_directive(monkeypatch)
        bridge = SymbolBridge(make_mock_graph())
        text_res = AsyncMock(return_value=222)
        monkeypatch.setattr(bridge, "_resolve_scope_from_text", text_res)
        await self._run(bridge, {"task": "x"})
        assert spy.call_args.args[1].scope_node_id is None
        text_res.assert_not_awaited()                                  # flag off → coarse-only, no embed

    @pytest.mark.asyncio
    async def test_arm_path_shares_scope_resolution(self, monkeypatch):
        """The eval-arm path resolves scope identically to production, so the full-controller
        arm exercises the same scoped-competence signal (codex P2 — no eval/prod divergence)."""
        self._active(monkeypatch)
        monkeypatch.setattr(sym_config.settings, "metacog_eval_enabled", True, raising=False)
        seen = {}

        async def _arm(pool, ctx, arm, **kw):
            seen["scope"] = ctx.scope_node_id
            return SimpleNamespace(recs={}, audit=None)
        monkeypatch.setattr(_metacog, "arm_recommendations", _arm)
        bridge = SymbolBridge(make_mock_graph())
        monkeypatch.setattr(bridge, "_resolve_scope_from_text", AsyncMock(return_value=222))
        monkeypatch.setattr(bridge, "_resolve_goal_scope", AsyncMock(return_value=None))
        await self._run(bridge, {"task": "how do I x", "arm": "on"})
        assert seen["scope"] == 222

    @pytest.mark.asyncio
    async def test_resolve_scope_from_text_seeds_and_follows_merge(self, monkeypatch):
        """The text resolver embeds, resolves via the shared goal-scope primitive, and follows
        a node merge so the READ lands on the same survivor the WRITE accrues onto."""
        graph = make_mock_graph()
        graph._embedder = MagicMock(); graph._embedder.embed = MagicMock(return_value=[0.1, 0.2])
        bridge = SymbolBridge(graph)
        import nmem_sym.goals as _goals
        monkeypatch.setattr(_goals, "resolve_goal_scope_node",
                            AsyncMock(return_value={"scope_node_id": 7, "scope_label": "spwig"}))
        monkeypatch.setattr(bridge, "_follow_merged_node", AsyncMock(return_value=9))   # 7 merged → 9
        assert await bridge._resolve_scope_from_text("about spwig") == 9
        # no confident node → None (coarse-only, never fabricate)
        monkeypatch.setattr(_goals, "resolve_goal_scope_node", AsyncMock(return_value=None))
        assert await bridge._resolve_scope_from_text("noise") is None


# ── §12.x: organic graph-anchored scope (node anchor + eligibility + idempotency + merge) ──
import nmem_sym.activation as _sym_activation
from nmem_sym.goals import resolve_goal_scope_node
from nmem_sym.capability import merge_scoped_capability


def _scope_on(monkeypatch, min_score=0.5):
    monkeypatch.setattr(sym_config.settings, "metacog_scope_source_enabled", True, raising=False)
    monkeypatch.setattr(sym_config.settings, "metacog_scope_min_score", min_score, raising=False)


class TestScopeSource:
    @pytest.mark.asyncio
    async def test_anchor_picks_top_entity_above_floor(self, monkeypatch):
        _scope_on(monkeypatch)
        monkeypatch.setattr(_sym_activation, "find_seed_nodes", AsyncMock(return_value=[
            {"id": 7, "label": "Spwig", "node_type": "entity", "similarity": 0.82},
        ]))
        assert await resolve_goal_scope_node(object(), [0.1]) == {"scope_node_id": 7, "scope_label": "Spwig"}

    @pytest.mark.asyncio
    async def test_anchor_skips_non_entity_and_below_floor(self, monkeypatch):
        _scope_on(monkeypatch, min_score=0.5)
        # a high-scoring EVENT is skipped; the first entity/concept above the floor wins
        monkeypatch.setattr(_sym_activation, "find_seed_nodes", AsyncMock(return_value=[
            {"id": 1, "label": "did-a-thing", "node_type": "event", "similarity": 0.9},
            {"id": 2, "label": "architecture", "node_type": "concept", "similarity": 0.61},
        ]))
        assert await resolve_goal_scope_node(object(), [0.1]) == {"scope_node_id": 2, "scope_label": "architecture"}

    @pytest.mark.asyncio
    async def test_anchor_none_when_all_below_floor(self, monkeypatch):
        _scope_on(monkeypatch, min_score=0.5)
        monkeypatch.setattr(_sym_activation, "find_seed_nodes", AsyncMock(return_value=[
            {"id": 3, "label": "weak", "node_type": "entity", "similarity": 0.2},
        ]))
        assert await resolve_goal_scope_node(object(), [0.1]) is None        # young/ambiguous → coarse

    @pytest.mark.asyncio
    async def test_anchor_inherits_parent_when_unresolved(self, monkeypatch):
        _scope_on(monkeypatch, min_score=0.5)
        monkeypatch.setattr(_sym_activation, "find_seed_nodes", AsyncMock(return_value=[]))
        assert await resolve_goal_scope_node(object(), [0.1], parent_scope_node_id=9) == {
            "scope_node_id": 9, "scope_inherited": True}

    @pytest.mark.asyncio
    async def test_anchor_off_by_default(self, monkeypatch):
        monkeypatch.setattr(sym_config.settings, "metacog_scope_source_enabled", False, raising=False)
        seed = AsyncMock(return_value=[{"id": 7, "label": "Spwig", "node_type": "entity", "similarity": 0.9}])
        monkeypatch.setattr(_sym_activation, "find_seed_nodes", seed)
        assert await resolve_goal_scope_node(object(), [0.1]) is None
        seed.assert_not_awaited()                                            # flag off → no seed query

    @pytest.mark.asyncio
    async def test_scoped_eligibility_and_idempotency(self, monkeypatch):
        monkeypatch.setattr(sym_config.settings, "competence_axis", False, raising=False)  # legacy scoped path (axis graduated on 2026-10-08)
        monkeypatch.setattr(sym_config.settings, "metacog_scoped_competence_enabled", True, raising=False)
        bridge = SymbolBridge(make_mock_graph())
        spy = AsyncMock(return_value=True)
        monkeypatch.setattr(bridge, "_record_scoped_capability_from_outcome", spy)
        common = dict(action_type="x", source="s", scope_node_id=7)          # explicit host scope (a node id)
        # eligible ran-success → credited once
        await bridge.record_action_outcome(status="success", outcome_status="success", proposal_id="p1", **common)
        assert spy.await_count == 1
        # duplicate DELIVERY (same proposal_id) → not re-credited
        await bridge.record_action_outcome(status="success", outcome_status="success", proposal_id="p1", **common)
        assert spy.await_count == 1 and bridge._scope_counters["duplicate"] == 1
        # BLOCKED (never ran, coarse status flattened to failure) → ineligible → not credited
        await bridge.record_action_outcome(status="failure", outcome_status="blocked", proposal_id="p2", **common)
        assert spy.await_count == 1 and bridge._scope_counters["ineligible"] == 1
        # ERROR (raised|unknown) → ineligible
        await bridge.record_action_outcome(status="failure", outcome_status="error", proposal_id="p3", **common)
        assert spy.await_count == 1 and bridge._scope_counters["ineligible"] == 2
        # a genuine re-pursuit = NEW proposal_id → a real new sample
        await bridge.record_action_outcome(status="failure", outcome_status="failure", proposal_id="p4", **common)
        assert spy.await_count == 2

    @pytest.mark.asyncio
    async def test_coarse_capability_skips_non_execution(self, monkeypatch):
        """T006: the COARSE capability write folds in an outcome only when the capability
        was actually EXERCISED. blocked (never ran) / error (faulted) are not incompetence
        and must not drag mean_task_success — mirrors the scoped eligibility gate. Success
        CREDIT still tracks the verified coarse status, so a ran-but-unverified action is a
        real failure sample (not a skip, not a spurious success)."""
        monkeypatch.setattr(sym_config.settings, "competence_axis", False, raising=False)  # legacy coarse path (axis graduated on 2026-10-08)
        monkeypatch.setattr(sym_config.settings, "self_capability_enabled", True, raising=False)
        bridge = SymbolBridge(make_mock_graph())
        rec = AsyncMock(return_value=True)
        monkeypatch.setattr("nmem_sym.capability.record_capability_outcome", rec)
        common = dict(action_type="x", source="s")
        # ran + verified → recorded as a success
        await bridge.record_action_outcome(status="success", outcome_status="success", proposal_id="p1", **common)
        assert rec.await_count == 1 and rec.await_args.kwargs["success"] is True
        # ran but failed VERIFICATION (outcome_status success, coarse status failure) → real failure sample
        await bridge.record_action_outcome(status="failure", outcome_status="success", proposal_id="p2", **common)
        assert rec.await_count == 2 and rec.await_args.kwargs["success"] is False
        # BLOCKED (never ran, coarse flattened to failure) → skipped, not a sample
        await bridge.record_action_outcome(status="failure", outcome_status="blocked", proposal_id="p3", **common)
        assert rec.await_count == 2
        # ERROR (raised|unknown) → skipped
        await bridge.record_action_outcome(status="error", outcome_status="error", proposal_id="p4", **common)
        assert rec.await_count == 2
        # a genuine failure that RAN → recorded
        await bridge.record_action_outcome(status="failure", outcome_status="failure", proposal_id="p5", **common)
        assert rec.await_count == 3 and rec.await_args.kwargs["success"] is False

    @pytest.mark.asyncio
    async def test_scope_resolved_from_goal_id(self, monkeypatch):
        monkeypatch.setattr(sym_config.settings, "competence_axis", False, raising=False)  # legacy scoped path (axis graduated on 2026-10-08)
        monkeypatch.setattr(sym_config.settings, "metacog_scoped_competence_enabled", True, raising=False)
        monkeypatch.setattr(sym_config.settings, "metacog_scope_source_enabled", True, raising=False)
        bridge = SymbolBridge(make_mock_graph())
        monkeypatch.setattr(bridge, "_resolve_goal_scope", AsyncMock(return_value=7))
        spy = AsyncMock(return_value=True)
        monkeypatch.setattr(bridge, "_record_scoped_capability_from_outcome", spy)
        # no explicit scope → resolved (to a node id) from goal_id
        await bridge.record_action_outcome(status="success", outcome_status="success",
                                           proposal_id="g1", goal_id=42, action_type="x", source="s")
        bridge._resolve_goal_scope.assert_awaited_once_with(42)
        assert spy.await_count == 1

    @pytest.mark.asyncio
    async def test_scope_source_off_no_resolution(self, monkeypatch):
        monkeypatch.setattr(sym_config.settings, "metacog_scoped_competence_enabled", True, raising=False)
        monkeypatch.setattr(sym_config.settings, "metacog_scope_source_enabled", False, raising=False)
        bridge = SymbolBridge(make_mock_graph())
        res = AsyncMock(return_value=7)
        monkeypatch.setattr(bridge, "_resolve_goal_scope", res)
        spy = AsyncMock(return_value=True)
        monkeypatch.setattr(bridge, "_record_scoped_capability_from_outcome", spy)
        await bridge.record_action_outcome(status="success", outcome_status="success",
                                           proposal_id="g2", goal_id=42, action_type="x", source="s")
        res.assert_not_awaited()          # scope-source off → no goal_id resolution
        assert spy.await_count == 0        # no scope → coarse-only

    @pytest.mark.asyncio
    async def test_follow_merged_node_chases_to_survivor(self, monkeypatch):
        bridge = SymbolBridge(make_mock_graph())
        # node 7 archived → merged_into 9; node 9 live → itself
        bridge._graph.pool.fetchrow = AsyncMock(side_effect=[
            {"archived": True, "merged_into": "9"},
            {"archived": False, "merged_into": None},
        ])
        assert await bridge._follow_merged_node(7) == 9
        # a live node returns itself with a single lookup
        bridge._graph.pool.fetchrow = AsyncMock(return_value={"archived": False, "merged_into": None})
        assert await bridge._follow_merged_node(5) == 5

    @pytest.mark.asyncio
    async def test_merge_scoped_capability_gating(self, monkeypatch):
        pool = AsyncMock()
        pool.execute = AsyncMock()
        monkeypatch.setattr(sym_config.settings, "metacog_scoped_competence_enabled", False, raising=False)
        assert await merge_scoped_capability(pool, 5, 9) is False            # disabled → no-op
        pool.execute.assert_not_awaited()
        monkeypatch.setattr(sym_config.settings, "metacog_scoped_competence_enabled", True, raising=False)
        assert await merge_scoped_capability(pool, 5, 5) is False            # same node → no-op
        assert await merge_scoped_capability(pool, 5, 9) is True             # atomic fold+delete (1 CTE)
        assert pool.execute.await_count == 1


# ── T027: bridge → consolidation read seam ────────────────────────────────────

class TestConsolidatedPatternSeam:
    @pytest.mark.asyncio
    async def test_lookup_is_owner_scoped_and_maps_row(self, monkeypatch):
        monkeypatch.setattr(sym_config.settings, "consolidation_enabled", True)
        b = SymbolBridge(make_mock_graph())
        b._agent_id = "agent_m"
        row = {"situation_key": "search|7", "action_type": "search", "goal_id": 7,
               "kind": "failure", "success_count": 1, "failure_count": 5,
               "mean_task_success": 0.12, "episodes_seen": 6, "description": "d"}
        captured = {}
        async def fake_fetchrow(sql, *args):
            captured["args"] = args
            return row
        b._graph.pool.fetchrow = fake_fetchrow
        pat = await b.consolidated_pattern("search", 7)
        assert pat is not None and pat.kind == "failure" and pat.failure_count == 5
        assert captured["args"][0] == "agent_m"          # agent_id = effective_owner (owner-scoped)
        assert captured["args"][1] == "search|7"          # situation_key

    @pytest.mark.asyncio
    async def test_no_graph_returns_none(self):
        b = SymbolBridge(make_mock_graph())
        b._graph = None
        assert await b.consolidated_pattern("search", 7) is None

    @pytest.mark.asyncio
    async def test_lookup_error_is_fail_open(self, monkeypatch):
        monkeypatch.setattr(sym_config.settings, "consolidation_enabled", True)
        b = SymbolBridge(make_mock_graph())
        async def boom(*a, **k):
            raise RuntimeError("db down")
        b._graph.pool.fetchrow = boom
        assert await b.consolidated_pattern("search", 7) is None   # never raises into the proposer


class TestExecutePlanSeam:
    @pytest.mark.asyncio
    async def test_no_graph_returns_planned_false(self):
        b = SymbolBridge(make_mock_graph())
        b._graph = None
        async def rs(s): return None
        async def je(s, o): return "done"
        r = await b.execute_plan(7, run_step=rs, judge_effect=je)
        assert r["planned"] is False                     # no cognition → caller improvises

    @pytest.mark.asyncio
    async def test_walk_crash_defers_instead_of_planned_false(self, monkeypatch):
        # a mid-walk crash must DEFER (planned True, verdict None), NOT planned=False — else the
        # caller re-improvises the whole objective and redoes already-run steps.
        import nmem_sym.plan_execution as px
        async def boom(*a, **k):
            raise RuntimeError("walk exploded mid-flight")
        monkeypatch.setattr(px, "walk_plan", boom)
        b = SymbolBridge(make_mock_graph())
        async def rs(s): return None
        async def je(s, o): return "done"
        r = await b.execute_plan(7, run_step=rs, judge_effect=je)
        assert r["planned"] is True and r["verdict"] is None   # → PlanStepExecutor defers (infra)


class TestPostmortemMultiOwner:
    """T042: on a SHARED graph only the keeper runs dreamstate, so the keeper's post-mortem pass
    must distil EVERY owner that has undistilled failures — not just its own — else a contributor's
    failures are never post-mortemed. Solo/anonymous behavior stays byte-identical."""

    def _patch_common(self, monkeypatch):
        import nmem_sym.postmortem as pm
        import nmem_sym.gain_budget as gb
        monkeypatch.setattr(sym_config.settings, "postmortem_mode", "active")
        distilled_for = []

        async def fake_distill(pool, embedder, *, backends, model, agent_id="",
                               mode=None, timeout_s=8.0):
            distilled_for.append(agent_id)
            return {"considered": 1, "distilled": 1, "written": 1}

        monkeypatch.setattr(pm, "distill_failures", fake_distill)
        monkeypatch.setattr(gb, "should_run_op", AsyncMock(return_value=True))
        monkeypatch.setattr(gb, "record_op_outcome", AsyncMock(return_value=None))
        return distilled_for

    def _wire_graph(self, b):
        b._graph.vllm_backends = ["http://x"]
        b._graph.vllm_model = "m"
        b._graph.embedder = object()

    @pytest.mark.asyncio
    async def test_keeper_distills_every_owner_with_pending_failures(self, monkeypatch):
        distilled_for = self._patch_common(monkeypatch)
        b = SymbolBridge(make_mock_graph())
        b._agent_id = "keeper"
        self._wire_graph(b)
        # three distinct owners currently have undistilled failing episodes
        b._graph.pool.fetch = AsyncMock(return_value=[
            {"owner_agent": "keeper"}, {"owner_agent": "contribA"}, {"owner_agent": "contribB"}])
        await b._run_postmortem_distillation()
        assert set(distilled_for) == {"keeper", "contribA", "contribB"}

    @pytest.mark.asyncio
    async def test_solo_real_owner_is_identical_single_pass(self, monkeypatch):
        distilled_for = self._patch_common(monkeypatch)
        b = SymbolBridge(make_mock_graph())
        b._agent_id = "agent_m"
        self._wire_graph(b)
        b._graph.pool.fetch = AsyncMock(return_value=[{"owner_agent": "agent_m"}])
        await b._run_postmortem_distillation()
        assert distilled_for == ["agent_m"]                 # one owner → one pass, as before

    @pytest.mark.asyncio
    async def test_owner_loop_is_bounded_and_rotates(self, monkeypatch):
        """The per-cycle owner loop is capped at _POSTMORTEM_MAX_OWNERS_PER_CYCLE with fair
        rotation, so a large hive can't serialize an unbounded number of LLM distill passes per
        keeper cycle; every owner is still covered across successive cycles."""
        import nmem_sym.bridge as bridge_mod
        distilled_for = self._patch_common(monkeypatch)
        monkeypatch.setattr(bridge_mod, "_POSTMORTEM_MAX_OWNERS_PER_CYCLE", 2)  # shrink for the test
        b = SymbolBridge(make_mock_graph())
        b._agent_id = "keeper"
        self._wire_graph(b)
        # five owners with pending failures, stable order (as ORDER BY owner_agent would give)
        five = [{"owner_agent": o} for o in ["o1", "o2", "o3", "o4", "o5"]]
        b._graph.pool.fetch = AsyncMock(return_value=five)

        seen = set()
        for _ in range(3):                                    # ceil(5/2)=3 cycles cover all five
            distilled_for.clear()
            await b._run_postmortem_distillation()
            assert len(distilled_for) <= 2                    # bounded every cycle
            seen |= set(distilled_for)
        assert seen == {"o1", "o2", "o3", "o4", "o5"}         # fair rotation covers everyone

    @pytest.mark.asyncio
    async def test_anonymous_agent_uses_all_undistilled_pass(self, monkeypatch):
        """effective_owner == '' → keep the old single all-undistilled pass (agent_id='') and do
        NOT enumerate owners (byte-identical to pre-T042)."""
        distilled_for = self._patch_common(monkeypatch)
        monkeypatch.setattr(sym_config.settings, "recall_agent_id", "")
        b = SymbolBridge(make_mock_graph())
        b._agent_id = ""                                     # anonymous / legacy
        self._wire_graph(b)
        # would return an owner if queried — assert it is NOT queried for enumeration
        b._graph.pool.fetch = AsyncMock(return_value=[{"owner_agent": "someone"}])
        await b._run_postmortem_distillation()
        assert distilled_for == [""]                          # single all-undistilled pass
        b._graph.pool.fetch.assert_not_awaited()             # no owner enumeration
