"""
Acceptance tests for 0.6.0 Stage E — question-driven hypothesis API.

Stage E's contract from docs/0.6.0-implementation-plan.md:

  1. SymbolGraph.hypothesize(question, shapes=..., max_per_shape=...,
     store=...) is the public API for question-driven generation.
     Activates from the question, runs the requested shape generators,
     returns candidates with seed_query populated.

  2. SymbolBridge.hypothesize_for_query(question, query_id, ...) is
     the host-application entry point. Calls graph.hypothesize, dual-
     writes journal entries immediately (source='question_seeded'),
     surfaces results back through the curiosity channel, returns
     serialised dicts.

  3. Question-seeded hypotheses participate in the closed loop —
     they get test_predicates from the shape generators, the watcher
     accumulates evidence against them, journal-mediated lifespan
     applies (orphaned ones become soft-disputed per Q2 lock).
"""
from unittest.mock import AsyncMock, MagicMock

import pytest

from nmem_sym import hypothesis


# ──────────────────────────────────────────────────────────────
# Stage E.1 — SymbolGraph.hypothesize
# ──────────────────────────────────────────────────────────────


def _make_graph_stub(activated_count: int = 3):
    """Construct a SymbolGraph stand-in with the fields hypothesize()
    reads. Bypasses __init__ which requires a real DB and embedder."""
    from nmem_sym.api import SymbolGraph
    from nmem_sym.activation import ActivatedNode, ActivationResult
    graph = SymbolGraph.__new__(SymbolGraph)
    graph._pool = MagicMock()
    graph._embedder = MagicMock()
    graph.domain = "test"
    graph.vllm_backends = []  # default: no LLM
    graph.vllm_model = None
    graph.edge_types = set()
    activated = []
    for i in range(activated_count):
        activated.append(ActivatedNode(
            id=i+1, label=f"node{i+1}", node_type="concept",
            activation=0.5, hop=1, path=[i+1],
        ))
    result = ActivationResult(
        activated_nodes=activated, query="q",
        elapsed_ms=1.0, total_nodes=activated_count,
        total_edges_traversed=0, hops_reached=1,
        seed_nodes=[], budget_exhausted=False, timeout_hit=False,
    )
    async def fake_activate(self_, q):
        return result
    graph.activate = fake_activate.__get__(graph)
    return graph


class TestSymbolGraphHypothesize:

    @pytest.mark.asyncio
    async def test_empty_question_returns_empty(self):
        graph = _make_graph_stub()
        result = await graph.hypothesize("")
        assert result == []

    @pytest.mark.asyncio
    async def test_no_activation_returns_empty(self):
        graph = _make_graph_stub(activated_count=0)
        result = await graph.hypothesize("why does X happen?")
        assert result == []

    @pytest.mark.asyncio
    async def test_no_llm_fallback_respects_shape_filter(self, monkeypatch):
        """Codex P2 regression (0.7.0 final). Without a vLLM backend
        the fallback path used to unconditionally generate path_bridge
        candidates. A caller asking for shapes=['abductive'] would
        still get path_bridge rows produced (and stored under
        store=True). The fix guards the fallback with an explicit
        `path_bridge in active_shapes` check."""
        graph = _make_graph_stub()

        from nmem_sym.hypothesis import HypothesisCandidate
        pb_candidate = HypothesisCandidate(
            path_node_ids=[1, 2], path_labels=["a", "b"],
            path_edge_types=["causes"], path_edge_ids=[1],
            hop_count=1,
        )

        async def fake_generate(pool, result, **kwargs):
            return [pb_candidate]
        monkeypatch.setattr(
            "nmem_sym.api._generate_hypotheses", fake_generate,
        )

        # Ask only for abductive; no vLLM configured. Fallback must
        # NOT produce path_bridge candidates.
        result = await graph.hypothesize(
            "q", shapes=["abductive"], store=False,
        )
        assert result == [], (
            "no-LLM fallback must respect shape filter — an "
            "abductive-only request must not yield path_bridge rows"
        )

    @pytest.mark.asyncio
    async def test_no_llm_uses_novelty_only(self, monkeypatch):
        """When no vLLM backend is configured, the path falls back to
        the novelty-only generation path. Still returns candidates if
        the cascade produces any."""
        graph = _make_graph_stub()

        # Mock the underlying generate_hypotheses to return one candidate
        from nmem_sym.hypothesis import HypothesisCandidate
        candidate = HypothesisCandidate(
            path_node_ids=[1, 2], path_labels=["a", "b"],
            path_edge_types=["causes"], path_edge_ids=[1],
            hop_count=1, novelty_score=0.5, plausibility=0.5,
            confidence=0.5, description="x causes y",
        )

        async def fake_generate(pool, result, **kwargs):
            return [candidate]

        monkeypatch.setattr(
            "nmem_sym.api._generate_hypotheses", fake_generate,
        )

        # store=False to skip the storage path (pool is a MagicMock)
        result = await graph.hypothesize("question", store=False)
        assert len(result) == 1
        # seed_query must be populated
        assert result[0].seed_query == "question"

    @pytest.mark.asyncio
    async def test_store_false_does_not_persist(self, monkeypatch):
        """Codex P2 (0.6.0 final): store=False must actually skip
        storage. The first draft of hypothesize() called the generators
        which stored internally, then checked the `if store` flag —
        too late. Now the generators receive store=False and
        hypothesize() controls persistence."""
        graph = _make_graph_stub()

        from nmem_sym.hypothesis import HypothesisCandidate
        cand = HypothesisCandidate(
            path_node_ids=[1, 2], path_labels=["a", "b"],
            path_edge_types=[], path_edge_ids=[],
            hop_count=1, description="hyp",
        )
        store_kwargs_seen = []
        async def fake_generate(pool, result, **kwargs):
            store_kwargs_seen.append(kwargs.get("store"))
            return [cand]

        monkeypatch.setattr(
            "nmem_sym.api._generate_hypotheses", fake_generate,
        )

        # Critical: store=False must propagate to the underlying
        # generator, not just be a no-op check at the end.
        result = await graph.hypothesize("q", shapes=["path_bridge"],
                                          store=False)
        assert len(result) == 1
        assert store_kwargs_seen == [False], (
            "hypothesize(store=False) must pass store=False to "
            "_generate_hypotheses so the cascade's internal "
            "store_hypotheses call is skipped"
        )

    @pytest.mark.asyncio
    async def test_respects_max_per_shape(self, monkeypatch):
        """The cap applies per shape — passing max_per_shape=2 means
        no more than 2 from path_bridge and no more than 2 from
        abductive.

        Codex P2 fix (0.6.0 final): the cap is enforced BEFORE
        storage by passing max_results into _generate_hypotheses,
        so the fake generator here must respect that kwarg to
        validate the cap behaviour."""
        graph = _make_graph_stub()

        from nmem_sym.hypothesis import HypothesisCandidate
        many = [
            HypothesisCandidate(
                path_node_ids=[i], path_labels=[f"n{i}"],
                path_edge_types=[], path_edge_ids=[],
                hop_count=1, description=f"hyp{i}",
            )
            for i in range(5)
        ]
        # The new contract: _generate_hypotheses receives max_results
        # and must honor it. Our fake honors it the same way the real
        # one does (slice before return).
        async def fake_generate(pool, result, **kwargs):
            cap = kwargs.get("max_results")
            return many[:cap] if cap is not None else many
        monkeypatch.setattr(
            "nmem_sym.api._generate_hypotheses", fake_generate,
        )

        result = await graph.hypothesize(
            "q", shapes=["path_bridge"], max_per_shape=2, store=False,
        )
        assert len(result) == 2


# ──────────────────────────────────────────────────────────────
# Stage E.2 — SymbolBridge.hypothesize_for_query
# ──────────────────────────────────────────────────────────────


def _make_bridge_for_query():
    from nmem_sym.bridge import SymbolBridge, BridgeStats, BridgeConfig
    bridge = SymbolBridge.__new__(SymbolBridge)
    # Bypassing __init__ means every attribute a helper touches must be set here. `_agent_id`
    # is one: the memory-write paths resolve their agent identity through effective_owner(),
    # and an unset attribute raises AttributeError into a swallowing `except` — which shows up
    # as a helper silently doing nothing rather than as an error.
    bridge._agent_id = ""
    bridge._memory = None
    bridge._graph = MagicMock()
    bridge._stats = BridgeStats()
    # __new__ bypasses __init__, so set the config the exercised paths read (hypothesize_for_query →
    # _goal_relevance consults self._config.curiosity_business_impact_from_goals).
    bridge._config = BridgeConfig()
    return bridge


class TestBridgeHypothesizeForQuery:

    @pytest.mark.asyncio
    async def test_no_candidates_returns_empty(self):
        bridge = _make_bridge_for_query()
        bridge._graph.hypothesize = AsyncMock(return_value=[])
        result = await bridge.hypothesize_for_query("test", "q1")
        assert result == []

    @pytest.mark.asyncio
    async def test_serialises_candidates_with_query_id(self):
        bridge = _make_bridge_for_query()

        from nmem_sym.hypothesis import HypothesisCandidate
        cand = HypothesisCandidate(
            path_node_ids=[1, 2], path_labels=["a", "b"],
            path_edge_types=["causes"], path_edge_ids=[1],
            hop_count=1, hypothesis_type="path_bridge",
            description="X causes Y",
            mechanism="via Z",
            test_description="watch for X then Y",
            plausibility=0.7, confidence=0.5,
            surprise_level="moderate",
        )
        bridge._graph.hypothesize = AsyncMock(return_value=[cand])

        # Stub the dual-write so we can verify it was called
        dual_write_called = []
        async def fake_dual_write():
            dual_write_called.append(True)
        bridge._dual_write_hypothesis_journals = fake_dual_write

        result = await bridge.hypothesize_for_query("question?", "q42")
        assert len(result) == 1
        item = result[0]
        assert item["hypothesis_type"] == "path_bridge"
        assert item["description"] == "X causes Y"
        assert item["mechanism"] == "via Z"
        assert item["test"] == "watch for X then Y"
        assert item["plausibility"] == 0.7
        assert item["query_id"] == "q42"
        assert dual_write_called

    @pytest.mark.asyncio
    async def test_emits_curiosity_when_memory_present(self):
        bridge = _make_bridge_for_query()
        memory = MagicMock()
        memory.cognitive = MagicMock()
        memory.cognitive.emit_curiosity = AsyncMock()
        bridge._memory = memory

        from nmem_sym.hypothesis import HypothesisCandidate
        cand = HypothesisCandidate(
            path_node_ids=[1], path_labels=["a"],
            path_edge_types=[], path_edge_ids=[],
            hop_count=1, description="some hypothesis",
        )
        bridge._graph.hypothesize = AsyncMock(return_value=[cand])

        async def noop():
            pass
        bridge._dual_write_hypothesis_journals = noop

        await bridge.hypothesize_for_query("question?", "q1")
        memory.cognitive.emit_curiosity.assert_awaited()
        call_kwargs = memory.cognitive.emit_curiosity.await_args.kwargs
        assert call_kwargs["trigger_type"] == "question_seeded"

    @pytest.mark.asyncio
    async def test_curiosity_failure_swallowed(self):
        """If curiosity emission fails, the function still returns the
        serialised candidates — observability failure must not lose
        the hypothesis result."""
        bridge = _make_bridge_for_query()
        memory = MagicMock()
        memory.cognitive = MagicMock()
        memory.cognitive.emit_curiosity = AsyncMock(
            side_effect=Exception("event bus down"),
        )
        bridge._memory = memory

        from nmem_sym.hypothesis import HypothesisCandidate
        cand = HypothesisCandidate(
            path_node_ids=[1], path_labels=["a"],
            path_edge_types=[], path_edge_ids=[],
            hop_count=1, description="hyp",
        )
        bridge._graph.hypothesize = AsyncMock(return_value=[cand])

        async def noop():
            pass
        bridge._dual_write_hypothesis_journals = noop

        result = await bridge.hypothesize_for_query("q", "q1")
        assert len(result) == 1
