"""
Acceptance tests for 0.6.0 Stage C — surprise triggers + abductive
generator.

Stage C's contract from docs/0.6.0-implementation-plan.md:

  1. Three surprise event types route into abductive generation:
       hypothesis.disputed       (fired by Stage B's auto-grounder
                                  on N-evidence refutation)
       prediction.failed         (fired by prediction.ground_predictions
                                  on action-observed-but-outcome-absent)
       extraction.contradiction  (fired by extract.run_extraction when
                                  a new triple opposes an existing edge)

  2. generate_abductive_hypotheses takes an observation + a pre-computed
     causal activation result, asks the LLM for candidate causes drawn
     from the activated nodes, stores them with hypothesis_type='abductive'
     and surprise_source populated.

  3. The bridge wires the three events to the generator via
     _on_surprise_event, with per-event-kind rate limiting
     (HYPOTHESIS_ABDUCTIVE_MAX_PER_HOUR default 20).

  4. Contradiction detection uses CONTRADICTING_EDGE_PAIRS symmetrically
     — opposing-polarity pairs fire regardless of insertion order.

These tests use mocks for the LLM, pool, and embedder — no real network
or DB access.
"""
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from nmem_sym import config, hypothesis


# ──────────────────────────────────────────────────────────────
# Stage C.1 — Abductive generator
# ──────────────────────────────────────────────────────────────


def _activation_result(nodes):
    result = MagicMock()
    result.activated_nodes = nodes
    result.query = "observation text"
    result.seed_nodes = []
    return result


def _activated_node(*, id, label, node_type="concept", activation=0.8):
    n = MagicMock()
    n.id = id
    n.label = label
    n.node_type = node_type
    n.activation = activation
    return n


class _AbductivePool:
    def __init__(self):
        self.causal_edges_by_source: dict[int, list[dict]] = {}
        self.insert_args: list = []

    async def fetch(self, sql, *args):
        if "FROM symbol_edges" in sql and "source_id = $1" in sql:
            return self.causal_edges_by_source.get(args[0], [])
        return []

    async def fetchrow(self, sql, *args):
        if "INSERT INTO symbol_hypotheses" in sql:
            self.insert_args.append(args)
            return {"id": len(self.insert_args)}
        return None

    async def fetchval(self, sql, *args):
        return 0


class TestAbductiveGenerator:

    @pytest.mark.asyncio
    async def test_no_llm_returns_empty(self):
        """Abductive requires LLM — no useful output without it. Unlike
        path_bridge, there's no novelty-only fallback."""
        result = _activation_result([_activated_node(id=1, label="X")])
        stored = await hypothesis.generate_abductive_hypotheses(
            MagicMock(), result,
            {"kind": "hypothesis_disputed", "description": "test"},
            client=None, backend_url=None, model=None,
        )
        assert stored == []

    @pytest.mark.asyncio
    async def test_empty_activation_returns_empty(self):
        result = _activation_result([])
        stored = await hypothesis.generate_abductive_hypotheses(
            MagicMock(), result,
            {"kind": "hypothesis_disputed", "description": "test"},
            client=MagicMock(), backend_url="http://x", model="m",
        )
        assert stored == []

    @pytest.mark.asyncio
    async def test_no_candidate_causes_returns_empty(self):
        """Activated nodes without outgoing causal edges aren't
        candidate causes — they can't produce the observation."""
        pool = _AbductivePool()
        # No causal edges populated → no candidates
        result = _activation_result([_activated_node(id=1, label="X")])
        stored = await hypothesis.generate_abductive_hypotheses(
            pool, result,
            {"kind": "hypothesis_disputed", "description": "test"},
            client=MagicMock(), backend_url="http://x", model="m",
        )
        assert stored == []

    @pytest.mark.asyncio
    async def test_happy_path_stores_abductive_hypothesis(self, monkeypatch):
        """End-to-end with mocked LLM returning two candidate causes."""
        pool = _AbductivePool()
        pool.causal_edges_by_source = {
            1: [{"edge_type": "causes", "target_id": 99}],
            2: [{"edge_type": "triggers", "target_id": 99}],
        }
        nodes = [
            _activated_node(id=1, label="cause_one", activation=0.9),
            _activated_node(id=2, label="cause_two", activation=0.7),
        ]
        result = _activation_result(nodes)

        # Mock the LLM response
        llm_response = {
            "candidates": [
                {
                    "hypothesis": "cause_one drove the unexpected outcome",
                    "anchor_concept": "cause_one",
                    "mechanism": "cause_one activates pathway X",
                    "test": "see if Y appears alongside cause_one",
                    "surprise_level": "moderate",
                    "plausibility": 0.7,
                    "test_predicate": {
                        "kind": "ltm_observation",
                        "anchors": ["cause_one", "outcome"],
                        "watch_for": "cause_one preceded outcome",
                        "polarity": "confirms",
                        "ltm_query_hint": "cause_one outcome",
                    },
                },
                {
                    "hypothesis": "cause_two also a candidate",
                    "anchor_concept": "cause_two",
                    "mechanism": "alternate route via Z",
                    "test": "Z markers",
                    "surprise_level": "high",
                    "plausibility": 0.5,
                    "test_predicate": {
                        "kind": "ltm_observation",
                        "anchors": ["cause_two", "outcome"],
                        "watch_for": "cause_two precedes outcome",
                        "polarity": "confirms",
                        "ltm_query_hint": "cause_two outcome",
                    },
                },
            ]
        }

        client = MagicMock()
        resp = MagicMock()
        resp.json = MagicMock(return_value={
            "choices": [{"message": {"content": json.dumps(llm_response)}}],
        })
        resp.raise_for_status = MagicMock()
        client.post = AsyncMock(return_value=resp)

        stored = await hypothesis.generate_abductive_hypotheses(
            pool, result,
            {"kind": "hypothesis_disputed", "hypothesis_id": 42,
             "description": "claim X was disputed"},
            client=client, backend_url="http://vllm", model="qwen3",
            max_hypotheses=2,
        )

        assert len(stored) == 2
        # Both candidates use hypothesis_type='abductive'
        assert all(c.hypothesis_type == "abductive" for c in stored)
        # surprise_source populated with the lineage
        for c in stored:
            assert c.surprise_source["kind"] == "hypothesis_disputed"
            assert c.surprise_source["hypothesis_id"] == 42
        # And persisted (insert args captured)
        assert len(pool.insert_args) == 2

    @pytest.mark.asyncio
    async def test_llm_picks_non_candidate_concept_is_dropped(self):
        """The LLM may hallucinate a cause not in the candidate list.
        Drop those rather than inventing node IDs."""
        pool = _AbductivePool()
        pool.causal_edges_by_source = {1: [{"edge_type": "causes"}]}
        nodes = [_activated_node(id=1, label="real_cause")]
        result = _activation_result(nodes)

        llm_response = {
            "candidates": [
                {
                    "hypothesis": "fabricated cause",
                    "anchor_concept": "doesnt_exist_in_graph",
                    "mechanism": "made up",
                    "test": "x",
                    "surprise_level": "high",
                    "plausibility": 0.9,
                    "test_predicate": {"kind": "ltm_observation",
                                       "anchors": ["x", "y"],
                                       "watch_for": "x", "polarity": "confirms",
                                       "ltm_query_hint": "x"},
                },
            ]
        }

        client = MagicMock()
        resp = MagicMock()
        resp.json = MagicMock(return_value={
            "choices": [{"message": {"content": json.dumps(llm_response)}}],
        })
        resp.raise_for_status = MagicMock()
        client.post = AsyncMock(return_value=resp)

        stored = await hypothesis.generate_abductive_hypotheses(
            pool, result,
            {"kind": "hypothesis_disputed", "description": "test"},
            client=client, backend_url="http://vllm", model="qwen3",
        )
        assert stored == []
        assert pool.insert_args == []

    @pytest.mark.asyncio
    async def test_llm_failure_returns_empty(self):
        """LLM exception isolated — no partial state."""
        pool = _AbductivePool()
        pool.causal_edges_by_source = {1: [{"edge_type": "causes"}]}
        result = _activation_result([_activated_node(id=1, label="X")])

        client = MagicMock()
        client.post = AsyncMock(side_effect=Exception("LLM offline"))

        stored = await hypothesis.generate_abductive_hypotheses(
            pool, result,
            {"kind": "hypothesis_disputed", "description": "test"},
            client=client, backend_url="http://vllm", model="qwen3",
        )
        assert stored == []
        assert pool.insert_args == []


# ──────────────────────────────────────────────────────────────
# Stage C.2 — Contradiction detection
# ──────────────────────────────────────────────────────────────


class TestContradictionDetection:

    @pytest.mark.asyncio
    async def test_finds_opposing_causes_prevents(self):
        from nmem_sym.extract import _find_opposing_edge
        pool = MagicMock()
        pool.fetchrow = AsyncMock(return_value={
            "id": 999, "edge_type": "prevents",
        })
        result = await _find_opposing_edge(
            pool, source_id=1, target_id=2, new_edge_type="causes",
        )
        assert result is not None
        assert result["edge_type"] == "prevents"
        # The SQL must have queried for the opposite ('prevents')
        called_args = pool.fetchrow.await_args.args
        assert "causes" not in called_args[3] or "prevents" in called_args[3]

    @pytest.mark.asyncio
    async def test_pair_is_symmetric(self):
        """Insertion order shouldn't matter — if the pair (a, b) is
        in CONTRADICTING_EDGE_PAIRS, both 'new=a, existing=b' AND
        'new=b, existing=a' should fire."""
        from nmem_sym.extract import _find_opposing_edge
        pool = MagicMock()
        pool.fetchrow = AsyncMock(return_value={
            "id": 999, "edge_type": "causes",
        })
        result = await _find_opposing_edge(
            pool, source_id=1, target_id=2, new_edge_type="prevents",
        )
        assert result is not None
        assert result["edge_type"] == "causes"

    @pytest.mark.asyncio
    async def test_no_opposing_returns_none(self):
        from nmem_sym.extract import _find_opposing_edge
        pool = MagicMock()
        pool.fetchrow = AsyncMock(return_value=None)
        result = await _find_opposing_edge(
            pool, source_id=1, target_id=2, new_edge_type="causes",
        )
        assert result is None

    @pytest.mark.asyncio
    async def test_unrecognized_edge_type_skips_check(self):
        """An edge type not in any CONTRADICTING_EDGE_PAIRS row → no
        DB query, return None immediately."""
        from nmem_sym.extract import _find_opposing_edge
        pool = MagicMock()
        pool.fetchrow = AsyncMock()
        result = await _find_opposing_edge(
            pool, source_id=1, target_id=2, new_edge_type="related_to",
        )
        assert result is None
        pool.fetchrow.assert_not_awaited()

    def test_contradicting_pairs_have_causal_opposites(self):
        """Sanity check on the config — the obvious medical/scientific
        opposites are present."""
        pairs = config.CONTRADICTING_EDGE_PAIRS
        # Convert to symmetric set for membership check
        flat = {tuple(sorted(p)) for p in pairs}
        for a, b in [
            ("causes", "prevents"),
            ("increases_risk", "decreases_risk"),
            ("triggers", "resolves"),
        ]:
            assert tuple(sorted([a, b])) in flat, (
                f"({a}, {b}) must be in CONTRADICTING_EDGE_PAIRS"
            )


# ──────────────────────────────────────────────────────────────
# Stage C.3 — Rate limit
# ──────────────────────────────────────────────────────────────


class TestAbductiveRateLimit:

    @pytest.mark.asyncio
    async def test_count_recent_abductive_uses_source_kind(self):
        from nmem_sym.hypothesis import count_recent_abductive
        pool = MagicMock()
        pool.fetchval = AsyncMock(return_value=15)
        result = await count_recent_abductive(pool, "prediction_failed")
        assert result == 15
        # The SQL must filter by source kind via JSONB containment
        sql = pool.fetchval.await_args.args[0]
        assert "surprise_source" in sql
        assert "kind" in sql

    @pytest.mark.asyncio
    async def test_count_failure_returns_zero(self):
        """If the count query fails, the rate-limiter must not block
        new abductive generation — better to generate than to silently
        drop signals."""
        from nmem_sym.hypothesis import count_recent_abductive
        pool = MagicMock()
        pool.fetchval = AsyncMock(side_effect=Exception("DB down"))
        result = await count_recent_abductive(pool, "prediction_failed")
        assert result == 0


# ──────────────────────────────────────────────────────────────
# Stage C.4 — Bridge surprise event routing
# ──────────────────────────────────────────────────────────────


def _make_bridge():
    """Same pattern as Stage A's tests — instantiate via __new__."""
    from nmem_sym.bridge import SymbolBridge, BridgeStats
    bridge = SymbolBridge.__new__(SymbolBridge)
    # Bypassing __init__ means every attribute a helper touches must be set here. `_agent_id`
    # is one: the memory-write paths resolve their agent identity through effective_owner(),
    # and an unset attribute raises AttributeError into a swallowing `except` — which shows up
    # as a helper silently doing nothing rather than as an error.
    bridge._agent_id = ""
    bridge._memory = None
    bridge._graph = MagicMock()
    bridge._graph.pool = MagicMock()
    bridge._stats = BridgeStats()
    return bridge


class TestBridgeSurpriseRouting:

    def test_unknown_event_type_returns_none(self, monkeypatch):
        """Non-surprise events return None — the drive_emit scheduler
        ignores them (no task created)."""
        monkeypatch.setattr(config.settings, "hypothesis_abductive_enabled", True)
        bridge = _make_bridge()
        result = bridge._on_surprise_event("dreamstate.complete", {})
        assert result is None

    def test_surprise_handler_registered_when_drives_disabled(self, monkeypatch):
        """Codex P2 (0.7.0 final): abductive generation is independent
        of drives. The surprise handler must be registered even when
        NMEM_SYM_DRIVES_ENABLED=0 (the default) so
        prediction.failed / hypothesis.disputed / extraction.contradiction
        actually reach the abductive generator.

        Pre-fix, the registration was inside `if DRIVES_ENABLED:` — on
        default deployments (drives off, abductive on), surprise events
        fired but no handler listened."""
        monkeypatch.setattr(config.settings, "drives_enabled", False)
        monkeypatch.setattr(config.settings, "hypothesis_abductive_enabled", True)

        from nmem_sym.bridge import SymbolBridge, BridgeConfig, BridgeStats
        import nmem_sym.drive_events as drive_events_mod

        # Isolate the handler registry across tests
        original_handlers = list(drive_events_mod._handlers)
        drive_events_mod._handlers.clear()
        try:
            bridge = SymbolBridge.__new__(SymbolBridge)
            bridge._config = BridgeConfig()
            bridge._stats = BridgeStats()
            bridge._graph = MagicMock()
            bridge._memory = None
            bridge._connected = False
            bridge._drives = None
            bridge._emotion = None
            bridge._temporal = None
            bridge._plugins = {}
            bridge._activation_params = {}
            bridge._post_dreamstate_hooks = []

            # Build a memory stub with the minimum surface connect() reads
            mem = MagicMock()
            mem.on = MagicMock(return_value=lambda fn: fn)
            mem.consolidation.register_full_cycle_step = MagicMock()
            mem.consolidation.register_nightly_step = MagicMock()

            bridge.connect(mem)

            # The surprise handler must be registered even with drives off
            assert bridge._on_surprise_event in drive_events_mod._handlers
        finally:
            drive_events_mod._handlers[:] = original_handlers

    def test_disabled_flag_disables_routing(self, monkeypatch):
        """When the env var is off, the handler is a no-op even for
        surprise events."""
        monkeypatch.setattr(config.settings, "hypothesis_abductive_enabled", False)
        bridge = _make_bridge()
        result = bridge._on_surprise_event(
            "hypothesis.disputed", {"hypothesis_id": 1},
        )
        assert result is None

    def test_surprise_event_returns_coroutine(self, monkeypatch):
        """When enabled, surprise events return a coroutine the
        scheduler will create_task on."""
        import asyncio
        monkeypatch.setattr(config.settings, "hypothesis_abductive_enabled", True)
        bridge = _make_bridge()
        result = bridge._on_surprise_event(
            "hypothesis.disputed", {"hypothesis_id": 1},
        )
        assert result is not None
        assert asyncio.iscoroutine(result)
        # Clean up the unscheduled coroutine
        result.close()

    @pytest.mark.asyncio
    async def test_disputed_trigger_fetches_hypothesis(self, monkeypatch):
        """_trigger_abductive_for_disputed must fetch the disputed
        hypothesis's description before running abductive."""
        monkeypatch.setattr(config.settings, "hypothesis_abductive_max_per_hour", 100)
        bridge = _make_bridge()

        bridge._graph.pool = MagicMock()
        bridge._graph.pool.fetchrow = AsyncMock(return_value={
            "description": "X causes Y", "domain_context": "physics",
        })
        bridge._graph.pool.fetchval = AsyncMock(return_value=0)

        run_calls = []
        async def fake_run_abductive(observation, domain):
            run_calls.append((observation, domain))
        bridge._run_abductive = fake_run_abductive

        await bridge._trigger_abductive_for_disputed({"hypothesis_id": 42})

        assert run_calls
        observation, domain = run_calls[0]
        assert observation["kind"] == "hypothesis_disputed"
        assert observation["hypothesis_id"] == 42
        assert "X causes Y" in observation["description"]
        assert domain == "physics"

    @pytest.mark.asyncio
    async def test_disputed_trigger_no_description_skips(self, monkeypatch):
        monkeypatch.setattr(config.settings, "hypothesis_abductive_max_per_hour", 100)
        bridge = _make_bridge()

        bridge._graph.pool.fetchrow = AsyncMock(return_value={
            "description": "", "domain_context": None,
        })
        bridge._graph.pool.fetchval = AsyncMock(return_value=0)

        run_calls = []
        async def fake_run_abductive(observation, domain):
            run_calls.append((observation, domain))
        bridge._run_abductive = fake_run_abductive

        await bridge._trigger_abductive_for_disputed({"hypothesis_id": 42})
        assert run_calls == []

    @pytest.mark.asyncio
    async def test_rate_limit_blocks_over_quota(self, monkeypatch):
        """When count_recent_abductive >= HYPOTHESIS_ABDUCTIVE_MAX_PER_HOUR,
        the trigger short-circuits and doesn't call _run_abductive."""
        monkeypatch.setattr(config.settings, "hypothesis_abductive_max_per_hour", 5)
        bridge = _make_bridge()

        bridge._graph.pool.fetchval = AsyncMock(return_value=5)  # at quota

        run_calls = []
        async def fake_run_abductive(observation, domain):
            run_calls.append((observation, domain))
        bridge._run_abductive = fake_run_abductive

        await bridge._trigger_abductive_for_disputed({"hypothesis_id": 42})
        assert run_calls == [], (
            "rate limit must short-circuit before fetching the hypothesis"
        )

    @pytest.mark.asyncio
    async def test_prediction_failed_trigger(self, monkeypatch):
        monkeypatch.setattr(config.settings, "hypothesis_abductive_max_per_hour", 100)
        bridge = _make_bridge()

        bridge._graph.pool.fetchrow = AsyncMock(return_value={
            "action_description": "metformin daily",
            "outcome_label": "glucose normalised",
        })
        bridge._graph.pool.fetchval = AsyncMock(return_value=0)

        run_calls = []
        async def fake_run_abductive(observation, domain):
            run_calls.append((observation, domain))
        bridge._run_abductive = fake_run_abductive

        await bridge._trigger_abductive_for_prediction_failed(
            {"prediction_id": 7},
        )
        assert run_calls
        obs = run_calls[0][0]
        assert obs["kind"] == "prediction_failed"
        assert obs["prediction_id"] == 7
        assert "metformin daily" in obs["description"]
        assert "glucose normalised" in obs["description"]

    @pytest.mark.asyncio
    async def test_contradiction_trigger(self, monkeypatch):
        monkeypatch.setattr(config.settings, "hypothesis_abductive_max_per_hour", 100)
        bridge = _make_bridge()
        bridge._graph.pool.fetchval = AsyncMock(return_value=0)

        run_calls = []
        async def fake_run_abductive(observation, domain):
            run_calls.append((observation, domain))
        bridge._run_abductive = fake_run_abductive

        await bridge._trigger_abductive_for_contradiction({
            "subject_label": "metformin",
            "object_label": "weight_gain",
            "new_edge_type": "prevents",
            "existing_edge_type": "causes",
        })
        assert run_calls
        obs = run_calls[0][0]
        assert obs["kind"] == "extraction_contradiction"
        assert "metformin" in obs["description"]
        assert "prevents" in obs["description"]
        assert "causes" in obs["description"]
