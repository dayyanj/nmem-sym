"""
Acceptance tests for 0.7.0 Stage D — MCP tools.

Stage D's contract from docs/0.7.0-implementation-plan.md:

  Seven tools registered under nmem's blended `memory_*` namespace,
  all returning JSON strings (matches nmem convention per user Q8).

  Each tool is a thin adapter — no new business logic — over the
  existing SymbolGraph / SymbolBridge / hypothesis module API.

  Every tool degrades gracefully when state is disabled:
  returns `{"reason": "nmem-sym not wired"}` (or the tool-specific
  equivalent) instead of raising.

Tools tested here call the module-level implementations directly.
The FastMCP registration path is tested by asserting register()
returns the expected tool names and calls mcp.tool() the right
number of times.
"""
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from nmem_sym import mcp_tools


def _disabled_state():
    return MagicMock(enabled=False, graph=None, bridge=None)


def _wired_state():
    """Build an enabled WiredState with mocked graph + bridge."""
    state = MagicMock()
    state.enabled = True
    state.graph = MagicMock()
    state.graph.pool = MagicMock()
    state.bridge = MagicMock()
    return state


# ──────────────────────────────────────────────────────────────
# Stage D.1 — Serialisation contract
# ──────────────────────────────────────────────────────────────


class TestSerialisation:

    def test_dumps_handles_datetime(self):
        import datetime
        s = mcp_tools._dumps({"when": datetime.datetime(2026, 7, 16, 12, 0)})
        assert "2026-07-16T12:00:00" in s

    def test_dumps_handles_set(self):
        s = mcp_tools._dumps({"types": {"causes", "prevents"}})
        # Sorted list
        data = json.loads(s)
        assert data["types"] == ["causes", "prevents"]

    def test_dumps_handles_unknown_via_str(self):
        class Weird:
            def __str__(self):
                return "weird-value"
        s = mcp_tools._dumps({"x": Weird()})
        assert "weird-value" in s


# ──────────────────────────────────────────────────────────────
# Stage D.2 — memory_augment
# ──────────────────────────────────────────────────────────────


class TestMemoryAugment:

    @pytest.mark.asyncio
    async def test_disabled_returns_reason(self):
        result = json.loads(await mcp_tools._memory_augment(_disabled_state(), "q"))
        assert result["context"] == ""
        assert "reason" in result

    @pytest.mark.asyncio
    async def test_happy_path_calls_bridge_augment_search(self):
        state = _wired_state()
        state.bridge.augment_search = AsyncMock(return_value="activated context text")
        result = json.loads(await mcp_tools._memory_augment(state, "test query"))
        assert result["context"] == "activated context text"
        assert result["query"] == "test query"
        state.bridge.augment_search.assert_awaited_once_with("test query")

    @pytest.mark.asyncio
    async def test_augment_failure_swallowed(self):
        state = _wired_state()
        state.bridge.augment_search = AsyncMock(side_effect=RuntimeError("oops"))
        result = json.loads(await mcp_tools._memory_augment(state, "q"))
        assert result["context"] == ""
        assert "error" in result


# ──────────────────────────────────────────────────────────────
# Stage D.3 — memory_hypothesize
# ──────────────────────────────────────────────────────────────


class TestMemoryHypothesize:

    @pytest.mark.asyncio
    async def test_disabled(self):
        result = json.loads(await mcp_tools._memory_hypothesize(_disabled_state(), "q"))
        assert result["candidates"] == []

    @pytest.mark.asyncio
    async def test_empty_question(self):
        result = json.loads(await mcp_tools._memory_hypothesize(_wired_state(), ""))
        assert result["candidates"] == []
        assert "empty" in result["reason"]

    @pytest.mark.asyncio
    async def test_wraps_bridge_hypothesize_for_query_when_storing(self):
        state = _wired_state()
        state.bridge.hypothesize_for_query = AsyncMock(return_value=[
            {"hypothesis_type": "abductive", "description": "X causes Y",
             "mechanism": "via Z", "test": "watch Y",
             "plausibility": 0.7, "confidence": 0.5,
             "surprise_level": "moderate", "query_id": None},
        ])
        result = json.loads(await mcp_tools._memory_hypothesize(
            state, "why does X happen?", store=True,
        ))
        assert len(result["candidates"]) == 1
        assert result["candidates"][0]["hypothesis_type"] == "abductive"

    @pytest.mark.asyncio
    async def test_store_false_uses_graph_hypothesize(self):
        """store=False path: pass through graph.hypothesize with
        store=False so no rows are persisted."""
        state = _wired_state()
        cand = MagicMock()
        cand.hypothesis_type = "path_bridge"
        cand.description = "hyp"
        cand.mechanism = "m"
        cand.test_description = "t"
        cand.plausibility = 0.5
        cand.confidence = 0.3
        cand.surprise_level = "moderate"
        cand.path_labels = ["a", "b"]
        cand.seed_query = "question"

        state.bridge.hypothesize_for_query = AsyncMock(return_value=[])
        state.graph.hypothesize = AsyncMock(return_value=[cand])

        result = json.loads(await mcp_tools._memory_hypothesize(
            state, "q", store=False,
        ))
        assert len(result["candidates"]) == 1
        state.graph.hypothesize.assert_awaited_once()
        # Verify store=False was passed
        assert state.graph.hypothesize.await_args.kwargs["store"] is False

    @pytest.mark.asyncio
    async def test_store_false_does_not_call_bridge(self):
        """Codex P2 regression (0.7.0 Stage D). The first draft
        called bridge.hypothesize_for_query FIRST and then overwrote
        results from graph.hypothesize(store=False). But
        hypothesize_for_query internally calls graph.hypothesize with
        store=True AND emits journal/curiosity side effects — so the
        supposedly non-storing MCP request still persisted rows before
        the dry-run replaced the return value. Branching on `store`
        BEFORE choosing the code path is the fix."""
        state = _wired_state()
        state.bridge.hypothesize_for_query = AsyncMock(return_value=[])
        state.graph.hypothesize = AsyncMock(return_value=[])

        await mcp_tools._memory_hypothesize(state, "q", store=False)

        # Bridge method (which stores + emits side effects) must NOT
        # have been called
        state.bridge.hypothesize_for_query.assert_not_called()
        # Graph method WAS called with store=False
        state.graph.hypothesize.assert_awaited_once()
        assert state.graph.hypothesize.await_args.kwargs["store"] is False


# ──────────────────────────────────────────────────────────────
# Stage D.4 — memory_hypothesis_stats
# ──────────────────────────────────────────────────────────────


class TestMemoryHypothesisStats:

    @pytest.mark.asyncio
    async def test_disabled(self):
        result = json.loads(await mcp_tools._memory_hypothesis_stats(_disabled_state()))
        assert "reason" in result

    @pytest.mark.asyncio
    async def test_returns_stats(self):
        state = _wired_state()
        state.graph.hypothesis_stats = AsyncMock(return_value={
            "total": 100, "by_type": {"path_bridge": 60, "abductive": 40},
            "hit_rate_v06": 0.7, "competition_count": 5,
        })
        result = json.loads(await mcp_tools._memory_hypothesis_stats(state))
        assert result["total"] == 100
        assert result["hit_rate_v06"] == 0.7


# ──────────────────────────────────────────────────────────────
# Stage D.5 — memory_hypothesis_list
# ──────────────────────────────────────────────────────────────


class TestMemoryHypothesisList:

    @pytest.mark.asyncio
    async def test_disabled(self):
        result = json.loads(await mcp_tools._memory_hypothesis_list(_disabled_state()))
        assert result["hypotheses"] == []

    @pytest.mark.asyncio
    async def test_no_filters_returns_recent(self):
        state = _wired_state()
        state.graph.pool.fetch = AsyncMock(return_value=[
            {"id": 1, "hypothesis_type": "path_bridge", "description": "h1",
             "status": "speculative", "plausibility": 0.7},
            {"id": 2, "hypothesis_type": "abductive", "description": "h2",
             "status": "grounded", "plausibility": 0.9},
        ])
        result = json.loads(await mcp_tools._memory_hypothesis_list(state))
        assert len(result["hypotheses"]) == 2

    @pytest.mark.asyncio
    async def test_status_filter_added_to_sql(self):
        state = _wired_state()
        state.graph.pool.fetch = AsyncMock(return_value=[])
        await mcp_tools._memory_hypothesis_list(state, status="grounded")
        sql = state.graph.pool.fetch.await_args.args[0]
        args = state.graph.pool.fetch.await_args.args[1:]
        assert "status = $1" in sql
        assert "grounded" in args

    @pytest.mark.asyncio
    async def test_type_filter_added(self):
        state = _wired_state()
        state.graph.pool.fetch = AsyncMock(return_value=[])
        await mcp_tools._memory_hypothesis_list(state, hypothesis_type="abductive")
        sql = state.graph.pool.fetch.await_args.args[0]
        args = state.graph.pool.fetch.await_args.args[1:]
        assert "hypothesis_type" in sql
        assert "abductive" in args

    @pytest.mark.asyncio
    async def test_limit_capped(self):
        state = _wired_state()
        state.graph.pool.fetch = AsyncMock(return_value=[])
        await mcp_tools._memory_hypothesis_list(state, limit=99999)
        # Limit is the LAST positional arg (after any filter args)
        args = state.graph.pool.fetch.await_args.args[1:]
        assert 100 in args, "limit must be capped at 100"


# ──────────────────────────────────────────────────────────────
# Stage D.6 — memory_hypothesis_explain
# ──────────────────────────────────────────────────────────────


class TestMemoryHypothesisExplain:

    @pytest.mark.asyncio
    async def test_disabled(self):
        result = json.loads(await mcp_tools._memory_hypothesis_explain(
            _disabled_state(), 42,
        ))
        assert "reason" in result

    @pytest.mark.asyncio
    async def test_returns_full_lineage(self):
        state = _wired_state()
        state.graph.pool.fetchrow = AsyncMock(return_value={
            "id": 42, "hypothesis_type": "path_bridge",
            "description": "hyp", "status": "speculative",
            "path_nodes": [1, 2, 3], "evidence_ids": [700, 701],
        })
        result = json.loads(await mcp_tools._memory_hypothesis_explain(state, 42))
        assert result["hypothesis"]["id"] == 42
        assert result["hypothesis"]["path_nodes"] == [1, 2, 3]

    @pytest.mark.asyncio
    async def test_not_found(self):
        state = _wired_state()
        state.graph.pool.fetchrow = AsyncMock(return_value=None)
        result = json.loads(await mcp_tools._memory_hypothesis_explain(state, 99999))
        assert result["error"] == "not_found"

    @pytest.mark.asyncio
    async def test_jsonb_fields_decoded_not_double_encoded(self):
        # T093: the graph pool has no jsonb codec, so asyncpg returns JSONB
        # columns as raw JSON *strings*. Without decoding, _dumps re-escapes
        # them and the agent receives unparseable strings. Simulate that
        # codec-less return and assert the lineage fields come back structured.
        state = _wired_state()
        state.graph.pool.fetchrow = AsyncMock(return_value={
            "id": 7, "hypothesis_type": "path_bridge",
            "description": "hyp", "status": "speculative",
            # JSONB columns as strings (what the codec-less pool yields):
            "path_nodes": "[1, 2, 3]",
            "path_edges": "[10, 11]",
            "evidence_ids": "[700, 701]",
            "grounded_by": "[42]",
            "competes_with": "[8, 9]",
            "seed_node_ids": "[5]",
            "test_predicate": '{"op": "co_occurs", "window": 3}',
            "surprise_source": '{"kind": "prediction_error"}',
            # non-JSONB scalar left as-is:
            "seed_query": "why do X and Y co-occur",
            "posterior": 0.42,
        })
        result = json.loads(await mcp_tools._memory_hypothesis_explain(state, 7))
        h = result["hypothesis"]
        assert h["path_nodes"] == [1, 2, 3]
        assert h["path_edges"] == [10, 11]
        assert h["evidence_ids"] == [700, 701]
        assert h["grounded_by"] == [42]
        assert h["competes_with"] == [8, 9]
        assert h["seed_node_ids"] == [5]
        assert h["test_predicate"] == {"op": "co_occurs", "window": 3}
        assert h["surprise_source"] == {"kind": "prediction_error"}
        # scalars untouched
        assert h["seed_query"] == "why do X and Y co-occur"
        assert h["posterior"] == 0.42

    @pytest.mark.asyncio
    async def test_jsonb_decode_tolerates_already_decoded_and_nulls(self):
        # Idempotent: if a future codec (or a different pool) returns
        # already-decoded values or NULLs, decoding must not raise or corrupt.
        state = _wired_state()
        state.graph.pool.fetchrow = AsyncMock(return_value={
            "id": 8, "path_nodes": [1, 2],        # already a list
            "evidence_ids": None,                  # NULL JSONB
            "test_predicate": {"op": "x"},         # already a dict
        })
        result = json.loads(await mcp_tools._memory_hypothesis_explain(state, 8))
        h = result["hypothesis"]
        assert h["path_nodes"] == [1, 2]
        assert h["evidence_ids"] is None
        assert h["test_predicate"] == {"op": "x"}


# ──────────────────────────────────────────────────────────────
# Stage D.7 — memory_hypothesis_evaluate (Q9 verdict semantics)
# ──────────────────────────────────────────────────────────────


class TestMemoryHypothesisEvaluate:

    @pytest.mark.asyncio
    async def test_disabled_returns_skipped(self):
        result = json.loads(await mcp_tools._memory_hypothesis_evaluate(
            _disabled_state(), 1, "confirms",
        ))
        assert result["outcome"] == "skipped"

    @pytest.mark.asyncio
    async def test_invalid_verdict(self):
        result = json.loads(await mcp_tools._memory_hypothesis_evaluate(
            _wired_state(), 1, "hopeful",
        ))
        assert result["outcome"] == "invalid_verdict"
        assert "expected" in result

    @pytest.mark.asyncio
    async def test_confirms_routes_through_observe_evidence(self):
        state = _wired_state()
        state.graph.observe_hypothesis_evidence = AsyncMock(return_value=999)
        result = json.loads(await mcp_tools._memory_hypothesis_evaluate(
            state, 42, "confirms", notes="looks right",
        ))
        assert result["outcome"] == "recorded"
        assert result["ltm_id"] == 999
        assert result["verdict"] == "confirms"
        # Called with supports=True and hypothesis_id
        state.graph.observe_hypothesis_evidence.assert_awaited_once()
        call = state.graph.observe_hypothesis_evidence.await_args
        assert call.kwargs["supports"] is True
        assert call.kwargs["hypothesis_id"] == 42
        assert "looks right" in call.kwargs["evidence_description"]

    @pytest.mark.asyncio
    async def test_refutes_routes_with_supports_false(self):
        state = _wired_state()
        state.graph.observe_hypothesis_evidence = AsyncMock(return_value=1000)
        await mcp_tools._memory_hypothesis_evaluate(
            state, 42, "refutes",
        )
        call = state.graph.observe_hypothesis_evidence.await_args
        assert call.kwargs["supports"] is False

    @pytest.mark.asyncio
    async def test_decisive_confirm_transitions_directly(self):
        state = _wired_state()
        state.graph.update_hypothesis = AsyncMock()
        result = json.loads(await mcp_tools._memory_hypothesis_evaluate(
            state, 42, "decisive_confirm",
        ))
        assert result["outcome"] == "transitioned"
        assert result["new_status"] == "grounded"
        state.graph.update_hypothesis.assert_awaited_once()
        call = state.graph.update_hypothesis.await_args
        assert call.kwargs["status"] == "grounded"
        assert call.kwargs["hypothesis_id"] == 42

    @pytest.mark.asyncio
    async def test_decisive_refute_transitions_to_disputed(self):
        state = _wired_state()
        state.graph.update_hypothesis = AsyncMock()
        result = json.loads(await mcp_tools._memory_hypothesis_evaluate(
            state, 42, "decisive_refute",
        ))
        assert result["new_status"] == "disputed"

    @pytest.mark.asyncio
    async def test_case_insensitive_verdict(self):
        state = _wired_state()
        state.graph.observe_hypothesis_evidence = AsyncMock(return_value=1)
        result = json.loads(await mcp_tools._memory_hypothesis_evaluate(
            state, 42, "CONFIRMS",
        ))
        assert result["outcome"] == "recorded"


# ──────────────────────────────────────────────────────────────
# Stage D.8 — memory_symbol_stats
# ──────────────────────────────────────────────────────────────


class TestMemorySymbolStats:

    @pytest.mark.asyncio
    async def test_disabled(self):
        result = json.loads(await mcp_tools._memory_symbol_stats(_disabled_state()))
        assert "reason" in result

    @pytest.mark.asyncio
    async def test_returns_graph_shape(self):
        state = _wired_state()
        call_count = {"n": 0}
        async def fake_fetchval(sql, *args):
            call_count["n"] += 1
            # Order: node_count, archived, edge_count, proposals
            return [100, 5, 500, 3][call_count["n"] - 1]
        state.graph.pool.fetchval = fake_fetchval
        state.graph.pool.fetch = AsyncMock(return_value=[
            {"edge_type": "causes", "cnt": 200},
            {"edge_type": "prevents", "cnt": 100},
        ])
        result = json.loads(await mcp_tools._memory_symbol_stats(state))
        assert result["nodes"] == 100
        assert result["nodes_archived"] == 5
        assert result["edges"] == 500
        assert result["edge_types"]["causes"] == 200
        assert result["proposals"] == 3

    @pytest.mark.asyncio
    async def test_missing_proposals_table_defaults_zero(self):
        """Older schemas may not have symbol_edge_type_proposals —
        the stats tool must degrade gracefully."""
        state = _wired_state()
        call_count = {"n": 0}
        async def fake_fetchval(sql, *args):
            call_count["n"] += 1
            if "symbol_edge_type_proposals" in sql:
                raise Exception("relation does not exist")
            return [100, 5, 500][call_count["n"] - 1]
        state.graph.pool.fetchval = fake_fetchval
        state.graph.pool.fetch = AsyncMock(return_value=[])
        result = json.loads(await mcp_tools._memory_symbol_stats(state))
        assert result["proposals"] == 0
        assert result["nodes"] == 100


# ──────────────────────────────────────────────────────────────
# Part C — memory_episodes (agent-facing read over symbol_episodes)


class TestMemoryEpisodes:

    @pytest.mark.asyncio
    async def test_disabled_returns_reason(self):
        result = json.loads(await mcp_tools._memory_episodes(_disabled_state()))
        assert result == {"episodes": [], "reason": "nmem-sym not wired"}

    @pytest.mark.asyncio
    async def test_happy_path_owner_scoped_newest_first(self):
        state = _wired_state()
        state.bridge.effective_owner = MagicMock(return_value="agent-a")
        state.graph.pool.fetch = AsyncMock(return_value=[
            {"id": 2, "action_type": "search", "status": "success", "source": "drive:novelty"},
            {"id": 1, "action_type": "pursue_knowledge", "status": "blocked", "source": "goal:7"},
        ])
        result = json.loads(await mcp_tools._memory_episodes(state, limit=5))
        assert [e["id"] for e in result["episodes"]] == [2, 1]
        # EXACT owner scope (no NULL clause — that would leak a peer's unlabelled rows on a shared DB).
        sql = state.graph.pool.fetch.await_args.args[0]
        args = state.graph.pool.fetch.await_args.args[1:]
        assert "owner_agent = $1" in sql
        assert "IS NULL" not in sql                       # the disclosure vector must be gone
        assert "ORDER BY created_at DESC" in sql
        assert args[0] == "agent-a" and args[1] == 5

    @pytest.mark.asyncio
    async def test_fails_closed_when_owner_unresolved(self):
        """No resolved owner → return nothing WITHOUT querying: an unscoped read could disclose a
        peer's episodes on a shared DB."""
        state = _wired_state()
        state.bridge.effective_owner = MagicMock(return_value="")   # unresolved
        state.graph.pool.fetch = AsyncMock(return_value=[{"id": 99}])
        result = json.loads(await mcp_tools._memory_episodes(state))
        assert result["episodes"] == [] and "owner" in result["reason"]
        state.graph.pool.fetch.assert_not_awaited()                 # fail-closed: never hit the DB

    @pytest.mark.asyncio
    async def test_limit_is_clamped(self):
        state = _wired_state()
        state.bridge.effective_owner = MagicMock(return_value="agent-a")
        state.graph.pool.fetch = AsyncMock(return_value=[])
        await mcp_tools._memory_episodes(state, limit=9999)       # over the cap
        assert state.graph.pool.fetch.await_args.args[2] == 50     # clamped to 50
        await mcp_tools._memory_episodes(state, limit=0)           # 0 → floor (NOT default)
        assert state.graph.pool.fetch.await_args.args[2] == 1
        await mcp_tools._memory_episodes(state, limit=-5)          # negative → floor 1
        assert state.graph.pool.fetch.await_args.args[2] == 1
        await mcp_tools._memory_episodes(state)                    # omitted → default 10
        assert state.graph.pool.fetch.await_args.args[2] == 10

    @pytest.mark.asyncio
    async def test_fetch_error_is_swallowed(self):
        state = _wired_state()
        state.bridge.effective_owner = MagicMock(return_value="agent-a")
        state.graph.pool.fetch = AsyncMock(side_effect=RuntimeError("relation does not exist"))
        result = json.loads(await mcp_tools._memory_episodes(state))
        assert result["episodes"] == [] and "error" in result


# Part C / C1 — memory_self_model_evolution (how the self-model has changed)


class TestSelfModelEvolutionDiff:
    def test_flatten_numeric_nested_excludes_bool_and_str(self):
        flat = mcp_tools._flatten_numeric({"a": 1, "b": {"c": 2.0, "d": True}, "e": "x"})
        assert flat == {"a": 1.0, "b.c": 2.0}   # bool + str dropped, nested dotted

    def test_numeric_diff_directions(self):
        diff = mcp_tools._snapshot_numeric_diff(
            {"up": 0.5, "down": 0.9, "gone": 1.0, "same": 0.3},
            {"up": 0.7, "down": 0.4, "same": 0.3, "new": 0.2})
        assert diff["up"] == {"before": 0.5, "after": 0.7, "delta": 0.2}       # strengthened
        assert diff["down"] == {"before": 0.9, "after": 0.4, "delta": -0.5}    # weakened
        assert "same" not in diff                                              # unchanged omitted
        assert diff["new"] == {"before": None, "after": 0.2, "delta": None}    # appeared
        assert diff["gone"] == {"before": 1.0, "after": None, "delta": None}   # disappeared

    def test_numeric_diff_capped(self):
        prev = {f"k{i}": 0.0 for i in range(100)}
        cur = {f"k{i}": float(i) for i in range(100)}   # all moved, by increasing magnitude
        diff = mcp_tools._snapshot_numeric_diff(prev, cur, cap=5)
        assert len(diff) == 5
        assert "k99" in diff and "k95" in diff          # kept the largest-|delta| moves

    def test_small_real_move_keeps_direction(self):
        """A small-but-real change must NOT collapse to before==after/delta=0 (codex): round to 6."""
        diff = mcp_tools._snapshot_numeric_diff({"x": 1.0}, {"x": 1.00001})
        assert diff["x"]["before"] == 1.0 and diff["x"]["after"] == 1.00001
        assert diff["x"]["delta"] == 1e-05

    def test_cap_ranks_on_unrounded_delta(self):
        """Two near-equal rounded deltas must be capped by their UNROUNDED magnitude, not by which
        rounds larger (codex)."""
        diff = mcp_tools._snapshot_numeric_diff(
            {"a": 0.0, "b": 0.0}, {"a": 0.100010, "b": 0.100040}, cap=1)
        assert list(diff.keys()) == ["b"]              # b's raw delta is larger → kept


class TestMemorySelfModelEvolution:
    @pytest.mark.asyncio
    async def test_disabled_returns_reason(self):
        result = json.loads(await mcp_tools._memory_self_model_evolution(_disabled_state()))
        assert result == {"snapshots": [], "reason": "nmem-sym not wired"}

    @pytest.mark.asyncio
    async def test_fails_closed_when_owner_unresolved(self):
        state = _wired_state()
        state.bridge.effective_owner = MagicMock(return_value="")
        state.graph.pool.fetch = AsyncMock(return_value=[{"id": 1}])
        result = json.loads(await mcp_tools._memory_self_model_evolution(state))
        assert result["snapshots"] == [] and "owner" in result["reason"]
        state.graph.pool.fetch.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_happy_path_owner_scoped_diff(self):
        state = _wired_state()
        state.bridge.effective_owner = MagicMock(return_value="agent-a")
        state.graph.pool.fetch = AsyncMock(return_value=[
            {"id": 2, "created_at": "t2",
             "snapshot_data": {"prediction_accuracy": 0.8, "hit_rate": 0.3, "new_metric": 0.5}},
            {"id": 1, "created_at": "t1",
             "snapshot_data": {"prediction_accuracy": 0.6, "hit_rate": 0.3, "old_metric": 0.9}},
        ])
        result = json.loads(await mcp_tools._memory_self_model_evolution(state, limit=5))
        assert [s["id"] for s in result["snapshots"]] == [2, 1]     # newest first
        d = result["latest_vs_previous"]
        assert d["prediction_accuracy"] == {"before": 0.6, "after": 0.8, "delta": 0.2}
        assert "hit_rate" not in d                                  # unchanged omitted
        assert d["new_metric"]["before"] is None                    # appeared
        assert d["old_metric"]["after"] is None                     # disappeared
        sql = state.graph.pool.fetch.await_args.args[0]
        assert "owner_agent = $1" in sql and "IS NULL" not in sql   # exact scope, no leak clause
        assert state.graph.pool.fetch.await_args.args[1:] == ("agent-a", 5)

    @pytest.mark.asyncio
    async def test_empty_returns_reason(self):
        state = _wired_state()
        state.bridge.effective_owner = MagicMock(return_value="agent-a")
        state.graph.pool.fetch = AsyncMock(return_value=[])          # only legacy NULL rows exist
        result = json.loads(await mcp_tools._memory_self_model_evolution(state))
        assert result["snapshots"] == [] and "snapshot" in result["reason"]

    @pytest.mark.asyncio
    async def test_single_snapshot_returns_it_with_empty_diff(self):
        """Exactly one owned snapshot → return it with an empty diff (safe/useful), per the docstring."""
        state = _wired_state()
        state.bridge.effective_owner = MagicMock(return_value="agent-a")
        state.graph.pool.fetch = AsyncMock(return_value=[
            {"id": 1, "created_at": "t1", "snapshot_data": {"prediction_accuracy": 0.6}},
        ])
        result = json.loads(await mcp_tools._memory_self_model_evolution(state))
        assert [s["id"] for s in result["snapshots"]] == [1]
        assert result["latest_vs_previous"] == {}

    @pytest.mark.asyncio
    async def test_limit_clamped_min_two(self):
        state = _wired_state()
        state.bridge.effective_owner = MagicMock(return_value="agent-a")
        state.graph.pool.fetch = AsyncMock(return_value=[])
        await mcp_tools._memory_self_model_evolution(state, limit=1)   # below the 2-snapshot floor
        assert state.graph.pool.fetch.await_args.args[2] == 2
        await mcp_tools._memory_self_model_evolution(state, limit=0)   # 0 → floor 2 (NOT default 5)
        assert state.graph.pool.fetch.await_args.args[2] == 2
        await mcp_tools._memory_self_model_evolution(state, limit=999)
        assert state.graph.pool.fetch.await_args.args[2] == 20


# Stage D.9 — register() FastMCP registration
# ──────────────────────────────────────────────────────────────


class TestRegistration:

    def test_registers_expected_tools(self):
        """The tools land on the FastMCP instance via @mcp.tool() decorators,
        and register() returns their names (7 from 0.7.0 + memory_drive_state A3)."""
        mcp = MagicMock()
        # mcp.tool() must return a decorator that returns the fn
        def tool_decorator():
            def wrap(fn):
                return fn
            return wrap
        mcp.tool = tool_decorator

        state = _wired_state()
        names = mcp_tools.register(mcp, state)
        assert set(names) == {
            "memory_augment",
            "memory_hypothesize",
            "memory_hypothesis_stats",
            "memory_hypothesis_list",
            "memory_hypothesis_explain",
            "memory_hypothesis_evaluate",
            "memory_symbol_stats",
            "memory_drive_state",
            "memory_episodes",
            "memory_self_model_evolution",
            "memory_source_check",
        }
        assert len(names) == 11

    def test_registered_tool_names_use_memory_prefix(self):
        """User-locked Q3 — blended memory_* namespace, not
        memory_symbol_*."""
        mcp = MagicMock()
        def tool_decorator():
            def wrap(fn):
                return fn
            return wrap
        mcp.tool = tool_decorator
        names = mcp_tools.register(mcp, _wired_state())
        for name in names:
            assert name.startswith("memory_"), (
                f"tool '{name}' violates the blended memory_* namespace"
            )
