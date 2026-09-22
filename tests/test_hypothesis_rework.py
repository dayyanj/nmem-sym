"""
Acceptance tests for the 0.5.1 hypothesis-layer rework.

Covers the items in docs/0.5.1-implementation-plan.md:

  - A: PLAUSIBILITY_PROMPT rewrite (prompt-template assertions)
  - B: domain + seed_query plumbed from activation → store
  - C: HYPOTHESIS_MIN_HOPS read from config, default 3
  - D: hub-degree filter rejects paths through high-degree nodes
  - E: edge-type weighting + all-associative rejection
  - F: storage writes the new context columns
  - G: surprise_level filter respected end-to-end
  - H: HYPOTHESIS_AUTO_GENERATE deleted

Unit-level only — no real LLM or DB required.
"""
import json
from dataclasses import dataclass, field
from unittest.mock import AsyncMock, MagicMock

import pytest

from nmem_sym import config, hypothesis


# ──────────────────────────────────────────────────────────────
# Lightweight fakes
# ──────────────────────────────────────────────────────────────


@dataclass
class FakeNode:
    """Minimal ActivatedNode shape for hypothesis tests."""
    id: int
    label: str
    hop: int = 0
    path: list[int] = field(default_factory=list)
    edges_in: list[dict] = field(default_factory=list)


@dataclass
class FakeSeed:
    id: int
    label: str


@dataclass
class FakeActivationResult:
    activated_nodes: list[FakeNode]
    seed_nodes: list[FakeSeed] = field(default_factory=list)
    query: str = ""


class FakePool:
    """A minimal asyncpg.Pool stand-in with stubbed responses."""

    def __init__(self):
        self._edge_exists_responses: list[bool] = []
        self._novelty_rows: list[dict] = []
        self._hub_node_ids: set[int] = set()
        self._hub_node_count: int = 0
        # Capture all INSERTs so tests can assert what was stored
        self.stored_inserts: list[dict] = []

    async def fetchval(self, sql: str, *args):
        sql_lower = sql.lower()
        if "from symbol_edges where source_id" in sql_lower:
            return True if self._edge_exists_responses.pop(0) else None
        if "count(*) from symbol_nodes" in sql_lower:
            return self._hub_node_count
        if "percentile_cont" in sql_lower:
            # Return a non-degenerate cutoff. 0.5.1 codex P1 fix added
            # a safety guard that bails out when cutoff <= 1 (every
            # connected node would be a hub), so this stub returns a
            # higher value to let the filter actually fire.
            return 5 if self._hub_node_ids else 0
        return None

    async def fetch(self, sql: str, *args):
        sql_lower = sql.lower()
        if "select ltp_score" in sql_lower:
            return self._novelty_rows
        if "node_id from" in sql_lower and "degree" in sql_lower:
            return [{"node_id": nid} for nid in self._hub_node_ids]
        return []

    async def fetchrow(self, sql: str, *args):
        # Used by store_hypotheses. Capture the INSERT payload and
        # return a fake id.
        self.stored_inserts.append({
            "description": args[0],
            "path_nodes": args[1],
            "path_edges": args[2],
            "novelty_score": args[3],
            "plausibility": args[4],
            "confidence": args[5],
            "seed_query": args[6],
            "seed_node_ids": args[7],
            "domain_context": args[8],
            "mechanism": args[9],
            "test_description": args[10],
            "surprise_level": args[11],
        })
        return {"id": len(self.stored_inserts)}


# ──────────────────────────────────────────────────────────────
# Item A — prompt template
# ──────────────────────────────────────────────────────────────


class TestPromptRewrite:
    """The 0.5.1 prompt must ask for testable claims with mechanism,
    test, and surprise_level — not just plausibility."""

    def test_prompt_includes_required_fields(self):
        prompt = hypothesis.PLAUSIBILITY_PROMPT.format(
            path_description="[A] --causes--> [B]",
            start_label="A",
            end_label="B",
            domain="pharmacology",
            seed_query="metformin safety",
            edge_vocabulary="causes, part_of",
        )
        # Must ask for the five output fields
        for field_name in ("hypothesis", "mechanism", "test", "surprise_level", "plausibility"):
            assert field_name in prompt, f"prompt missing '{field_name}'"

    def test_prompt_demands_a_falsifying_observation(self):
        """99.3% of 482 live hypotheses were emitted `confirms`-only.

        The prompt used to carry ONE observation plus a polarity label, and said
        "usually confirms" — so the model complied and the test could only ever
        succeed. A test with no failing observation is not a test.
        """
        prompt = hypothesis.PLAUSIBILITY_PROMPT.format(
            path_description="x", start_label="A", end_label="B",
            domain="general", seed_query="?", edge_vocabulary="causes",
        )
        # In the OUTPUT SCHEMA, not merely in the prose above it. A first version
        # checked the whole prompt and so passed when the field was deleted from
        # the JSON template but left in the explanation — the model emits the
        # schema, not the commentary.
        schema = prompt[prompt.index("Respond with ONLY a JSON object"):]
        assert "refute_when" in schema, (
            "the output schema does not ask for a refuting observation, so the "
            "model has nothing to fill in")
        assert "REQUIRED" in prompt, "refute_when must not be presented as optional"
        # And it must not invite a negation, which is unobservable.
        assert "not its negation" in prompt or "not observable" in prompt

    def test_prompt_carries_temporal_scope_and_horizon(self):
        """What is true today may not be true tomorrow, and vice versa.

        Without a scope a contradiction cannot be told apart from a change, and
        without a horizon silence never counts — which is why 95.2% of her
        hypotheses sit in `speculative` having simply never been revisited.
        """
        prompt = hypothesis.PLAUSIBILITY_PROMPT.format(
            path_description="x", start_label="A", end_label="B",
            domain="general", seed_query="?", edge_vocabulary="causes",
        )
        schema = prompt[prompt.index("Respond with ONLY a JSON object"):]
        for token in ("temporal_scope", "horizon_days"):
            assert token in schema, f"output schema missing '{token}'"
        for token in ("persistent", "windowed", "point"):
            assert token in prompt, f"prompt does not explain '{token}'"

    def test_prompt_constrains_the_edge_vocabulary(self):
        """59.1% of edge_appearance predicates named a type the graph lacks."""
        prompt = hypothesis.PLAUSIBILITY_PROMPT.format(
            path_description="x", start_label="A", end_label="B",
            domain="general", seed_query="?",
            edge_vocabulary="causes, part_of, correlates_with",
        )
        assert "causes, part_of, correlates_with" in prompt, (
            "the live vocabulary is not reaching the generator")
        assert "unresolvable" in prompt.lower()

    def test_prompt_asks_for_testable_claim_not_just_rating(self):
        prompt = hypothesis.PLAUSIBILITY_PROMPT.format(
            path_description="x", start_label="A", end_label="B",
            domain="general", seed_query="?",
            edge_vocabulary="causes, part_of",
        )
        # The old prompt asked "Is there a plausible direct relationship?"
        # The new one asks for proposition + mechanism + test.
        assert "Propose" in prompt or "propose" in prompt
        assert "mechanism" in prompt.lower()
        assert "observation" in prompt.lower() or "experiment" in prompt.lower()

    def test_prompt_includes_domain_and_seed_query(self):
        prompt = hypothesis.PLAUSIBILITY_PROMPT.format(
            path_description="x", start_label="A", end_label="B",
            domain="pharmacology",
            seed_query="metformin renal safety",
            edge_vocabulary="causes, part_of",
        )
        assert "pharmacology" in prompt
        assert "metformin renal safety" in prompt


# ──────────────────────────────────────────────────────────────
# Item C — hop floor reads config
# ──────────────────────────────────────────────────────────────


class TestHopFloor:

    @pytest.mark.asyncio
    async def test_hop_floor_3_rejects_2_hop_paths(self, monkeypatch):
        monkeypatch.setattr(config.settings, "hypothesis_min_hops", 3)
        pool = FakePool()
        # A 2-hop path: A → X → B (path length 3)
        nodes = [
            FakeNode(id=1, label="A", hop=0, path=[1]),
            FakeNode(id=2, label="X", hop=1, path=[1, 2], edges_in=[
                {"edge_id": 100, "source_id": 1, "edge_type": "causes"},
            ]),
            FakeNode(id=3, label="B", hop=2, path=[1, 2, 3], edges_in=[
                {"edge_id": 101, "source_id": 2, "edge_type": "causes"},
            ]),
        ]
        candidates = await hypothesis.find_novel_paths(pool, nodes)
        # hop=2 path should be rejected by the new floor
        assert candidates == []

    @pytest.mark.asyncio
    async def test_hop_floor_3_accepts_3_hop_paths(self, monkeypatch):
        monkeypatch.setattr(config.settings, "hypothesis_min_hops", 3)
        # Disable hub filter so it doesn't interfere
        monkeypatch.setattr(config.settings, "hypothesis_hub_degree_percentile", 100)
        pool = FakePool()
        pool._edge_exists_responses = [False, False]  # no direct A-D edge

        nodes = [
            FakeNode(id=1, label="A", hop=0, path=[1]),
            FakeNode(id=2, label="X", hop=1, path=[1, 2], edges_in=[
                {"edge_id": 100, "source_id": 1, "edge_type": "causes"},
            ]),
            FakeNode(id=3, label="Y", hop=2, path=[1, 2, 3], edges_in=[
                {"edge_id": 101, "source_id": 2, "edge_type": "prevents"},
            ]),
            FakeNode(id=4, label="D", hop=3, path=[1, 2, 3, 4], edges_in=[
                {"edge_id": 102, "source_id": 3, "edge_type": "triggers"},
            ]),
        ]
        candidates = await hypothesis.find_novel_paths(pool, nodes)
        assert len(candidates) >= 1
        assert candidates[0].hop_count == 3


# ──────────────────────────────────────────────────────────────
# Item D — hub-degree filter
# ──────────────────────────────────────────────────────────────


class TestHubFilter:

    @pytest.mark.asyncio
    async def test_paths_through_hubs_are_rejected(self, monkeypatch):
        monkeypatch.setattr(config.settings, "hypothesis_min_hops", 3)
        monkeypatch.setattr(config.settings, "hypothesis_hub_degree_percentile", 99)
        monkeypatch.setattr(config.settings, "hypothesis_hub_min_graph_size", 5)
        pool = FakePool()
        pool._hub_node_count = 100  # > min graph size
        pool._hub_node_ids = {2}  # node X is a hub
        pool._edge_exists_responses = [False, False, False, False]

        # Path 1: A → X(hub) → Y → B — rejected, X is hub intermediate
        # Path 2: A → P → Q → B — accepted, no hub on the path
        nodes = [
            FakeNode(id=1, label="A", hop=0, path=[1]),
            # Path through hub
            FakeNode(id=2, label="X", hop=1, path=[1, 2], edges_in=[
                {"edge_id": 200, "source_id": 1, "edge_type": "causes"},
            ]),
            FakeNode(id=3, label="Y", hop=2, path=[1, 2, 3], edges_in=[
                {"edge_id": 201, "source_id": 2, "edge_type": "causes"},
            ]),
            FakeNode(id=10, label="B", hop=3, path=[1, 2, 3, 10], edges_in=[
                {"edge_id": 202, "source_id": 3, "edge_type": "causes"},
            ]),
            # Path avoiding hub
            FakeNode(id=4, label="P", hop=1, path=[1, 4], edges_in=[
                {"edge_id": 300, "source_id": 1, "edge_type": "triggers"},
            ]),
            FakeNode(id=5, label="Q", hop=2, path=[1, 4, 5], edges_in=[
                {"edge_id": 301, "source_id": 4, "edge_type": "triggers"},
            ]),
            FakeNode(id=11, label="C", hop=3, path=[1, 4, 5, 11], edges_in=[
                {"edge_id": 302, "source_id": 5, "edge_type": "triggers"},
            ]),
        ]
        candidates = await hypothesis.find_novel_paths(pool, nodes)
        # Hub-passing path is filtered; hub-free path survives
        path_ends = {tuple(c.path_node_ids) for c in candidates}
        assert (1, 4, 5, 11) in path_ends, "non-hub path should pass"
        assert (1, 2, 3, 10) not in path_ends, "hub-intermediate path should be rejected"

    @pytest.mark.asyncio
    async def test_hub_filter_disabled_below_min_graph_size(self, monkeypatch):
        monkeypatch.setattr(config.settings, "hypothesis_hub_degree_percentile", 99)
        monkeypatch.setattr(config.settings, "hypothesis_hub_min_graph_size", 1000)
        pool = FakePool()
        pool._hub_node_count = 50  # below min graph size
        pool._hub_node_ids = {2}
        hubs = await hypothesis._compute_hub_node_ids(pool)
        assert hubs == set(), "hub filter must skip on tiny graphs"

    @pytest.mark.asyncio
    async def test_hub_filter_disabled_at_percentile_100(self, monkeypatch):
        monkeypatch.setattr(config.settings, "hypothesis_hub_degree_percentile", 100)
        pool = FakePool()
        pool._hub_node_count = 99999
        pool._hub_node_ids = {2}
        hubs = await hypothesis._compute_hub_node_ids(pool)
        assert hubs == set()


# ──────────────────────────────────────────────────────────────
# Item E — edge-type weighting + all-associative rejection
# ──────────────────────────────────────────────────────────────


class TestEdgeTypeWeighting:

    def test_path_quality_favours_causal(self):
        assert hypothesis._path_quality(["causes", "prevents"]) > hypothesis._path_quality(["related_to", "related_to"])

    def test_all_associative_rejected_in_path_extraction(self, monkeypatch):
        import asyncio
        monkeypatch.setattr(config.settings, "hypothesis_min_hops", 3)
        monkeypatch.setattr(config.settings, "hypothesis_hub_degree_percentile", 100)
        pool = FakePool()
        pool._edge_exists_responses = [False, False, False, False]

        nodes = [
            FakeNode(id=1, label="A", hop=0, path=[1]),
            # All-associative path — should be rejected
            FakeNode(id=2, label="X", hop=1, path=[1, 2], edges_in=[
                {"edge_id": 400, "source_id": 1, "edge_type": "related_to"},
            ]),
            FakeNode(id=3, label="Y", hop=2, path=[1, 2, 3], edges_in=[
                {"edge_id": 401, "source_id": 2, "edge_type": "related_to"},
            ]),
            FakeNode(id=4, label="B", hop=3, path=[1, 2, 3, 4], edges_in=[
                {"edge_id": 402, "source_id": 3, "edge_type": "related_to"},
            ]),
            # Mixed-causal path
            FakeNode(id=5, label="P", hop=1, path=[1, 5], edges_in=[
                {"edge_id": 500, "source_id": 1, "edge_type": "related_to"},
            ]),
            FakeNode(id=6, label="Q", hop=2, path=[1, 5, 6], edges_in=[
                {"edge_id": 501, "source_id": 5, "edge_type": "causes"},
            ]),
            FakeNode(id=7, label="C", hop=3, path=[1, 5, 6, 7], edges_in=[
                {"edge_id": 502, "source_id": 6, "edge_type": "triggers"},
            ]),
        ]
        candidates = asyncio.run(hypothesis.find_novel_paths(pool, nodes))
        path_ends = {tuple(c.path_node_ids) for c in candidates}
        assert (1, 5, 6, 7) in path_ends, "mixed-causal path should pass"
        assert (1, 2, 3, 4) not in path_ends, "all-associative path should be rejected"


# ──────────────────────────────────────────────────────────────
# Item F + B — storage of new context columns
# ──────────────────────────────────────────────────────────────


class TestStorage:

    @pytest.mark.asyncio
    async def test_store_writes_context_columns(self):
        pool = FakePool()
        c = hypothesis.HypothesisCandidate(
            path_node_ids=[1, 2, 3, 4],
            path_labels=["A", "X", "Y", "B"],
            path_edge_types=["causes", "prevents", "triggers"],
            path_edge_ids=[10, 11, 12],
            hop_count=3,
            novelty_score=0.6,
            plausibility=0.7,
            confidence=0.42,
            description="A → B via X, Y — direct claim",
            seed_query="why does A reach B?",
            seed_node_ids=[1],
            domain="pharmacology",
            mechanism="enzyme inhibition reduces clearance",
            test_description="measure B levels with and without A",
            surprise_level="moderate",
        )
        ids = await hypothesis.store_hypotheses(pool, [c])
        assert ids == [1]
        inserted = pool.stored_inserts[0]
        assert inserted["seed_query"] == "why does A reach B?"
        assert json.loads(inserted["seed_node_ids"]) == [1]
        assert inserted["domain_context"] == "pharmacology"
        assert inserted["mechanism"] == "enzyme inhibition reduces clearance"
        assert inserted["test_description"] == "measure B levels with and without A"
        assert inserted["surprise_level"] == "moderate"


# ──────────────────────────────────────────────────────────────
# Item G — surprise_level filter
# ──────────────────────────────────────────────────────────────


class TestSurpriseFilter:

    @pytest.mark.asyncio
    async def test_min_surprise_moderate_drops_low(self, monkeypatch):
        """generate_hypotheses(min_surprise='moderate') must drop scored
        candidates whose LLM-rated surprise is 'low'."""
        monkeypatch.setattr(config.settings, "hypothesis_min_hops", 3)
        monkeypatch.setattr(config.settings, "hypothesis_hub_degree_percentile", 100)
        pool = FakePool()
        pool._edge_exists_responses = [False, False]  # no direct A-D edge

        nodes = [
            FakeNode(id=1, label="A", hop=0, path=[1]),
            FakeNode(id=2, label="X", hop=1, path=[1, 2], edges_in=[
                {"edge_id": 100, "source_id": 1, "edge_type": "causes"},
            ]),
            FakeNode(id=3, label="Y", hop=2, path=[1, 2, 3], edges_in=[
                {"edge_id": 101, "source_id": 2, "edge_type": "prevents"},
            ]),
            FakeNode(id=4, label="D", hop=3, path=[1, 2, 3, 4], edges_in=[
                {"edge_id": 102, "source_id": 3, "edge_type": "triggers"},
            ]),
        ]
        result = FakeActivationResult(
            activated_nodes=nodes,
            seed_nodes=[FakeSeed(id=1, label="A")],
            query="why does A reach D?",
        )

        # Fake LLM returns surprise_level='low' so the filter drops it.
        low_response = json.dumps({
            "hypothesis": "A reaches D",
            "mechanism": "via X then Y",
            "test": "observe D after A",
            "surprise_level": "low",
            "plausibility": 0.9,
        })
        fake_resp = MagicMock()
        fake_resp.raise_for_status = MagicMock()
        fake_resp.json.return_value = {
            "choices": [{"message": {"content": low_response}}]
        }
        client = MagicMock()
        client.post = AsyncMock(return_value=fake_resp)

        kept = await hypothesis.generate_hypotheses(
            pool, result, client=client,
            backend_url="http://fake/v1", model="m",
            domain="general",
            min_surprise="moderate",
        )
        assert kept == [], "low surprise should be dropped at min='moderate'"
        # And nothing landed in storage either
        assert pool.stored_inserts == []

    @pytest.mark.asyncio
    async def test_min_surprise_moderate_keeps_high(self, monkeypatch):
        monkeypatch.setattr(config.settings, "hypothesis_min_hops", 3)
        monkeypatch.setattr(config.settings, "hypothesis_hub_degree_percentile", 100)
        pool = FakePool()
        pool._edge_exists_responses = [False, False]

        nodes = [
            FakeNode(id=1, label="A", hop=0, path=[1]),
            FakeNode(id=2, label="X", hop=1, path=[1, 2], edges_in=[
                {"edge_id": 100, "source_id": 1, "edge_type": "causes"},
            ]),
            FakeNode(id=3, label="Y", hop=2, path=[1, 2, 3], edges_in=[
                {"edge_id": 101, "source_id": 2, "edge_type": "prevents"},
            ]),
            FakeNode(id=4, label="D", hop=3, path=[1, 2, 3, 4], edges_in=[
                {"edge_id": 102, "source_id": 3, "edge_type": "triggers"},
            ]),
        ]
        result = FakeActivationResult(
            activated_nodes=nodes,
            seed_nodes=[FakeSeed(id=1, label="A")],
            query="why does A reach D?",
        )

        high_response = json.dumps({
            "hypothesis": "A directly enables D via novel mechanism",
            "mechanism": "X inhibition cascades into Y activation",
            "test": "observe D after blocking X-Y pathway",
            "surprise_level": "high",
            "plausibility": 0.6,
        })
        fake_resp = MagicMock()
        fake_resp.raise_for_status = MagicMock()
        fake_resp.json.return_value = {
            "choices": [{"message": {"content": high_response}}]
        }
        client = MagicMock()
        client.post = AsyncMock(return_value=fake_resp)

        kept = await hypothesis.generate_hypotheses(
            pool, result, client=client,
            backend_url="http://fake/v1", model="m",
            domain="general",
            min_surprise="moderate",
        )
        assert len(kept) == 1
        assert kept[0].surprise_level == "high"
        assert pool.stored_inserts and pool.stored_inserts[0]["surprise_level"] == "high"


# ──────────────────────────────────────────────────────────────
# Item H — dead toggle deletion
# ──────────────────────────────────────────────────────────────


class TestDeadToggleRemoval:

    def test_hypothesis_auto_generate_is_gone(self):
        """The HYPOTHESIS_AUTO_GENERATE constant was a documented no-op
        for two releases. 0.5.1 deletes it. Callers that referenced it
        should now AttributeError loudly rather than silently no-op."""
        assert not hasattr(config, "HYPOTHESIS_AUTO_GENERATE")


# ──────────────────────────────────────────────────────────────
# Codex 0.5.1 P1 regression — hub-cutoff SQL shape
# ──────────────────────────────────────────────────────────────


class TestHubCutoffSqlShape:
    """Regression for the codex 0.5.1 P1 finding.

    The pre-fix `_compute_hub_node_ids` had `GROUP BY id` on
    `symbol_edges` (the row PK), so the percentile cutoff query
    aggregated over rows-of-degree-1 and produced cutoff=1. Every
    connected node then matched the second query's `degree >= cutoff`
    check and got marked as a hub, which made `find_novel_paths`
    reject essentially every multi-hop path.

    The unit-level hub test passes the broken code because its
    FakePool returns a stubbed cutoff. These tests inspect the actual
    SQL strings sent to the pool, so the regression can't be masked
    by a fake.
    """

    @pytest.mark.asyncio
    async def test_cutoff_query_aggregates_over_node_degrees(self, monkeypatch):
        monkeypatch.setattr(config.settings, "hypothesis_hub_degree_percentile", 99)
        monkeypatch.setattr(config.settings, "hypothesis_hub_min_graph_size", 5)

        captured: list[str] = []

        class CapturingPool:
            async def fetchval(self, sql, *args):
                captured.append(sql)
                if "COUNT(*) FROM symbol_nodes" in sql:
                    return 1000  # > min graph size
                if "percentile_cont" in sql:
                    return 4.2  # any positive number > 1
                return 0

            async def fetch(self, sql, *args):
                captured.append(sql)
                return []

        await hypothesis._compute_hub_node_ids(CapturingPool())
        cutoff_sql = next((s for s in captured if "percentile_cont" in s), "")
        # The fix: must aggregate per-node degree, not per-edge-row.
        # The bug shape was `FROM symbol_edges GROUP BY id`.
        assert "FROM symbol_edges GROUP BY id" not in cutoff_sql, (
            "regression: hub cutoff query still groups per-edge-row "
            "instead of per-node — every node will be marked as a hub. "
            "See codex review of 0.5.1."
        )
        # Positive shape check: cutoff query must compute per-endpoint
        # counts (matching the second query) so the percentile applies
        # to the same population it's filtering.
        assert "UNION ALL" in cutoff_sql, (
            "cutoff query should use the per-endpoint UNION ALL shape "
            "so source and target contribute to each node's total degree"
        )
        assert "GROUP BY source_id" in cutoff_sql
        assert "GROUP BY target_id" in cutoff_sql

    @pytest.mark.asyncio
    async def test_degenerate_cutoff_bails_out(self, monkeypatch):
        """Even with the SQL fix, near-degenerate graphs (mostly leaf
        nodes) can produce cutoff <= 1. That would mark every connected
        node as a hub and starve find_novel_paths. Belt-and-braces: the
        helper bails out when cutoff <= 1."""
        monkeypatch.setattr(config.settings, "hypothesis_hub_degree_percentile", 99)
        monkeypatch.setattr(config.settings, "hypothesis_hub_min_graph_size", 5)

        class LowCutoffPool:
            async def fetchval(self, sql, *args):
                if "COUNT(*) FROM symbol_nodes" in sql:
                    return 1000
                if "percentile_cont" in sql:
                    return 1  # degenerate: leaf-dominated graph
                return 0

            async def fetch(self, sql, *args):
                return [{"node_id": 99}]

        hubs = await hypothesis._compute_hub_node_ids(LowCutoffPool())
        assert hubs == set(), (
            "cutoff=1 means every connected node is a hub; the helper "
            "must bail out rather than starve hypothesis generation"
        )


# ──────────────────────────────────────────────────────────────
# Codex 0.5.1 P2 regression — schema.sql in sync with the writer
# ──────────────────────────────────────────────────────────────


class TestSchemaInSyncWithInsert:
    """Regression for codex 0.5.1 P2: the canonical schema.sql is the
    fresh-manual-install path. Migration 008 adds columns to existing
    DBs, but a brand-new install that runs schema.sql and skips
    nmem.migrate would hit `column "seed_query" does not exist` on the
    first hypothesis store. Verify the canonical schema contains the
    columns the writer needs."""

    def test_schema_contains_0_5_1_columns(self):
        import os
        schema_path = os.path.join(
            os.path.dirname(hypothesis.__file__), "schema.sql"
        )
        schema = open(schema_path).read()
        # Inside the symbol_hypotheses CREATE TABLE, all six 0.5.1
        # columns must be declared.
        for col in (
            "seed_query", "seed_node_ids", "domain_context",
            "mechanism", "test_description", "surprise_level",
        ):
            assert col in schema, (
                f"schema.sql is missing '{col}' — fresh manual installs "
                f"will fail on the post-0.5.1 INSERT in "
                f"hypothesis.store_hypotheses. See codex review of 0.5.1."
            )


# ──────────────────────────────────────────────────────────────
# A1 — falsifiability and temporal validity
# ──────────────────────────────────────────────────────────────


class TestFalsifiableTemporalPredicates:
    """Measured on a restored 19 Sep copy of a live brain: 402 of 405 predicates
    (99.3%) were `confirms`-only, 59.1% of edge predicates named an edge type the
    graph does not have, and `disputed` had NEVER occurred in 482 hypotheses.

    A system that cannot be wrong cannot learn, so these pin the two properties
    that make being wrong possible: a failing observation, and a deadline.
    """

    @staticmethod
    def _p(raw):
        return hypothesis._normalise_test_predicate(
            raw, fallback_anchors=["a", "b"], fallback_watch_for="t")

    def test_a_predicate_without_a_refuting_observation_is_not_falsifiable(self):
        p = self._p({"kind": "edge_appearance", "watch_for": "x causes y",
                     "polarity": "confirms"})
        assert p["falsifiable"] is False, (
            "the old shape — one observation plus a polarity label — must not be "
            "counted as a test; 99.3% of live hypotheses had exactly this shape")

    def test_a_refuting_observation_makes_it_falsifiable(self):
        p = self._p({"kind": "edge_appearance", "watch_for": "x causes y",
                     "refute_when": "y occurs with no x beforehand"})
        assert p["falsifiable"] is True
        assert p["refute_when"]
        assert p["refute_query_hint"], "the refuting side needs its own search hint"

    def test_silence_never_refutes_an_unfalsifiable_hypothesis(self):
        """Absence of evidence is evidence only when the test could have failed.

        Otherwise the horizon would manufacture an error signal out of the
        generator's weakness rather than discovering one in the world.
        """
        from datetime import datetime, timezone
        now = datetime(2026, 9, 22, tzinfo=timezone.utc)
        weak = self._p({"kind": "ltm_observation", "watch_for": "w"})
        assert hypothesis.predicate_horizon(weak, now) is None
        strong = self._p({"kind": "ltm_observation", "watch_for": "w",
                          "refute_when": "r"})
        assert hypothesis.predicate_horizon(strong, now) is not None

    def test_a_point_claim_has_no_deadline(self):
        """One occurrence suffices and may arrive at any time, so silence about a
        point claim is genuinely uninformative — unlike a persistent one."""
        from datetime import datetime, timezone
        now = datetime(2026, 9, 22, tzinfo=timezone.utc)
        pt = self._p({"kind": "ltm_observation", "watch_for": "w",
                      "refute_when": "r", "temporal_scope": "point"})
        assert hypothesis.predicate_horizon(pt, now) is None
        persistent = self._p({"kind": "ltm_observation", "watch_for": "w",
                              "refute_when": "r", "temporal_scope": "persistent"})
        assert hypothesis.predicate_horizon(persistent, now) is not None

    def test_temporal_scope_defaults_and_is_validated(self):
        assert self._p({"watch_for": "w"})["temporal_scope"] == "persistent"
        assert self._p({"watch_for": "w",
                        "temporal_scope": "nonsense"})["temporal_scope"] == "persistent"
        for scope in ("persistent", "windowed", "point"):
            assert self._p({"watch_for": "w",
                            "temporal_scope": scope})["temporal_scope"] == scope

    def test_horizon_is_clamped_to_something_sane(self):
        assert self._p({"watch_for": "w", "horizon_days": 99999})["horizon_days"] == 365.0
        assert self._p({"watch_for": "w", "horizon_days": 0})["horizon_days"] > 0
        assert self._p({"watch_for": "w", "horizon_days": "junk"})["horizon_days"] > 0

    def test_the_old_shape_still_parses(self):
        """Her 482 existing hypotheses must keep working — they are simply
        recorded as unfalsifiable rather than rejected."""
        p = self._p({"kind": "edge_appearance", "anchors": ["a", "b"],
                     "watch_for": "w", "polarity": "confirms",
                     "ltm_query_hint": "h", "expected_edge_type": "causes"})
        assert p["kind"] == "edge_appearance"
        assert p["expected_edge_type"] == "causes"
        assert p["falsifiable"] is False
