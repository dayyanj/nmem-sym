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
            # Return any non-zero number — the _compute_hub_node_ids
            # logic only checks for truthiness before fetching IDs.
            return 1 if self._hub_node_ids else 0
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
        )
        # Must ask for the five output fields
        for field_name in ("hypothesis", "mechanism", "test", "surprise_level", "plausibility"):
            assert field_name in prompt, f"prompt missing '{field_name}'"

    def test_prompt_asks_for_testable_claim_not_just_rating(self):
        prompt = hypothesis.PLAUSIBILITY_PROMPT.format(
            path_description="x", start_label="A", end_label="B",
            domain="general", seed_query="?",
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
        )
        assert "pharmacology" in prompt
        assert "metformin renal safety" in prompt


# ──────────────────────────────────────────────────────────────
# Item C — hop floor reads config
# ──────────────────────────────────────────────────────────────


class TestHopFloor:

    @pytest.mark.asyncio
    async def test_hop_floor_3_rejects_2_hop_paths(self, monkeypatch):
        monkeypatch.setattr(config, "HYPOTHESIS_MIN_HOPS", 3)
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
        monkeypatch.setattr(config, "HYPOTHESIS_MIN_HOPS", 3)
        # Disable hub filter so it doesn't interfere
        monkeypatch.setattr(config, "HYPOTHESIS_HUB_DEGREE_PERCENTILE", 100)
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
        monkeypatch.setattr(config, "HYPOTHESIS_MIN_HOPS", 3)
        monkeypatch.setattr(config, "HYPOTHESIS_HUB_DEGREE_PERCENTILE", 99)
        monkeypatch.setattr(config, "HYPOTHESIS_HUB_MIN_GRAPH_SIZE", 5)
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
        monkeypatch.setattr(config, "HYPOTHESIS_HUB_DEGREE_PERCENTILE", 99)
        monkeypatch.setattr(config, "HYPOTHESIS_HUB_MIN_GRAPH_SIZE", 1000)
        pool = FakePool()
        pool._hub_node_count = 50  # below min graph size
        pool._hub_node_ids = {2}
        hubs = await hypothesis._compute_hub_node_ids(pool)
        assert hubs == set(), "hub filter must skip on tiny graphs"

    @pytest.mark.asyncio
    async def test_hub_filter_disabled_at_percentile_100(self, monkeypatch):
        monkeypatch.setattr(config, "HYPOTHESIS_HUB_DEGREE_PERCENTILE", 100)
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
        monkeypatch.setattr(config, "HYPOTHESIS_MIN_HOPS", 3)
        monkeypatch.setattr(config, "HYPOTHESIS_HUB_DEGREE_PERCENTILE", 100)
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
        monkeypatch.setattr(config, "HYPOTHESIS_MIN_HOPS", 3)
        monkeypatch.setattr(config, "HYPOTHESIS_HUB_DEGREE_PERCENTILE", 100)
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
        monkeypatch.setattr(config, "HYPOTHESIS_MIN_HOPS", 3)
        monkeypatch.setattr(config, "HYPOTHESIS_HUB_DEGREE_PERCENTILE", 100)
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
