"""
Acceptance tests for 0.6.0 Stage D — the four additional hypothesis
shapes (mechanistic, counterfactual, exception, analogical_completion).

Each shape has its own generator function, prompt template, and
trigger pattern. All four write to symbol_hypotheses with the
appropriate hypothesis_type and produce structured test_predicates
that flow through the Stage B closed loop.

These tests cover:
  - Each generator's happy path with a mocked LLM
  - Each generator's empty-input edge case
  - The shared helpers (_call_shape_llm, _candidate_from_llm_response)
    are robust against partial LLM compliance
  - Config flags default sensibly per shape
"""
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from nmem_sym import config, hypothesis


# Shared LLM response factory ─────────────────────────────────


def _llm_response(payload: dict):
    """Build a mock httpx.Response for chat/completions."""
    resp = MagicMock()
    resp.json = MagicMock(return_value={
        "choices": [{"message": {"content": json.dumps(payload)}}],
    })
    resp.raise_for_status = MagicMock()
    return resp


def _llm_client(payload: dict):
    """httpx.AsyncClient stub returning a single payload."""
    client = MagicMock()
    client.post = AsyncMock(return_value=_llm_response(payload))
    return client


def _store_pool():
    """Pool that captures store_hypotheses INSERTs."""
    pool = MagicMock()
    pool.inserted: list = []
    async def fake_fetchrow(sql, *args):
        if "INSERT INTO symbol_hypotheses" in sql:
            pool.inserted.append(args)
            return {"id": len(pool.inserted)}
        return None
    pool.fetchrow = fake_fetchrow
    return pool


# ──────────────────────────────────────────────────────────────
# Stage D.1 — Mechanistic
# ──────────────────────────────────────────────────────────────


class TestMechanistic:

    @pytest.mark.asyncio
    async def test_no_llm_returns_empty(self):
        pool = MagicMock()
        result = await hypothesis.generate_mechanistic_hypotheses(
            pool, client=None, backend_url=None, model=None,
        )
        assert result == []

    @pytest.mark.asyncio
    async def test_no_orphan_edges_returns_empty(self):
        pool = _store_pool()
        pool.fetch = AsyncMock(return_value=[])
        result = await hypothesis.generate_mechanistic_hypotheses(
            pool, client=MagicMock(), backend_url="http://x", model="m",
        )
        assert result == []

    @pytest.mark.asyncio
    async def test_proposes_mechanism_for_empty_field(self):
        pool = _store_pool()
        pool.fetch = AsyncMock(return_value=[{
            "edge_id": 100, "source_id": 1, "target_id": 2,
            "edge_type": "causes",
            "subject_label": "metformin", "object_label": "glucose_drop",
        }])

        client = _llm_client({
            "hypothesis": "metformin works via AMPK activation",
            "mechanism": "binds mitochondrial complex I, raises AMP",
            "test": "AMP/ATP ratio rises after metformin",
            "surprise_level": "low",
            "plausibility": 0.7,
            "test_predicate": {
                "kind": "ltm_observation",
                "anchors": ["metformin", "glucose_drop"],
                "watch_for": "AMP/ATP ratio after metformin",
                "polarity": "confirms",
                "ltm_query_hint": "metformin AMPK",
            },
        })

        result = await hypothesis.generate_mechanistic_hypotheses(
            pool, client=client, backend_url="http://x", model="m",
            domain="pharmacology",
        )
        assert len(result) == 1
        assert result[0].hypothesis_type == "mechanistic"
        assert "AMPK" in result[0].description
        # Stored
        assert len(pool.inserted) == 1
        # SQL filter checks for empty/missing mechanism. Stage F's
        # competitor detection also runs a fetch after store, so check
        # the FIRST fetch (the mechanistic edge candidate query),
        # not the last.
        fetch_call_args = pool.fetch.await_args_list[0].args
        assert "mechanism" in fetch_call_args[0]


# ──────────────────────────────────────────────────────────────
# Stage D.2 — Counterfactual
# ──────────────────────────────────────────────────────────────


class TestCounterfactual:

    @pytest.mark.asyncio
    async def test_no_llm_returns_empty(self):
        result = await hypothesis.generate_counterfactual_hypotheses(
            MagicMock(), client=None, backend_url=None, model=None,
        )
        assert result == []

    @pytest.mark.asyncio
    async def test_no_grounded_chains_returns_empty(self):
        pool = _store_pool()
        pool.fetch = AsyncMock(return_value=[])
        result = await hypothesis.generate_counterfactual_hypotheses(
            pool, client=MagicMock(), backend_url="http://x", model="m",
        )
        assert result == []

    @pytest.mark.asyncio
    async def test_requires_groundedness_filter(self):
        """The SQL must filter for groundedness > N — counterfactuals
        are only informative on well-established chains."""
        pool = _store_pool()
        pool.fetch = AsyncMock(return_value=[])
        await hypothesis.generate_counterfactual_hypotheses(
            pool, client=MagicMock(), backend_url="http://x", model="m",
        )
        sql = pool.fetch.await_args.args[0]
        assert "groundedness" in sql

    @pytest.mark.asyncio
    async def test_happy_path_stores_counterfactual(self):
        pool = _store_pool()
        pool.fetch = AsyncMock(return_value=[{
            "edge_id": 100, "source_id": 1, "target_id": 2,
            "edge_type": "causes", "groundedness": 12,
            "subject_label": "exercise", "object_label": "weight_loss",
        }])
        client = _llm_client({
            "hypothesis": "without exercise, no weight loss in this cohort",
            "mechanism": "thermogenic deficit absent",
            "test": "observe weight in cohort without exercise",
            "surprise_level": "moderate",
            "plausibility": 0.6,
            "test_predicate": {
                "kind": "ltm_observation",
                "anchors": ["exercise", "weight_loss"],
                "watch_for": "weight stable in no-exercise cohort",
                "polarity": "confirms",
                "ltm_query_hint": "weight no exercise",
            },
        })

        result = await hypothesis.generate_counterfactual_hypotheses(
            pool, client=client, backend_url="http://x", model="m",
        )
        assert len(result) == 1
        assert result[0].hypothesis_type == "counterfactual"
        assert len(pool.inserted) == 1


# ──────────────────────────────────────────────────────────────
# Stage D.3 — Exception
# ──────────────────────────────────────────────────────────────


class TestException:

    @pytest.mark.asyncio
    async def test_happy_path(self):
        pool = _store_pool()
        client = _llm_client({
            "hypothesis": "rule fails in pediatric patients",
            "mechanism": "developing liver lacks the metabolic pathway",
            "test": "observe drug-X effect in patients under 12",
            "surprise_level": "moderate",
            "plausibility": 0.7,
            "test_predicate": {
                "kind": "ltm_observation",
                "anchors": ["drug-X", "pediatric_patient"],
                "watch_for": "drug-X failure in pediatric patient",
                "polarity": "confirms",
                "ltm_query_hint": "pediatric drug-X",
            },
        })

        result = await hypothesis.generate_exception_hypothesis(
            pool, rule_description="drug-X always lowers BP",
            rule_anchor="drug-X",
            counterexample_description="patient #42 (age 10) BP unchanged",
            client=client, backend_url="http://x", model="m",
            domain="medicine",
        )
        assert result is not None
        assert result.hypothesis_type == "exception"
        assert result.surprise_source["kind"] == "rule_violation"
        assert "pediatric" in result.description.lower()
        assert len(pool.inserted) == 1

    @pytest.mark.asyncio
    async def test_llm_failure_returns_none(self):
        pool = _store_pool()
        client = MagicMock()
        client.post = AsyncMock(side_effect=Exception("LLM dead"))
        result = await hypothesis.generate_exception_hypothesis(
            pool, rule_description="X", rule_anchor="X",
            counterexample_description="Y",
            client=client, backend_url="http://x", model="m",
        )
        assert result is None
        assert pool.inserted == []


# ──────────────────────────────────────────────────────────────
# Stage D.4 — Analogical completion
# ──────────────────────────────────────────────────────────────


class TestAnalogicalCompletion:

    @pytest.mark.asyncio
    async def test_no_unmatched_returns_empty(self):
        """If the target region has all features of the source, there's
        nothing to predict."""
        pool = _store_pool()
        client = MagicMock()
        result = await hypothesis.generate_analogical_hypotheses(
            pool,
            source_region={"label": "src"},
            target_region={"label": "tgt"},
            mapping={"matched_features": ["a", "b"],
                     "unmatched_in_target": []},
            client=client, backend_url="http://x", model="m",
        )
        assert result == []
        client.post.assert_not_called() if hasattr(client.post, "assert_not_called") else None

    @pytest.mark.asyncio
    async def test_proposes_predicted_feature(self):
        pool = _store_pool()
        client = _llm_client({
            "hypothesis": "tgt region may have feature_c",
            "mechanism": "structural similarity predicts feature transfer",
            "test": "look for feature_c in tgt region nodes",
            "surprise_level": "moderate",
            "plausibility": 0.6,
            "test_predicate": {
                "kind": "edge_appearance",
                "anchors": ["tgt", "feature_c"],
                "watch_for": "feature_c edge in tgt region",
                "polarity": "confirms",
                "ltm_query_hint": "tgt feature_c",
            },
        })

        result = await hypothesis.generate_analogical_hypotheses(
            pool,
            source_region={"label": "src"},
            target_region={"label": "tgt"},
            mapping={
                "matched_features": ["feature_a", "feature_b"],
                "unmatched_in_target": ["feature_c"],
            },
            client=client, backend_url="http://x", model="m",
        )
        assert len(result) == 1
        assert result[0].hypothesis_type == "analogical_completion"
        assert result[0].surprise_source["predicted_feature"] == "feature_c"
        assert result[0].surprise_source["kind"] == "analogy_found"
        assert len(pool.inserted) == 1

    @pytest.mark.asyncio
    async def test_caps_at_max_predictions(self):
        """Even if the analogy has many unmatched features, we cap how
        many predictions we make — each is one LLM call."""
        pool = _store_pool()
        # Same response shape for every call
        client = _llm_client({
            "hypothesis": "x", "mechanism": "y", "test": "z",
            "surprise_level": "moderate", "plausibility": 0.5,
            "test_predicate": {
                "kind": "edge_appearance",
                "anchors": ["tgt", "feature"], "watch_for": "x",
                "polarity": "confirms", "ltm_query_hint": "x",
            },
        })

        result = await hypothesis.generate_analogical_hypotheses(
            pool,
            source_region={"label": "src"},
            target_region={"label": "tgt"},
            mapping={
                "matched_features": ["m"],
                "unmatched_in_target": ["f1", "f2", "f3", "f4", "f5"],
            },
            client=client, backend_url="http://x", model="m",
            max_predictions=3,
        )
        assert len(result) == 3
        # The LLM was called exactly 3 times (not 5)
        assert client.post.await_count == 3


# ──────────────────────────────────────────────────────────────
# Stage D.5 — Shared candidate builder
# ──────────────────────────────────────────────────────────────


class TestCandidateBuilder:

    def test_default_surprise_used_when_invalid(self):
        c = hypothesis._candidate_from_llm_response(
            {"hypothesis": "h", "mechanism": "m", "test": "t",
             "surprise_level": "banana",  # invalid
             "plausibility": 0.5,
             "test_predicate": {}},
            hypothesis_type="mechanistic",
            path_node_ids=[1, 2], path_labels=["a", "b"],
            path_edge_types=["causes"], path_edge_ids=[10],
            fallback_anchors=["a", "b"],
            default_surprise="low",
        )
        assert c.surprise_level == "low"

    def test_plausibility_coerced_safely(self):
        """Non-numeric plausibility gets clamped to 0.0 — no crash."""
        c = hypothesis._candidate_from_llm_response(
            {"hypothesis": "h", "mechanism": "m", "test": "t",
             "surprise_level": "high",
             "plausibility": "not a number",  # invalid
             "test_predicate": {}},
            hypothesis_type="mechanistic",
            path_node_ids=[1, 2], path_labels=["a", "b"],
            path_edge_types=["causes"], path_edge_ids=[10],
            fallback_anchors=["a", "b"],
        )
        assert c.plausibility == 0.0

    def test_description_merges_hypothesis_and_mechanism(self):
        c = hypothesis._candidate_from_llm_response(
            {"hypothesis": "X causes Y",
             "mechanism": "via Z",
             "test": "t", "surprise_level": "moderate",
             "plausibility": 0.7, "test_predicate": {}},
            hypothesis_type="mechanistic",
            path_node_ids=[1], path_labels=["a"],
            path_edge_types=[], path_edge_ids=[],
            fallback_anchors=["a", "b"],
        )
        assert "X causes Y" in c.description
        assert "via Z" in c.description


# ──────────────────────────────────────────────────────────────
# Stage D.6 — Config flag defaults
# ──────────────────────────────────────────────────────────────


class TestStageD_ConfigFlags:

    def test_mechanistic_defaults_on(self):
        """Mechanistic fills the 0.5.0 mechanism gap — default on."""
        import importlib, os, nmem_sym.config as cfg_mod
        os.environ.pop("NMEM_SYM_HYPOTHESIS_MECHANISTIC_ENABLED", None)
        importlib.reload(cfg_mod)
        assert cfg_mod.settings.hypothesis_mechanistic_enabled is True

    def test_counterfactual_defaults_on(self):
        """Counterfactual GRADUATED default-on for the v1.0.0 wild-test release (was corpus-bound opt-in)."""
        import importlib, os, nmem_sym.config as cfg_mod
        os.environ.pop("NMEM_SYM_HYPOTHESIS_COUNTERFACTUAL_ENABLED", None)
        importlib.reload(cfg_mod)
        assert cfg_mod.settings.hypothesis_counterfactual_enabled is True

    def test_exception_and_analogical_default_on(self):
        """Event-driven shapes default on — they only fire when their
        trigger fires, so they have low autonomous cost."""
        import importlib, os, nmem_sym.config as cfg_mod
        os.environ.pop("NMEM_SYM_HYPOTHESIS_EXCEPTION_ENABLED", None)
        os.environ.pop("NMEM_SYM_HYPOTHESIS_ANALOGICAL_COMPLETION_ENABLED", None)
        importlib.reload(cfg_mod)
        assert cfg_mod.settings.hypothesis_exception_enabled is True
        assert cfg_mod.settings.hypothesis_analogical_completion_enabled is True
