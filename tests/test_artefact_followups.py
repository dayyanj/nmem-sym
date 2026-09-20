"""
Acceptance tests for the 0.5.5 follow-ups driven by the
emergent-gravity deployment artefact bundle.

Three follow-ups:

  1. concept-cluster fallback: when resolved-prediction outcome nodes
     are too few, cluster the top-N most-grounded nodes so
     concept_clusters is non-empty on any populated graph.
  2. hole-bridge tagging: dreamstate._hypothesize_holes writes
     `surprise_level='low'` so hypothesis_stats.hit_rate excludes
     structural pointers.
  3. edge_distribution.by_type + other_types breakdown in
     bridge.healthcheck() and a status warning when 'other' > 10%.

No real LLM or DB required.
"""
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from nmem_sym import config, hypothesis, self_model
from nmem_sym.bridge import SymbolBridge


# ──────────────────────────────────────────────────────────────
# Follow-up 1: concept-cluster fallback
# ──────────────────────────────────────────────────────────────


class _FakePool:
    def __init__(self):
        self.outcome_ids: list[int] = []
        self.fallback_ids: list[int] = []
        self.captured_queries: list[tuple[str, tuple]] = []

    async def fetch(self, sql, *args):
        self.captured_queries.append((sql, args))
        if "FROM symbol_predictions" in sql and "status IN" in sql:
            return [{"id": i} for i in self.outcome_ids]
        if "FROM symbol_nodes" in sql and "ORDER BY groundedness DESC" in sql:
            return [{"id": i} for i in self.fallback_ids]
        return []


class TestConceptClusterFallback:

    @pytest.mark.asyncio
    async def test_uses_resolved_predictions_when_sufficient(self, monkeypatch):
        """When there are >= MIN_OUTCOME_NODES resolved predictions, use
        them directly — no fallback fetch."""
        monkeypatch.setattr(config.settings, "self_model_cluster_min_outcome_nodes", 5)

        # Stub cluster_concept_nodes so we can inspect what ids were
        # passed in.
        passed_ids = {}
        async def fake_cluster(pool, ids, **kwargs):
            passed_ids["ids"] = list(ids)
            return []
        monkeypatch.setattr(self_model, "cluster_concept_nodes", fake_cluster)
        monkeypatch.setattr(self_model, "_concept_cluster_accuracy",
                            AsyncMock(return_value=[]))

        pool = _FakePool()
        pool.outcome_ids = [1, 2, 3, 4, 5, 6]  # >= threshold

        # collect_stats needs more queries; minimal stub for the parts
        # the test touches.
        pool.fetchval = AsyncMock(return_value=0)
        pool.fetchrow = AsyncMock(return_value=None)

        stats = await self_model.collect_stats(pool)
        assert stats["concept_cluster_source"] == "resolved_predictions"
        assert passed_ids["ids"] == [1, 2, 3, 4, 5, 6]

    @pytest.mark.asyncio
    async def test_falls_back_to_top_grounded_when_predictions_scarce(self, monkeypatch):
        """When resolved-prediction count < threshold, fall back to
        top-N-by-groundedness nodes."""
        monkeypatch.setattr(config.settings, "self_model_cluster_min_outcome_nodes", 5)
        monkeypatch.setattr(config.settings, "self_model_cluster_fallback_top_n", 100)

        passed_ids = {}
        async def fake_cluster(pool, ids, **kwargs):
            passed_ids["ids"] = list(ids)
            return []
        monkeypatch.setattr(self_model, "cluster_concept_nodes", fake_cluster)
        monkeypatch.setattr(self_model, "_concept_cluster_accuracy",
                            AsyncMock(return_value=[]))

        pool = _FakePool()
        pool.outcome_ids = [1, 2]  # below threshold (5)
        pool.fallback_ids = list(range(10, 60))  # 50 top-grounded nodes
        pool.fetchval = AsyncMock(return_value=0)
        pool.fetchrow = AsyncMock(return_value=None)

        stats = await self_model.collect_stats(pool)
        assert stats["concept_cluster_source"] == "top_grounded_fallback"
        assert passed_ids["ids"] == list(range(10, 60))

    @pytest.mark.asyncio
    async def test_derive_assessments_emits_coverage_labels_on_fallback(self, monkeypatch):
        """On the fallback path, clusters have total=0 (no predictions)
        but should still produce coverage-density assessments based on
        cluster size."""
        monkeypatch.setattr(config.settings, "self_model_min_evidence", 5)
        monkeypatch.setattr(config.settings, "self_model_capability_threshold", 0.7)

        stats = {
            "domain_accuracy": {},
            "node_types": {},
            "concept_clusters": [
                {
                    "label": "general relativity",
                    "node_ids": list(range(100, 125)),  # 25 nodes
                    "central_node_id": 100,
                    "size": 25,
                    "avg_groundedness": 4.0,
                    "confirmed": 0, "refuted": 0, "expired": 0, "total": 0,
                    "accuracy": 0.0,
                },
                {
                    "label": "Q-balls",
                    "node_ids": list(range(200, 205)),  # 5 nodes
                    "central_node_id": 200,
                    "size": 5,
                    "avg_groundedness": 1.5,
                    "confirmed": 0, "refuted": 0, "expired": 0, "total": 0,
                    "accuracy": 0.0,
                },
            ],
        }
        pool = MagicMock()
        pool.fetchrow = AsyncMock(return_value={"id": 999})
        pool.execute = AsyncMock(return_value=None)
        embedder = MagicMock()
        import numpy as np
        embedder.embed = MagicMock(return_value=np.zeros(16, dtype=np.float32).tolist())

        caps, lims = await self_model.derive_assessments(pool, stats, embedder)
        cap_labels = [c.label for c in caps]
        # The 25-node cluster should produce a coverage capability even
        # with no predictions
        assert any("general relativity" in lab for lab in cap_labels), (
            f"expected coverage label for 25-node cluster; got {cap_labels}"
        )


# ──────────────────────────────────────────────────────────────
# Follow-up 2: hole-bridge tagging + hit_rate exclusion
# ──────────────────────────────────────────────────────────────


class TestHoleBridgeTagging:

    @pytest.mark.asyncio
    async def test_hole_hypothesis_insert_includes_surprise_level_low(self):
        """The _hypothesize_holes INSERT must set surprise_level='low'
        and a mechanism string identifying it as a structural pointer."""
        from nmem_sym.dreamstate import DreamstateScheduler

        # Build a minimal DreamstateScheduler against fakes
        pool = MagicMock()
        captured_sql = {}

        async def fake_fetchrow(sql, *args):
            captured_sql["sql"] = sql
            captured_sql["args"] = args
            return {"id": 99}

        pool.fetchrow = fake_fetchrow
        embedder = MagicMock()
        scheduler = DreamstateScheduler(pool, embedder, vllm_backends=[])
        ids = await scheduler._hypothesize_holes([{
            "id_a": 1, "id_b": 2,
            "label_a": "X", "label_b": "Y",
            "type_a": "entity", "type_b": "entity",
            "similarity": 0.95,
        }])
        assert ids == [99]
        assert "surprise_level" in captured_sql["sql"]
        assert "'low'" in captured_sql["sql"]
        # The mechanism column should also be populated so it's not NULL
        assert "mechanism" in captured_sql["sql"]


class TestHypothesisStatsHitRate:

    @pytest.mark.asyncio
    async def test_hit_rate_excludes_surprise_low_hypotheses(self):
        """Hole-bridge hypotheses (surprise_level='low') must NOT drag
        hit_rate down. hit_rate is now grounded_gradable / gradable."""
        pool = MagicMock()

        async def fake_fetch(sql, *args):
            # by_status query
            return [
                {"status": "speculative", "cnt": 100},
                {"status": "grounded", "cnt": 5},
            ]

        async def fake_fetchrow(sql, *args):
            # gradable subset query — 30 of the 105 are 'low' so 75 are
            # gradable; all 5 grounded are gradable
            return {"gradable": 75, "grounded": 5}

        pool.fetch = fake_fetch
        pool.fetchrow = fake_fetchrow

        stats = await hypothesis.hypothesis_stats(pool)
        assert stats["total"] == 105
        assert stats["gradable"] == 75
        assert stats["grounded_gradable"] == 5
        # 5/75 = 0.067, not 5/105 = 0.048
        assert stats["hit_rate"] == round(5 / 75, 3)

    @pytest.mark.asyncio
    async def test_hit_rate_falls_back_on_missing_surprise_column(self):
        """On a database without the surprise_level column (very old
        deployment), the fetchrow raises and we fall back to the
        legacy hit_rate calculation rather than crashing."""
        pool = MagicMock()

        async def fake_fetch(sql, *args):
            return [
                {"status": "speculative", "cnt": 100},
                {"status": "grounded", "cnt": 5},
            ]

        async def fake_fetchrow(sql, *args):
            raise RuntimeError("column \"surprise_level\" does not exist")

        pool.fetch = fake_fetch
        pool.fetchrow = fake_fetchrow

        stats = await hypothesis.hypothesis_stats(pool)
        # Legacy whole-population hit_rate
        assert stats["hit_rate"] == round(5 / 105, 3)


# ──────────────────────────────────────────────────────────────
# Follow-up 3: edge_distribution.by_type + other_types + warning
# ──────────────────────────────────────────────────────────────


class TestEdgeDistributionByType:

    @pytest.mark.asyncio
    async def test_by_type_and_other_types_populated(self):
        """Healthcheck must return:
          - by_type: top 25 edge_types by frequency
          - other_types: edge_types not in any categorised group
        """
        graph = MagicMock()
        bridge = SymbolBridge(graph)
        pool = MagicMock()

        async def fake_fetch(sql, *args):
            return [
                {"edge_type": "causes", "n": 100},
                {"edge_type": "related_to", "n": 500},
                {"edge_type": "instance_of", "n": 300},
                # Two uncategorised types
                {"edge_type": "custom_evidence", "n": 200},
                {"edge_type": "domain_extension_x", "n": 150},
            ]

        pool.fetch = fake_fetch
        dist = await bridge._healthcheck_edge_distribution(pool)
        assert dist["total"] == 1250
        assert dist["causal"] == 100
        assert dist["associative"] == 500
        assert dist["structural"] == 300
        assert dist["other"] == 350
        # by_type is the top-25 (only 5 here)
        assert dist["by_type"] == {
            "related_to": 500, "instance_of": 300,
            "custom_evidence": 200, "domain_extension_x": 150,
            "causes": 100,
        }
        # other_types is everything outside the categorised groups
        assert dist["other_types"] == {
            "custom_evidence": 200, "domain_extension_x": 150,
        }


class TestSelfModelHitRateAlignment:
    """0.5.5 codex P2 regression, upgraded by Phase 0.

    History: self_model.collect_stats() carried a SECOND, hand-maintained copy
    of hypothesis_stats()'s arithmetic — and it is the copy the appraiser
    consumes (collect_stats -> snapshot -> interoception -> appraisal
    'track_record'). The two drifted: the 0.5.5 gradable-subset fix landed in
    the public helper and was missed in the duplicate, so for a whole release
    the appraiser read a different number from every operator-facing surface.

    The original tests here defended alignment by RE-SIMULATING both SQL
    shapes, which meant they could only ever catch drift they were updated to
    know about. Phase 0 deletes the duplicate outright, so alignment is now
    structural and these tests assert THAT instead: collect_stats must
    delegate, and must surface what the helper returns. A future metric change
    is written once and cannot drift by construction.
    """

    @pytest.mark.asyncio
    async def test_collect_stats_delegates_to_the_single_source_of_truth(self):
        """No second implementation: whatever the helper says, the snapshot says."""
        pool = MagicMock()
        pool.fetch = AsyncMock(return_value=[])
        pool.fetchrow = AsyncMock(return_value=None)
        pool.fetchval = AsyncMock(return_value=0)

        canned = {
            "total": 105, "by_status": {"speculative": 100, "grounded": 5},
            "gradable": 75, "grounded_gradable": 5, "hit_rate": round(5 / 75, 3),
            "self_confirmed_rate": 0.926, "refutation_rate": None,
            "ledger_refutation_rate": 0.25, "unfalsifiable_rate": 0.75,
            "self_model_endpoint_rate": 0.603,
        }
        with patch("nmem_sym.hypothesis.hypothesis_stats",
                   AsyncMock(return_value=canned)) as spy:
            stats = await self_model.collect_stats(pool)

        spy.assert_awaited_once()
        h = stats["hypotheses"]
        assert h["total"] == 105
        assert h["gradable"] == 75
        assert h["grounded_gradable"] == 5
        # The gradable hit_rate, not the legacy whole-population 5/105.
        assert h["hit_rate"] == round(5 / 75, 3)
        # Phase 0 signals reach the snapshot so a self-observation can be
        # raised on a loop that is confirming itself rather than learning.
        assert h["self_confirmed_rate"] == 0.926
        assert h["unfalsifiable_rate"] == 0.75
        assert h["self_model_endpoint_rate"] == 0.603

    @pytest.mark.asyncio
    async def test_snapshot_degrades_to_a_neutral_prior_not_a_fabricated_rate(self):
        """On a metrics failure, omit hit_rate rather than invent one.

        An earlier version of this test asserted the opposite — that hit_rate
        must ALWAYS be present, on the reasoning that omitting it lets
        interoception fall back to its 0.2 default and report a
        plausible-looking track record for a failing subsystem. That reasoning
        was wrong, because the alternative is worse: the fabricated value was
        0, which is not neutral but maximally bad, and
        detect_self_observations() turns it into a PERSISTED belief that the
        agent's hypothesis ability has collapsed. Given a choice between a
        neutral prior and a fabricated extreme that writes cognition, take the
        prior. `stats_unavailable` keeps the outage legible, which was the
        legitimate half of the original concern.

        Snapshot collection must still not break, and the structural keys
        stay so downstream shape assumptions hold.
        """
        pool = MagicMock()
        pool.fetch = AsyncMock(return_value=[])
        pool.fetchrow = AsyncMock(return_value=None)
        pool.fetchval = AsyncMock(return_value=0)

        with patch("nmem_sym.hypothesis.hypothesis_stats",
                   AsyncMock(side_effect=RuntimeError("relation does not exist"))):
            stats = await self_model.collect_stats(pool)

        h = stats["hypotheses"]
        for key in ("by_status", "total", "gradable", "grounded_gradable"):
            assert key in h, f"structural key {key!r} missing"
        assert "hit_rate" not in h
        assert h["stats_unavailable"] is True

    @pytest.mark.asyncio
    async def test_metrics_outage_does_not_manufacture_a_self_belief(self):
        """An observability failure must not write cognition.

        The fail-open branch used to fill in hit_rate=0 to keep the dict shape
        stable. detect_self_observations() then compared that against the
        previous snapshot, concluded the rate had collapsed, and PERSISTED a
        "My hypothesis hit rate dropped from X% to 0%" self_observation node
        with the valence that rides along. A failed query would have created a
        durable false belief about the self — the one thing this slice must
        never do.
        """
        pool = MagicMock()
        pool.fetch = AsyncMock(return_value=[])
        pool.fetchrow = AsyncMock(return_value=None)
        pool.fetchval = AsyncMock(return_value=0)

        with patch("nmem_sym.hypothesis.hypothesis_stats",
                   AsyncMock(side_effect=RuntimeError("relation does not exist"))):
            stats = await self_model.collect_stats(pool)

        h = stats["hypotheses"]
        # No fabricated rate at all, and the outage is legible.
        assert h["stats_unavailable"] is True
        assert "hit_rate" not in h, "a metrics outage must not assert a hit rate"

        # A healthy previous snapshot + this outage must raise NO degradation
        # observation. (0.6 -> absent would trip `curr < prev * 0.7` if the
        # absent value were read as 0 via .get().)
        embedder = MagicMock()
        embedder.embed = MagicMock(return_value=[0.0] * 384)
        obs_pool = MagicMock()
        obs_pool.fetch = AsyncMock(return_value=[])
        obs_pool.fetchrow = AsyncMock(return_value=None)
        obs_pool.fetchval = AsyncMock(return_value=1)
        obs_pool.execute = AsyncMock(return_value="INSERT 0 1")
        healthy_prev = {"hypotheses": {"hit_rate": 0.6}}

        obs = await self_model.record_observations(
            obs_pool, stats, embedder, healthy_prev)
        assert not [o for o in obs if o.trigger == "hypothesis_degradation"]

        # The check must still fire on a REAL drop — the guard suppresses
        # outages, not the signal.
        real_drop = dict(stats)
        real_drop["hypotheses"] = {"hit_rate": 0.1, "total": 1, "by_status": {},
                                   "gradable": 1, "grounded_gradable": 0}
        obs = await self_model.record_observations(
            obs_pool, real_drop, embedder, healthy_prev)
        assert [o for o in obs if o.trigger == "hypothesis_degradation"]

    @pytest.mark.asyncio
    async def test_older_db_without_surprise_level_does_not_crash(self):
        """Pre-0.6.0 schema: the helper's own fallback path still yields a
        legacy whole-population hit_rate, and collect_stats passes it through."""
        pool = MagicMock()

        async def fake_fetch(sql, *args):
            if "FROM symbol_hypotheses" in sql and "GROUP BY status" in sql:
                return [
                    {"status": "speculative", "cnt": 100},
                    {"status": "grounded", "cnt": 5},
                ]
            return []

        async def fake_fetchrow(sql, *args):
            if "FILTER (WHERE surprise_level" in sql:
                raise RuntimeError('column "surprise_level" does not exist')
            return None

        pool.fetch = fake_fetch
        pool.fetchrow = fake_fetchrow
        pool.fetchval = AsyncMock(return_value=0)

        stats = await self_model.collect_stats(pool)
        assert stats["hypotheses"]["hit_rate"] == round(5 / 105, 3)


class TestStatusOtherWarning:
    def test_status_fires_warning_on_high_other_share(self):
        from nmem_sym.status import _evaluate_warnings
        health = {
            "subsystems": {},
            "plugins_pending": [],
            "stats": {},
            "feedback_channels": {
                "predictions": {"pending": 0, "resolved": 0},
                "hypotheses": {"total": 0, "grounded": 0, "speculative": 0},
                "plasticity": {"myelinated": 0, "hebbian_shortcuts": 0},
                "analogies": {"total": 0},
                "activation_traces": {"total": 100, "last_hour": 5},
                "schemas": {"total": 5},
                "edge_distribution": {
                    "causal": 50, "mechanism": 50, "structural": 200,
                    "temporal": 0, "associative": 200, "self_model": 50,
                    "procedural": 50, "other": 400,  # 40% other
                    "total": 1000,
                    "by_type": {},
                    "other_types": {
                        "custom_x": 250, "domain_y": 100, "noise_z": 50,
                    },
                },
            },
        }
        warnings = _evaluate_warnings(health)
        flat = "\n".join(warnings)
        assert "other" in flat.lower()
        # The warning should name the top contenders
        assert "custom_x" in flat
        assert "domain_y" in flat
