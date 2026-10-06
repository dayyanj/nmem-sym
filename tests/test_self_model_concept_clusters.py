"""
Acceptance tests for the 0.5.2 self-model concept-cluster aggregation.

Covers the items in docs/0.5.2-implementation-plan.md:

  A: cluster_concept_nodes produces sensibly-grouped clusters and
     drops singletons.
  B: collect_stats populates stats['concept_clusters'] when enabled
     and skips it when disabled.
  C: derive_assessments runs the concept-cluster path alongside the
     existing node_type path.
  D: env-var gating is honoured.

No real DB or LLM required.
"""
import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from nmem_sym import config, self_model


# ──────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────


def _make_embedding(seed: int, group: int, dim: int = 16) -> list[float]:
    """Synthetic embedding centred on `group`'s region of dim-space.

    Three clearly-separated groups: group=0 lights the first third,
    group=1 the middle third, group=2 the last third. A small random
    perturbation keeps the vectors distinct within a group without
    crossing the boundary.
    """
    rng = np.random.default_rng(seed)
    vec = rng.normal(0, 0.02, size=dim).astype(np.float32)
    region = dim // 3
    if group == 0:
        vec[:region] += 1.0
    elif group == 1:
        vec[region:2 * region] += 1.0
    else:
        vec[2 * region:] += 1.0
    return vec.tolist()


def _row(node_id: int, label: str, groundedness: int, embedding: list[float]) -> dict:
    """Build an asyncpg-style row dict."""
    return {
        "id": node_id,
        "label": label,
        "embedding": "[" + ",".join(f"{x:.4f}" for x in embedding) + "]",
        "groundedness": groundedness,
    }


# ──────────────────────────────────────────────────────────────
# Item A — cluster_concept_nodes
# ──────────────────────────────────────────────────────────────


class TestClusterConceptNodes:
    """The clustering helper must produce sensible groups, drop
    singletons, and label each cluster by its most-grounded node."""

    @pytest.mark.asyncio
    async def test_three_separated_groups_yield_three_clusters(self):
        rows = []
        for i in range(4):
            rows.append(_row(i, f"black_hole_{i}", 1, _make_embedding(i, 0)))
        for i in range(4, 8):
            rows.append(_row(i, f"qball_{i}", 1, _make_embedding(i, 1)))
        for i in range(8, 12):
            rows.append(_row(i, f"dm_{i}", 1, _make_embedding(i, 2)))

        pool = MagicMock()
        pool.fetch = AsyncMock(return_value=rows)

        clusters = await self_model.cluster_concept_nodes(
            pool, list(range(12)),
        )
        assert len(clusters) == 3
        assert sorted(c["size"] for c in clusters) == [4, 4, 4]

    @pytest.mark.asyncio
    async def test_singleton_clusters_are_dropped(self, monkeypatch):
        monkeypatch.setattr(config.settings, "self_model_cluster_min_size", 3)
        rows = []
        # One nice cluster of 4
        for i in range(4):
            rows.append(_row(i, f"cluster_a_{i}", 1, _make_embedding(i, 0)))
        # And two singletons far from each other and from the cluster
        rows.append(_row(99, "lone_b", 1, _make_embedding(99, 1)))
        rows.append(_row(100, "lone_c", 1, _make_embedding(100, 2)))

        pool = MagicMock()
        pool.fetch = AsyncMock(return_value=rows)
        clusters = await self_model.cluster_concept_nodes(
            pool, list(range(4)) + [99, 100],
        )
        assert len(clusters) == 1
        assert clusters[0]["size"] == 4
        assert all("lone" not in label for label in [m for c in clusters for m in [c["label"]]])

    @pytest.mark.asyncio
    async def test_cluster_label_is_most_grounded_node(self):
        # Four nodes in one cluster; node id=7 has the highest groundedness
        # so its label must win.
        rows = [
            _row(1, "minor_a", 1, _make_embedding(1, 0)),
            _row(2, "minor_b", 2, _make_embedding(2, 0)),
            _row(7, "black_hole", 99, _make_embedding(7, 0)),
            _row(3, "minor_c", 3, _make_embedding(3, 0)),
        ]
        pool = MagicMock()
        pool.fetch = AsyncMock(return_value=rows)
        clusters = await self_model.cluster_concept_nodes(
            pool, [1, 2, 3, 7],
        )
        assert len(clusters) == 1
        assert clusters[0]["label"] == "black_hole"

    @pytest.mark.asyncio
    async def test_empty_input_returns_empty(self):
        pool = MagicMock()
        pool.fetch = AsyncMock(return_value=[])
        clusters = await self_model.cluster_concept_nodes(pool, [])
        assert clusters == []

    @pytest.mark.asyncio
    async def test_undersized_input_returns_empty(self, monkeypatch):
        monkeypatch.setattr(config.settings, "self_model_cluster_min_size", 3)
        rows = [
            _row(1, "a", 1, _make_embedding(1, 0)),
            _row(2, "b", 1, _make_embedding(2, 0)),
        ]
        pool = MagicMock()
        pool.fetch = AsyncMock(return_value=rows)
        clusters = await self_model.cluster_concept_nodes(pool, [1, 2])
        assert clusters == []


# ──────────────────────────────────────────────────────────────
# Item B — concept-cluster accuracy aggregation
# ──────────────────────────────────────────────────────────────


class TestConceptClusterAccuracy:
    """_concept_cluster_accuracy must aggregate symbol_predictions
    outcomes by cluster membership and report confirmed/refuted/etc."""

    @pytest.mark.asyncio
    async def test_accuracy_aggregated_per_cluster(self):
        clusters = [
            {"label": "black_hole", "node_ids": [1, 2, 3], "size": 3,
             "avg_groundedness": 4.0},
            {"label": "qball", "node_ids": [10, 11], "size": 2,
             "avg_groundedness": 2.0},
        ]
        # Per-cluster prediction outcomes
        per_cluster = {
            tuple([1, 2, 3]): {"confirmed": 7, "refuted": 1, "expired": 0, "total": 8},
            tuple([10, 11]): {"confirmed": 1, "refuted": 4, "expired": 0, "total": 5},
        }

        pool = MagicMock()
        async def fetchrow(sql, node_ids):
            return per_cluster[tuple(node_ids)]
        pool.fetchrow = fetchrow

        enriched = await self_model._concept_cluster_accuracy(pool, clusters)
        assert len(enriched) == 2
        first = next(c for c in enriched if c["label"] == "black_hole")
        assert first["accuracy"] == 0.875
        second = next(c for c in enriched if c["label"] == "qball")
        assert second["accuracy"] == 0.2


# ──────────────────────────────────────────────────────────────
# Item C — derive_assessments concept-cluster path
# ──────────────────────────────────────────────────────────────


class TestDeriveAssessmentsConceptPath:
    """derive_assessments should produce both node-type and concept-cluster
    assessments when both have qualifying data."""

    @pytest.mark.asyncio
    async def test_both_paths_emit_assessments(self, monkeypatch):
        monkeypatch.setattr(config.settings, "self_model_min_evidence", 5)
        monkeypatch.setattr(config.settings, "self_model_capability_threshold", 0.7)
        monkeypatch.setattr(config.settings, "self_model_limitation_threshold", 0.3)

        stats = {
            # Existing node_type path
            "domain_accuracy": {
                "concept": {
                    "confirmed": 9, "refuted": 1, "expired": 0, "total": 10,
                    "accuracy": 0.9,
                },
            },
            "node_types": {},
            # New concept-cluster path
            "concept_clusters": [
                {
                    "label": "black hole thermodynamics",
                    "node_ids": [101, 102, 103, 104],
                    "size": 4, "avg_groundedness": 5.0,
                    "confirmed": 8, "refuted": 0, "expired": 1, "total": 9,
                    "accuracy": 0.889,
                },
                {
                    "label": "Q-ball cosmology",
                    "node_ids": [201, 202, 203, 204],
                    "size": 4, "avg_groundedness": 2.5,
                    "confirmed": 1, "refuted": 4, "expired": 1, "total": 6,
                    "accuracy": 0.167,
                },
            ],
        }

        # The downstream upsert calls fetchrow / execute; stub them.
        pool = MagicMock()
        pool.fetchrow = AsyncMock(return_value={"id": 999})
        pool.execute = AsyncMock(return_value=None)
        embedder = MagicMock()
        embedder.embed = MagicMock(return_value=np.zeros(16, dtype=np.float32).tolist())

        caps, lims = await self_model.derive_assessments(pool, stats, embedder)

        cap_labels = [c.label for c in caps]
        lim_labels = [lim.label for lim in lims]

        # Node-type capability ("concept")
        assert any("concept" in lab for lab in cap_labels), cap_labels
        # Concept-cluster capability (high-accuracy cluster)
        assert any("black hole thermodynamics" in lab for lab in cap_labels), cap_labels
        # Concept-cluster limitation (low-accuracy cluster)
        assert any("Q-ball cosmology" in lab for lab in lim_labels), lim_labels

    @pytest.mark.asyncio
    async def test_negative_outcome_cluster_reframed_as_foresight(self, monkeypatch):
        # A high-accuracy cluster whose OUTCOME is a failure must be reframed to foresight
        # ("I'm well-calibrated about locating ...") — NOT "I'm good at predicting failure ..." — while
        # keeping the identity key (domain) stable so an existing row self-heals to the new label.
        monkeypatch.setattr(config.settings, "self_model_min_evidence", 5)
        monkeypatch.setattr(config.settings, "self_model_capability_threshold", 0.7)
        stats = {"domain_accuracy": {}, "node_types": {}, "concept_clusters": [{
            "label": "failure to locate configuration files", "node_ids": [1, 2, 3, 4],
            "size": 4, "avg_groundedness": 3.0, "confirmed": 8, "refuted": 1, "expired": 0,
            "total": 9, "accuracy": 0.89}]}
        pool = MagicMock()
        pool.fetchrow = AsyncMock(return_value={"id": 1})
        pool.execute = AsyncMock(return_value=None)
        embedder = MagicMock()
        embedder.embed = MagicMock(return_value=np.zeros(16, dtype=np.float32).tolist())
        caps, _ = await self_model.derive_assessments(pool, stats, embedder)
        cap_labels = [c.label for c in caps]
        assert any("well-calibrated about locating configuration files" in lab for lab in cap_labels), cap_labels
        assert not any("good at predicting failure" in lab for lab in cap_labels), cap_labels
        # identity key unchanged → existing row self-heals
        cap = next(c for c in caps if "well-calibrated" in c.label)
        assert cap.domain == "failure to locate configuration files"

    @pytest.mark.asyncio
    async def test_low_total_concept_clusters_dropped(self, monkeypatch):
        """Concept clusters whose total < SELF_MODEL_MIN_EVIDENCE must
        be skipped (not enough data to claim a capability)."""
        monkeypatch.setattr(config.settings, "self_model_min_evidence", 5)
        stats = {
            "domain_accuracy": {},
            "node_types": {},
            "concept_clusters": [
                {
                    "label": "tiny cluster",
                    "node_ids": [1, 2, 3],
                    "size": 3, "avg_groundedness": 1.0,
                    "confirmed": 2, "refuted": 0, "expired": 0, "total": 2,
                    "accuracy": 1.0,
                },
            ],
        }
        pool = MagicMock()
        pool.fetchrow = AsyncMock(return_value={"id": 999})
        pool.execute = AsyncMock(return_value=None)
        embedder = MagicMock()
        embedder.embed = MagicMock(return_value=np.zeros(16, dtype=np.float32).tolist())

        caps, lims = await self_model.derive_assessments(pool, stats, embedder)
        assert not any("tiny cluster" in c.label for c in caps + lims), (
            "low-total cluster should be dropped"
        )

    @pytest.mark.asyncio
    async def test_self_prefixed_cluster_labels_skipped(self, monkeypatch):
        """Cluster labels starting with `self_` come from the self-model
        itself; we shouldn't recurse into recursive capability claims."""
        monkeypatch.setattr(config.settings, "self_model_min_evidence", 1)
        stats = {
            "domain_accuracy": {},
            "node_types": {},
            "concept_clusters": [
                {
                    "label": "self_observation",
                    "node_ids": [1, 2, 3, 4, 5],
                    "size": 5, "avg_groundedness": 1.0,
                    "confirmed": 5, "refuted": 0, "expired": 0, "total": 5,
                    "accuracy": 1.0,
                },
            ],
        }
        pool = MagicMock()
        pool.fetchrow = AsyncMock(return_value={"id": 999})
        pool.execute = AsyncMock(return_value=None)
        embedder = MagicMock()
        embedder.embed = MagicMock(return_value=np.zeros(16, dtype=np.float32).tolist())

        caps, lims = await self_model.derive_assessments(pool, stats, embedder)
        assert not any("self_" in c.label for c in caps + lims)


# ──────────────────────────────────────────────────────────────
# Item D — env-var gating
# ──────────────────────────────────────────────────────────────


class TestCentralNodeEdgeWiring:
    """0.5.2 codex P2 regression. Concept-cluster assessments must be
    linked back to their cluster's central node via the
    self_capable_of / self_limited_by edge, NOT via a `WHERE node_type
    = $1` lookup that uses the cluster label as if it were a node_type
    (which it isn't — cluster labels are node labels).
    """

    @pytest.mark.asyncio
    async def test_cluster_path_links_via_central_node_id(self, monkeypatch):
        monkeypatch.setattr(config.settings, "self_model_min_evidence", 5)
        monkeypatch.setattr(config.settings, "self_model_capability_threshold", 0.7)

        stats = {
            "domain_accuracy": {},
            "node_types": {},
            "concept_clusters": [
                {
                    "label": "black hole thermodynamics",
                    "node_ids": [101, 102, 103, 104],
                    "central_node_id": 101,
                    "size": 4, "avg_groundedness": 5.0,
                    "confirmed": 8, "refuted": 0, "expired": 1, "total": 9,
                    "accuracy": 0.889,
                },
            ],
        }

        # Capture every fetchrow call so we can see which lookups
        # actually fired. The cluster path should look up by id; the
        # legacy node_type lookup must NOT be the one that finds the
        # central node.
        fetchrow_calls: list[tuple[str, tuple]] = []
        execute_calls: list[tuple[str, tuple]] = []
        upserted_self_node_id = 999

        async def fetchrow(sql, *args):
            fetchrow_calls.append((sql, args))
            # First call: the self-node upsert (RETURNING id)
            if "INSERT INTO symbol_nodes" in sql:
                return {"id": upserted_self_node_id}
            # The id-based lookup (new path) returns a row
            if "WHERE id = $1 AND NOT archived" in sql:
                return {"id": args[0]}
            # The legacy node_type lookup (old path). If the cluster
            # path falls back here it would return NOTHING because
            # cluster labels aren't node_types.
            if "WHERE node_type = $1" in sql:
                return None
            return None

        async def execute(sql, *args):
            execute_calls.append((sql, args))

        pool = MagicMock()
        pool.fetchrow = fetchrow
        pool.execute = execute
        embedder = MagicMock()
        embedder.embed = MagicMock(return_value=np.zeros(16, dtype=np.float32).tolist())

        caps, lims = await self_model.derive_assessments(pool, stats, embedder)
        assert len(caps) == 1, "concept-cluster capability should have been emitted"

        # 1. The id-based lookup MUST have been called with the
        #    cluster's central_node_id.
        id_lookups = [args for (sql, args) in fetchrow_calls
                      if "WHERE id = $1 AND NOT archived" in sql]
        assert id_lookups, (
            "central_node_id lookup never ran — cluster path will fall "
            "back to the node_type lookup that codex P2 flagged"
        )
        assert (101,) in id_lookups, (
            f"expected lookup by central_node_id=101, saw {id_lookups}"
        )

        # 2. A self_capable_of edge INSERT must have been issued linking
        #    the new self-node to the cluster's central node.
        edge_inserts = [
            args for (sql, args) in execute_calls
            if "INSERT INTO symbol_edges" in sql
        ]
        assert edge_inserts, (
            "no edge was inserted — the concept-cluster assessment is "
            "floating in the graph with no link back to its cluster. "
            "See codex 0.5.2 P2."
        )
        # The args layout is (source_self_node_id, target_central_node_id, edge_type, ...)
        first_insert = edge_inserts[0]
        assert first_insert[0] == upserted_self_node_id
        assert first_insert[1] == 101  # central_node_id
        assert first_insert[2] in ("self_capable_of", "self_limited_by")

    @pytest.mark.asyncio
    async def test_legacy_node_type_path_still_works(self, monkeypatch):
        """Belt-and-braces: the legacy node-type aggregation path must
        keep using the WHERE node_type lookup so existing behaviour is
        unaffected."""
        monkeypatch.setattr(config.settings, "self_model_min_evidence", 5)
        monkeypatch.setattr(config.settings, "self_model_capability_threshold", 0.7)

        stats = {
            "domain_accuracy": {
                "concept": {
                    "confirmed": 9, "refuted": 1, "expired": 0, "total": 10,
                    "accuracy": 0.9,
                },
            },
            "node_types": {},
            "concept_clusters": [],
        }

        fetchrow_calls: list[tuple[str, tuple]] = []

        async def fetchrow(sql, *args):
            fetchrow_calls.append((sql, args))
            if "INSERT INTO symbol_nodes" in sql:
                return {"id": 999}
            if "WHERE node_type = $1" in sql:
                return {"id": 42}  # the "concept" central node
            return None

        pool = MagicMock()
        pool.fetchrow = fetchrow
        pool.execute = AsyncMock(return_value=None)
        embedder = MagicMock()
        embedder.embed = MagicMock(return_value=np.zeros(16, dtype=np.float32).tolist())

        await self_model.derive_assessments(pool, stats, embedder)

        type_lookups = [args for (sql, args) in fetchrow_calls
                        if "WHERE node_type = $1" in sql]
        assert ("concept",) in type_lookups, (
            "legacy node-type assessment should still resolve its central "
            "node via the node_type lookup"
        )


class TestEnvGating:

    @pytest.mark.asyncio
    async def test_collect_stats_skips_clusters_when_disabled(self, monkeypatch):
        """SELF_MODEL_CONCEPT_CLUSTERS=False must bypass the new
        aggregation path entirely so the pre-0.5.2 stats shape is
        reproducible bit-for-bit."""
        monkeypatch.setattr(config.settings, "self_model_concept_clusters", False)

        pool = MagicMock()
        # Just enough to make collect_stats not throw — the cluster
        # path is what we're verifying, everything else is a stub.
        pool.fetch = AsyncMock(return_value=[])
        pool.fetchrow = AsyncMock(return_value={"total_resolved": 0})
        pool.fetchval = AsyncMock(return_value=0)

        stats = await self_model.collect_stats(pool)
        assert stats["concept_clusters"] == []


def test_capability_label_reframe_unit():
    f = self_model._capability_label
    # positive / neutral outcome → default template
    assert f("black hole thermodynamics") == "I'm good at predicting black hole thermodynamics outcomes"
    # negative-valence outcome → valence-decoupled foresight label
    assert f("failure to locate configuration files") == "I'm well-calibrated about locating configuration files"
    assert f("failure to identify execution flow") == "I'm well-calibrated about identifying execution flow"
    assert f("unsuccessful search") == "I'm well-calibrated about search"
    assert f("struggle with concept predictions") == "I'm well-calibrated about concept predictions"
    # un-strippable pure-negative → skip minting (don't assert a vacuous capability)
    assert f("failure") is None
