"""
Regression tests for docs/issue-clustering-dead-zone.md.

Three related bugs that together produced permanent unresolvable
curiosity signals in the spwig_refinery deployment:

  Fix 1  cluster.py::run_clustering
         Pairs at similarity ≥ MERGE_THRESHOLD with mismatched
         node_type (or type in SKIP_MERGE_TYPES) were dropped by
         BOTH the merge branch (type guard fails) AND the alias
         branch (< merge_threshold upper bound). Fix: exhaustive
         partition — anything ≥ alias_threshold that wasn't
         actually merged gets an alias edge.

  Fix 2  dreamstate.py::detect_structural_holes
         Cap similarity at MERGE_THRESHOLD so hole detection stops
         invading clustering's turf. Pairs above are clustering's
         responsibility (either a merge or an alias, per fix 1),
         not structural holes worth bridging.

  Fix 3  dreamstate.py::_hypothesize_holes
         plausibility hardcoded to 0.0 made every hole hypothesis
         rank identically as maximally uncertain
         (uncertainty = 1.0 - 0.0 = 1.0). Fix: plausibility =
         similarity so higher-similarity holes signal higher
         plausibility.
"""
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from nmem_sym import config, dreamstate


# ──────────────────────────────────────────────────────────────
# Fix 1 — cluster.py exhaustive partition
# ──────────────────────────────────────────────────────────────


class TestClusteringDeadZone:
    """The dead zone: pairs at similarity ≥ merge_threshold with
    mismatched types used to be dropped entirely. Fix makes the
    merge/alias branches exhaustive over `pairs`."""

    @pytest.mark.asyncio
    async def test_mismatched_type_above_merge_becomes_alias(self, monkeypatch):
        """A pair at sim ≥ MERGE_THRESHOLD but with different node_types
        must NOT be silently dropped — it becomes an alias edge instead."""
        monkeypatch.setattr(config, "MERGE_THRESHOLD", 0.9)
        monkeypatch.setattr(config, "ALIAS_THRESHOLD", 0.8)

        from nmem_sym import cluster

        # Live-evidence shape from the issue doc: escalated_pending
        # entity ↔ concept at 1.00 similarity.
        pair = {
            "id_a": 431, "id_b": 1517,
            "type_a": "entity", "type_b": "concept",
            "label_a": "escalated_pending", "label_b": "escalated_pending",
            "similarity": 1.0,
        }

        pool = MagicMock()
        pool.fetchval = AsyncMock(return_value=0)
        pool.fetch = AsyncMock(return_value=[])  # No cluster members to iterate
        pool.close = AsyncMock()

        # Patch dependencies
        alias_calls = []
        merge_calls = []

        async def fake_find_pairs(pool_arg, threshold, since=None, knn_k=20):
            return [pair]

        async def fake_create_alias_edge(pool_arg, id_a, id_b, sim, dry_run):
            alias_calls.append((id_a, id_b, sim))

        async def fake_merge_nodes(pool_arg, keeper, other, dry_run):
            merge_calls.append((keeper, other))

        async def fake_create_pool(dsn):
            return pool

        import asyncpg
        monkeypatch.setattr(asyncpg, "create_pool", fake_create_pool)
        monkeypatch.setattr(cluster, "find_similar_pairs", fake_find_pairs)
        monkeypatch.setattr(cluster, "create_alias_edge", fake_create_alias_edge)
        monkeypatch.setattr(cluster, "merge_nodes", fake_merge_nodes)

        await cluster.run_clustering(
            merge_threshold=0.9, alias_threshold=0.8,
            dry_run=False, db_dsn="postgresql://x",
        )

        # The mismatched-type pair MUST have become an alias edge.
        # Pre-fix, this list was empty.
        assert (431, 1517, 1.0) in alias_calls, (
            "mismatched-type pair at sim=1.0 must produce an alias edge — "
            "pre-fix it fell through both branches (see "
            "docs/issue-clustering-dead-zone.md)"
        )
        # And no merge — the type guard rightly stopped that
        assert merge_calls == []

    @pytest.mark.asyncio
    async def test_temporal_type_above_merge_becomes_alias(self, monkeypatch):
        """SKIP_MERGE_TYPES pairs (temporal/event) at ≥ merge_threshold
        also fall through the type guard and must get alias edges."""
        monkeypatch.setattr(config, "MERGE_THRESHOLD", 0.9)
        monkeypatch.setattr(config, "ALIAS_THRESHOLD", 0.8)

        from nmem_sym import cluster

        pair = {
            "id_a": 1, "id_b": 2,
            "type_a": "temporal", "type_b": "temporal",
            "label_a": "2024-01-01", "label_b": "January 1, 2024",
            "similarity": 0.95,
        }

        pool = MagicMock()
        pool.fetchval = AsyncMock(return_value=0)
        pool.fetch = AsyncMock(return_value=[])
        pool.close = AsyncMock()

        alias_calls = []
        merge_calls = []

        async def fake_find_pairs(pool_arg, threshold, since=None, knn_k=20):
            return [pair]
        async def fake_create_alias_edge(pool_arg, id_a, id_b, sim, dry_run):
            alias_calls.append((id_a, id_b))
        async def fake_merge_nodes(pool_arg, keeper, other, dry_run):
            merge_calls.append((keeper, other))
        async def fake_create_pool(dsn):
            return pool

        import asyncpg
        monkeypatch.setattr(asyncpg, "create_pool", fake_create_pool)
        monkeypatch.setattr(cluster, "find_similar_pairs", fake_find_pairs)
        monkeypatch.setattr(cluster, "create_alias_edge", fake_create_alias_edge)
        monkeypatch.setattr(cluster, "merge_nodes", fake_merge_nodes)

        await cluster.run_clustering(
            merge_threshold=0.9, alias_threshold=0.8,
            dry_run=False, db_dsn="postgresql://x",
        )

        # Temporal-typed pair got an alias, not a merge (SKIP_MERGE_TYPES
        # prevents the merge; the fix ensures it doesn't fall through)
        assert alias_calls == [(1, 2)]
        assert merge_calls == []

    @pytest.mark.asyncio
    async def test_matched_type_above_merge_lexically_equal_merges(self, monkeypatch):
        """Regression guard on the fix: the happy path
        (matched type + ≥ merge_threshold + LEXICALLY EQUAL labels)
        must STILL trigger merge, not an alias. "drive_engine" and
        "DriveEngine" normalize to the same key, so they merge."""
        monkeypatch.setattr(config, "MERGE_THRESHOLD", 0.9)
        monkeypatch.setattr(config, "ALIAS_THRESHOLD", 0.8)
        # v2 is opt-in (default off); this pair only normalizes equal under v2.
        monkeypatch.setattr(config.settings, "normalize_v2", True)

        from nmem_sym import cluster

        pair = {
            "id_a": 10, "id_b": 20,
            "type_a": "concept", "type_b": "concept",
            "label_a": "drive_engine", "label_b": "DriveEngine",
            "similarity": 0.95,
        }

        pool = MagicMock()
        pool.fetchval = AsyncMock(return_value=0)
        pool.fetch = AsyncMock(return_value=[
            {"id": 10, "label": "drive_engine", "node_type": "concept",
             "groundedness": 5},
            {"id": 20, "label": "DriveEngine", "node_type": "concept",
             "groundedness": 3},
        ])
        pool.close = AsyncMock()

        alias_calls = []
        merge_calls = []

        async def fake_find_pairs(pool_arg, threshold, since=None, knn_k=20):
            return [pair]
        async def fake_create_alias_edge(pool_arg, id_a, id_b, sim, dry_run):
            alias_calls.append((id_a, id_b))
        async def fake_merge_nodes(pool_arg, keeper, other, dry_run):
            merge_calls.append((keeper, other))
        async def fake_create_pool(dsn):
            return pool

        import asyncpg
        monkeypatch.setattr(asyncpg, "create_pool", fake_create_pool)
        monkeypatch.setattr(cluster, "find_similar_pairs", fake_find_pairs)
        monkeypatch.setattr(cluster, "create_alias_edge", fake_create_alias_edge)
        monkeypatch.setattr(cluster, "merge_nodes", fake_merge_nodes)

        await cluster.run_clustering(
            merge_threshold=0.9, alias_threshold=0.8,
            dry_run=False, db_dsn="postgresql://x",
        )

        # Merge happened, alias did NOT
        assert merge_calls == [(10, 20)], (
            "matched-type ≥ merge_threshold with lexically-equal labels must "
            "still merge — the fix must not regress the primary merge path"
        )
        assert alias_calls == []

    @pytest.mark.asyncio
    async def test_matched_type_above_merge_lexically_distinct_aliases(self, monkeypatch):
        """The lexical-equality merge gate (Fix A / dedup-analogy-waste):
        a matched-type pair at ≥ merge_threshold whose labels are NOT
        lexically equal must ALIAS, not merge. This is the guard against
        embedding similarity collapsing distinct entities/values — e.g.
        "curiosity_signal_3160" vs "curiosity_signal_30162" at 0.95."""
        monkeypatch.setattr(config, "MERGE_THRESHOLD", 0.9)
        monkeypatch.setattr(config, "ALIAS_THRESHOLD", 0.8)

        from nmem_sym import cluster

        pair = {
            "id_a": 10, "id_b": 20,
            "type_a": "entity", "type_b": "entity",
            "label_a": "curiosity_signal_3160", "label_b": "curiosity_signal_30162",
            "similarity": 0.95,
        }

        pool = MagicMock()
        pool.fetchval = AsyncMock(return_value=0)
        pool.fetch = AsyncMock(return_value=[])  # no merge clusters expected
        pool.close = AsyncMock()

        alias_calls = []
        merge_calls = []

        async def fake_find_pairs(pool_arg, threshold, since=None, knn_k=20):
            return [pair]
        async def fake_create_alias_edge(pool_arg, id_a, id_b, sim, dry_run):
            alias_calls.append((id_a, id_b, sim))
        async def fake_merge_nodes(pool_arg, keeper, other, dry_run):
            merge_calls.append((keeper, other))
        async def fake_create_pool(dsn):
            return pool

        import asyncpg
        monkeypatch.setattr(asyncpg, "create_pool", fake_create_pool)
        monkeypatch.setattr(cluster, "find_similar_pairs", fake_find_pairs)
        monkeypatch.setattr(cluster, "create_alias_edge", fake_create_alias_edge)
        monkeypatch.setattr(cluster, "merge_nodes", fake_merge_nodes)

        await cluster.run_clustering(
            merge_threshold=0.9, alias_threshold=0.8,
            dry_run=False, db_dsn="postgresql://x",
        )

        # Distinct IDs must NOT merge — they alias instead.
        assert merge_calls == [], (
            "lexically-distinct labels (distinct IDs) must NOT merge even at "
            "0.95 similarity — embedding collapses them, lexical equality guards it"
        )
        assert (10, 20, 0.95) in alias_calls

    @pytest.mark.asyncio
    async def test_below_merge_above_alias_still_becomes_alias(self, monkeypatch):
        """Regression guard: pairs in the original alias band
        (alias_threshold ≤ sim < merge_threshold) still become alias
        edges, regardless of type match."""
        monkeypatch.setattr(config, "MERGE_THRESHOLD", 0.9)
        monkeypatch.setattr(config, "ALIAS_THRESHOLD", 0.8)

        from nmem_sym import cluster

        pair = {
            "id_a": 100, "id_b": 200,
            "type_a": "concept", "type_b": "concept",
            "label_a": "X", "label_b": "Y",
            "similarity": 0.85,
        }

        pool = MagicMock()
        pool.fetchval = AsyncMock(return_value=0)
        pool.fetch = AsyncMock(return_value=[])
        pool.close = AsyncMock()

        alias_calls = []

        async def fake_find_pairs(pool_arg, threshold, since=None, knn_k=20):
            return [pair]
        async def fake_create_alias_edge(pool_arg, id_a, id_b, sim, dry_run):
            alias_calls.append((id_a, id_b, sim))
        async def fake_merge_nodes(pool_arg, keeper, other, dry_run):
            pass
        async def fake_create_pool(dsn):
            return pool

        import asyncpg
        monkeypatch.setattr(asyncpg, "create_pool", fake_create_pool)
        monkeypatch.setattr(cluster, "find_similar_pairs", fake_find_pairs)
        monkeypatch.setattr(cluster, "create_alias_edge", fake_create_alias_edge)
        monkeypatch.setattr(cluster, "merge_nodes", fake_merge_nodes)

        await cluster.run_clustering(
            merge_threshold=0.9, alias_threshold=0.8,
            dry_run=False, db_dsn="postgresql://x",
        )

        assert (100, 200, 0.85) in alias_calls


# ──────────────────────────────────────────────────────────────
# Fix 2 — detect_structural_holes upper bound
# ──────────────────────────────────────────────────────────────


class TestHoleDetectionUpperBound:

    @pytest.mark.asyncio
    async def test_query_includes_upper_bound(self):
        """The SQL must now have an upper bound on similarity so
        clustering-territory pairs (≥ MERGE_THRESHOLD) don't get
        re-flagged as holes."""
        pool = MagicMock()
        captured_args: list = []

        async def fake_fetch(sql, *args):
            captured_args.append((sql, args))
            if "FROM symbol_nodes\n" in sql and "ORDER BY activation_count" in sql:
                # sample query — return one node
                return [{"id": 1, "label": "n", "node_type": "concept",
                          "embedding": [0.1]*384, "groundedness": 3}]
            # neighbor query
            return []
        pool.fetch = fake_fetch

        await dreamstate.detect_structural_holes(pool)

        # Find the neighbor query (the one with `<=>` operator)
        neighbor_calls = [
            (sql, args) for sql, args in captured_args
            if "embedding <=>" in sql and "NOT EXISTS" in sql
        ]
        assert neighbor_calls, "neighbor query must fire"
        sql, args = neighbor_calls[0]
        # New upper bound must be in the SQL
        assert "< $3" in sql, (
            "detect_structural_holes SQL must have an upper bound on "
            "similarity — see docs/issue-clustering-dead-zone.md fix 2"
        )
        # And the arg must be the max_similarity value
        # (default = config.DREAMSTATE_HOLE_MAX_SIMILARITY = MERGE_THRESHOLD)
        assert args[2] == config.DREAMSTATE_HOLE_MAX_SIMILARITY

    @pytest.mark.asyncio
    async def test_custom_max_similarity_respected(self):
        """The new max_similarity parameter overrides the config default."""
        pool = MagicMock()
        captured_args: list = []

        async def fake_fetch(sql, *args):
            captured_args.append((sql, args))
            if "FROM symbol_nodes\n" in sql and "ORDER BY activation_count" in sql:
                return [{"id": 1, "label": "n", "node_type": "concept",
                          "embedding": [0.1]*384, "groundedness": 3}]
            return []
        pool.fetch = fake_fetch

        await dreamstate.detect_structural_holes(pool, max_similarity=0.75)

        neighbor_calls = [
            (sql, args) for sql, args in captured_args
            if "embedding <=>" in sql and "NOT EXISTS" in sql
        ]
        assert neighbor_calls
        assert neighbor_calls[0][1][2] == 0.75

    def test_config_default_matches_merge_threshold(self):
        """The default max_similarity for hole detection is
        MERGE_THRESHOLD. Above that is clustering's job."""
        assert config.DREAMSTATE_HOLE_MAX_SIMILARITY == config.MERGE_THRESHOLD


# ──────────────────────────────────────────────────────────────
# Fix 3 — hole hypothesis plausibility = similarity (not 0.0)
# ──────────────────────────────────────────────────────────────


class TestHoleHypothesisPlausibility:

    @pytest.mark.asyncio
    async def test_plausibility_equals_similarity(self):
        """Pre-fix, plausibility was hardcoded 0.0 which made
        every hole hypothesis rank identically as maximally
        uncertain. Fix: plausibility = similarity."""
        scheduler = dreamstate.DreamstateScheduler.__new__(
            dreamstate.DreamstateScheduler,
        )
        scheduler._pool = MagicMock()

        captured_args = []
        async def fake_fetchrow(sql, *args):
            captured_args.append((sql, args))
            return {"id": 42}
        scheduler._pool.fetchrow = fake_fetchrow

        holes = [{
            "id_a": 431, "label_a": "escalated_pending", "type_a": "entity",
            "id_b": 1517, "label_b": "escalated_pending", "type_b": "concept",
            "similarity": 0.87,
        }]
        await scheduler._hypothesize_holes(holes)

        assert captured_args
        sql, args = captured_args[0]
        # Positional args: description, path_nodes, similarity, mechanism
        # SQL now uses ($3, $3, $3) — novelty_score, plausibility,
        # confidence all bound to the similarity arg.
        assert args[2] == 0.87, (
            "similarity must be threaded as arg $3 (novelty/plausibility/"
            "confidence all bind to the same value)"
        )
        # SQL must NOT contain the hardcoded `0.0` for plausibility
        # in the VALUES clause
        assert "$3, 0.0, $3" not in sql, (
            "plausibility must not be hardcoded 0.0 — pre-fix this made "
            "uncertainty = 1.0 for every hole hypothesis regardless of "
            "similarity. See docs/issue-clustering-dead-zone.md fix 3."
        )
        # New shape: three $3s so plausibility takes the similarity value
        assert "$3, $3, $3" in sql

    @pytest.mark.asyncio
    async def test_high_and_low_similarity_holes_ranked_differently(self):
        """End-to-end: two holes at very different similarities must
        get different plausibility values written to the DB."""
        scheduler = dreamstate.DreamstateScheduler.__new__(
            dreamstate.DreamstateScheduler,
        )
        scheduler._pool = MagicMock()

        captured_args = []
        async def fake_fetchrow(sql, *args):
            captured_args.append(args)
            return {"id": len(captured_args)}
        scheduler._pool.fetchrow = fake_fetchrow

        holes = [
            {"id_a": 1, "label_a": "high_sim", "type_a": "concept",
             "id_b": 2, "label_b": "high_sim_2", "type_b": "concept",
             "similarity": 0.88},
            {"id_a": 3, "label_a": "low_sim", "type_a": "concept",
             "id_b": 4, "label_b": "low_sim_2", "type_b": "concept",
             "similarity": 0.55},
        ]
        await scheduler._hypothesize_holes(holes)

        # Similarity is arg[2] on each insert
        similarities = [args[2] for args in captured_args]
        assert similarities == [0.88, 0.55]
        # And the values differ, which is the whole point — the uncertainty
        # score derived from these will now discriminate.
        assert similarities[0] != similarities[1]
