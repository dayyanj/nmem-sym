"""
Acceptance tests for 0.6.0 Stage F — competition + supersession.

Stage F's contract from docs/0.6.0-implementation-plan.md:

  1. detect_competitors runs at store time on every new hypothesis.
     Returns IDs of existing same-type rows whose path_nodes overlap
     above the Jaccard threshold (default 0.7).

  2. mark_competitors persists competes_with symmetrically so both
     sides see the relationship without graph traversal.

  3. supersede_competitors fires when a hypothesis transitions to
     grounded — its competitors get status='superseded',
     superseded_by populated, evaluated_at stamped. They do NOT get
     LTD (we don't know they're wrong, they lost to better evidence).

  4. hypothesis_stats exposes competition_count so operators can see
     how many speculative hypotheses are explanation-alternatives.
"""
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from nmem_sym import config, hypothesis


# ──────────────────────────────────────────────────────────────
# Stage F.1 — Competitor detection (Jaccard)
# ──────────────────────────────────────────────────────────────


def _candidate(path_node_ids: list[int], hypothesis_type: str = "path_bridge"):
    return hypothesis.HypothesisCandidate(
        path_node_ids=path_node_ids,
        path_labels=[f"n{i}" for i in path_node_ids],
        path_edge_types=[],
        path_edge_ids=[],
        hop_count=1,
        hypothesis_type=hypothesis_type,
    )


class TestDetectCompetitors:

    @pytest.mark.asyncio
    async def test_no_path_nodes_returns_empty(self):
        pool = MagicMock()
        result = await hypothesis.detect_competitors(pool, _candidate([]))
        assert result == []

    @pytest.mark.asyncio
    async def test_fetch_failure_returns_empty(self):
        """DB errors during competitor lookup are non-blocking — the
        hypothesis is already stored, supersession is a refinement."""
        pool = MagicMock()
        pool.fetch = AsyncMock(side_effect=Exception("DB down"))
        result = await hypothesis.detect_competitors(pool, _candidate([1, 2]))
        assert result == []

    @pytest.mark.asyncio
    async def test_high_overlap_detected(self):
        """Jaccard above threshold → competitor."""
        pool = MagicMock()
        # New candidate has [1, 2, 3]; existing row has [1, 2, 4] →
        # intersection {1, 2}, union {1, 2, 3, 4}, Jaccard 0.5
        # Below default 0.7, NOT a competitor.
        pool.fetch = AsyncMock(return_value=[
            {"id": 99, "path_nodes": [1, 2, 4]},
        ])
        result = await hypothesis.detect_competitors(pool, _candidate([1, 2, 3]))
        assert result == []  # Jaccard 0.5 < 0.7 threshold

    @pytest.mark.asyncio
    async def test_above_threshold_returns_competitor(self):
        """Jaccard 0.75 (intersection 3, union 4) → above 0.7 → competitor."""
        pool = MagicMock()
        # New: [1, 2, 3, 4]; existing: [1, 2, 3, 5]
        # intersection {1, 2, 3}, union {1, 2, 3, 4, 5}, Jaccard 0.6
        # Try a clearer pair: new [1,2,3], existing [1,2,3] → Jaccard 1.0
        pool.fetch = AsyncMock(return_value=[
            {"id": 99, "path_nodes": [1, 2, 3]},  # Jaccard 1.0
        ])
        result = await hypothesis.detect_competitors(pool, _candidate([1, 2, 3]))
        assert result == [99]

    @pytest.mark.asyncio
    async def test_custom_threshold(self):
        pool = MagicMock()
        # Jaccard 0.5
        pool.fetch = AsyncMock(return_value=[
            {"id": 99, "path_nodes": [1, 2, 4]},
        ])
        # Lower threshold → competitor
        result = await hypothesis.detect_competitors(
            pool, _candidate([1, 2, 3]), jaccard_threshold=0.4,
        )
        assert result == [99]

    @pytest.mark.asyncio
    async def test_sql_filters_by_hypothesis_type(self):
        """Competitors must share the hypothesis_type — a path_bridge
        can't compete with an abductive."""
        pool = MagicMock()
        pool.fetch = AsyncMock(return_value=[])
        await hypothesis.detect_competitors(pool, _candidate([1], "abductive"))
        sql = pool.fetch.await_args.args[0]
        assert "hypothesis_type = $1" in sql
        # And the hypothesis_type value was passed
        assert pool.fetch.await_args.args[1] == "abductive"

    @pytest.mark.asyncio
    async def test_sql_excludes_archived_and_superseded(self):
        """Already-superseded competitors shouldn't appear in the list."""
        pool = MagicMock()
        pool.fetch = AsyncMock(return_value=[])
        await hypothesis.detect_competitors(pool, _candidate([1, 2]))
        sql = pool.fetch.await_args.args[0]
        assert "archived" in sql
        assert "superseded" in sql

    @pytest.mark.asyncio
    async def test_path_nodes_as_json_string(self):
        """Defensive — asyncpg may return JSONB as str on some paths."""
        pool = MagicMock()
        pool.fetch = AsyncMock(return_value=[
            {"id": 88, "path_nodes": json.dumps([1, 2, 3])},
        ])
        result = await hypothesis.detect_competitors(pool, _candidate([1, 2, 3]))
        assert result == [88]


# ──────────────────────────────────────────────────────────────
# Stage F.2 — mark_competitors symmetric persistence
# ──────────────────────────────────────────────────────────────


class TestMarkCompetitors:

    @pytest.mark.asyncio
    async def test_empty_competitors_no_writes(self):
        pool = MagicMock()
        pool.execute = AsyncMock()
        await hypothesis.mark_competitors(pool, 42, [])
        pool.execute.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_writes_new_row_and_each_competitor(self):
        pool = MagicMock()
        pool.execute = AsyncMock()
        await hypothesis.mark_competitors(pool, 42, [10, 20])
        # 1 write for the new row + 2 writes for the competitors
        assert pool.execute.await_count == 3

    @pytest.mark.asyncio
    async def test_failure_is_swallowed(self):
        pool = MagicMock()
        pool.execute = AsyncMock(side_effect=Exception("DB error"))
        # Must not raise
        await hypothesis.mark_competitors(pool, 42, [10])


# ──────────────────────────────────────────────────────────────
# Stage F.3 — supersede_competitors on grounding
# ──────────────────────────────────────────────────────────────


def _find_sql(pool, fragment: str) -> str:
    """Return the SQL containing `fragment`, from either execute() or fetch().

    Tests that asserted on `pool.execute.await_args` (the LAST call) were
    coupled to both the number AND the shape of the statements a function
    issues — they broke when an additive ledger INSERT was added, and again
    when the supersession UPDATE moved to fetch(... RETURNING id) so it could
    ledger exactly the rows it moved. Matching on intent across both call
    shapes keeps them testing the contract instead of the plumbing.
    """
    seen = []
    for mock in (pool.execute, pool.fetch):
        for call in getattr(mock, "await_args_list", []):
            sql = call.args[0] if call.args else ""
            seen.append(sql[:60])
            if fragment in sql:
                return sql
    raise AssertionError(f"no statement contained {fragment!r}; got: {seen!r}")


class TestSupersedeCompetitors:

    @pytest.mark.asyncio
    async def test_no_competitors_returns_zero(self):
        pool = MagicMock()
        pool.fetchrow = AsyncMock(return_value={"competes_with": None})
        result = await hypothesis.supersede_competitors(pool, 42)
        assert result == 0

    @pytest.mark.asyncio
    async def test_supersedes_listed_competitors(self, monkeypatch):
        # Mechanics test: exercise the pre-T014 supersede-all path (flag off).
        # The T014 exclusivity gate (default-on) is covered in
        # test_hypothesis_competition.py.
        monkeypatch.setattr(
            config.settings, "hypothesis_supersession_requires_exclusivity", False)
        pool = MagicMock()
        pool.fetchrow = AsyncMock(return_value={
            "description": "winner", "competes_with": [10, 20, 30],
        })
        # supersede_competitors now uses `UPDATE ... RETURNING id` so it can
        # ledger exactly the rows it moved (passing the whole competes_with
        # list would restamp competitors an earlier cycle already superseded).
        pool.fetch = AsyncMock(return_value=[{"id": 10}, {"id": 20}, {"id": 30}])
        pool.execute = AsyncMock(return_value="INSERT 0 3")
        result = await hypothesis.supersede_competitors(pool, 42)
        assert result == 3
        # UPDATE must use status='superseded' and superseded_by.
        # Locate the UPDATE among the executed statements rather than
        # assuming it is the last one — Phase 0 appends a verdict-ledger
        # INSERT after it, and that is observability, not the behaviour
        # under test here.
        sql = _find_sql(pool, "UPDATE symbol_hypotheses")
        assert "superseded" in sql
        assert "superseded_by" in sql
        assert "RETURNING id" in sql

    @pytest.mark.asyncio
    async def test_only_speculative_competitors_superseded(self, monkeypatch):
        """Already-grounded or already-disputed competitors are left
        alone — supersession is a status transition for ambiguous
        states, not a rewrite of resolved beliefs."""
        monkeypatch.setattr(
            config.settings, "hypothesis_supersession_requires_exclusivity", False)
        pool = MagicMock()
        pool.fetchrow = AsyncMock(return_value={
            "description": "winner", "competes_with": [10, 20],
        })
        pool.fetch = AsyncMock(return_value=[{"id": 10}])
        pool.execute = AsyncMock(return_value="INSERT 0 1")
        await hypothesis.supersede_competitors(pool, 42)
        sql = _find_sql(pool, "UPDATE symbol_hypotheses")
        assert "status = 'speculative'" in sql


# ──────────────────────────────────────────────────────────────
# Stage F.4 — Integration: storing → competitor wiring
# ──────────────────────────────────────────────────────────────


class TestStoreHypothesesIntegration:

    @pytest.mark.asyncio
    async def test_store_triggers_competitor_detection(self, monkeypatch):
        """When HYPOTHESIS_COMPETITION_ENABLED is True, store_hypotheses
        runs the detect_competitors query for each new row."""
        monkeypatch.setattr(config.settings, "hypothesis_competition_enabled", True)

        pool = MagicMock()
        inserted: list = []
        async def fake_fetchrow(sql, *args):
            if "INSERT INTO symbol_hypotheses" in sql:
                inserted.append(args)
                return {"id": 99}
            return None

        # Competitor detection's fetch
        fetched_competitor_sql: list = []
        async def fake_fetch(sql, *args):
            fetched_competitor_sql.append(sql)
            return []  # no competitors

        pool.fetchrow = fake_fetchrow
        pool.fetch = fake_fetch
        pool.execute = AsyncMock()

        c = _candidate([1, 2, 3])
        await hypothesis.store_hypotheses(pool, [c])
        assert inserted
        # Detect-competitors query fired after the insert
        assert any("FROM symbol_hypotheses" in s and "hypothesis_type = $1" in s
                   for s in fetched_competitor_sql)

    @pytest.mark.asyncio
    async def test_competition_disabled_skips_detection(self, monkeypatch):
        """The env var off → no competitor query at all."""
        monkeypatch.setattr(config.settings, "hypothesis_competition_enabled", False)

        pool = MagicMock()
        async def fake_fetchrow(sql, *args):
            return {"id": 99}
        fetched_sql: list = []
        async def fake_fetch(sql, *args):
            fetched_sql.append(sql)
            return []
        pool.fetchrow = fake_fetchrow
        pool.fetch = fake_fetch
        pool.execute = AsyncMock()

        await hypothesis.store_hypotheses(pool, [_candidate([1, 2, 3])])
        # No competitor query
        assert not any("hypothesis_type = $1" in s for s in fetched_sql)


# ──────────────────────────────────────────────────────────────
# Stage F.5 — Config defaults
# ──────────────────────────────────────────────────────────────


class TestCodexFinalP2Regressions:
    """Regression tests for the final codex round on the v0.6.0 surface."""

    @pytest.mark.asyncio
    async def test_self_competition_excluded(self):
        """Codex P2: store_hypotheses must pass exclude_id so the
        just-inserted row doesn't compete with itself (Jaccard 1.0)."""
        pool = MagicMock()
        # Detect_competitors fetch should receive the inserted ID
        captured_args: list = []
        async def fake_fetch(sql, *args):
            captured_args.append(args)
            return []
        pool.fetch = fake_fetch
        cand = _candidate([1, 2, 3])
        await hypothesis.detect_competitors(pool, cand, exclude_id=42)
        # args[1] is the COALESCE($2, 0) for the exclusion
        assert captured_args[0][1] == 42

    @pytest.mark.asyncio
    async def test_mark_competitors_handles_null_other_side(self):
        """Codex P2: the predicate must NOT skip rows where
        competes_with IS NULL — the COALESCE in the SET expression
        handles the array creation, but the WHERE predicate previously
        evaluated to NULL on NULL competes_with → no UPDATE → asymmetric
        link."""
        pool = MagicMock()
        captured_sql: list = []
        async def fake_execute(sql, *args):
            captured_sql.append(sql)
        pool.execute = fake_execute
        await hypothesis.mark_competitors(pool, 100, [200])
        # The second UPDATE (competitor → new row) must include the
        # IS NULL branch
        comp_update = [s for s in captured_sql if "$1" in s and "$2" in s][-1]
        assert "IS NULL" in comp_update, (
            "the competitor UPDATE must allow NULL competes_with to be "
            "initialised — otherwise the first competitor relationship "
            "is one-sided"
        )


class TestStageFConfig:

    def test_competition_defaults_on(self):
        import importlib, os, nmem_sym.config as cfg_mod
        os.environ.pop("NMEM_SYM_HYPOTHESIS_COMPETITION_ENABLED", None)
        importlib.reload(cfg_mod)
        assert cfg_mod.settings.hypothesis_competition_enabled is True

    def test_jaccard_default_is_0_7(self):
        import importlib, os, nmem_sym.config as cfg_mod
        os.environ.pop("NMEM_SYM_HYPOTHESIS_COMPETITION_JACCARD", None)
        importlib.reload(cfg_mod)
        assert cfg_mod.settings.hypothesis_competition_jaccard == 0.7
