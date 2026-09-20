"""
Acceptance tests for 0.6.0 Stage A — storage + journal bridge.

Stage A is the keystone for the 0.6.0 release: it adds the schema
columns the other five stages will write to, plus the bridge-level
dual-write that lets nmem's tiering govern hypothesis lifespan
(user-locked Q4).

Three things to verify here, none of which need a real DB:

  1. Migration 010 has the right shape — every promised column is
     declared with the right type and default; every promised index
     exists; idempotent ALTER + index forms; FK to self for
     superseded_by is added via a re-runnable DO block.

  2. The bridge's dual-write helper writes a journal entry and
     updates symbol_hypotheses.journal_entry_id. Graceful no-op when
     the memory bridge isn't wired or the flag is off.

  3. The tier-refresh helper handles all three nmem-side cases:
     get_entry_tier missing entirely (older nmem), get_entry_tier
     returning a (tier, entry) tuple, get_entry_tier returning a bare
     string. Graceful no-op when the readback API isn't present
     (graceful-degradation path documented in the 0.6.0 plan).
"""
import os
from unittest.mock import AsyncMock, MagicMock

import pytest

from nmem_sym import config


# ──────────────────────────────────────────────────────────────
# Stage A.1 — Migration 010 shape
# ──────────────────────────────────────────────────────────────


REQUIRED_COLUMNS = {
    "hypothesis_type",
    "test_predicate",
    "evidence_score",
    "evidence_confirming",
    "evidence_refuting",
    "competes_with",
    "superseded_by",
    "journal_entry_id",
    "journal_consolidation_tier",
    "surprise_source",
}


class TestMigration010Shape:

    @staticmethod
    def _read_migration() -> str:
        import nmem_sym
        path = os.path.join(
            os.path.dirname(nmem_sym.__file__),
            "migrations", "010_hypothesis_architecture.sql",
        )
        assert os.path.isfile(path), "migration 010 must be on disk"
        with open(path) as f:
            return f.read()

    def test_migration_file_exists(self):
        sql = self._read_migration()
        assert sql, "migration 010 must not be empty"

    def test_migration_adds_every_promised_column(self):
        sql = self._read_migration()
        for col in REQUIRED_COLUMNS:
            assert f"ADD COLUMN IF NOT EXISTS {col}" in sql, (
                f"migration 010 must add column '{col}' idempotently — "
                f"see docs/0.6.0-implementation-plan.md Stage A"
            )

    def test_migration_columns_have_safe_defaults(self):
        """Every NOT NULL column added must have a default so the migration
        is fast on existing tables (D2's 11k symbol_hypotheses rows)."""
        sql = self._read_migration()
        # hypothesis_type is the only NOT NULL added — must default to
        # 'path_bridge' so legacy rows are correctly typed as the prior
        # behaviour's output.
        assert "hypothesis_type            TEXT  NOT NULL DEFAULT 'path_bridge'" in sql

    def test_migration_adds_required_indexes(self):
        sql = self._read_migration()
        assert "idx_hypotheses_type_status" in sql, (
            "missing (hypothesis_type, status) index used by Stage F stats "
            "and the abductive generator dedupe lookup"
        )
        assert "idx_hypotheses_journal_entry" in sql, (
            "missing journal_entry_id index used by tier refresh"
        )
        assert "idx_hypotheses_superseded_by" in sql, (
            "missing superseded_by reverse-lookup index"
        )

    def test_partial_indexes_use_where_clause(self):
        """journal_entry_id and superseded_by are sparse on legacy data —
        partial indexes keep storage tight."""
        sql = self._read_migration()
        assert "WHERE journal_entry_id IS NOT NULL" in sql
        assert "WHERE superseded_by IS NOT NULL" in sql

    def test_superseded_by_fk_added_idempotently(self):
        """The FK uses a DO block that checks information_schema before
        adding so re-applying the migration doesn't raise on duplicate
        constraint."""
        sql = self._read_migration()
        assert "information_schema.table_constraints" in sql
        assert "symbol_hypotheses_superseded_by_fkey" in sql
        # Cascading set null on delete so a deleted winner doesn't break
        # superseded references (avoid orphan integrity errors).
        assert "ON DELETE SET NULL" in sql

    def test_indexes_use_if_not_exists(self):
        """Every CREATE INDEX must be IF NOT EXISTS so the migration is
        re-runnable. Audit guard — easy to forget."""
        sql = self._read_migration()
        # Count CREATE INDEX vs CREATE INDEX IF NOT EXISTS — they must match.
        create_count = sql.count("CREATE INDEX")
        ifnotexists_count = sql.count("CREATE INDEX IF NOT EXISTS")
        assert create_count == ifnotexists_count, (
            f"every CREATE INDEX must be IF NOT EXISTS; "
            f"found {create_count} CREATE INDEX vs {ifnotexists_count} "
            f"with IF NOT EXISTS"
        )


# ──────────────────────────────────────────────────────────────
# Stage A.2 — Journal dual-write helper
# ──────────────────────────────────────────────────────────────


def _make_bridge():
    """Construct a SymbolBridge stub good enough to exercise the dual-
    write paths without a real DB or memory.

    The bridge has many init dependencies — we sidestep them by
    instantiating via __new__ and assigning the fields the helpers
    actually touch."""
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


class TestDualWriteHelper:

    @pytest.mark.asyncio
    async def test_no_memory_bridge_is_noop(self, monkeypatch):
        """Sessions without an nmem bridge (graph-only deployments) must
        not crash and must not write anything."""
        monkeypatch.setattr(config.settings, "hypothesis_journal_dual_write", True)
        bridge = _make_bridge()
        bridge._memory = None
        written = await bridge._dual_write_hypothesis_journals()
        assert written == 0

    @pytest.mark.asyncio
    async def test_flag_off_is_noop_even_with_memory(self, monkeypatch):
        """The plan ships with graceful-degradation: deployments running
        against older nmem can disable dual-write entirely and the closed
        loop still works."""
        monkeypatch.setattr(config.settings, "hypothesis_journal_dual_write", False)
        bridge = _make_bridge()
        bridge._memory = MagicMock()
        bridge._memory.journal = MagicMock()
        written = await bridge._dual_write_hypothesis_journals()
        assert written == 0
        bridge._memory.journal.add.assert_not_called()

    @pytest.mark.asyncio
    async def test_writes_journal_entry_and_updates_row(self, monkeypatch):
        """Happy path — a hypothesis without a journal_entry_id gets one
        written via memory.journal.add and the row updated."""
        monkeypatch.setattr(config.settings, "hypothesis_journal_dual_write", True)
        bridge = _make_bridge()

        # Mock memory with a journal.add that returns an object with id
        memory = MagicMock()
        entry = MagicMock()
        entry.id = 12345
        memory.journal = MagicMock()
        memory.journal.add = AsyncMock(return_value=entry)
        bridge._memory = memory

        # Mock pool — fetch returns one pending hypothesis without a
        # journal entry; execute is called for the UPDATE.
        pool = MagicMock()
        pool.fetch = AsyncMock(return_value=[{
            "id": 42,
            "description": "X may relate to Y via Z",
            "hypothesis_type": "path_bridge",
            "surprise_source": None,
            "seed_query": None,
        }])
        pool.execute = AsyncMock()
        bridge._graph.pool = pool

        written = await bridge._dual_write_hypothesis_journals()

        assert written == 1
        memory.journal.add.assert_awaited_once()
        call_kwargs = memory.journal.add.await_args.kwargs
        # The journal dual-write is attributed to THE AGENT, not to a generic "nmem-sym".
        assert call_kwargs["agent_id"] == config.settings.recall_agent_id
        assert call_kwargs["entry_type"] == "hypothesis"
        # Source classified as dreamstate (no seed_query, no surprise)
        assert "source:dreamstate" in call_kwargs["tags"]
        assert "hypothesis:path_bridge" in call_kwargs["tags"]

        # Row updated with journal_entry_id
        pool.execute.assert_awaited_once()
        update_args = pool.execute.await_args.args
        assert update_args[1] == 12345  # journal entry id
        assert update_args[2] == 42     # hypothesis id

    @pytest.mark.asyncio
    async def test_question_seeded_classification(self, monkeypatch):
        """Hypotheses with seed_query but no surprise_source are tagged
        as question_seeded — supports Stage E's question-driven API."""
        monkeypatch.setattr(config.settings, "hypothesis_journal_dual_write", True)
        bridge = _make_bridge()

        memory = MagicMock()
        entry = MagicMock()
        entry.id = 200
        memory.journal = MagicMock()
        memory.journal.add = AsyncMock(return_value=entry)
        bridge._memory = memory

        pool = MagicMock()
        pool.fetch = AsyncMock(return_value=[{
            "id": 11,
            "description": "test",
            "hypothesis_type": "abductive",
            "surprise_source": None,
            "seed_query": "why does X happen?",
        }])
        pool.execute = AsyncMock()
        bridge._graph.pool = pool

        await bridge._dual_write_hypothesis_journals()

        tags = memory.journal.add.await_args.kwargs["tags"]
        assert "source:question_seeded" in tags
        assert "hypothesis:abductive" in tags

    @pytest.mark.asyncio
    async def test_surprise_triggered_classification(self, monkeypatch):
        """Hypotheses with non-null surprise_source are tagged
        surprise_triggered — supports Stage C's abductive lineage."""
        monkeypatch.setattr(config.settings, "hypothesis_journal_dual_write", True)
        bridge = _make_bridge()

        memory = MagicMock()
        entry = MagicMock()
        entry.id = 300
        memory.journal = MagicMock()
        memory.journal.add = AsyncMock(return_value=entry)
        bridge._memory = memory

        pool = MagicMock()
        pool.fetch = AsyncMock(return_value=[{
            "id": 22,
            "description": "test",
            "hypothesis_type": "abductive",
            # populated by abductive generator with the upstream surprise
            "surprise_source": {"kind": "prediction_failed", "origin_id": 7},
            "seed_query": "the failed prediction context",
        }])
        pool.execute = AsyncMock()
        bridge._graph.pool = pool

        await bridge._dual_write_hypothesis_journals()

        tags = memory.journal.add.await_args.kwargs["tags"]
        # surprise wins over question — abductive lineage is the
        # important signal for analytics consumers
        assert "source:surprise_triggered" in tags

    @pytest.mark.asyncio
    async def test_picks_up_backlog_older_than_one_hour(self, monkeypatch):
        """Codex P2 regression. The first Stage A draft filtered the
        dual-write query to hypotheses created in the last hour, copying
        the pattern from _emit_hypothesis_curiosity. But curiosity is
        time-relevant (recent hypotheses surface as questions), while
        dual-write is *unconditional bookkeeping* — every speculative
        hypothesis without a journal entry needs one, even if nmem was
        down for a day. The fix removes the time filter and orders
        oldest-first so backlog drains before new arrivals.
        """
        monkeypatch.setattr(config.settings, "hypothesis_journal_dual_write", True)
        bridge = _make_bridge()

        memory = MagicMock()
        entry = MagicMock()
        entry.id = 500
        memory.journal = MagicMock()
        memory.journal.add = AsyncMock(return_value=entry)
        bridge._memory = memory

        # The bridge composes the SQL itself, so we can't directly check
        # the time filter is gone — but we *can* assert the query that
        # actually fires has the right shape: no NOW() reference, oldest-
        # first ordering.
        captured_sql = {}

        async def capture_fetch(sql, *args):
            captured_sql["sql"] = sql
            return [{
                "id": 999, "description": "backlog hypothesis from yesterday",
                "hypothesis_type": "path_bridge",
                "surprise_source": None, "seed_query": None,
            }]

        pool = MagicMock()
        pool.fetch = capture_fetch
        pool.execute = AsyncMock()
        bridge._graph.pool = pool

        written = await bridge._dual_write_hypothesis_journals()
        assert written == 1

        sql = captured_sql["sql"]
        # No time-based filter — old hypotheses must remain eligible.
        assert "INTERVAL" not in sql, (
            "dual-write query must not filter by created_at — old "
            "hypotheses need their journal entries too. See codex review "
            "of 0.6.0 Stage A."
        )
        assert "NOW()" not in sql, (
            "dual-write query must not have a NOW()-based filter"
        )
        # Backlog drain — oldest-first so we catch up before adding more.
        assert "ORDER BY created_at ASC" in sql, (
            "dual-write must order oldest-first to drain backlog before "
            "new arrivals starve old rows"
        )

    @pytest.mark.asyncio
    async def test_journal_failure_is_swallowed(self, monkeypatch):
        """One bad write must not take down the batch — we swallow and
        continue. Symmetric with the existing curiosity emission path."""
        monkeypatch.setattr(config.settings, "hypothesis_journal_dual_write", True)
        bridge = _make_bridge()

        memory = MagicMock()
        memory.journal = MagicMock()
        memory.journal.add = AsyncMock(side_effect=RuntimeError("nmem down"))
        bridge._memory = memory

        pool = MagicMock()
        pool.fetch = AsyncMock(return_value=[{
            "id": 1, "description": "a", "hypothesis_type": "path_bridge",
            "surprise_source": None, "seed_query": None,
        }])
        pool.execute = AsyncMock()
        bridge._graph.pool = pool

        # Must not raise
        written = await bridge._dual_write_hypothesis_journals()
        assert written == 0
        # And UPDATE was never called because the journal write failed
        pool.execute.assert_not_awaited()


# ──────────────────────────────────────────────────────────────
# Stage A.2 — Tier-refresh helper
# ──────────────────────────────────────────────────────────────


class TestTierRefreshHelper:

    @pytest.mark.asyncio
    async def test_no_readback_api_is_noop(self, monkeypatch):
        """Graceful degradation when nmem hasn't shipped get_entry_tier
        yet — the documented Stage A behaviour."""
        monkeypatch.setattr(config.settings, "hypothesis_journal_dual_write", True)
        bridge = _make_bridge()
        memory = MagicMock(spec=[])  # spec=[] → no attributes at all
        bridge._memory = memory
        updated = await bridge._refresh_journal_tiers()
        assert updated == 0

    @pytest.mark.asyncio
    async def test_readback_returns_tuple(self, monkeypatch):
        """Forward-compat shape #1: nmem returns (tier_name, entry).
        Bridge unpacks the tuple."""
        monkeypatch.setattr(config.settings, "hypothesis_journal_dual_write", True)
        bridge = _make_bridge()

        memory = MagicMock()
        memory.get_entry_tier = AsyncMock(return_value=("ltm", MagicMock()))
        bridge._memory = memory

        pool = MagicMock()
        pool.fetch = AsyncMock(return_value=[{
            "id": 5, "journal_entry_id": 999,
            "journal_consolidation_tier": "journal",
        }])
        pool.execute = AsyncMock()
        bridge._graph.pool = pool

        updated = await bridge._refresh_journal_tiers()
        assert updated == 1
        update_args = pool.execute.await_args.args
        assert update_args[1] == "ltm"
        assert update_args[2] == 5

    @pytest.mark.asyncio
    async def test_readback_returns_bare_string(self, monkeypatch):
        """Forward-compat shape #2: nmem returns the tier name directly.
        Bridge accepts both shapes."""
        monkeypatch.setattr(config.settings, "hypothesis_journal_dual_write", True)
        bridge = _make_bridge()

        memory = MagicMock()
        memory.get_entry_tier = AsyncMock(return_value="shared")
        bridge._memory = memory

        pool = MagicMock()
        pool.fetch = AsyncMock(return_value=[{
            "id": 6, "journal_entry_id": 1000,
            "journal_consolidation_tier": "ltm",
        }])
        pool.execute = AsyncMock()
        bridge._graph.pool = pool

        updated = await bridge._refresh_journal_tiers()
        assert updated == 1
        assert pool.execute.await_args.args[1] == "shared"

    @pytest.mark.asyncio
    async def test_unchanged_tier_skipped(self, monkeypatch):
        """No-op writes are skipped — keeps the refresh cheap on
        long-running graphs where most entries haven't moved."""
        monkeypatch.setattr(config.settings, "hypothesis_journal_dual_write", True)
        bridge = _make_bridge()

        memory = MagicMock()
        memory.get_entry_tier = AsyncMock(return_value="journal")
        bridge._memory = memory

        pool = MagicMock()
        pool.fetch = AsyncMock(return_value=[{
            "id": 7, "journal_entry_id": 1001,
            "journal_consolidation_tier": "journal",  # already there
        }])
        pool.execute = AsyncMock()
        bridge._graph.pool = pool

        updated = await bridge._refresh_journal_tiers()
        assert updated == 0
        pool.execute.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_readback_none_becomes_archived(self, monkeypatch):
        """nmem returning None means the entry was deleted entirely —
        record as 'archived' so the standard TTL logic can pick it up."""
        monkeypatch.setattr(config.settings, "hypothesis_journal_dual_write", True)
        bridge = _make_bridge()

        memory = MagicMock()
        memory.get_entry_tier = AsyncMock(return_value=None)
        bridge._memory = memory

        pool = MagicMock()
        pool.fetch = AsyncMock(return_value=[{
            "id": 8, "journal_entry_id": 1002,
            "journal_consolidation_tier": "journal",
        }])
        pool.execute = AsyncMock()
        bridge._graph.pool = pool

        updated = await bridge._refresh_journal_tiers()
        assert updated == 1
        assert pool.execute.await_args.args[1] == "archived"

    @pytest.mark.asyncio
    async def test_readback_exception_swallowed(self, monkeypatch):
        """One failed readback must not stop the batch."""
        monkeypatch.setattr(config.settings, "hypothesis_journal_dual_write", True)
        bridge = _make_bridge()

        call_count = {"n": 0}

        async def flaky_get_tier(**kwargs):
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise RuntimeError("transient nmem error")
            return "ltm"

        memory = MagicMock()
        memory.get_entry_tier = flaky_get_tier
        bridge._memory = memory

        pool = MagicMock()
        pool.fetch = AsyncMock(return_value=[
            {"id": 9, "journal_entry_id": 2001,
             "journal_consolidation_tier": "journal"},
            {"id": 10, "journal_entry_id": 2002,
             "journal_consolidation_tier": "journal"},
        ])
        pool.execute = AsyncMock()
        bridge._graph.pool = pool

        updated = await bridge._refresh_journal_tiers()
        # First call failed silently, second succeeded
        assert updated == 1
        assert call_count["n"] == 2


# ──────────────────────────────────────────────────────────────
# Stage A — Config flag defaults
# ──────────────────────────────────────────────────────────────


class TestConfigFlags:
    """User-locked decisions in the 0.6.0 plan are codified as config
    defaults. If anyone changes them without the corresponding plan-doc
    update, these tests catch it."""

    def test_journal_dual_write_default_on(self):
        """Default-on so 'live tomorrow' deployments pick up the
        journal-mediated lifespan automatically."""
        # We can't trust the runtime value (tests may have set an env var
        # before import); instead, check the canonical config source.
        import importlib, nmem_sym.config as cfg_mod
        os.environ.pop("NMEM_SYM_HYPOTHESIS_JOURNAL_DUAL_WRITE", None)
        importlib.reload(cfg_mod)
        assert cfg_mod.settings.hypothesis_journal_dual_write is True

    def test_evidence_threshold_is_three(self):
        """User locked N=3 — 'slower learning is fine'."""
        import importlib, nmem_sym.config as cfg_mod
        os.environ.pop("NMEM_SYM_HYPOTHESIS_EVIDENCE_THRESHOLD", None)
        importlib.reload(cfg_mod)
        assert cfg_mod.settings.hypothesis_evidence_threshold == 3

    def test_refutation_threshold_is_three(self):
        """Symmetric with evidence threshold."""
        import importlib, nmem_sym.config as cfg_mod
        os.environ.pop("NMEM_SYM_HYPOTHESIS_REFUTATION_THRESHOLD", None)
        importlib.reload(cfg_mod)
        assert cfg_mod.settings.hypothesis_refutation_threshold == 3

    def test_orphan_ttl_shorter_than_standard(self):
        """Orphaned hypotheses (journal decayed without evidence) get a
        shorter TTL than the standard 30-day — soft refutation signal."""
        import importlib, nmem_sym.config as cfg_mod
        os.environ.pop("NMEM_SYM_HYPOTHESIS_ORPHAN_TTL_DAYS", None)
        importlib.reload(cfg_mod)
        assert cfg_mod.settings.hypothesis_orphan_ttl_days == 3
