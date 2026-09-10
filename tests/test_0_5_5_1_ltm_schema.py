"""
Acceptance tests for the 0.5.5.1 LTM schema fixes.

Reported by the emergent-gravity deployment after upgrading to 0.5.4:
three bugs blocking the grounding contract on a real nmem 0.7.0
deployment.

  1. `nmem_long_term_memory.metadata` JSONB column doesn't exist in
     nmem 0.7.0. Migration 009 adds it idempotently.
  2. observe_outcome / observe_hypothesis_evidence fallback INSERTs
     omitted NOT NULL columns that the SQLAlchemy model has Python-side
     defaults for (but raw INSERTs don't honour). The fallbacks now
     route through `_ltm_fallback_insert` which supplies every NOT NULL
     column.
  3. `python -m nmem_sym.status` had no warning rule for the missing
     metadata column. Bridge.healthcheck now probes
     information_schema.columns and surfaces a red warning when
     the column is absent.
"""
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from nmem_sym import config


# ──────────────────────────────────────────────────────────────
# Bug 1 — migration 009 file exists and is idempotent
# ──────────────────────────────────────────────────────────────


class TestMigration009Shape:

    def test_migration_file_exists(self):
        import os
        import nmem_sym
        pkg_dir = os.path.dirname(nmem_sym.__file__)
        mig_path = os.path.join(
            pkg_dir, "migrations", "009_nmem_metadata_column.sql",
        )
        assert os.path.isfile(mig_path), "migration 009 must be on disk"
        with open(mig_path) as f:
            sql = f.read()
        # Idempotent shape
        assert "ADD COLUMN IF NOT EXISTS metadata JSONB" in sql, (
            "migration must use IF NOT EXISTS so it's safe to re-apply "
            "on a deployment that already has the column"
        )
        # Partial indexes for the two metadata tag keys
        assert "idx_ltm_metadata_hypothesis" in sql
        assert "idx_ltm_metadata_prediction" in sql

    def test_migration_guards_against_missing_ltm_table(self):
        """0.5.5.1 codex P2 regression. SymbolGraph.connect() runs
        migrations BEFORE the healthcheck has any chance to flag a
        missing LTM table. On a standalone nmem-sym deployment (no
        nmem schema installed) an unconditional ALTER TABLE would
        raise UndefinedTable and block startup for features that don't
        even need LTM. The migration must wrap the ALTER in a
        to_regclass guard so it's a no-op on databases without the
        table.
        """
        import os
        import nmem_sym
        mig_path = os.path.join(
            os.path.dirname(nmem_sym.__file__),
            "migrations", "009_nmem_metadata_column.sql",
        )
        with open(mig_path) as f:
            sql = f.read()
        # to_regclass is the canonical "does this table exist?" check
        # for PostgreSQL. Catch both the to_regclass call and the
        # NULL-check that selects the no-op path.
        assert "to_regclass" in sql, (
            "migration must guard the ALTER with to_regclass to avoid "
            "blocking startup on standalone deployments without nmem "
            "schema. See codex review of 0.5.5.1."
        )
        assert "IS NULL" in sql, (
            "migration must check `to_regclass(...) IS NULL` and skip "
            "when the table is absent"
        )
        # And the ALTER must live inside the guarded block, not before
        # it. Crude but effective: the ALTER's line number must come
        # after the to_regclass line.
        lines = sql.splitlines()
        regclass_line = next(i for i, ln in enumerate(lines) if "to_regclass" in ln)
        alter_line = next(i for i, ln in enumerate(lines) if "ALTER TABLE" in ln)
        assert alter_line > regclass_line, (
            "ALTER TABLE must be inside the to_regclass guard block, "
            "not before it"
        )


# ──────────────────────────────────────────────────────────────
# Bug 2 — fallback INSERT supplies every NOT NULL field
# ──────────────────────────────────────────────────────────────


# The 11 NOT NULL columns the SQLAlchemy model defines with Python-side
# defaults; raw INSERTs that omit them violate the constraints.
REQUIRED_LTM_COLUMNS = {
    "agent_id",
    "category",
    "key",
    "content",
    "embedding",
    "importance",
    "auto_importance",
    "salience",
    "access_count",
    "promoted_to_shared",
    "source",
    "record_type",
    "grounding",
    "status",
    "version",
}


class TestLTMFallbackInsert:

    @pytest.mark.asyncio
    async def test_fallback_supplies_every_required_column(self):
        """The _ltm_fallback_insert SQL must reference every NOT NULL
        column. Pre-0.5.5.1 it referenced only 5; the rest fell to NULL
        and the INSERT raised."""
        from nmem_sym.api import SymbolGraph

        captured_sql = {}

        class FakePool:
            async def fetchrow(self, sql, *args):
                captured_sql["sql"] = sql
                captured_sql["args"] = args
                return {"id": 42}

        graph = SymbolGraph.__new__(SymbolGraph)
        # pool / embedder are properties — set the backing _pool /
        # _embedder fields directly.
        graph._pool = FakePool()
        embedder = MagicMock()
        encoded = MagicMock()
        encoded.tolist = MagicMock(return_value=[0.1] * 384)
        embedder.embed = MagicMock(return_value=encoded.tolist())
        graph._embedder = embedder

        result = await graph._ltm_fallback_insert(
            content="some evidence",
            key="hypothesis_42_evidence",
            category="hypothesis_evidence",
            metadata={"hypothesis_id": 42, "supports": True},
        )
        assert result == 42
        sql = captured_sql["sql"]
        for col in REQUIRED_LTM_COLUMNS:
            assert col in sql, (
                f"_ltm_fallback_insert SQL is missing required column "
                f"'{col}' — would fail NOT NULL on real nmem 0.7.0 "
                f"deployments. See codex review of 0.5.5.1."
            )
        # metadata must also be there (added by migration 009)
        assert "metadata" in sql

    @pytest.mark.asyncio
    async def test_observe_outcome_routes_through_fallback_helper(self):
        """observe_outcome's mem=None path must call _ltm_fallback_insert
        rather than re-implementing the INSERT (which was the source of
        the bug — both paths having different incomplete column lists)."""
        from nmem_sym.api import SymbolGraph

        called = {"fallback": 0}

        async def fake_fallback(self, **kwargs):
            called["fallback"] += 1
            assert kwargs["category"] == "prediction_outcome"
            assert kwargs["metadata"]["prediction_id"] == 7
            return 100

        graph = SymbolGraph.__new__(SymbolGraph)
        graph._ltm_fallback_insert = fake_fallback.__get__(graph)
        # Provide minimal stubs for what observe_outcome touches before
        # the fallback path. pool / embedder are read via properties so
        # the backing fields must be set directly.
        graph._pool = MagicMock()
        graph._embedder = MagicMock()

        ltm_id = await graph.observe_outcome(
            prediction_id=7,
            outcome_description="the gravity test succeeded",
        )
        assert called["fallback"] == 1
        assert ltm_id == 100

    @pytest.mark.asyncio
    async def test_observe_hypothesis_evidence_routes_through_helper(self):
        from nmem_sym.api import SymbolGraph

        called = {"fallback": 0, "metadata": None}

        async def fake_fallback(self, **kwargs):
            called["fallback"] += 1
            called["metadata"] = kwargs["metadata"]
            return 200

        graph = SymbolGraph.__new__(SymbolGraph)
        graph._ltm_fallback_insert = fake_fallback.__get__(graph)
        graph._pool = MagicMock()
        graph._embedder = MagicMock()

        ltm_id = await graph.observe_hypothesis_evidence(
            hypothesis_id=42,
            evidence_description="evidence text",
            supports=False,  # also verifies the 0.5.4 codex P2 polarity flow
        )
        assert called["fallback"] == 1
        assert ltm_id == 200
        # 0.5.4 polarity marker round-trips through the fallback path
        assert called["metadata"]["hypothesis_id"] == 42
        assert called["metadata"]["supports"] is False


# ──────────────────────────────────────────────────────────────
# Bug 3 — healthcheck warning for missing metadata column
# ──────────────────────────────────────────────────────────────


class TestSchemaProbeWarning:

    @pytest.mark.asyncio
    async def test_metadata_column_missing_fires_warning(self):
        """When the LTM table exists but lacks the metadata column,
        bridge.healthcheck must report a schema warning."""
        from nmem_sym.bridge import SymbolBridge

        class FakePool:
            async def fetchrow(self, sql, *args):
                if "information_schema.columns" in sql:
                    return {"has_metadata": None, "has_ltm_table": 1}
                return None

        bridge = SymbolBridge(MagicMock())
        warnings = await bridge._healthcheck_schema_warnings(FakePool())
        assert warnings, "missing metadata column must fire a warning"
        assert any("metadata" in w for w in warnings)
        assert any("migration 009" in w for w in warnings)

    @pytest.mark.asyncio
    async def test_metadata_column_present_no_warning(self):
        from nmem_sym.bridge import SymbolBridge

        class FakePool:
            async def fetchrow(self, sql, *args):
                if "information_schema.columns" in sql:
                    return {"has_metadata": 1, "has_ltm_table": 1}
                return None

        bridge = SymbolBridge(MagicMock())
        warnings = await bridge._healthcheck_schema_warnings(FakePool())
        assert warnings == []

    @pytest.mark.asyncio
    async def test_no_ltm_table_no_warning(self):
        """When nmem schema is absent entirely (e.g. nmem-sym used
        standalone without nmem), the metadata-column warning is
        spurious and must not fire. The deployment will hit a
        different problem first."""
        from nmem_sym.bridge import SymbolBridge

        class FakePool:
            async def fetchrow(self, sql, *args):
                if "information_schema.columns" in sql:
                    return {"has_metadata": None, "has_ltm_table": None}
                return None

        bridge = SymbolBridge(MagicMock())
        warnings = await bridge._healthcheck_schema_warnings(FakePool())
        assert warnings == []

    def test_status_cli_renders_schema_warnings_red(self):
        from nmem_sym.status import _evaluate_warnings
        health = {
            "subsystems": {},
            "plugins_pending": [],
            "stats": {},
            "feedback_channels": {},
            "schema_warnings": [
                "nmem_long_term_memory.metadata column is MISSING — run migration 009"
            ],
        }
        warnings = _evaluate_warnings(health)
        # The warning is included
        assert any("metadata" in w for w in warnings)
        # And it's coloured red (ANSI 31) when stdout is a tty. In CI
        # _USE_COLOR is False so we just verify the text is present.
        joined = "\n".join(warnings)
        assert "migration 009" in joined
