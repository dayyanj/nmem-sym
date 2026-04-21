"""Bootstrap detection for existing nmem-sym installations.

When the migration system is introduced to a database that already has
nmem-sym tables, this module detects which migrations have effectively
already been applied and marks them so the runner only applies new ones.

Called once on first run — when schema_migrations has zero rows for
project 'nmem-sym' but the database clearly has existing tables.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nmem.migrate import MigrationRunner

log = logging.getLogger(__name__)


async def bootstrap_existing(runner: MigrationRunner) -> int:
    """Detect existing schema and mark migrations as applied.

    Returns number of migrations marked.
    """
    applied = await runner.applied()
    if applied:
        return 0  # already bootstrapped

    all_files = runner.discover()
    if not all_files:
        return 0

    pool = runner._exec._pool  # type: ignore[attr-defined]
    marked = 0

    # 001: Check if symbol_nodes exists (initial schema)
    has_nodes = await pool.fetchval(
        "SELECT EXISTS (SELECT 1 FROM information_schema.tables "
        "WHERE table_name = 'symbol_nodes')"
    )
    if has_nodes:
        migration = _find(all_files, 1)
        if migration:
            content = migration.read_text(encoding="utf-8")
            await runner.mark_applied(1, migration.name, content)
            marked += 1
            log.info("Bootstrap: marked 001 (initial schema) as applied")

    # 002: Check if symbol_predictions exists
    has_predictions = await pool.fetchval(
        "SELECT EXISTS (SELECT 1 FROM information_schema.tables "
        "WHERE table_name = 'symbol_predictions')"
    )
    if has_predictions:
        migration = _find(all_files, 2)
        if migration:
            content = migration.read_text(encoding="utf-8")
            await runner.mark_applied(2, migration.name, content)
            marked += 1
            log.info("Bootstrap: marked 002 (prediction table) as applied")

    # 003: Check if symbol_procedures exists
    has_procedures = await pool.fetchval(
        "SELECT EXISTS (SELECT 1 FROM information_schema.tables "
        "WHERE table_name = 'symbol_procedures')"
    )
    if has_procedures:
        migration = _find(all_files, 3)
        if migration:
            content = migration.read_text(encoding="utf-8")
            await runner.mark_applied(3, migration.name, content)
            marked += 1
            log.info("Bootstrap: marked 003 (procedural table) as applied")

    # 004: Check if prerequisite_ids column exists on symbol_procedures
    if has_procedures:
        has_prereqs = await pool.fetchval(
            "SELECT EXISTS (SELECT 1 FROM information_schema.columns "
            "WHERE table_name = 'symbol_procedures' "
            "AND column_name = 'prerequisite_ids')"
        )
        if has_prereqs:
            migration = _find(all_files, 4)
            if migration:
                content = migration.read_text(encoding="utf-8")
                await runner.mark_applied(4, migration.name, content)
                marked += 1
                log.info("Bootstrap: marked 004 (composability) as applied")

    # 005: Check if expected_by column exists on symbol_predictions
    if has_predictions:
        has_expected_by = await pool.fetchval(
            "SELECT EXISTS (SELECT 1 FROM information_schema.columns "
            "WHERE table_name = 'symbol_predictions' "
            "AND column_name = 'expected_by')"
        )
        if has_expected_by:
            migration = _find(all_files, 5)
            if migration:
                content = migration.read_text(encoding="utf-8")
                await runner.mark_applied(5, migration.name, content)
                marked += 1
                log.info("Bootstrap: marked 005 (prediction expected_by) as applied")

    if marked:
        log.info("Bootstrap: marked %d existing migration(s) as applied", marked)

    return marked


def _find(files: list[tuple[int, Path]], version: int) -> Path | None:
    """Find a migration file by version number."""
    for v, p in files:
        if v == version:
            return p
    return None
