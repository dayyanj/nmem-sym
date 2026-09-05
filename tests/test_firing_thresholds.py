"""Regression tests for graph.update_firing_thresholds.

Covers the deadlock fix: update_firing_thresholds used to run a whole-table
UPDATE of symbol_nodes at the end of every extraction. Under load, several
concurrent extraction runs (EXTRACT_MAX_PARALLEL) each locked every node row
in effectively arbitrary order and lock-waited on each other, so Postgres
killed one as a DeadlockDetectedError (~80/day observed).

The fix scopes the UPDATE to the nodes an extraction actually touched
(WHERE id = ANY(...)), locks them in ascending id order (ORDER BY id
FOR UPDATE) so concurrent runs cannot deadlock against each other, and wraps
it in a small deadlock-retry loop as a safety net.

These tests exercise the real SQL against a Postgres instance. They provision
throwaway TEMP/schema tables and are skipped unless a DSN is provided via
NMEM_SYM_TEST_DB_DSN (or NMEM_SYM_DB_DSN).
"""
import asyncio
import os

import pytest

_DSN = os.environ.get("NMEM_SYM_TEST_DB_DSN") or os.environ.get("NMEM_SYM_DB_DSN")

pytestmark = pytest.mark.skipif(
    not _DSN,
    reason="needs Postgres — set NMEM_SYM_TEST_DB_DSN (or NMEM_SYM_DB_DSN)",
)


async def _seed_temp_tables(pool):
    """Create per-connection TEMP symbol tables and seed known degrees.

    node 1 → degree 5  → 0.3 + 5/50  = 0.4
    node 2 → degree 25 → 0.3 + 25/50 = 0.8
    node 3 → degree 100 → clamps to 0.9
    node 4 → degree 0  → stays 0.3
    """
    await pool.execute(
        """
        CREATE TEMP TABLE symbol_nodes (
            id BIGINT PRIMARY KEY,
            firing_threshold DOUBLE PRECISION DEFAULT 0.3
        );
        CREATE TEMP TABLE symbol_edges (
            id BIGSERIAL PRIMARY KEY,
            source_id BIGINT, target_id BIGINT
        );
        """
    )
    await pool.execute("INSERT INTO symbol_nodes(id) SELECT g FROM generate_series(1,4) g")
    await pool.execute("INSERT INTO symbol_edges(source_id,target_id) SELECT 1, g FROM generate_series(101,105) g")
    await pool.execute("INSERT INTO symbol_edges(source_id,target_id) SELECT 2, g FROM generate_series(201,225) g")
    await pool.execute("INSERT INTO symbol_edges(source_id,target_id) SELECT 3, g FROM generate_series(301,400) g")


async def _thresholds(pool):
    rows = await pool.fetch("SELECT id, firing_threshold FROM symbol_nodes ORDER BY id")
    return {r["id"]: round(r["firing_threshold"], 4) for r in rows}


@pytest.mark.asyncio
async def test_scoped_update_only_touches_given_nodes():
    import asyncpg
    from nmem_sym.graph import update_firing_thresholds

    # size=1 so the per-connection TEMP tables survive across pool.execute calls
    pool = await asyncpg.create_pool(_DSN, min_size=1, max_size=1)
    try:
        await _seed_temp_tables(pool)

        # Scoped to {1,2}; unsorted + duplicate id on purpose.
        await update_firing_thresholds(pool, [2, 1, 1])
        t = await _thresholds(pool)
        assert t[1] == 0.4
        assert t[2] == 0.8
        assert t[3] == 0.3, "node 3 was not in scope — must be untouched"
        assert t[4] == 0.3

        # Empty list is a no-op.
        await update_firing_thresholds(pool, [])
        assert await _thresholds(pool) == t

        # None recomputes the whole table (backfill path); node 3 now clamps.
        await update_firing_thresholds(pool, None)
        t2 = await _thresholds(pool)
        assert t2[3] == 0.9
        assert t2[1] == 0.4 and t2[2] == 0.8 and t2[4] == 0.3
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_concurrent_overlapping_updates_do_not_deadlock():
    """Many concurrent scoped updates over overlapping node sets, submitted in
    opposing id orders, must all complete without a DeadlockDetectedError
    escaping (ordered locking + retry loop)."""
    import asyncpg
    from nmem_sym.graph import update_firing_thresholds

    schema = "nmem_sym_firing_test"
    setup = await asyncpg.connect(_DSN)
    await setup.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE; CREATE SCHEMA {schema};")
    await setup.execute(
        f"""
        CREATE TABLE {schema}.symbol_nodes(
            id BIGINT PRIMARY KEY, firing_threshold DOUBLE PRECISION DEFAULT 0.3);
        CREATE TABLE {schema}.symbol_edges(
            id BIGSERIAL PRIMARY KEY, source_id BIGINT, target_id BIGINT);
        INSERT INTO {schema}.symbol_nodes(id) SELECT g FROM generate_series(1,200) g;
        INSERT INTO {schema}.symbol_edges(source_id,target_id)
            SELECT (g%200)+1, ((g*7)%200)+1 FROM generate_series(1,4000) g;
        """
    )
    await setup.close()

    pool = await asyncpg.create_pool(
        _DSN, min_size=8, max_size=8, server_settings={"search_path": schema}
    )
    errors: list[str] = []

    async def worker(w: int):
        for i in range(40):
            base = [((w * 13 + i * 3 + k) % 200) + 1 for k in range(30)]
            ids = base if w % 2 == 0 else list(reversed(base))
            try:
                await update_firing_thresholds(pool, ids)
            except Exception as e:  # pragma: no cover - only on regression
                errors.append(f"w{w} i{i}: {type(e).__name__}: {e}")

    try:
        await asyncio.gather(*[worker(w) for w in range(8)])
        assert not errors, f"deadlock/other error escaped the retry loop: {errors[:3]}"
    finally:
        await pool.close()
        cleanup = await asyncpg.connect(_DSN)
        await cleanup.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE;")
        await cleanup.close()
