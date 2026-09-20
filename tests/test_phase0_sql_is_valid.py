"""Every SQL string Phase 0 ships must actually parse.

Why this file exists. The Phase 0 metric helpers are covered by fast unit tests
that drive them through a fake pool, and that fake matches SQL by SUBSTRING —
so it happily accepts a query Postgres would reject. A malformed `ledger_rates`
query shipped twice under that regime: once unvalidated, and once as a trailing
comma left behind by removing two columns. Both times every test passed, the
helper's own try/except swallowed the error at debug level, and the entire
ledger surface — the one the docs tell operators to PREFER, because it is the
retention-neutral one — silently reported 0/None.

The defect class is "observability that fails silently", which is precisely what
this whole slice exists to eliminate. A fake pool cannot catch it, so this file
takes the opposite approach: it CAPTURES the query strings the module actually
issues and hands each one to a real Postgres for parse + plan, without
executing it. It asserts nothing about results — only that the SQL is real.

Skips unless NMEM_SYM_TEST_DSN points at a throwaway Postgres, mirroring
nmem-sym's existing real-DB test convention (see test_drive_backoff.py).
"""
import os

import pytest

asyncpg = pytest.importorskip("asyncpg")

from nmem_sym import hypothesis as H  # noqa: E402

_DSN = os.environ.get("NMEM_SYM_TEST_DSN")

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(not _DSN, reason="set NMEM_SYM_TEST_DSN to a throwaway Postgres"),
]


class _CapturingPool:
    """Records every SQL string, returns shapes plausible enough to proceed."""

    def __init__(self):
        self.sql: list[tuple[str, tuple]] = []

    async def fetch(self, sql, *args):
        self.sql.append((sql, args))
        return []

    async def fetchrow(self, sql, *args):
        self.sql.append((sql, args))
        return None

    async def fetchval(self, sql, *args):
        self.sql.append((sql, args))
        return 0

    async def execute(self, sql, *args):
        self.sql.append((sql, args))
        return "INSERT 0 0"


async def _capture_all() -> list[tuple[str, tuple]]:
    """Drive every Phase 0 query at least once and collect the SQL."""
    pool = _CapturingPool()
    await H.hypothesis_stats(pool)          # fans out to every metric helper
    await H.ledger_rates(pool)
    await H.record_verdicts_bulk(pool, [1, 2], "grounded")
    await H.update_hypothesis_status(pool, 1, "grounded")
    return pool.sql


async def _schema(conn):
    """Apply the shipped schema so the queries have tables to bind against."""
    here = os.path.dirname(os.path.dirname(os.path.abspath(H.__file__)))
    root = os.path.join(here, "nmem_sym")
    await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    with open(os.path.join(root, "schema.sql")) as f:
        await conn.execute(f.read())
    # The self-confirmation metric reads nmem's LTM table, which lives in the
    # host schema. Minimal stand-in: only the columns the query names.
    await conn.execute("""
        CREATE TABLE IF NOT EXISTS nmem_long_term_memory (
            id BIGSERIAL PRIMARY KEY,
            source_journal_id INTEGER,
            content TEXT,
            created_at TIMESTAMP DEFAULT NOW()
        )
    """)


async def test_every_shipped_query_parses_and_plans():
    captured = await _capture_all()
    assert captured, "captured no SQL — the helpers did not run"

    conn = await asyncpg.connect(_DSN)
    try:
        await _schema(conn)
        failures = []
        for i, (sql, args) in enumerate(captured):
            if not sql.strip():
                continue
            try:
                # PREPARE parses, binds and plans without executing. This is
                # what a substring-matching fake can never do.
                stmt = await conn.prepare(sql)
                assert stmt is not None
            except Exception as e:  # noqa: BLE001 — collect all, report together
                failures.append(f"\n--- query #{i} ({type(e).__name__}: {e}) ---\n{sql}")
        assert not failures, (
            f"{len(failures)} of {len(captured)} shipped queries do not parse:"
            + "".join(failures))
    finally:
        await conn.close()


async def test_ledger_rates_reports_unavailable_when_its_query_fails():
    """The flag that would have made the shipped syntax error loud.

    A fail-open returning hard zeros is indistinguishable from an empty
    ledger — that is what kept a broken query invisible.
    """
    class _Broken:
        async def fetchrow(self, sql, *args):
            raise RuntimeError('syntax error at or near "FROM"')

    out = await H.ledger_rates(_Broken())
    assert out["ledger_unavailable"] is True
    assert out["ledger_hit_rate"] is None


async def test_ledger_rates_clears_unavailable_on_a_real_read():
    conn = await asyncpg.connect(_DSN)
    try:
        await _schema(conn)

        class _RealPool:
            async def fetchrow(self, sql, *args):
                return await conn.fetchrow(sql, *args)

        out = await H.ledger_rates(_RealPool())
        assert out["ledger_unavailable"] is False, (
            "the shipped ledger_rates query did not execute against real Postgres")
        assert out["ledger_rows"] == 0          # empty, but genuinely read
    finally:
        await conn.close()
