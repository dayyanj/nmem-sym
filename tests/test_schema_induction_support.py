"""T029 / STRUCT-001 — schema support must not inflate every cycle.

extract_patterns re-scans the newest 500 hypotheses/predictions each cycle, so it re-finds the same
instances. The old upsert did `instance_count + $5`, inflating support nightly with no new evidence
(and drifting the confidence weighted-average). promote_patterns now RECOMPUTES support from the
current cycle's matches, so re-finding the same set is a no-op and refuted instances drop off.
Exercises the real ON CONFLICT SQL → needs Postgres.
"""
import os

import pytest

_DSN = os.environ.get("NMEM_SYM_TEST_DSN")
pytestmark = [
    pytest.mark.skipif(not _DSN, reason="set NMEM_SYM_TEST_DSN to a throwaway Postgres"),
    pytest.mark.asyncio,
]


def _candidate(n, conf):
    from nmem_sym.schema_induction import PatternCandidate
    return PatternCandidate(
        edge_types=("treats", "causes"),
        node_types=("drug", "condition", "symptom"),
        instances=[{"path_nodes": [i], "path_edges": [i], "source": "hypothesis", "source_id": i}
                   for i in range(n)],
        confidence=conf,
    )


# The pattern these tests promote — used to scope cleanup so we never DROP the shared table (it can
# have FK dependents, e.g. symbol_analogies.schema_id, once migrations have run in the full suite).
_PATTERN = '["treats", "causes"]'


async def _conn():
    import asyncpg
    from nmem_sym import schema_induction
    c = await asyncpg.connect(_DSN)
    await c.execute(schema_induction.SCHEMAS_TABLE_SQL)                 # ensure table (no-op if exists)
    await c.execute("DELETE FROM symbol_schemas WHERE edge_pattern = $1::jsonb", _PATTERN)  # clean slate
    return c


async def _cleanup(conn):
    await conn.execute("DELETE FROM symbol_schemas WHERE edge_pattern = $1::jsonb", _PATTERN)
    await conn.close()


async def _row(conn):
    return await conn.fetchrow(
        "SELECT instance_count, confidence FROM symbol_schemas "
        "WHERE status='active' AND edge_pattern = $1::jsonb", _PATTERN)


async def _promote(conn, cand):
    from unittest.mock import AsyncMock, patch
    from nmem_sym import schema_induction
    with patch.object(schema_induction, "viz_emit", AsyncMock()), \
         patch.object(schema_induction, "drive_emit", AsyncMock()):
        return await schema_induction.promote_patterns(conn, [cand])


async def test_re_finding_same_instances_does_not_inflate_support():
    conn = await _conn()
    try:
        await _promote(conn, _candidate(5, 0.8))          # first promotion → INSERT
        assert (await _row(conn))["instance_count"] == 5
        await _promote(conn, _candidate(5, 0.8))          # SAME instances re-found next cycle
        r = await _row(conn)
        assert r["instance_count"] == 5                   # recomputed, NOT 10 — the T029 fix
        assert round(r["confidence"], 4) == 0.8           # confidence stays put (no drift)
    finally:
        await _cleanup(conn)


async def test_support_recomputes_down_when_instances_drop_out():
    conn = await _conn()
    try:
        await _promote(conn, _candidate(8, 0.8))
        assert (await _row(conn))["instance_count"] == 8
        await _promote(conn, _candidate(3, 0.9))          # only 3 still match (5 fell out of the window)
        r = await _row(conn)
        assert r["instance_count"] == 3                   # subtracts — support follows CURRENT evidence
        assert round(r["confidence"], 4) == 0.9           # confidence replaced, not weighted-averaged
    finally:
        await _cleanup(conn)
