"""T067 — store_analogy must be idempotent per (schema, source-set, target-set).

Analogy discovery is deterministic, so every pass re-finds the same pairs; the old unconditional
INSERT accumulated duplicate rows and re-emitted `analogy.found` each time (a spurious novelty
signal). store_analogy now coalesces on the node SETS (order-independent). Exercises the real SQL →
needs Postgres.
"""
import os

import pytest

_DSN = os.environ.get("NMEM_SYM_TEST_DSN")
pytestmark = [
    pytest.mark.skipif(not _DSN, reason="set NMEM_SYM_TEST_DSN to a throwaway Postgres"),
    pytest.mark.asyncio,
]


def _cand(schema_id, src, tgt, score=0.7):
    from nmem_sym.analogy import AnalogyCandidate
    return AnalogyCandidate(
        schema_id=schema_id, schema_name="t067", source_nodes=src, source_edges=[],
        target_nodes=tgt, target_edges=[], alignment={},
        structural_score=0.5, semantic_score=0.5, weight_score=0.5, overall_score=score)


async def _setup():
    import asyncpg
    from nmem_sym import analogy, schema_induction
    c = await asyncpg.connect(_DSN)
    await c.execute(schema_induction.SCHEMAS_TABLE_SQL)
    await c.execute(analogy.ANALOGIES_TABLE_SQL)
    sid = await c.fetchval(
        "INSERT INTO symbol_schemas (name, edge_pattern, pattern_length) "
        "VALUES ('t067-test', '[\"t067\"]'::jsonb, 1) RETURNING id")
    return c, sid


async def _teardown(conn, sid):
    await conn.execute("DELETE FROM symbol_analogies WHERE schema_id = $1", sid)
    await conn.execute("DELETE FROM symbol_schemas WHERE id = $1", sid)
    await conn.close()


async def test_re_storing_same_pair_is_idempotent_and_silent():
    from unittest.mock import AsyncMock, patch
    from nmem_sym import analogy
    conn, sid = await _setup()
    try:
        with patch.object(analogy, "drive_emit", AsyncMock()) as emit:
            id1 = await analogy.store_analogy(conn, _cand(sid, [1, 2, 3], [4, 5, 6], score=0.7))
            # a later pass re-discovers the SAME analogy — same node sets, DIFFERENT order + score
            reseen = await analogy.store_analogy(conn, _cand(sid, [3, 2, 1], [6, 5, 4], score=0.9))
        assert id1 is not None
        assert reseen is None                                # re-seen → None (nothing new to announce)
        n = await conn.fetchval("SELECT count(*) FROM symbol_analogies WHERE schema_id=$1", sid)
        assert n == 1                                        # one row, not two
        assert emit.await_count == 1                         # analogy.found emitted ONLY for the new one
        score = await conn.fetchval("SELECT overall_score FROM symbol_analogies WHERE id=$1", id1)
        assert score == pytest.approx(0.9)                   # score refreshed on the re-seen analogy
    finally:
        await _teardown(conn, sid)


async def test_distinct_pairs_each_insert_and_emit():
    from unittest.mock import AsyncMock, patch
    from nmem_sym import analogy
    conn, sid = await _setup()
    try:
        with patch.object(analogy, "drive_emit", AsyncMock()) as emit:
            a = await analogy.store_analogy(conn, _cand(sid, [1, 2], [3, 4]))
            b = await analogy.store_analogy(conn, _cand(sid, [1, 2], [5, 6]))   # different target set
        assert a is not None and b is not None and a != b    # genuinely distinct → two rows
        n = await conn.fetchval("SELECT count(*) FROM symbol_analogies WHERE schema_id=$1", sid)
        assert n == 2
        assert emit.await_count == 2                         # each novel pair announces once
    finally:
        await _teardown(conn, sid)
