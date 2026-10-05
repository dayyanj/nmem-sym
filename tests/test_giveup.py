"""Real-DB tests for T123 lever B (a) — capability-gap give-up store (giveup.py).

Exercises the actual SQL: the boundary-futility counter riding drive_backoff, the embedding-backed
topic-suppression store (record/match/TTL-expiry/clear), and the fail-open contract. Skips unless
``NMEM_SYM_TEST_DSN`` points at a throwaway Postgres, mirroring the repo's real-DB convention.
"""
import os
from datetime import datetime, timezone

import pytest
import pytest_asyncio

asyncpg = pytest.importorskip("asyncpg")
from nmem_sym import giveup  # noqa: E402

_DSN = os.environ.get("NMEM_SYM_TEST_DSN")
pytestmark = [
    pytest.mark.skipif(not _DSN, reason="set NMEM_SYM_TEST_DSN to a throwaway Postgres"),
    pytest.mark.asyncio,
]

_MIG_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                        "src", "nmem_sym", "migrations")
_OWNER = "agent_m"
# Two orthogonal unit vectors → cosine(v1,v1)=1.0, cosine(v1,v2)=0.0.
_V1 = [1.0] + [0.0] * 383
_V2 = [0.0, 1.0] + [0.0] * 382


@pytest_asyncio.fixture
async def conn():
    c = await asyncpg.connect(_DSN)
    await c.execute("CREATE EXTENSION IF NOT EXISTS vector")
    await c.execute("DROP TABLE IF EXISTS drive_backoff")
    await c.execute("DROP TABLE IF EXISTS symbol_giveup_topics")
    with open(os.path.join(_MIG_DIR, "023_drive_backoff.sql")) as f:
        await c.execute(f.read())
    with open(os.path.join(_MIG_DIR, "053_giveup_topics.sql")) as f:
        await c.execute(f.read())
    giveup._table_ready = True   # tables provisioned by the migration; skip lazy DDL
    try:
        yield c
    finally:
        giveup._table_ready = False
        await c.execute("DROP TABLE IF EXISTS drive_backoff")
        await c.execute("DROP TABLE IF EXISTS symbol_giveup_topics")
        await c.close()


async def test_boundary_counter_increments_and_reads(conn):
    assert await giveup.boundary_failure_count(conn, owner=_OWNER, boundary_key="auth:github") == 0
    assert await giveup.record_boundary_failure(conn, owner=_OWNER, boundary_key="auth:github") == 1
    assert await giveup.record_boundary_failure(conn, owner=_OWNER, boundary_key="auth:github") == 2
    # read-only pre-check does NOT increment
    assert await giveup.boundary_failure_count(conn, owner=_OWNER, boundary_key="auth:github") == 2
    assert await giveup.boundary_failure_count(conn, owner=_OWNER, boundary_key="auth:github") == 2
    # distinct boundaries are independent
    assert await giveup.boundary_failure_count(conn, owner=_OWNER, boundary_key="fs:outside-roots") == 0


async def test_topic_suppression_matches_similar_only(conn):
    await giveup.record_giveup_topic(conn, owner=_OWNER, boundary_key="auth:github",
                                     topic_emb=_V1, objective="find AGENT_A config", ttl_days=14)
    up, bkey = await giveup.is_topic_given_up(conn, owner=_OWNER, topic_emb=_V1, threshold=0.9)
    assert up is True and bkey == "auth:github"
    # an orthogonal topic (cosine 0) is NOT suppressed
    up2, _ = await giveup.is_topic_given_up(conn, owner=_OWNER, topic_emb=_V2, threshold=0.9)
    assert up2 is False
    # threshold >= 1.0 disables suppression entirely
    up3, _ = await giveup.is_topic_given_up(conn, owner=_OWNER, topic_emb=_V1, threshold=1.0)
    assert up3 is False


async def test_similar_topic_merges_into_one_row(conn):
    # identical (cosine 1.0 >= dedup) → merge, not a new row
    await giveup.record_giveup_topic(conn, owner=_OWNER, boundary_key="auth:github",
                                     topic_emb=_V1, objective="a", ttl_days=14)
    await giveup.record_giveup_topic(conn, owner=_OWNER, boundary_key="auth:github",
                                     topic_emb=_V1, objective="b", ttl_days=14)
    rows = await conn.fetch("SELECT boundary_key, seen_count FROM symbol_giveup_topics")
    assert len(rows) == 1 and rows[0]["seen_count"] == 2


async def test_distinct_topics_get_separate_rows_no_eviction(conn):
    # THE eviction-bug regression: two DISSIMILAR topics on one coarse boundary must BOTH persist —
    # a give-up triggered by B must not evict A's anchor (which would let A resume churning).
    await giveup.record_giveup_topic(conn, owner=_OWNER, boundary_key="cap:fetch",
                                     topic_emb=_V1, objective="topic A", ttl_days=14)
    await giveup.record_giveup_topic(conn, owner=_OWNER, boundary_key="cap:fetch",
                                     topic_emb=_V2, objective="topic B", ttl_days=14)
    rows = await conn.fetch("SELECT boundary_key FROM symbol_giveup_topics WHERE boundary_key='cap:fetch'")
    assert len(rows) == 2
    # BOTH topics remain suppressed (A not evicted)
    up_a, _ = await giveup.is_topic_given_up(conn, owner=_OWNER, topic_emb=_V1, threshold=0.9)
    up_b, _ = await giveup.is_topic_given_up(conn, owner=_OWNER, topic_emb=_V2, threshold=0.9)
    assert up_a is True and up_b is True


async def test_per_boundary_cap_evicts_oldest(conn):
    # three DISTINCT topics, cap=2 → oldest evicted, newest two retained
    v3 = [0.0, 0.0, 1.0] + [0.0] * 381
    await giveup.record_giveup_topic(conn, owner=_OWNER, boundary_key="cap:x",
                                     topic_emb=_V1, objective="A", ttl_days=14, per_boundary_cap=2)
    await giveup.record_giveup_topic(conn, owner=_OWNER, boundary_key="cap:x",
                                     topic_emb=_V2, objective="B", ttl_days=14, per_boundary_cap=2)
    await giveup.record_giveup_topic(conn, owner=_OWNER, boundary_key="cap:x",
                                     topic_emb=v3, objective="C", ttl_days=14, per_boundary_cap=2)
    rows = await conn.fetch(
        "SELECT representative_objective FROM symbol_giveup_topics WHERE boundary_key='cap:x' "
        "ORDER BY updated_at")
    assert len(rows) == 2 and {r["representative_objective"] for r in rows} == {"B", "C"}


async def test_ttl_expiry_lifts_suppression(conn):
    # ttl_days=0 → no TTL (never lapses)
    await giveup.record_giveup_topic(conn, owner=_OWNER, boundary_key="net:unreachable",
                                     topic_emb=_V1, objective="x", ttl_days=0)
    row = await conn.fetchrow("SELECT expires_at FROM symbol_giveup_topics WHERE boundary_key='net:unreachable'")
    assert row["expires_at"] is None
    # force the row already expired → not suppressed, and active_giveups excludes it
    await conn.execute("UPDATE symbol_giveup_topics SET expires_at = $1 WHERE boundary_key='net:unreachable'",
                       datetime(2000, 1, 1, tzinfo=timezone.utc))
    up, _ = await giveup.is_topic_given_up(conn, owner=_OWNER, topic_emb=_V1, threshold=0.9)
    assert up is False
    assert await giveup.active_giveups(conn, owner=_OWNER) == []


async def test_clear_boundary_lifts_counter_and_topic(conn):
    await giveup.record_boundary_failure(conn, owner=_OWNER, boundary_key="auth:github")
    await giveup.record_giveup_topic(conn, owner=_OWNER, boundary_key="auth:github",
                                     topic_emb=_V1, objective="x", ttl_days=14)
    await giveup.clear_boundary(conn, owner=_OWNER, boundary_key="auth:github")
    assert await giveup.boundary_failure_count(conn, owner=_OWNER, boundary_key="auth:github") == 0
    up, _ = await giveup.is_topic_given_up(conn, owner=_OWNER, topic_emb=_V1, threshold=0.9)
    assert up is False


async def test_empty_embedding_is_noop_not_error(conn):
    assert await giveup.record_giveup_topic(conn, owner=_OWNER, boundary_key="cap:x",
                                            topic_emb=None, objective="x", ttl_days=14) is False
    assert await giveup.record_giveup_topic(conn, owner=_OWNER, boundary_key="cap:x",
                                            topic_emb=[], objective="x", ttl_days=14) is False
    up, _ = await giveup.is_topic_given_up(conn, owner=_OWNER, topic_emb=None, threshold=0.9)
    assert up is False
