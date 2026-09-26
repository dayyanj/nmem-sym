"""Real-DB tests for the drive backoff ledger (design §8.4 / §10.2-R4).

Exercises the actual SQL — exponential ``make_interval``/``power`` backoff, the keyed
``ON CONFLICT`` upsert, corpus-revision reopen, and the I5 non-attempt rule — so a change that
breaks the interval math or the reopen predicate fails here. Skips unless ``NMEM_SYM_TEST_DSN``
points at a throwaway Postgres (asyncpg DSN), mirroring nmem's real-DB test convention.
"""
import os
from datetime import datetime, timedelta, timezone

import pytest
import pytest_asyncio

asyncpg = pytest.importorskip("asyncpg")
from nmem_sym import drive_backoff as bo  # noqa: E402

_DSN = os.environ.get("NMEM_SYM_TEST_DSN")
pytestmark = [
    pytest.mark.skipif(not _DSN, reason="set NMEM_SYM_TEST_DSN to a throwaway Postgres"),
    pytest.mark.asyncio,
]

_MIG = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                    "src", "nmem_sym", "migrations", "023_drive_backoff.sql")
_K = dict(owner="michelle", drive="recall", action="recall", target_kind="query")
_FP = "fp:test-query-1"
_T0 = datetime(2026, 9, 11, 12, 0, 0, tzinfo=timezone.utc)
_BASE, _CAP = 100, 1000


@pytest_asyncio.fixture
async def conn():
    c = await asyncpg.connect(_DSN)
    await c.execute("DROP TABLE IF EXISTS drive_backoff")
    with open(_MIG) as f:
        await c.execute(f.read())
    try:
        yield c
    finally:
        await c.execute("DROP TABLE IF EXISTS drive_backoff")
        await c.close()


async def test_first_no_match_sets_base_backoff(conn):
    r = await bo.record_no_match(conn, **_K, target_fingerprint=_FP, corpus_revision=0,
                                 base_seconds=_BASE, cap_seconds=_CAP, now=_T0)
    assert r["no_result_count"] == 1
    assert abs((r["next_retry_at"] - (_T0 + timedelta(seconds=_BASE))).total_seconds()) < 1


async def test_suspended_window_then_eligible(conn):
    await bo.record_no_match(conn, **_K, target_fingerprint=_FP, corpus_revision=0,
                             base_seconds=_BASE, cap_seconds=_CAP, now=_T0)
    assert await bo.is_suspended(conn, **_K, target_fingerprint=_FP, corpus_revision=0,
                                 now=_T0 + timedelta(seconds=10)) is True
    assert await bo.is_suspended(conn, **_K, target_fingerprint=_FP, corpus_revision=0,
                                 now=_T0 + timedelta(seconds=_BASE + 5)) is False


async def test_exponential_growth(conn):
    await bo.record_no_match(conn, **_K, target_fingerprint=_FP, corpus_revision=0,
                             base_seconds=_BASE, cap_seconds=_CAP, now=_T0)
    t1 = _T0 + timedelta(seconds=_BASE + 5)
    r = await bo.record_no_match(conn, **_K, target_fingerprint=_FP, corpus_revision=0,
                                 base_seconds=_BASE, cap_seconds=_CAP, now=t1)
    assert r["no_result_count"] == 2
    assert abs((r["next_retry_at"] - (t1 + timedelta(seconds=_BASE * 2))).total_seconds()) < 1


async def test_corpus_bump_reopens(conn):
    await bo.record_no_match(conn, **_K, target_fingerprint=_FP, corpus_revision=0,
                             base_seconds=_BASE, cap_seconds=_CAP, now=_T0)
    t = _T0 + timedelta(seconds=10)
    assert await bo.is_suspended(conn, **_K, target_fingerprint=_FP, corpus_revision=0, now=t) is True
    assert await bo.is_suspended(conn, **_K, target_fingerprint=_FP, corpus_revision=1, now=t) is False


async def test_non_attempt_never_increments_and_is_noop_on_unknown(conn):
    await bo.record_no_match(conn, **_K, target_fingerprint=_FP, corpus_revision=0,
                             base_seconds=_BASE, cap_seconds=_CAP, now=_T0)
    await bo.record_non_attempt(conn, **_K, target_fingerprint=_FP, outcome="unavailable",
                                base_seconds=_BASE, now=_T0 + timedelta(seconds=1))
    row = await conn.fetchrow(
        "SELECT no_result_count, last_outcome FROM drive_backoff WHERE target_fingerprint=$1", _FP)
    assert row["no_result_count"] == 1 and row["last_outcome"] == "unavailable"
    # I5: a non-attempt on a never-searched target mints no futility row
    await bo.record_non_attempt(conn, **_K, target_fingerprint="fp:never", outcome="unavailable",
                                base_seconds=_BASE, now=_T0)
    assert await conn.fetchval(
        "SELECT count(*) FROM drive_backoff WHERE target_fingerprint=$1", "fp:never") == 0


async def test_projection_and_clear(conn):
    await bo.record_no_match(conn, **_K, target_fingerprint=_FP, corpus_revision=0,
                             base_seconds=_BASE, cap_seconds=_CAP, now=_T0)
    fps = await bo.load_suspensions(conn, owner="michelle", drive="recall",
                                    now=_T0 + timedelta(seconds=10))
    assert _FP in fps
    assert abs((fps[_FP] - (_T0 + timedelta(seconds=_BASE))).total_seconds()) < 1   # value = next_retry_at
    await bo.clear(conn, **_K, target_fingerprint=_FP)
    assert await conn.fetchval("SELECT count(*) FROM drive_backoff") == 0


async def test_projection_applies_corpus_reopen(conn):
    # codex astra P2: the projection must drop a fingerprint whose corpus advanced, matching
    # is_suspended — else a cache built from it keeps a reopened query suspended.
    await bo.record_no_match(conn, **_K, target_fingerprint=_FP, corpus_revision=0,
                             base_seconds=_BASE, cap_seconds=_CAP, now=_T0)
    t = _T0 + timedelta(seconds=10)
    assert _FP in await bo.load_suspensions(conn, owner="michelle", drive="recall",
                                                       corpus_revision=0, now=t)
    assert _FP not in await bo.load_suspensions(conn, owner="michelle", drive="recall",
                                                           corpus_revision=1, now=t)


async def test_saturation_caps_without_overflow(conn):
    # codex astra P2: a persistently-empty query must cap the delay, not overflow power(2, n).
    t = _T0
    for _ in range(60):                       # completing 60 iterations at all proves no overflow
        r = await bo.record_no_match(conn, **_K, target_fingerprint=_FP, corpus_revision=0,
                                     base_seconds=_BASE, cap_seconds=_CAP, now=t)
        t = r["next_retry_at"] + timedelta(seconds=1)
    fin = datetime(2027, 1, 1, tzinfo=timezone.utc)
    r = await bo.record_no_match(conn, **_K, target_fingerprint=_FP, corpus_revision=0,
                                 base_seconds=_BASE, cap_seconds=_CAP, now=fin)
    assert r["no_result_count"] == 61
    # saturated → delay is exactly the cap, not an overflowed/errored value
    assert abs((r["next_retry_at"] - (fin + timedelta(seconds=_CAP))).total_seconds()) < 1


async def test_decay_softens_count_without_clearing(conn):
    # accrue to 8, then decay ×0.5 → 4 (eligible now), not deleted
    for _ in range(8):
        await bo.record_no_match(conn, **_K, target_fingerprint=_FP, corpus_revision=0,
                                 base_seconds=_BASE, cap_seconds=_CAP, now=_T0)
    n = await bo.decay(conn, **_K, target_fingerprint=_FP, factor=0.5, floor=1,
                       now=_T0 + timedelta(seconds=5))
    assert n == 4
    row = await conn.fetchrow(
        "SELECT no_result_count FROM drive_backoff WHERE target_fingerprint=$1", _FP)
    assert row["no_result_count"] == 4              # row PRESERVED, not deleted
    # eligible now (next_retry_at == the decay timestamp)
    assert await bo.is_suspended(conn, **_K, target_fingerprint=_FP, corpus_revision=0,
                                 now=_T0 + timedelta(seconds=6)) is False


async def test_decay_floors_at_one_never_clears(conn):
    await bo.record_no_match(conn, **_K, target_fingerprint=_FP, corpus_revision=0,
                             base_seconds=_BASE, cap_seconds=_CAP, now=_T0)  # count 1
    n = await bo.decay(conn, **_K, target_fingerprint=_FP, factor=0.5, floor=1, now=_T0)
    assert n == 1                                   # floor(1*0.5)=0 → GREATEST(1,0)=1, never 0
    assert await conn.fetchval(
        "SELECT count(*) FROM drive_backoff WHERE target_fingerprint=$1", _FP) == 1


async def test_decay_noop_on_missing_row(conn):
    assert await bo.decay(conn, **_K, target_fingerprint="fp:none", factor=0.5) == 0
