"""Real-DB tests for the spine's durable at-most-once machinery (nmem_sym/spine_pg.py).

Proves (not just exercises): ON CONFLICT idempotency; the single-transaction
receipt+mutation+outbox commit; STALE rolls back EARLIER writes too (not just the guarded one);
a poisoned transaction never returns APPLIED; DUPLICATE skips mutation+outbox; a non-unique
guarded update is a rolled-back bug; concurrent apply_once mutates exactly once; naive timestamps
and non-APPLIED plans are rejected. Skips unless NMEM_SYM_TEST_DSN points at a throwaway Postgres.
"""
import asyncio
import os
from datetime import datetime, timezone

import pytest
import pytest_asyncio

asyncpg = pytest.importorskip("asyncpg")
pytest.importorskip("nmem.spine")           # core must be installed; else skip (don't fail collection)
pytest.importorskip("nmem_sym.spine_pg")

from nmem.spine import (  # noqa: E402
    Application,
    ApplicationEffect,
    ApplyPlan,
    Disposition,
    IdempotencyKey,
    OutboxRecord,
    Receipt,
)
from nmem_sym import spine_pg  # noqa: E402

_DSN = os.environ.get("NMEM_SYM_TEST_DSN")
pytestmark = [
    pytest.mark.skipif(not _DSN, reason="set NMEM_SYM_TEST_DSN to a throwaway Postgres"),
    pytest.mark.asyncio,
]

_MIG = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                    "src", "nmem_sym", "migrations", "068_spine_receipts.sql")
_T0 = datetime(2026, 10, 1, 12, 0, 0, tzinfo=timezone.utc)

_TARGET_DDL = """
CREATE TABLE IF NOT EXISTS spine_test_target (
    id TEXT PRIMARY KEY, revision INT NOT NULL, val INT NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS spine_test_side (id TEXT PRIMARY KEY);
"""


async def _reset(conn):
    await conn.execute("DROP TABLE IF EXISTS spine_receipts; DROP TABLE IF EXISTS spine_outbox; "
                       "DROP TABLE IF EXISTS spine_test_target; DROP TABLE IF EXISTS spine_test_side")
    with open(_MIG) as f:
        await conn.execute(f.read())
    await conn.execute(_TARGET_DDL)
    await conn.execute("INSERT INTO spine_test_target (id, revision, val) VALUES ('t1', 1, 0)")


@pytest_asyncio.fixture
async def pool():
    p = await asyncpg.create_pool(_DSN, min_size=2, max_size=8)
    async with p.acquire() as c:
        await _reset(c)
    try:
        yield p
    finally:
        async with p.acquire() as c:
            await c.execute("DROP TABLE IF EXISTS spine_receipts; DROP TABLE IF EXISTS spine_outbox; "
                            "DROP TABLE IF EXISTS spine_test_target; DROP TABLE IF EXISTS spine_test_side")
        await p.close()


def _receipt(key, disp=Disposition.APPLIED, apps=(), result=None, at=_T0):
    return Receipt(key=key, disposition=disp, at=at, applications=apps, result=result)


async def _outbox_count(pool, event_id):
    async with pool.acquire() as c:
        return await c.fetchval("SELECT count(*) FROM spine_outbox WHERE event_id = $1", event_id)


async def _target(pool):
    async with pool.acquire() as c:
        return await c.fetchrow("SELECT revision, val FROM spine_test_target WHERE id = 't1'")


async def _guarded_update(conn, expected_rev=1):
    tag = await conn.execute("UPDATE spine_test_target SET val = val + 1, revision = revision + 1 "
                             "WHERE id = 't1' AND revision = $1", expected_rev)
    return int(tag.split()[-1])


# ── ledger idempotency + JSON fidelity ─────────────────────────────────────────

async def test_record_first_then_duplicate_and_lookup(pool):
    led = spine_pg.PgReceiptLedger(pool)
    key = IdempotencyKey("e1", "competence", 1)
    apps = (Application("skill:7", ApplicationEffect.APPLIED, "reranked"),)
    nested = {"changed": [7, 9], "meta": {"who": "agent_m", "n": 2}}
    assert await led.record_first(_receipt(key, apps=apps, result=nested)) is Disposition.APPLIED
    assert await led.record_first(_receipt(key, Disposition.REJECTED)) is Disposition.DUPLICATE
    got = await led.lookup(key)
    assert got.disposition is Disposition.APPLIED and got.result == nested       # JSON fidelity
    assert got.applications[0].effect is ApplicationEffect.APPLIED and got.steered() is True


async def test_keys_separate(pool):
    led = spine_pg.PgReceiptLedger(pool)
    for k in (IdempotencyKey("e1", "c", 1), IdempotencyKey("e1", "c", 2),
              IdempotencyKey("e1", "c", 1, "goal:42"), IdempotencyKey("e1", "world", 1)):
        assert await led.record_first(_receipt(k)) is Disposition.APPLIED
    assert await led.record_first(_receipt(IdempotencyKey("e1", "c", 1))) is Disposition.DUPLICATE
    assert await led.lookup(IdempotencyKey("e1", "missing", 1)) is None


# ── atomic apply: APPLIED / STALE / DUPLICATE ──────────────────────────────────

async def test_apply_once_applied_runs_mutation_and_outbox(pool):
    ap = spine_pg.PgAtomicApply(pool)
    key = IdempotencyKey("m1", "goals", 1, "goal:t1")
    plan = ApplyPlan(receipt=_receipt(key), outbox=(OutboxRecord("m1", "goal.closed", "agent:agent_m"),))
    assert await ap.apply_once(plan, _guarded_update) is Disposition.APPLIED
    t = await _target(pool)
    assert t["revision"] == 2 and t["val"] == 1
    assert await _outbox_count(pool, "m1") == 1
    assert await spine_pg.PgReceiptLedger(pool).lookup(key) is not None


async def test_apply_once_stale_rolls_back_all_earlier_writes(pool):
    ap = spine_pg.PgAtomicApply(pool)
    key = IdempotencyKey("m2", "goals", 1, "goal:t1")
    plan = ApplyPlan(receipt=_receipt(key), outbox=(OutboxRecord("m2", "goal.closed", "a"),))

    async def side_write_then_stale(conn):
        await conn.execute("INSERT INTO spine_test_side (id) VALUES ('leak')")  # an EARLIER write
        return await _guarded_update(conn, expected_rev=999)                     # 0 rows → STALE

    assert await ap.apply_once(plan, side_write_then_stale) is Disposition.STALE
    # the ENTIRE transaction rolled back: receipt absent, outbox absent, target untouched, side write gone
    assert await spine_pg.PgReceiptLedger(pool).lookup(key) is None
    assert await _outbox_count(pool, "m2") == 0
    assert (await _target(pool))["revision"] == 1
    async with pool.acquire() as c:
        assert await c.fetchval("SELECT count(*) FROM spine_test_side") == 0
    # a fresher retry is clean and applies
    assert await ap.apply_once(plan, _guarded_update) is Disposition.APPLIED
    assert (await _target(pool))["revision"] == 2


async def test_apply_once_duplicate_skips_mutation_and_outbox(pool):
    ap = spine_pg.PgAtomicApply(pool)
    key = IdempotencyKey("m3", "goals", 1, "goal:t1")
    plan = ApplyPlan(receipt=_receipt(key), outbox=(OutboxRecord("m3", "goal.closed", "a"),))
    calls = {"n": 0}

    async def counting(conn):
        calls["n"] += 1
        return await _guarded_update(conn)

    assert await ap.apply_once(plan, counting) is Disposition.APPLIED
    assert await ap.apply_once(plan, counting) is Disposition.DUPLICATE
    assert calls["n"] == 1 and await _outbox_count(pool, "m3") == 1 and (await _target(pool))["val"] == 1


async def test_apply_once_multirow_is_rolled_back_bug(pool):
    ap = spine_pg.PgAtomicApply(pool)
    async with pool.acquire() as c:
        await c.execute("INSERT INTO spine_test_target (id, revision, val) VALUES ('t2', 1, 0)")
    key = IdempotencyKey("m4", "goals", 1)

    async def wide(conn):
        return int((await conn.execute("UPDATE spine_test_target SET val = val + 1")).split()[-1])  # 2 rows

    with pytest.raises(RuntimeError):
        await ap.apply_once(ApplyPlan(receipt=_receipt(key)), wide)
    assert await spine_pg.PgReceiptLedger(pool).lookup(key) is None      # rolled back
    assert (await _target(pool))["val"] == 0                             # no leaked increment


async def test_apply_once_mutate_raising_propagates_and_rolls_back(pool):
    ap = spine_pg.PgAtomicApply(pool)
    key = IdempotencyKey("m5", "goals", 1)

    async def boom(conn):
        await conn.execute("INSERT INTO spine_test_side (id) VALUES ('leak')")
        raise RuntimeError("consumer failed")

    with pytest.raises(RuntimeError):
        await ap.apply_once(ApplyPlan(receipt=_receipt(key)), boom)
    assert await spine_pg.PgReceiptLedger(pool).lookup(key) is None
    async with pool.acquire() as c:
        assert await c.fetchval("SELECT count(*) FROM spine_test_side") == 0


async def test_apply_once_swallowed_sql_error_never_returns_applied(pool):
    """A mutate that triggers a SQL error, swallows it, and returns 1 poisons the transaction. The
    health probe must catch it so apply_once raises instead of returning APPLIED over a rolled-back
    tx (spine review #3). Empty outbox so the probe is the only thing that can catch it."""
    ap = spine_pg.PgAtomicApply(pool)
    key = IdempotencyKey("m6", "goals", 1)

    async def poison(conn):
        try:
            await conn.execute("INSERT INTO spine_test_target (id, revision, val) VALUES ('t1', 1, 0)")  # PK dup → error
        except Exception:
            pass
        return 1

    with pytest.raises(Exception):     # InFailedSqlTransactionError from the SELECT 1 probe
        await ap.apply_once(ApplyPlan(receipt=_receipt(key)), poison)
    assert await spine_pg.PgReceiptLedger(pool).lookup(key) is None
    assert (await _target(pool))["revision"] == 1


async def test_apply_once_bad_count_rejected(pool):
    ap = spine_pg.PgAtomicApply(pool)
    for bad in (True, 0.5, -1, None):
        async def m(conn, _b=bad):
            return _b
        with pytest.raises((TypeError, ValueError)):
            await ap.apply_once(ApplyPlan(receipt=_receipt(IdempotencyKey(f"bad{bad}", "g", 1))), m)


# ── validation: naive datetime + non-APPLIED plan ─────────────────────────────

async def test_rejects_naive_datetime(pool):
    naive = datetime(2026, 10, 1, 12, 0, 0)
    with pytest.raises(ValueError):
        await spine_pg.PgReceiptLedger(pool).record_first(_receipt(IdempotencyKey("n1", "c", 1), at=naive))
    with pytest.raises(ValueError):
        await spine_pg.PgAtomicApply(pool).apply_once(
            ApplyPlan(receipt=_receipt(IdempotencyKey("n2", "c", 1), at=naive)))


async def test_apply_once_rejects_non_applied_plan(pool):
    ap = spine_pg.PgAtomicApply(pool)
    for disp in (Disposition.DUPLICATE, Disposition.STALE, Disposition.REJECTED):
        with pytest.raises(ValueError):
            await ap.apply_once(ApplyPlan(receipt=_receipt(IdempotencyKey("x", "g", 1), disp=disp)))


# ── concurrency: mutate runs exactly once ──────────────────────────────────────

async def test_concurrent_apply_once_mutates_exactly_once(pool):
    ap = spine_pg.PgAtomicApply(pool)
    key = IdempotencyKey("hot", "goals", 1, "goal:t1")
    plan = ApplyPlan(receipt=_receipt(key), outbox=(OutboxRecord("hot", "goal.closed", "a"),))
    out = await asyncio.gather(*(ap.apply_once(plan, _guarded_update) for _ in range(24)))
    assert out.count(Disposition.APPLIED) == 1
    assert out.count(Disposition.DUPLICATE) == 23
    assert (await _target(pool))["val"] == 1          # mutation ran exactly once
    assert await _outbox_count(pool, "hot") == 1


async def test_apply_once_single_connection_pool_no_deadlock(pool):
    # a correct mutate uses the handed conn; apply_once must work holding exactly one connection
    p1 = await asyncpg.create_pool(_DSN, min_size=1, max_size=1)
    try:
        ap = spine_pg.PgAtomicApply(p1)
        key = IdempotencyKey("sc1", "goals", 1, "goal:t1")
        disp = await asyncio.wait_for(ap.apply_once(ApplyPlan(receipt=_receipt(key)), _guarded_update),
                                      timeout=10)
        assert disp is Disposition.APPLIED
    finally:
        await p1.close()
