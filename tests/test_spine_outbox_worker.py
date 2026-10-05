"""Real-DB tests for the spine outbox delivery worker (nmem_sym/spine_outbox_worker.py).

Proves: a staged row is delivered exactly once; a same-conn handler effect commits atomically with
the delivered-mark (and rolls back together on a handler error — no half-delivery); a failing handler
backs off exponentially and is DEAD-LETTERED at max_attempts (kept, never dropped, never redelivered
blindly); a not-yet-due row is left; an unknown topic is deferred (not dead); and a locked row is
skipped (SKIP LOCKED concurrency). Skips unless NMEM_SYM_TEST_DSN + nmem core."""
import os
from datetime import datetime, timedelta, timezone

import pytest
import pytest_asyncio

asyncpg = pytest.importorskip("asyncpg")
pytest.importorskip("nmem_sym.spine_outbox_worker")

from nmem_sym import spine_outbox_worker as w  # noqa: E402

_DSN = os.environ.get("NMEM_SYM_TEST_DSN")
pytestmark = [
    pytest.mark.skipif(not _DSN, reason="set NMEM_SYM_TEST_DSN to a throwaway Postgres"),
    pytest.mark.asyncio,
]

_T0 = datetime(2026, 10, 2, 12, 0, 0, tzinfo=timezone.utc)
_SIDE = "CREATE TABLE IF NOT EXISTS obx_side (event_id TEXT PRIMARY KEY)"


@pytest_asyncio.fixture
async def pool():
    p = await asyncpg.create_pool(_DSN, min_size=2, max_size=6)
    async with p.acquire() as c:
        await c.execute("DROP TABLE IF EXISTS spine_outbox; DROP TABLE IF EXISTS obx_side")
    await w.ensure_schema(p)
    async with p.acquire() as c:
        await c.execute(_SIDE)
    try:
        yield p
    finally:
        async with p.acquire() as c:
            await c.execute("DROP TABLE IF EXISTS spine_outbox; DROP TABLE IF EXISTS obx_side")
        await p.close()


async def _stage(pool, *, event_id, topic="t.default", owner="agent:m", digest=None):
    async with pool.acquire() as c:
        await c.execute(
            "INSERT INTO spine_outbox (event_id, topic, owner_scope, payload_digest, created_at) "
            "VALUES ($1,$2,$3,$4,$5)", event_id, topic, owner, digest, _T0)


async def _row(pool, event_id):
    async with pool.acquire() as c:
        return await c.fetchrow(
            "SELECT delivered_at, attempts, dead, next_attempt_at, last_error "
            "FROM spine_outbox WHERE event_id=$1", event_id)


def _recording_handler(seen):
    async def h(conn, record):
        seen.append(record)
    return h


def _side_effect_handler(fail=False):
    async def h(conn, record):
        await conn.execute("INSERT INTO obx_side (event_id) VALUES ($1)", record["event_id"])
        if fail:
            raise RuntimeError("handler boom")
    return h


async def _side_has(pool, event_id):
    async with pool.acquire() as c:
        return await c.fetchval("SELECT count(*) FROM obx_side WHERE event_id=$1", event_id) == 1


# ── happy path ────────────────────────────────────────────────────────────────────────────────────

async def test_delivers_once_and_marks_delivered(pool):
    seen = []
    await _stage(pool, event_id="e1", topic="t.a")
    stats = await w.deliver_pending(pool, {"t.a": _recording_handler(seen)}, now=_T0)
    assert stats["delivered"] == 1 and len(seen) == 1 and seen[0]["event_id"] == "e1"
    assert (await _row(pool, "e1"))["delivered_at"] is not None
    # a second sweep delivers nothing (already delivered)
    stats2 = await w.deliver_pending(pool, {"t.a": _recording_handler(seen)}, now=_T0 + timedelta(minutes=1))
    assert stats2["delivered"] == 0 and len(seen) == 1


async def test_same_conn_effect_is_atomic_with_the_mark(pool):
    await _stage(pool, event_id="e2", topic="t.fx")
    await w.deliver_pending(pool, {"t.fx": _side_effect_handler()}, now=_T0)
    assert await _side_has(pool, "e2")                       # effect landed
    assert (await _row(pool, "e2"))["delivered_at"] is not None


# ── failure → backoff → dead-letter ─────────────────────────────────────────────────────────────────

async def test_handler_error_rolls_back_effect_and_backs_off(pool):
    await _stage(pool, event_id="e3", topic="t.fx")
    stats = await w.deliver_pending(pool, {"t.fx": _side_effect_handler(fail=True)}, now=_T0)
    assert stats["failed"] == 1 and stats["delivered"] == 0
    assert not await _side_has(pool, "e3")                   # effect rolled back with the mark
    r = await _row(pool, "e3")
    assert r["delivered_at"] is None and r["attempts"] == 1 and not r["dead"]
    assert r["next_attempt_at"] == _T0 + timedelta(seconds=60) and "boom" in (r["last_error"] or "")


async def test_not_due_row_is_left_alone(pool):
    await _stage(pool, event_id="e3", topic="t.fx")
    await w.deliver_pending(pool, {"t.fx": _side_effect_handler(fail=True)}, now=_T0)   # → next at +60s
    # a sweep BEFORE next_attempt_at claims nothing
    stats = await w.deliver_pending(pool, {"t.fx": _recording_handler([])}, now=_T0 + timedelta(seconds=30))
    assert stats == {"delivered": 0, "failed": 0, "dead": 0, "skipped_unknown": 0}


async def test_dead_letters_after_max_attempts(pool):
    await _stage(pool, event_id="e4", topic="t.fx")
    h = {"t.fx": _side_effect_handler(fail=True)}
    await w.deliver_pending(pool, h, now=_T0, max_attempts=2, base_seconds=1)                 # attempt 1
    r1 = await _row(pool, "e4"); assert r1["attempts"] == 1 and not r1["dead"]
    await w.deliver_pending(pool, h, now=_T0 + timedelta(seconds=5), max_attempts=2, base_seconds=1)  # attempt 2 → dead
    r2 = await _row(pool, "e4")
    assert r2["attempts"] == 2 and r2["dead"] is True and r2["delivered_at"] is None
    dls = await w.dead_letters(pool)
    assert len(dls) == 1 and dls[0]["event_id"] == "e4"
    # a dead row is never claimed again
    assert (await w.deliver_pending(pool, h, now=_T0 + timedelta(hours=2)))["delivered"] == 0


async def test_nul_byte_in_handler_error_does_not_wedge_the_row(pool):
    # a NUL (or invalid unicode) in the exception text must be sanitized — else the retry UPDATE itself
    # fails and the row can NEVER advance its retry clock (a persistent cross-sweep wedge).
    await _stage(pool, event_id="e6", topic="t.fx")

    async def nul_handler(conn, record):
        raise RuntimeError("bad\x00input\udcff")

    stats = await w.deliver_pending(pool, {"t.fx": nul_handler}, now=_T0)
    assert stats["failed"] == 1                              # recorded, not wedged
    r = await _row(pool, "e6")
    assert r["attempts"] == 1 and "\x00" not in (r["last_error"] or "")


# ── unknown topic deferred, never dead ───────────────────────────────────────────────────────────────

async def test_unknown_topic_is_deferred_not_dead(pool):
    await _stage(pool, event_id="e5", topic="t.nohandler")
    stats = await w.deliver_pending(pool, {}, now=_T0, unknown_defer_seconds=1800)
    assert stats["skipped_unknown"] == 1
    r = await _row(pool, "e5")
    assert r["delivered_at"] is None and not r["dead"]
    assert r["next_attempt_at"] == _T0 + timedelta(seconds=1800)
    # once a handler registers AND it's due, it delivers
    seen = []
    stats2 = await w.deliver_pending(pool, {"t.nohandler": _recording_handler(seen)},
                                     now=_T0 + timedelta(seconds=1801))
    assert stats2["delivered"] == 1 and len(seen) == 1


# ── P1 guard: a stale retry-record never clobbers a delivered/dead row ───────────────────────────────

async def test_failure_record_is_a_noop_on_delivered_or_dead_rows(pool):
    # the guarded _RECORD_FAILURE_SQL must touch ONLY still-undelivered, non-dead rows — so a worker
    # that stalled on an old snapshot cannot resurrect a dead-letter or un-deliver a delivered row.
    await _stage(pool, event_id="done", topic="t.a")
    await w.deliver_pending(pool, {"t.a": _recording_handler([])}, now=_T0)      # → delivered
    async with pool.acquire() as c:
        await c.execute("UPDATE spine_outbox SET dead=true WHERE event_id='done'")  # also mark dead
        rv = await c.fetchval(w._RECORD_FAILURE_SQL, 1, 8, _T0, 3600, 60, "stale")
    assert rv is None                                                            # guarded out → no write
    r = await _row(pool, "done")
    assert r["delivered_at"] is not None and r["attempts"] == 0 and r["last_error"] is None


# ── concurrency: a locked row is skipped, the other delivers ───────────────────────────────────────

async def test_locked_row_is_skipped(pool):
    await _stage(pool, event_id="lockme", topic="t.a")
    await _stage(pool, event_id="other", topic="t.a")
    seen = []
    async with pool.acquire() as locker:
        tx = locker.transaction()
        await tx.start()
        # hold a row lock on the lower id so deliver_pending must SKIP LOCKED past it
        locked_id = await locker.fetchval("SELECT id FROM spine_outbox WHERE event_id='lockme' FOR UPDATE")
        assert locked_id is not None
        stats = await w.deliver_pending(pool, {"t.a": _recording_handler(seen)}, now=_T0, limit=10)
        await tx.rollback()
    assert [r["event_id"] for r in seen] == ["other"]        # skipped the locked one
    assert stats["delivered"] == 1
    assert (await _row(pool, "lockme"))["delivered_at"] is None
    assert (await _row(pool, "other"))["delivered_at"] is not None
