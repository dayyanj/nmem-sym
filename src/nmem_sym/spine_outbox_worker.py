"""The spine's outbox DELIVERY worker — the retrying reader that drains ``spine_outbox``.

``spine_pg`` / ``constraint_lease`` STAGE ``spine_outbox`` rows atomically with their effect (so a
committed effect always has its notification staged and a rolled-back one never does), but nothing
delivered them — leaving the reversal cascade (``constraint.cleared`` → invalidate Bucket-1 cache +
queue Bucket-5 reassessment) and every other cross-consumer notification inert. This module is the
generic delivery loop.

A HANDLER is ``async def handler(conn, record: dict) -> None`` (``record`` = event_id/topic/
owner_scope/payload_digest). It runs on the SAME connection+transaction as the delivered-mark:
  * a handler whose effect is DB work on ``conn`` is EXACTLY-ONCE (effect + mark commit together, or
    both roll back on error — no half-delivery);
  * a handler with effects OUTSIDE this transaction (HTTP, another pool) is AT-LEAST-ONCE and MUST
    dedup downstream (its own spine receipt keyed by ``event_id``).

One row per transaction, claimed ``FOR UPDATE SKIP LOCKED`` so concurrent workers never collide. A
handler that raises → the transaction rolls back (no half-effect) and the row backs off exponentially;
at ``max_attempts`` it is DEAD-LETTERED (kept for inspection, never redelivered, never silently
dropped). An unknown topic is DEFERRED (a handler may register later), never dead. asyncpg; ``now``
injected (tz-aware) for deterministic tests. Additive: dormant until a host schedules it + registers
handlers. Schema: migration 071 (mirrored in ``spine_pg.SPINE_OUTBOX_SCHEMA``).
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any, Awaitable, Callable

log = logging.getLogger(__name__)

Handler = Callable[[Any, dict], Awaitable[None]]

_OUTBOX_DELIVERY_COLUMNS = (
    "ALTER TABLE spine_outbox ADD COLUMN IF NOT EXISTS attempts        INT         NOT NULL DEFAULT 0;",
    "ALTER TABLE spine_outbox ADD COLUMN IF NOT EXISTS next_attempt_at TIMESTAMPTZ;",
    "ALTER TABLE spine_outbox ADD COLUMN IF NOT EXISTS dead            BOOLEAN     NOT NULL DEFAULT false;",
    "ALTER TABLE spine_outbox ADD COLUMN IF NOT EXISTS last_error      TEXT;",
    "CREATE INDEX IF NOT EXISTS spine_outbox_due "
    "ON spine_outbox (id) WHERE delivered_at IS NULL AND dead = false;",
)


async def ensure_schema(pool) -> None:
    """Create the outbox table + delivery columns if absent (idempotent). Safe on an existing
    spine_outbox (ADD COLUMN IF NOT EXISTS). The lazy path for a DB opened without the migration
    runner; mirrors migration 071 / spine_pg.SPINE_OUTBOX_SCHEMA."""
    from .spine_pg import ensure_schema as ensure_spine
    await ensure_spine(pool)                       # creates spine_outbox itself (fresh DB)
    async with pool.acquire() as conn:
        for stmt in _OUTBOX_DELIVERY_COLUMNS:      # add delivery columns to a pre-071 table
            await conn.execute(stmt)


def _safe_err(e: Exception) -> str:
    """A diagnostic string safe to bind to a Postgres TEXT column. A handler exception can carry a
    NUL byte or invalid unicode (TEXT rejects NUL) — if that reached the retry UPDATE it would fail,
    so the row could NEVER advance its retry clock or dead-letter (a persistent cross-sweep wedge).
    Strip NUL + replace unencodable code points; never raise."""
    try:
        s = str(e)
    except Exception:  # noqa: BLE001 — a pathological __str__ must not break bookkeeping
        s = repr(type(e))
    return s.encode("utf-8", "replace").decode("utf-8", "replace").replace("\x00", "")[:500]


_CLAIM_SQL = """
SELECT id, event_id, topic, owner_scope, payload_digest, attempts
FROM spine_outbox
WHERE delivered_at IS NULL AND dead = false
  AND (next_attempt_at IS NULL OR next_attempt_at <= $1)
ORDER BY id
FOR UPDATE SKIP LOCKED
LIMIT 1
"""


async def deliver_pending(
    pool,
    handlers: dict[str, Handler],
    *,
    now: datetime,
    limit: int = 100,
    max_attempts: int = 8,
    base_seconds: int = 60,
    cap_seconds: int = 3600,
    unknown_defer_seconds: int = 3600,
) -> dict[str, int]:
    """Deliver up to ``limit`` due outbox rows, one per transaction. Returns a stats dict
    (delivered / failed / dead / skipped_unknown). Never raises — a delivery error backs the row off;
    an infra error ends the sweep (retried next call)."""
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    # clamp timings POSITIVE: a 0/negative defer or base leaves a row due at the same `now`, so it
    # would be re-claimed every iteration and starve the rest of the sweep.
    max_attempts = max(1, int(max_attempts))
    base_seconds = max(1, int(base_seconds))
    cap_seconds = max(1, int(cap_seconds))
    unknown_defer_seconds = max(1, int(unknown_defer_seconds))
    stats = {"delivered": 0, "failed": 0, "dead": 0, "skipped_unknown": 0}
    for _ in range(max(0, int(limit))):
        if not await _deliver_one(pool, handlers, now, max_attempts, base_seconds, cap_seconds,
                                  unknown_defer_seconds, stats):
            break
    return stats


# the retry/dead-letter record is a GUARDED, SELF-INCREMENTING update: it never writes a stale
# snapshot (so a concurrent worker that already delivered or dead-lettered the row is not clobbered —
# the WHERE excludes those), derives the new attempt count + exponential backoff from the row's OWN
# current counter in SQL, and dead-letters at max_attempts. RETURNING dead → whether it went dead.
_RECORD_FAILURE_SQL = """
UPDATE spine_outbox
   SET attempts        = attempts + 1,
       dead            = (attempts + 1 >= $2),
       next_attempt_at = $3::timestamptz + make_interval(secs =>
           LEAST($4::bigint, ($5::bigint * (2 ^ LEAST(attempts, 30))::bigint))),
       last_error      = $6
 WHERE id = $1 AND delivered_at IS NULL AND dead = false
 RETURNING dead
"""


async def _deliver_one(pool, handlers, now, max_attempts, base_seconds, cap_seconds,
                       unknown_defer_seconds, stats) -> bool:
    """Claim+deliver ONE due row, one transaction. Returns True if a row was claimed (keep sweeping),
    False if nothing is due or a NON-delivery (claim/defer/infra) error occurred (end the sweep;
    retried next call). Only a genuine HANDLER failure advances the retry/dead-letter clock."""
    row_id: int | None = None
    handler_attempted = False
    try:
        async with pool.acquire() as conn:
            async with conn.transaction():
                row = await conn.fetchrow(_CLAIM_SQL, now)
                if row is None:
                    return False
                row_id = row["id"]
                handler = handlers.get(row["topic"])
                if handler is None:
                    # defer (not dead) — a handler may register later; don't hot-loop on it.
                    await conn.execute(
                        "UPDATE spine_outbox SET next_attempt_at = $2 WHERE id = $1",
                        row_id, now + timedelta(seconds=unknown_defer_seconds))
                    outcome = "skipped_unknown"
                else:
                    record = {"event_id": row["event_id"], "topic": row["topic"],
                              "owner_scope": row["owner_scope"], "payload_digest": row["payload_digest"]}
                    handler_attempted = True
                    # same conn → the handler's DB effect commits atomically with the delivered-mark
                    await handler(conn, record)
                    await conn.execute(
                        "UPDATE spine_outbox SET delivered_at = $2, last_error = NULL WHERE id = $1",
                        row_id, now)
                    outcome = "delivered"
        stats[outcome] += 1                       # only after the transaction COMMITTED (not before)
        return True
    except Exception as e:  # noqa: BLE001 — a handler/mark failure must not break the sweep
        if not handler_attempted:
            # claim / unknown-defer / infra error — NOT a handler failure. Never dead-letter it; end
            # the sweep (retried next scheduled call). The row keeps its prior state.
            log.warning("outbox worker: non-delivery error (ending sweep; row=%s): %s", row_id, e)
            return False
        # the delivery transaction (handler effect + mark, or its commit) rolled back → no half-effect.
        try:
            async with pool.acquire() as conn:
                newdead = await conn.fetchval(_RECORD_FAILURE_SQL, row_id, max_attempts, now,
                                              cap_seconds, base_seconds, _safe_err(e))
            if newdead is None:
                pass                               # concurrently delivered / dead — nothing to record
            elif newdead:
                stats["dead"] += 1
                log.warning("outbox worker: row %s DEAD-LETTERED: %s", row_id, e)
            else:
                stats["failed"] += 1
            return True
        except Exception as e2:  # noqa: BLE001 — the retry clock didn't advance; END the sweep so the
            # unchanged lowest-id row is NOT re-claimed immediately (a within-sweep hot loop). Retried
            # next scheduled call.
            log.warning("outbox worker: failed to record attempt for row %s (ending sweep): %s",
                        row_id, e2)
            return False


async def pending_count(pool, *, now: datetime, include_dead: bool = False) -> int:
    """Due (deliverable) outbox rows — observability / a scheduler's has-work check."""
    clause = "delivered_at IS NULL AND (next_attempt_at IS NULL OR next_attempt_at <= $1)"
    if not include_dead:
        clause += " AND dead = false"
    async with pool.acquire() as conn:
        return int(await conn.fetchval(f"SELECT count(*) FROM spine_outbox WHERE {clause}", now) or 0)


async def dead_letters(pool, *, limit: int = 100) -> list[dict]:
    """Dead-lettered rows (exhausted retries) for inspection — never auto-dropped."""
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT id, event_id, topic, owner_scope, attempts, last_error, created_at "
            "FROM spine_outbox WHERE dead = true ORDER BY id LIMIT $1", int(limit))
    return [dict(r) for r in rows]
