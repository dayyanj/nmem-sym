"""Postgres-backed durable implementations of the remediation spine's at-most-once contracts
(``nmem.spine.ReceiptLedger`` / ``nmem.spine.AtomicApply``). This is the ONE piece of shared
durable machinery every root-cause bucket reuses — a crash-safe idempotency ledger and the
single-transaction "receipt + guarded mutation + outbox" commit.

Lives in nmem-sym because the dominant consumers (outcomes, goals, hypotheses) are in sym's
asyncpg-backed ``symbol_*`` tables, and sym already depends on core (so it may implement core's
protocols). Uses asyncpg directly (positional ``$N``); ``created_at`` comes from the caller's
``Receipt.at`` (must be tz-aware) so tests are deterministic. Schema mirrors migration
``068_spine_receipts.sql`` and is also in ``schema.sql``; :func:`ensure_schema` creates it lazily.

The at-most-once guarantee is the database's: :meth:`PgReceiptLedger.record_first` is an
``INSERT … ON CONFLICT DO NOTHING RETURNING`` (a concurrent second writer for the same key gets
DUPLICATE), and :meth:`PgAtomicApply.apply_once` runs the receipt insert, the consumer's guarded
mutation, and the outbox insert in ONE transaction — a STALE (0-row) mutation rolls the receipt
back too (clean retry), and a crash before commit leaves nothing.

TWO USAGE RULES the contract depends on (see review dispositions in docs/spine-build-status.md):
  * **`record_first` is receipt accounting only.** It commits on its own connection, so it must
    NOT be used to "reserve" a key *before* a separate external effect — a crash between the two
    would leave a receipt suppressing an unapplied effect. To gate an effect, use
    :meth:`PgAtomicApply.apply_once`, which commits the receipt and the effect together.
  * **`mutate` must use the connection it is handed**, run exactly the guarded conditional write,
    return its own affected-row count, and NOT acquire another connection, open/commit an outer
    transaction, or swallow SQL errors. Acquiring a second pool connection can deadlock a small
    pool; swallowing a SQL error poisons the transaction. ``apply_once`` probes transaction health
    before commit to catch the latter, but the rule stands.

OUTBOX SCOPE: ``spine_outbox`` is durably *staged* in the effect's transaction; a delivery worker
(retrying reader with downstream dedup) is a SEPARATE follow-up increment. Until it exists, the
guarantee is "staged atomically with the effect", not "delivered".
"""
from __future__ import annotations

import json
from typing import Any

from nmem.spine import (
    Application,
    ApplicationEffect,
    ApplyPlan,
    Disposition,
    GuardedMutate,
    IdempotencyKey,
    OutboxRecord,
    Receipt,
)

SPINE_RECEIPTS_SCHEMA = """
CREATE TABLE IF NOT EXISTS spine_receipts (
    event_id       TEXT        NOT NULL,
    consumer       TEXT        NOT NULL,
    policy_version INTEGER     NOT NULL,
    binding        TEXT        NOT NULL DEFAULT '',
    disposition    TEXT        NOT NULL,
    applications   JSONB       NOT NULL DEFAULT '[]'::jsonb,
    result         JSONB,
    detail         TEXT,
    created_at     TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (event_id, consumer, policy_version, binding)
);
"""

SPINE_OUTBOX_SCHEMA = """
CREATE TABLE IF NOT EXISTS spine_outbox (
    id             BIGSERIAL PRIMARY KEY,
    event_id       TEXT        NOT NULL,
    topic          TEXT        NOT NULL,
    owner_scope    TEXT        NOT NULL,
    payload_digest TEXT,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    delivered_at   TIMESTAMPTZ,
    -- delivery bookkeeping for the outbox worker (mig 071; mirrored here for fresh DBs):
    attempts        INT         NOT NULL DEFAULT 0,
    next_attempt_at TIMESTAMPTZ,
    dead            BOOLEAN     NOT NULL DEFAULT false,
    last_error      TEXT
);
CREATE INDEX IF NOT EXISTS spine_outbox_undelivered
    ON spine_outbox (id) WHERE delivered_at IS NULL;
CREATE INDEX IF NOT EXISTS spine_outbox_due
    ON spine_outbox (id) WHERE delivered_at IS NULL AND dead = false;
"""


async def ensure_schema(pool) -> None:
    """Create the spine tables if absent (the lazy path for a DB opened without the migration
    runner). Idempotent."""
    async with pool.acquire() as conn:
        await conn.execute(SPINE_RECEIPTS_SCHEMA)
        await conn.execute(SPINE_OUTBOX_SCHEMA)


def _dump(obj: Any) -> str:
    return json.dumps(obj)


def _dump_applications(apps: tuple[Application, ...]) -> str:
    return json.dumps([{"evidence_ref": a.evidence_ref, "effect": a.effect.value,
                        "detail": a.detail} for a in apps])


def _load_applications(text: str | None) -> tuple[Application, ...]:
    data = json.loads(text or "[]")
    return tuple(Application(evidence_ref=d["evidence_ref"],
                             effect=ApplicationEffect(d["effect"]),
                             detail=d.get("detail")) for d in data)


def _require_aware(receipt: Receipt) -> None:
    if receipt.at.tzinfo is None:
        raise ValueError("receipt.at must be timezone-aware (naive datetimes persist in the "
                         "writer's local tz and diverge across hosts)")


async def _insert_receipt(conn, receipt: Receipt) -> bool:
    """Insert the receipt iff its key is absent. Returns True if inserted, False on conflict —
    kept SEPARATE from the stored disposition so a caller's disposition can never be mistaken for
    'already present' (spine review #2). Reads/writes JSONB via explicit ``::text`` so a registered
    jsonb codec can't double-encode (review #7)."""
    k = receipt.key
    inserted = await conn.fetchval(
        """
        INSERT INTO spine_receipts
            (event_id, consumer, policy_version, binding, disposition, applications, result,
             detail, created_at)
        VALUES ($1, $2, $3, $4, $5, $6::jsonb, $7::jsonb, $8, $9)
        ON CONFLICT (event_id, consumer, policy_version, binding) DO NOTHING
        RETURNING 1
        """,
        k.event_id, k.consumer, k.policy_version, k.binding, receipt.disposition.value,
        _dump_applications(receipt.applications),
        _dump(receipt.result) if receipt.result is not None else None,
        receipt.detail, receipt.at,
    )
    return inserted is not None


class PgReceiptLedger:
    """Durable :class:`nmem.spine.ReceiptLedger`. **Accounting only** — records a terminal receipt;
    see the module note on why this must not precede a separate external effect."""

    def __init__(self, pool) -> None:
        self._pool = pool

    async def record_first(self, receipt: Receipt) -> Disposition:
        _require_aware(receipt)
        async with self._pool.acquire() as conn:
            inserted = await _insert_receipt(conn, receipt)
        return receipt.disposition if inserted else Disposition.DUPLICATE

    async def lookup(self, key: IdempotencyKey) -> Receipt | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT disposition, applications::text AS applications, result::text AS result,
                       detail, created_at
                  FROM spine_receipts
                 WHERE event_id = $1 AND consumer = $2 AND policy_version = $3 AND binding = $4
                """,
                key.event_id, key.consumer, key.policy_version, key.binding,
            )
        if row is None:
            return None
        return Receipt(
            key=key,
            disposition=Disposition(row["disposition"]),
            at=row["created_at"],
            applications=_load_applications(row["applications"]),
            result=json.loads(row["result"]) if row["result"] is not None else None,
            detail=row["detail"],
        )


class _Stale(Exception):
    """Internal: a 0-row guarded mutation → roll back the whole transaction (incl. the receipt) so
    :meth:`PgAtomicApply.apply_once` returns STALE and a fresher retry is clean."""


def _validate_count(n: Any) -> int:
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError(f"mutate must return an int affected-row count, got {type(n).__name__}={n!r}")
    if n < 0:
        raise ValueError(f"mutate returned a negative row count: {n}")
    return n


class PgAtomicApply:
    """Durable :class:`nmem.spine.AtomicApply` — the single-transaction reserve + guarded-write +
    outbox commit that gives the buckets their crash-safe, at-most-once, no-lost-update guarantee."""

    def __init__(self, pool) -> None:
        self._pool = pool

    async def apply_once(self, plan: ApplyPlan, mutate: GuardedMutate | None = None) -> Disposition:
        receipt = plan.receipt
        if receipt.disposition is not Disposition.APPLIED:
            raise ValueError("apply_once requires an APPLIED-intent receipt; STALE/REJECTED/DUPLICATE "
                             "are outcomes it returns, not plans it accepts")
        _require_aware(receipt)
        async with self._pool.acquire() as conn:
            try:
                async with conn.transaction():
                    if not await _insert_receipt(conn, receipt):
                        return Disposition.DUPLICATE          # already applied — no effect, no outbox
                    if mutate is not None:
                        n = _validate_count(await mutate(conn))  # the consumer's guarded conditional write
                        if n == 0:
                            raise _Stale()                    # roll back the receipt too → clean retry
                        if n > 1:
                            raise RuntimeError(f"guarded mutation hit {n} rows; identity is not unique")
                    for ob in plan.outbox:
                        await self._insert_outbox(conn, ob)
                    # Probe transaction health before commit: if `mutate` ran a statement that
                    # errored and swallowed it, the tx is poisoned and this raises
                    # (InFailedSqlTransaction) — so we never return APPLIED over a rolled-back tx
                    # (spine review #3). With a non-empty outbox the INSERT above already probes.
                    await conn.execute("SELECT 1")
                    return Disposition.APPLIED
            except _Stale:
                return Disposition.STALE

    @staticmethod
    async def _insert_outbox(conn, ob: OutboxRecord) -> None:
        await conn.execute(
            """
            INSERT INTO spine_outbox (event_id, topic, owner_scope, payload_digest)
            VALUES ($1, $2, $3, $4)
            """,
            ob.event_id, ob.topic, ob.owner_scope, ob.payload_digest,
        )
