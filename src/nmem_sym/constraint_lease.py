"""Bucket 2 — the ConstraintLease store: the reversible, expiring, SCOPED replacement for the
`auth:<tool>` durable suppression that caused T132.

A lease is minted ONLY from a trusted, scoped denial (the host boundary passes the denial fields it
extracted from a ``CONSTRAINT_BLOCKED`` OutcomeEvidence — this module never sees result text and does
not import nmem_act). Minting is IDEMPOTENT by the source outcome event via the spine's
``AtomicApply``, and FENCED BY EVIDENCE ORDERING: a refresh/reactivation applies only when the
incoming denial is strictly newer than both the stored denial and any clear (so a delayed stale
denial cannot shrink a current wall or erase a newer clear). Reversibility is by design — reads honor
``state='active' AND expires_at > now``; :func:`clear_lease` lapses a lease on a newer authoritative
permission/success (fenced the same way). Expiry authorizes a RECHECK, never permission, and the TTL
is policy-bounded so a single mistaken denial can never suppress "forever" (the T132 failure mode).

asyncpg, positional ``$N``; ``now`` injected for tests. Schema mirrors migration 069.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timedelta

from nmem.spine import ApplyPlan, Disposition, IdempotencyKey, OutboxRecord, Receipt
from nmem_sym.spine_pg import PgAtomicApply
from nmem_sym.spine_pg import ensure_schema as _ensure_spine_schema

CONSTRAINT_LEASES_SCHEMA = """
CREATE TABLE IF NOT EXISTS constraint_leases (
    constraint_id   TEXT        PRIMARY KEY,
    owner_agent     TEXT        NOT NULL,
    kind            TEXT        NOT NULL,
    issuer          TEXT        NOT NULL,
    operation       TEXT        NOT NULL,
    resource_scope  TEXT        NOT NULL,
    reason_code     TEXT,
    source_event_id TEXT        NOT NULL,
    observed_at     TIMESTAMPTZ NOT NULL,
    expires_at      TIMESTAMPTZ NOT NULL,
    recheck_after   TIMESTAMPTZ,
    state           TEXT        NOT NULL DEFAULT 'active',
    cleared_at      TIMESTAMPTZ,
    cleared_reason  TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_constraint_leases_active
    ON constraint_leases (owner_agent, expires_at) WHERE state = 'active';
CREATE INDEX IF NOT EXISTS idx_constraint_leases_scope
    ON constraint_leases (owner_agent, operation, resource_scope) WHERE state = 'active';
"""

_CONSUMER = "constraint_lease"
MAX_TTL_SECONDS = 24 * 3600
"""Policy ceiling on a lease's life. A denial refreshes the lease while it keeps being hit, but a
ONE-TIME mistaken/confabulated denial can suppress for at most this long before it lapses on its own
— the bound that stops a wall hardening into the graph forever (T132)."""


def _require_owner(owner: str | None) -> str:
    """A lease MUST be owner-scoped. There is no shared/anonymous fallback: collapsing missing owners
    to one sentinel would let one agent's wall suppress another on a shared DB (the concern/drive
    cross-owner bug class). The host always knows its agent id — pass it."""
    o = (owner or "").strip()
    if not o:
        raise ValueError("constraint lease requires a non-empty owner (no shared/anonymous namespace)")
    return o


def constraint_id(owner: str, kind: str, operation: str, resource_scope: str) -> str:
    """Deterministic, collision-safe id (JSON-encoded tuple — a separator-injection-proof encoding,
    unlike a delimiter join) so repeated denials for the SAME (owner, kind, operation, scope) refer to
    ONE lease."""
    raw = json.dumps([_require_owner(owner), kind, operation, resource_scope], separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


@dataclass(frozen=True, slots=True)
class ConstraintLease:
    constraint_id: str
    owner_agent: str
    kind: str
    issuer: str
    operation: str
    resource_scope: str
    reason_code: str | None
    source_event_id: str
    observed_at: datetime
    expires_at: datetime
    recheck_after: datetime | None
    state: str
    cleared_at: datetime | None
    cleared_reason: str | None

    def active_at(self, now: datetime) -> bool:
        return self.state == "active" and now < self.expires_at

    def applies_to(self, operation: str, resource_scope: str) -> bool:
        """Blocks exactly its (operation, resource_scope) — a denial on repo:X never walls repo:Y."""
        return self.operation == operation and self.resource_scope == resource_scope


def _row_to_lease(row) -> ConstraintLease:
    return ConstraintLease(
        constraint_id=row["constraint_id"], owner_agent=row["owner_agent"], kind=row["kind"],
        issuer=row["issuer"], operation=row["operation"], resource_scope=row["resource_scope"],
        reason_code=row["reason_code"], source_event_id=row["source_event_id"],
        observed_at=row["observed_at"], expires_at=row["expires_at"], recheck_after=row["recheck_after"],
        state=row["state"], cleared_at=row["cleared_at"], cleared_reason=row["cleared_reason"])


async def ensure_schema(pool) -> None:
    """Create the spine + constraint_leases tables if absent (idempotent). The lazy path for a DB
    opened without the migration runner (mirrors outcome_store/spine_pg)."""
    await _ensure_spine_schema(pool)
    async with pool.acquire() as conn:
        await conn.execute(CONSTRAINT_LEASES_SCHEMA)


async def get_lease(pool, cid: str) -> ConstraintLease | None:
    async with pool.acquire() as conn:
        row = await conn.fetchrow("SELECT * FROM constraint_leases WHERE constraint_id = $1", cid)
    return _row_to_lease(row) if row else None


async def mint_lease(pool, *, owner: str | None, kind: str, issuer: str, operation: str,
                     resource_scope: str, source_event_id: str, now: datetime, ttl_seconds: int,
                     recheck_seconds: int | None = None, reason_code: str | None = None) -> ConstraintLease:
    """Mint (or refresh) a reversible, scoped lease from a trusted denial. Idempotent by
    ``source_event_id`` (spine AtomicApply) AND fenced by evidence time: the ON CONFLICT refresh only
    applies when this denial is strictly newer than the stored denial and any clear, so a delayed
    stale denial cannot shrink a live wall or undo a newer clear."""
    owner = _require_owner(owner)
    for name, val in (("kind", kind), ("issuer", issuer), ("operation", operation),
                      ("resource_scope", resource_scope), ("source_event_id", source_event_id)):
        if not (val and str(val).strip()):
            raise ValueError(f"mint_lease: {name} must be non-empty (an unscoped lease is not trusted)")
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    ttl = int(ttl_seconds)
    if not (0 < ttl <= MAX_TTL_SECONDS):
        raise ValueError(f"ttl_seconds must be in (0, {MAX_TTL_SECONDS}] — a bounded wall, not forever")
    cid = constraint_id(owner, kind, operation, resource_scope)
    expires = now + timedelta(seconds=ttl)
    recheck = now + timedelta(seconds=int(recheck_seconds)) if recheck_seconds else None

    async def mutate(conn) -> int:
        tag = await conn.execute(
            """
            INSERT INTO constraint_leases
                (constraint_id, owner_agent, kind, issuer, operation, resource_scope, reason_code,
                 source_event_id, observed_at, expires_at, recheck_after, state, updated_at)
            VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,'active',$9)
            ON CONFLICT (constraint_id) DO UPDATE SET
                issuer = EXCLUDED.issuer, reason_code = EXCLUDED.reason_code,
                source_event_id = EXCLUDED.source_event_id, observed_at = EXCLUDED.observed_at,
                expires_at = EXCLUDED.expires_at, recheck_after = EXCLUDED.recheck_after,
                state = 'active', cleared_at = NULL, cleared_reason = NULL, updated_at = EXCLUDED.observed_at
            WHERE EXCLUDED.observed_at > constraint_leases.observed_at
              AND (constraint_leases.cleared_at IS NULL OR EXCLUDED.observed_at > constraint_leases.cleared_at)
            """,
            cid, owner, kind, issuer, operation, resource_scope, reason_code,
            source_event_id, now, expires, recheck,
        )
        # INSERT (new) → 1; refresh that passed the fence → 1; a stale denial (fence failed) → 0.
        return int(tag.split()[-1])

    receipt = Receipt(key=IdempotencyKey(source_event_id, _CONSUMER, 1, cid),
                      disposition=Disposition.APPLIED, at=now)
    outbox = (OutboxRecord(event_id=source_event_id, topic="constraint.minted", owner_scope=owner,
                           payload_digest=cid),)
    # APPLIED (minted/refreshed) · DUPLICATE (this exact event already processed) · STALE (fence failed
    # — an older denial arrived after a newer one). In every case a row exists; return the current one.
    await PgAtomicApply(pool).apply_once(ApplyPlan(receipt=receipt, outbox=outbox), mutate)
    lease = await get_lease(pool, cid)
    assert lease is not None
    return lease


async def clear_lease(pool, cid: str, *, now: datetime, authorized_at: datetime, reason: str) -> bool:
    """Reverse a lease on a newer authoritative permission / matching authorized success. FENCED:
    clears only if the authorizing evidence (``authorized_at``) is newer than the denial it clears, so
    a delayed STALE permission can't clear a fresher denial. Stages a ``constraint.cleared`` outbox in
    the SAME transaction (delivery — the invalidation cascade to Bucket 1/5 — rides the outbox worker
    when it lands). Returns True iff an active lease was cleared."""
    if now.tzinfo is None or authorized_at.tzinfo is None:
        raise ValueError("now and authorized_at must be timezone-aware")
    async with pool.acquire() as conn:
        async with conn.transaction():
            tag = await conn.execute(
                "UPDATE constraint_leases SET state='cleared', cleared_at=$2, cleared_reason=$3, "
                "expires_at=$2, updated_at=$2 WHERE constraint_id=$1 AND state='active' "
                "AND observed_at < $4",
                cid, now, reason, authorized_at)
            if tag.split()[-1] != "1":
                return False
            await conn.execute(
                "INSERT INTO spine_outbox (event_id, topic, owner_scope, payload_digest) "
                "VALUES ($1, $2, (SELECT owner_agent FROM constraint_leases WHERE constraint_id=$1), $1)",
                cid, "constraint.cleared")
    return True


async def active_leases(pool, owner: str | None, *, now: datetime) -> list[ConstraintLease]:
    """The owner's active, unexpired leases — what Bucket 1 steering reads."""
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT * FROM constraint_leases WHERE owner_agent=$1 AND state='active' AND expires_at > $2 "
            "ORDER BY observed_at DESC",
            _require_owner(owner), now)
    return [_row_to_lease(r) for r in rows]


async def lease_for(pool, owner: str | None, *, operation: str, resource_scope: str,
                    now: datetime) -> ConstraintLease | None:
    """The active lease blocking exactly this (operation, resource_scope), if any."""
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT * FROM constraint_leases WHERE owner_agent=$1 AND operation=$2 AND resource_scope=$3 "
            "AND state='active' AND expires_at > $4 ORDER BY observed_at DESC LIMIT 1",
            _require_owner(owner), operation, resource_scope, now)
    return _row_to_lease(row) if row else None
