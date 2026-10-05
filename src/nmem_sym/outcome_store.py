"""Bucket 2 shadow-emission — the durable OutcomeEvidence envelope store.

Persists the factual outcome axis (call + run envelopes) with ZERO consumer effect, so the axis can
be proven correct on real paths before any consumer (competence / lease / give-up) reads it. This is
also the immutable envelope store the lease's `source_event_id` and replay/audit need.

Decoupled from nmem_act: the host (which owns both packages) produces the wire dict
(``OutcomeEvidence.to_wire()``) and passes it here; this module validates the envelope shape it
needs and never imports the taxonomy. Idempotent by ``event_id`` (a producer-assigned per-attempt
id) via ``ON CONFLICT DO NOTHING`` — re-delivery of one attempt persists once. asyncpg, positional
``$N``; ``now`` injected for tests. Schema mirrors migration 070.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from datetime import datetime
from typing import Any

_WIRE_SCHEMA_VERSION = 1
# Mirror nmem_act.outcomes (sym does not import it); a drift here fails validation loudly.
_SUBJECT_KINDS = frozenset({"call", "run", "verification"})
_OUTCOME_CLASSES = frozenset({
    "success_with_deliverable", "success_no_deliverable", "empty_result", "constraint_blocked",
    "budget_exhausted", "error", "interrupted", "indeterminate",
})

OUTCOME_EVIDENCE_SCHEMA = """
CREATE TABLE IF NOT EXISTS outcome_evidence (
    event_id       TEXT        PRIMARY KEY,
    owner_scope    TEXT        NOT NULL,
    subject_kind   TEXT        NOT NULL,
    outcome_class  TEXT        NOT NULL,
    tool_name      TEXT,
    action_key     TEXT,
    goal_id        BIGINT,
    created_at     TIMESTAMPTZ NOT NULL,
    envelope       JSONB       NOT NULL,
    recorded_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_outcome_evidence_owner_class
    ON outcome_evidence (owner_scope, outcome_class, created_at);
CREATE INDEX IF NOT EXISTS idx_outcome_evidence_goal
    ON outcome_evidence (goal_id) WHERE goal_id IS NOT NULL;
"""

_REQUIRED = ("event_id", "owner_scope", "subject_kind", "outcome_class", "created_at")


@dataclass(frozen=True, slots=True)
class StoredEvidence:
    event_id: str
    owner_scope: str
    subject_kind: str
    outcome_class: str
    tool_name: str | None
    action_key: str | None
    goal_id: int | None
    created_at: datetime
    envelope: dict[str, Any]


def _validate(wire: dict) -> datetime:
    """Validate a versioned wire envelope and return its tz-aware ``created_at``. Unknown
    enums / wrong version / missing class-provenance / naive timestamps are rejected — junk must not
    pollute the coverage metrics or become an unreplayable lease source."""
    if wire.get("schema_version") != _WIRE_SCHEMA_VERSION:
        raise ValueError(f"unsupported envelope schema_version {wire.get('schema_version')!r}")
    for k in _REQUIRED:
        v = wire.get(k)
        if v is None or (isinstance(v, str) and not v.strip()):
            raise ValueError(f"outcome envelope missing/blank required field {k!r}")
    if wire["subject_kind"] not in _SUBJECT_KINDS:
        raise ValueError(f"unknown subject_kind {wire['subject_kind']!r}")
    if wire["outcome_class"] not in _OUTCOME_CLASSES:
        raise ValueError(f"unknown outcome_class {wire['outcome_class']!r}")
    gid = wire.get("goal_id")
    if gid is not None and (isinstance(gid, bool) or not isinstance(gid, int)):
        raise ValueError("goal_id must be an int or null")
    if wire["outcome_class"] == "constraint_blocked" and not all(
            wire.get(f) for f in ("constraint_kind", "constraint_issuer", "constraint_operation",
                                  "constraint_scope")):
        raise ValueError("a constraint_blocked envelope must carry full denial provenance")
    try:
        created = datetime.fromisoformat(wire["created_at"])
    except (TypeError, ValueError):
        raise ValueError("created_at must be an ISO-8601 datetime string") from None
    if created.tzinfo is None:
        raise ValueError("created_at must be timezone-aware")
    return created


async def ensure_schema(pool) -> None:
    async with pool.acquire() as conn:
        await conn.execute(OUTCOME_EVIDENCE_SCHEMA)


async def record_evidence(pool, wire: dict, *, now: datetime | None = None) -> bool:
    """Persist a factual OutcomeEvidence wire envelope. Idempotent by ``event_id`` — returns True if
    this call inserted it, False if it was already stored (a re-delivery). SHADOW: this is the only
    effect; no competence/lease/give-up change here."""
    snap = copy.deepcopy(wire)                 # snapshot: an await can't split columns from the envelope
    created = _validate(snap)
    async with pool.acquire() as conn:
        tag = await conn.execute(
            """
            INSERT INTO outcome_evidence
                (event_id, owner_scope, subject_kind, outcome_class, tool_name, action_key, goal_id,
                 created_at, envelope, recorded_at)
            VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9::text::jsonb,COALESCE($10, NOW()))
            ON CONFLICT (event_id) DO NOTHING
            """,
            snap["event_id"], snap["owner_scope"], snap["subject_kind"], snap["outcome_class"],
            snap.get("tool_name"), snap.get("action_key"), snap.get("goal_id"), created,
            json.dumps(snap), now,
        )
    return tag.split()[-1] == "1"


async def get_evidence(pool, event_id: str) -> StoredEvidence | None:
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT event_id, owner_scope, subject_kind, outcome_class, tool_name, action_key, "
            "goal_id, created_at, envelope::text AS envelope FROM outcome_evidence WHERE event_id=$1",
            event_id)
    if row is None:
        return None
    return StoredEvidence(
        event_id=row["event_id"], owner_scope=row["owner_scope"], subject_kind=row["subject_kind"],
        outcome_class=row["outcome_class"], tool_name=row["tool_name"], action_key=row["action_key"],
        goal_id=row["goal_id"], created_at=row["created_at"], envelope=json.loads(row["envelope"]))


async def class_counts(pool, owner_scope: str, *, subject_kind: str | None = None,
                       since: datetime | None = None) -> dict[str, int]:
    """Histogram of outcome_class for an owner — the shadow class-preservation / coverage metric."""
    clauses = ["owner_scope = $1"]
    args: list[Any] = [owner_scope]
    if subject_kind is not None:
        args.append(subject_kind)
        clauses.append(f"subject_kind = ${len(args)}")
    if since is not None:
        args.append(since)
        clauses.append(f"created_at >= ${len(args)}")
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            f"SELECT outcome_class, count(*) AS n FROM outcome_evidence WHERE {' AND '.join(clauses)} "
            f"GROUP BY outcome_class", *args)
    return {r["outcome_class"]: r["n"] for r in rows}
