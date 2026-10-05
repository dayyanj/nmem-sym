"""Bucket 2 — Phase 3: the competence projection consumer (the first behaviour-changing axis reader).

Reads a RUN outcome-evidence wire envelope, computes ONE operational competence sample
(:func:`competence_sample.decide_competence_sample`), and folds it into BOTH capability tables:

  * ``self_capability_stats``  — coarse, per ``action_type`` (the T007 EWMA)
  * ``self_capability_scoped`` — per learned graph node a goal was about (additive sum/n)

with spine-backed at-most-once idempotency (``spine_pg.PgAtomicApply``, migration 068). The two
destinations carry SEPARATE receipts (``consumer`` ∈ {coarse_competence, scoped_competence}) so one
can retry without double-counting the other, and the identity is ``(event_id, consumer,
policy_version)`` with an EMPTY binding — it deliberately EXCLUDES the mutable scope node, so a node
merge then a replay cannot mint a second sample (the merge survivor is resolved for the DESTINATION
by the caller, never for the identity).

The EWMA upserts reuse ``capability.py``'s ``_UPSERT_SQL`` / ``_SCOPED_UPSERT_SQL`` verbatim and the
same ``success``/``task_success`` derivation the legacy writers use, so a flag-on sample produces the
SAME row mutation the legacy path would for an equivalent outcome — the migration changes WHICH
outcomes sample, not HOW a sample lands. Decoupled from nmem_act (the policy mirrors the enum
strings). Best-effort: the caller wraps this so a malformed envelope never breaks the outcome path.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone

from nmem.spine import ApplyPlan, Disposition, IdempotencyKey, Receipt

from . import config
from .capability import (
    SELF_CAPABILITY_SCOPED_TABLE_SQL,
    SELF_CAPABILITY_TABLE_SQL,
    _SCOPED_UPSERT_SQL,
    _UPSERT_SQL,
)
from .competence_sample import decide_competence_sample
from .spine_pg import PgAtomicApply
from .spine_pg import ensure_schema as _ensure_spine_schema

log = logging.getLogger(__name__)

POLICY_VERSION = 1                       # bump ONLY for an intentional policy change (re-processes events)
_COARSE = "coarse_competence"
_SCOPED = "scoped_competence"


@dataclass(frozen=True, slots=True)
class CompetenceApplyResult:
    """What the projection did for one run envelope — the coverage/idempotency signal the caller's
    counters key on. ``sample`` is the computed EWMA sample (None = nothing recorded); ``coarse`` /
    ``scoped`` are the per-destination :class:`Disposition` values (``applied`` first time,
    ``duplicate`` on replay), or None if that destination was not attempted."""

    sample: float | None
    reason: str
    coverage_gap: bool
    coarse: str | None = None
    scoped: str | None = None


def _affected(tag: str) -> int:
    """Row count from an asyncpg command tag (e.g. ``"INSERT 0 1"``). A single-row upsert that
    INSERTs or that takes the ON CONFLICT DO UPDATE branch both report 1; DO NOTHING reports 0."""
    try:
        return int(tag.split()[-1])
    except (ValueError, IndexError, AttributeError):
        return 0


def _receipt_at(run_wire: dict, now: datetime | None) -> datetime:
    """The receipt timestamp: prefer the event's own ``created_at`` (deterministic, the real event
    time); fall back to ``now``/UTC when it is missing or naive. The result is ALWAYS tz-aware — a
    naive datetime (incl. a caller-supplied naive ``now``) would make the spine reject the receipt
    and abort the whole apply."""
    raw = run_wire.get("created_at")
    if isinstance(raw, str):
        try:
            dt = datetime.fromisoformat(raw)
            if dt.tzinfo is not None:
                return dt
        except ValueError:
            pass
    dt = now or datetime.now(timezone.utc)
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


async def ensure_competence_schema(pool) -> None:
    """Create the spine + capability tables if absent (idempotent). Called once by the bridge before
    the first projection so a DB opened without the migration runner still works."""
    await _ensure_spine_schema(pool)
    async with pool.acquire() as conn:
        await conn.execute(SELF_CAPABILITY_TABLE_SQL)
        await conn.execute(SELF_CAPABILITY_SCOPED_TABLE_SQL)


async def apply_competence_evidence(
    pool,
    run_wire: dict,
    *,
    capability: str,
    agent_id: str,
    scope_node_id: int | None = None,
    scope_label: str = "",
    expected_owner: str | None = None,
    now: datetime | None = None,
    policy_version: int = POLICY_VERSION,
) -> CompetenceApplyResult:
    """Fold one run envelope's competence sample into the coarse (+ scoped, if a node is supplied)
    capability EWMA, idempotently. ``scope_node_id`` must already be the merge SURVIVOR (the caller
    follows merges); it is the destination only — never part of the dedup identity."""
    decision = decide_competence_sample(run_wire, expected_owner=expected_owner)
    if decision.value is None:
        return CompetenceApplyResult(None, decision.reason, decision.coverage_gap)

    # a sampleable run still needs a usable idempotency identity; without one we cannot safely record
    # it (a blank id would also raise in IdempotencyKey). Treat as a coverage gap, not an exception.
    event_id = run_wire.get("event_id")
    if not isinstance(event_id, str) or not event_id.strip():
        return CompetenceApplyResult(None, "malformed_event_id", True)

    # mirror the legacy writers' derivation EXACTLY: a win is success=True/ts=1.0, the one dent is
    # success=False/ts=0.0 (a failed attempt never raises the mean).
    sample = decision.value
    success = sample >= 1.0
    sc, fc = (1, 0) if success else (0, 1)
    ts = sample if success else 0.0
    alpha = float(getattr(config.settings, "capability_mean_alpha", 0.3))
    at = _receipt_at(run_wire, now)
    applier = PgAtomicApply(pool)

    def _plan(consumer: str) -> ApplyPlan:
        return ApplyPlan(receipt=Receipt(
            key=IdempotencyKey(event_id=event_id, consumer=consumer,
                               policy_version=policy_version, binding=""),
            disposition=Disposition.APPLIED, at=at,
            result={"sample": sample, "reason": decision.reason}))

    async def _apply(consumer: str, mutate) -> str:
        # Catch OUTSIDE apply_once so one destination's failure never blocks the other and leaves a
        # reportable 'error' (the event replays → the already-applied destination is a DUPLICATE, the
        # failed one retries cleanly). SQL errors still propagate INSIDE `mutate`, so apply_once's
        # transaction rolls back the receipt with the effect (no receipt-without-sample).
        try:
            return (await applier.apply_once(_plan(consumer), mutate)).value
        except Exception as e:  # noqa: BLE001
            log.warning("competence %s apply failed (non-fatal): %s", consumer, e)
            return "error"

    # ── coarse (per action_type) ──────────────────────────────────────────────────────────────
    coarse_disp: str | None = None
    if capability:
        async def _coarse_mutate(conn):
            return _affected(await conn.execute(
                _UPSERT_SQL, agent_id, capability, sc, fc, float(ts), alpha))
        coarse_disp = await _apply(_COARSE, _coarse_mutate)

    # ── scoped (per learned node) — the node id is the DESTINATION, not the identity ────────────
    scoped_disp: str | None = None
    if scope_node_id:
        async def _scoped_mutate(conn):
            return _affected(await conn.execute(
                _SCOPED_UPSERT_SQL, agent_id, scope_node_id, scope_label or "", "",
                sc, fc, float(ts)))
        scoped_disp = await _apply(_SCOPED, _scoped_mutate)

    return CompetenceApplyResult(sample, decision.reason, decision.coverage_gap,
                                 coarse=coarse_disp, scoped=scoped_disp)
