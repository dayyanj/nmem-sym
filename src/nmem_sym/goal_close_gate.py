"""Bucket 5 — Phase 3 (Stage A): evidence-gated closure, SHADOW-ENFORCE (measure-only).

Phase 1/1b/2 measured; Phase 3 is the first behaviour-changing step — it will REDIRECT a close that a
confident verifier shows is unsupported, instead of writing ``achieved``. **Stage A builds the gate but
does NOT enforce it**: it computes the pre-close decision at the ``resolve_goal`` seam and records what
it WOULD do (``would_block``) into an OBSERVATIONAL table (``goal_close_gate_shadow``), while the close
still proceeds unchanged. This gives the real would-block population to audit (Stage B) BEFORE any
redirect is armed (Stage C) — see ``docs/bucket5-phase3-evidence-closure-design.md``.

The gate is deliberately NARROW (design Codex-critique, folded): redirect fires ONLY when a close is
``contract_status == contracted`` AND ``task_type == lookup`` AND a LEAF (no children) AND
``status == achieved`` AND the goal's **latest terminal RUN** (``outcome_evidence`` ``subject_kind='run'``,
owner-matched, as-of the resolution) shows an absent deliverable (``empty_result`` /
``success_no_deliverable``). Everything else — any other task_type, non-leaf, non-contracted,
non-achieved, a CALL-level or missing or inconclusive or conflicting run — is ``allow`` (``unknown``).
**The rule: block ONLY on authoritative positive absence; allow whenever unsure.**

Why the *latest terminal RUN* (not the Phase-2 count-based ``assess``): an empty intermediate CALL is not
proof the goal produced nothing, and stale/older evidence bound only by goal_id is not evidence about THIS
close. So the gate looks at one authoritative signal — the most recent run-level outcome for this goal,
owner-scoped, bounded to ``created_at <= as-of`` (captured at the seam) — which keeps the shadow faithful
to the pre-close state rather than seeing evidence produced after the close.

SHADOW ONLY — changes no closure. Additive; dormant until ``NMEM_SYM_GOAL_CLOSE_GATE_SHADOW``; flag OFF
byte-identical. Pure ``evaluate_close_gate`` (unit-testable with primitives, STRICT-typed, NEVER raises)
separated from deadline-bounded DB retrieval (a verifier read is time-boxed; sustained degradation is
visible via the ``timeouts``/``errors`` counters, not hidden). Observational ≠ operational: this table
never affects admission/scheduling. Schema: migration 074.

Accepted residuals (Codex code review, consistent with the Phase-1b/2 sibling observers — this is a
MEASURE-ONLY stage that blocks nothing):
  * Shared-pool bound (``_MAX_INFLIGHT=1`` + acquire-timeout, not a dedicated observer pool) and the
    one-time ``ensure_schema`` DDL match the two sibling shadows; in production the tables/indexes are
    provisioned by migrations (070/073/074), so ``ensure_schema`` finds them present (no index build).
    A dedicated ``max_size=1`` observer pool is the hardening option if contention ever shows — and would
    be applied to all three observers together.
  * Goal metadata (objective/source_type/owner/children) is read in the detached task, a hair after the
    close; a concurrent objective edit in that window could change the inferred contract. Negligible for
    the dominant flat-leaf lookups (objective-invariant) and, being measure-only, cannot mis-ENFORCE.
  * Evidence is bound by ``goal_id`` + owner + ``created_at <= as-of``, NOT to the closing attempt/epoch
    (``symbol_goals`` has no epoch column). A reopened goal whose only run is an old absent-deliverable
    could read ``would_block`` on stale evidence — so the row records ``latest_run_at`` and Stage B's
    audit excludes stale rows; proper attempt-binding is a Stage-C ENFORCE prerequisite, not a block
    this measure-only stage can make wrongly.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime, timezone

from .goal_contract_shadow import (
    CLASSIFIER_VERSION, CONTRACTED, LOOKUP, classify_goal,
    _DELIVERABLE, _NO_DELIVERABLE, _EMPTY,
)

log = logging.getLogger(__name__)

ACHIEVED = "achieved"

# decision
ALLOW = "allow"
REDIRECT = "redirect"

# evidence_cause — WHY the decision landed (decision-side causes here; outage causes [timeouts/errors]
# live in the counters so sustained verifier degradation stays visible).
C_NOT_ACHIEVED = "not_achieved"
C_NON_LEAF = "non_leaf"
C_NOT_CONTRACTED = "not_contracted"
C_TYPE_NOT_GATED = "type_not_gated"
C_MISSING = "missing"        # no bound terminal run → unknown
C_SATISFIED = "satisfied"    # latest run established a deliverable
C_ABSENT = "absent"          # latest run shows absent deliverable → the ONLY block
C_INCONCLUSIVE = "other_run" # latest run error/budget/blocked/interrupted/indeterminate/malformed → unknown
C_CONFLICT = "conflict"      # deliverable AND absent both present at the latest timestamp → unknown

_ABSENT_CLASSES = frozenset({_EMPTY, _NO_DELIVERABLE})


@dataclass(frozen=True, slots=True)
class CloseDecision:
    action: str            # allow | redirect
    would_block: bool
    reason: str
    evidence_cause: str


def evaluate_close_gate(resolved_status, task_type, contract_status, is_leaf,
                        latest_run_class, *, conflict: bool = False) -> CloseDecision:
    """PURE decision over already-extracted snapshot primitives → allow vs redirect. STRICT-typed and
    NEVER raises (a malformed input returns a constant allow — the fail-open-SAFE direction; a verifier
    quirk must never block a close). Conservative: redirect ONLY for a contracted lookup LEAF
    achieved-close whose latest terminal run shows an absent deliverable; allow (unknown) otherwise."""
    # strict validation up front — EXACT built-in types only (a str subclass with a broken __hash__/__eq__
    # would otherwise raise on set membership / comparison), never treat a non-True as a leaf, never
    # format a pathological value into the reason string.
    if type(resolved_status) is not str or not resolved_status:
        return CloseDecision(ALLOW, False, "malformed-status → allow", C_NOT_ACHIEVED)
    if resolved_status != ACHIEVED:
        return CloseDecision(ALLOW, False, f"not-achieved:{resolved_status[:40]}", C_NOT_ACHIEVED)
    if is_leaf is not True:
        return CloseDecision(ALLOW, False, "non-leaf (parent not gated this slice)", C_NON_LEAF)
    if type(contract_status) is not str or contract_status != CONTRACTED:
        cs = contract_status[:40] if type(contract_status) is str else "non-string"
        return CloseDecision(ALLOW, False, f"not-contracted:{cs}", C_NOT_CONTRACTED)
    if type(task_type) is not str or task_type != LOOKUP:
        tt = task_type[:40] if type(task_type) is str else "non-string"
        return CloseDecision(ALLOW, False, f"type-not-gated:{tt}", C_TYPE_NOT_GATED)
    # The gated population: a contracted LOOKUP LEAF being marked ACHIEVED.
    if conflict is True:
        return CloseDecision(ALLOW, False, "ambiguous latest-timestamp runs → unknown", C_CONFLICT)
    if latest_run_class is None:
        return CloseDecision(ALLOW, False, "no bound terminal run → unknown", C_MISSING)
    if type(latest_run_class) is not str:
        return CloseDecision(ALLOW, False, "malformed run class → unknown", C_INCONCLUSIVE)
    if latest_run_class == _DELIVERABLE:
        return CloseDecision(ALLOW, False, "latest terminal run established a deliverable", C_SATISFIED)
    if latest_run_class in _ABSENT_CLASSES:
        return CloseDecision(REDIRECT, True,
                             "contracted lookup achieved — latest terminal run has no deliverable",
                             C_ABSENT)
    # error / budget_exhausted / constraint_blocked / interrupted / indeterminate → unknown → allow.
    return CloseDecision(ALLOW, False, f"latest run inconclusive:{latest_run_class[:40]}", C_INCONCLUSIVE)


def _resolve_latest(classes: set) -> tuple[str | None, bool]:
    """From the distinct run outcome-classes at the latest timestamp → (latest_run_class, conflict).
    CONSERVATIVE (Codex #7 + #2): equal timestamps must not let arbitrary ordering pick a verdict, and
    absence may redirect ONLY when it is UNAMBIGUOUS — every class at the latest timestamp agrees it is
    absent. Any mix of absent with a non-absent (deliverable or inconclusive) class at the same instant
    is doubt → return a non-redirecting signal (→ allow/unknown)."""
    if not classes:
        return None, False
    if classes <= _ABSENT_CLASSES:                       # ALL latest-ts runs agree: absent
        return (_EMPTY if _EMPTY in classes else _NO_DELIVERABLE), False
    if _DELIVERABLE in classes and (classes & _ABSENT_CLASSES):
        return None, True                                # explicit deliverable+absent contradiction
    if _DELIVERABLE in classes:
        return _DELIVERABLE, False                        # deliverable (+ inconclusive) → allow/satisfied
    # no deliverable, not all-absent → absent-mixed-with-inconclusive OR inconclusive-only. Return a
    # NON-absent class so evaluate_close_gate lands on C_INCONCLUSIVE (allow), never a block.
    non_absent = sorted(classes - _ABSENT_CLASSES)
    return (non_absent[0] if non_absent else None), False


# ── DB seam ──────────────────────────────────────────────────────────────────────────────────────────

GOAL_CLOSE_GATE_SHADOW_SCHEMA = """
CREATE TABLE IF NOT EXISTS goal_close_gate_shadow (
    id                 BIGSERIAL   PRIMARY KEY,
    goal_id            BIGINT      NOT NULL,
    owner_scope        TEXT,
    resolved_status    TEXT        NOT NULL,
    closure_path       TEXT        NOT NULL,
    task_type          TEXT        NOT NULL,
    contract_status    TEXT        NOT NULL,
    is_leaf            BOOLEAN     NOT NULL,
    latest_run_class   TEXT,
    latest_run_at      TIMESTAMPTZ,                   -- when the authoritative run landed (staleness audit)
    n_run_rows         INT         NOT NULL,
    decision           TEXT        NOT NULL,          -- allow | redirect
    would_block        BOOLEAN     NOT NULL,
    reason             TEXT        NOT NULL,
    evidence_cause     TEXT        NOT NULL,
    classifier_version INT         NOT NULL,
    objective_snapshot TEXT,
    source_type        TEXT,
    evidence_asof      TIMESTAMPTZ NOT NULL,          -- the created_at<= bound (≈ resolve time)
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_goal_close_gate_shadow_block
    ON goal_close_gate_shadow (owner_scope, would_block, created_at);
CREATE INDEX IF NOT EXISTS idx_goal_close_gate_shadow_goal
    ON goal_close_gate_shadow (goal_id);
"""

_schema_lock = asyncio.Lock()
_schema_ready: set[int] = set()


async def ensure_schema(pool) -> None:
    """Create the close-gate-shadow table (idempotent) + ``outcome_evidence`` (the evidence source). Per
    pool. In production migrations 070/074 already provision these, so this is a fast no-op check."""
    key = id(pool)
    if key in _schema_ready:
        return
    async with _schema_lock:
        if key in _schema_ready:
            return
        from . import outcome_store
        await outcome_store.ensure_schema(pool)
        async with pool.acquire(timeout=_ACQUIRE_TIMEOUT) as conn:
            await conn.execute(GOAL_CLOSE_GATE_SHADOW_SCHEMA)
        _schema_ready.add(key)


# fire-and-forget: a goal transition must NEVER await shadow I/O. Independent budget; _MAX_INFLIGHT=1 +
# acquire timeout so the observer can't occupy >1 pool connection or wait on a saturated pool (it drops,
# counted). timeouts/errors are the OUTAGE signals — a sustained climb means the verifier read is
# degrading (the gate would silently fall back to always-allow) and must be visible.
_inflight: set = set()
_MAX_INFLIGHT = 1
_SHADOW_TIMEOUT = 15.0
_ACQUIRE_TIMEOUT = 2.0
_EVIDENCE_TIMEOUT = 5.0   # deadline on the verifier read itself
_counters = {"scheduled": 0, "dropped": 0, "recorded": 0, "timeouts": 0, "errors": 0,
             "cancelled": 0, "no_goal": 0, "no_loop": 0}


def counters() -> dict:
    """Observer accounting so dropped/failed observations stay visible in the denominator, and a
    sustained verifier outage (timeouts/errors climbing) is observable during rollout. Every attempted
    observation lands in exactly one terminal bucket."""
    return dict(_counters)


def _on_done(task) -> None:
    """Task completion callback — the SINGLE place cancellation is booked, so a task cancelled BEFORE it
    begins running (which never enters `_bounded_record`) is still counted exactly once."""
    _inflight.discard(task)
    try:
        if task.cancelled():
            _counters["cancelled"] += 1
    except Exception:  # noqa: BLE001 — accounting must never surface
        pass


async def _bounded_record(pool, goal_id, resolved_status, closure_path, owner_scope, asof) -> None:
    try:
        await asyncio.wait_for(
            record_close_gate_shadow(pool, goal_id, resolved_status, closure_path=closure_path,
                                     owner_scope=owner_scope, now=asof),
            timeout=_SHADOW_TIMEOUT)
    except asyncio.TimeoutError:
        _counters["timeouts"] += 1
        log.debug("goal close-gate shadow for #%s timed out (ignored)", goal_id)
    except Exception as e:  # noqa: BLE001 — a detached observer must never surface
        _counters["errors"] += 1
        log.debug("goal close-gate shadow for #%s ended early (ignored): %s", goal_id, e)
    # NOTE: CancelledError (BaseException) is intentionally NOT caught here — it propagates so the task
    # ends cancelled, and `_on_done` books the single `cancelled` count (also catching cancel-before-start).


def schedule_close_gate_shadow(pool, goal_id: int, resolved_status: str, *, closure_path: str,
                               owner_scope: str | None = None) -> None:
    """Fire-and-forget one close-gate observation. Returns immediately; NEVER raises or blocks; drops
    under backpressure (counted); self-cancels a stuck one. The evidence as-of bound is captured HERE
    (synchronously, ≈ resolve time, before the detached task runs) so the verdict reflects the pre-close
    evidence state. Stage A only — zero closure effect."""
    try:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            _counters["no_loop"] += 1
            return
        if len(_inflight) >= _MAX_INFLIGHT:
            _counters["dropped"] += 1
            log.debug("goal close-gate shadow: %d in flight — dropping observation for #%s",
                      len(_inflight), goal_id)
            return
        asof = datetime.now(timezone.utc)
        _counters["scheduled"] += 1
        task = asyncio.ensure_future(
            _bounded_record(pool, goal_id, resolved_status, closure_path, owner_scope, asof))
        _inflight.add(task)
        task.add_done_callback(_on_done)
    except Exception as e:  # noqa: BLE001 — scheduling must never affect resolution
        _counters["errors"] += 1
        log.debug("goal close-gate shadow scheduling for #%s failed (ignored): %s", goal_id, e)


async def record_close_gate_shadow(
    pool, goal_id: int, resolved_status: str, *, closure_path: str,
    owner_scope: str | None = None, now: datetime | None = None,
) -> dict | None:
    """Observe one confirmed resolution: classify the objective, read the latest OWNER-MATCHED terminal
    RUN as-of the resolution, compute the (pure) gate decision, append ONE immutable observational row
    recording what the gate WOULD do. SHADOW ONLY — touches no goal, never enforces. Self-guarded
    (fail-open). ``now`` is the evidence as-of bound (captured at the seam; defaults to call time)."""
    no_goal = False
    result: dict | None = None
    try:
        asof = now or datetime.now(timezone.utc)
        await ensure_schema(pool)
        async with pool.acquire(timeout=_ACQUIRE_TIMEOUT) as conn:
            meta = await conn.fetchrow(
                "SELECT objective, source_type, owner_agent, "
                "       NOT EXISTS(SELECT 1 FROM symbol_goals c WHERE c.parent_id = $1) AS is_leaf "
                "FROM symbol_goals WHERE id = $1", goal_id)
            if meta is None:
                no_goal = True                  # book it AFTER the block exits cleanly (no double-count)
            else:
                is_leaf = bool(meta["is_leaf"])
                # owner for the evidence match: the resolution's owner_scope, else the goal row's owner.
                owner = owner_scope if owner_scope is not None else meta["owner_agent"]

                latest_run_class: str | None = None
                latest_run_at = None
                n_run_rows = 0
                conflict = False
                if owner is not None:   # Codex #6: a NULL owner can't isolate evidence → don't consult it.
                    # The distinct run classes AT THE LATEST timestamp (+ total run count for coverage),
                    # owner-matched, bounded to the as-of time. Deadline-bounded (a hung read must not
                    # even occupy the budget silently). Equal-ts conflicts are resolved by _resolve_latest.
                    rows = await asyncio.wait_for(conn.fetch(
                        """
                        WITH bounded AS (
                            SELECT outcome_class, created_at FROM outcome_evidence
                            WHERE goal_id = $1 AND subject_kind = 'run'
                              AND owner_scope = $2 AND created_at <= $3
                        )
                        SELECT outcome_class,
                               (SELECT count(*) FROM bounded) AS n_total,
                               (SELECT max(created_at) FROM bounded) AS latest_at
                        FROM bounded
                        WHERE created_at = (SELECT max(created_at) FROM bounded)
                        GROUP BY outcome_class
                        """, goal_id, owner, asof),
                        timeout=_EVIDENCE_TIMEOUT)
                    if rows:
                        n_run_rows = int(rows[0]["n_total"])
                        latest_run_at = rows[0]["latest_at"]
                        latest_run_class, conflict = _resolve_latest({r["outcome_class"] for r in rows})

                cls = classify_goal(meta["objective"], meta["source_type"])
                decision = evaluate_close_gate(
                    resolved_status, cls.task_type, cls.contract_status, is_leaf, latest_run_class,
                    conflict=conflict)

                await conn.execute(
                    """
                    INSERT INTO goal_close_gate_shadow
                        (goal_id, owner_scope, resolved_status, closure_path, task_type, contract_status,
                         is_leaf, latest_run_class, latest_run_at, n_run_rows, decision, would_block,
                         reason, evidence_cause, classifier_version, objective_snapshot, source_type,
                         evidence_asof)
                    VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18)
                    """,
                    goal_id, owner, resolved_status, closure_path, cls.task_type, cls.contract_status,
                    is_leaf, latest_run_class, latest_run_at, n_run_rows, decision.action,
                    decision.would_block, decision.reason, decision.evidence_cause, CLASSIFIER_VERSION,
                    meta["objective"], meta["source_type"], asof,
                )
                result = {"decision": decision.action, "would_block": decision.would_block,
                          "task_type": cls.task_type, "contract_status": cls.contract_status,
                          "latest_run_class": latest_run_class, "evidence_cause": decision.evidence_cause}
        # terminal accounting AFTER the acquire block exits cleanly (exactly one bucket, no double-count).
        if no_goal:
            _counters["no_goal"] += 1       # goal vanished before the observer ran — counted, not lost
            return None
        _counters["recorded"] += 1
        return result
    except asyncio.TimeoutError:
        raise                                   # → _bounded_record timeout counter (visible outage)
    except Exception as e:  # noqa: BLE001 — a shadow observation must NEVER break a goal transition
        _counters["errors"] += 1
        log.debug("goal close-gate shadow for #%s failed (ignored): %s", goal_id, e)
        return None


async def gate_stats(pool, *, owner_scope: str | None = None,
                     since: datetime | None = None) -> list[dict]:
    """The Stage-A would-block cross-tab: task_type × contract_status × resolved_status × decision ×
    evidence_cause counts from one grouped read — the honest would-block population (pair with
    :func:`counters` so dropped/timed-out observations stay in the denominator). Audit the
    ``decision='redirect'`` rows (Stage B) — excluding stale ``latest_run_at`` — before arming
    enforcement (Stage C)."""
    clauses: list[str] = []
    args: list = []
    if owner_scope is not None:
        args.append(owner_scope)
        clauses.append(f"owner_scope = ${len(args)}")
    if since is not None:
        args.append(since)
        clauses.append(f"created_at >= ${len(args)}")
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            f"SELECT task_type, contract_status, resolved_status, decision, evidence_cause, "
            f"count(*) AS n FROM goal_close_gate_shadow{where} GROUP BY 1,2,3,4,5 ORDER BY n DESC",
            *args)
    return [dict(r) for r in rows]
