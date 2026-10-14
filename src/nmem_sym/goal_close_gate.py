"""Bucket 5 — Phase 3 (Stage A): evidence-gated closure, SHADOW-ENFORCE (measure-only).

Phase 1/1b/2 measured; Phase 3 is the first behaviour-changing step — it will REDIRECT a close that a
confident verifier shows is unsupported, instead of writing ``achieved``. **Stage A builds the gate but
does NOT enforce it**: it computes the pre-close decision at the ``resolve_goal`` seam and records what
it WOULD do (``would_block``) into an OBSERVATIONAL table (``goal_close_gate_shadow``), while the close
still proceeds unchanged. This gives the real would-block population to audit (Stage B) BEFORE any
redirect is armed (Stage C) — see ``docs/bucket5-phase3-evidence-closure-design.md``.

The gate is deliberately NARROW (design Codex-critique, folded): redirect fires ONLY when a close is
``contract_status == contracted`` AND ``task_type == lookup`` AND a LEAF (no children) AND
``status == achieved`` AND the goal's **latest terminal run** authoritatively found NOTHING — an
``empty_result`` (a tool that genuinely searched with complete coverage and returned zero), with no
deliverable. The evidence for that run is the run-summary row AND its CALL rows (both carry the run's
timestamp — they are batch-written at run finalization — so they are gathered together by that timestamp;
this is what lets the gate see the CALL-level ``empty_result`` the run summary collapses into the
ambiguous ``success_no_deliverable``). ``success_no_deliverable`` is the producer's catch-all (real
announcement / unmeasured exploration / misrecorded negative) and is treated as INCONCLUSIVE — it NEVER
blocks (the Stage-A over-block fix, v3 classifier). Everything else — any other task_type, non-leaf,
non-contracted, non-achieved, a missing / inconclusive / conflicting run — is ``allow`` (``unknown``).
**The rule: block ONLY on authoritative positive absence (empty_result); allow whenever unsure.**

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
C_ABSENT = "absent"          # latest run authoritatively found nothing (empty_result) → the ONLY block
C_INCONCLUSIVE = "other_run" # swd (catch-all) / error / budget / blocked / interrupted / indeterminate → unknown
C_CONFLICT = "conflict"      # deliverable AND empty_result both present at the latest run → unknown

# Benign "produced nothing" classes, used by _resolve_latest to collapse the latest run's classes:
# empty_result (authoritative complete-coverage zero result) and success_no_deliverable (the producer's
# catch-all). They group together ONLY to pick a single representative when the latest run is
# uncontradicted-absent (empty wins over swd when both are present).
_ABSENT_CLASSES = frozenset({_EMPTY, _NO_DELIVERABLE})
# ...but the ACTUAL BLOCK TRIGGER is empty_result ONLY. success_no_deliverable is the ambiguous catch-all
# (real announcement / unmeasured exploration / misrecorded negative) and no longer blocks (the Stage-A
# over-block fix): a swd-only latest run resolves to swd and evaluate_close_gate lands it on
# C_INCONCLUSIVE → allow. empty_result still blocks; {empty,swd} resolves to empty → blocks.
_BLOCK_CLASS = _EMPTY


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
    if latest_run_class == _BLOCK_CLASS:
        return CloseDecision(REDIRECT, True,
                             "contracted lookup achieved — latest run authoritatively found nothing "
                             "(empty_result)", C_ABSENT)
    # success_no_deliverable (producer catch-all) / error / budget_exhausted / constraint_blocked /
    # interrupted / indeterminate → inconclusive → allow (NEVER block on the ambiguous swd — Stage-A fix).
    return CloseDecision(ALLOW, False, f"latest run inconclusive:{latest_run_class[:40]}", C_INCONCLUSIVE)


def _resolve_latest(classes: set) -> tuple[str | None, bool]:
    """From the distinct outcome-classes at the latest terminal run — the run-summary row AND its CALL
    rows, which share the run's timestamp — → (representative_class, conflict). CONSERVATIVE (Codex #7 +
    #2): equal timestamps must not let arbitrary ordering pick a verdict, and absence may be
    representative ONLY when UNAMBIGUOUS — every class agrees it is a benign "produced nothing"
    (empty_result / success_no_deliverable). Any mix of an absent class with a non-absent one (a
    deliverable, or a genuine doubt class like error/interrupted) is doubt → return a non-redirecting
    signal. empty_result wins over success_no_deliverable when both are present (authoritative over
    catch-all); whether that representative actually BLOCKS is evaluate_close_gate's call (empty only)."""
    if not classes:
        return None, False
    if classes <= _ABSENT_CLASSES:                       # ALL classes agree: benign absent
        return (_EMPTY if _EMPTY in classes else _NO_DELIVERABLE), False
    if _DELIVERABLE in classes and (classes & _ABSENT_CLASSES):
        return None, True                                # explicit deliverable+absent contradiction
    if _DELIVERABLE in classes:
        return _DELIVERABLE, False                        # deliverable (+ inconclusive) → allow/satisfied
    # no deliverable, not all-absent → absent-mixed-with-doubt OR doubt-only. Return a NON-absent class so
    # evaluate_close_gate lands on C_INCONCLUSIVE (allow), never a block (empty muddied by error = doubt).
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
    enforced           BOOLEAN     NOT NULL DEFAULT false,  -- Stage C: row WRITTEN BY the enforce path (vs the Stage-A shadow observer). NOT "the close changed" — an ACTUAL redirect is `enforced AND would_block`; enforce also records its allow decisions here for continuous measurement.
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_goal_close_gate_shadow_block
    ON goal_close_gate_shadow (owner_scope, would_block, created_at);
CREATE INDEX IF NOT EXISTS idx_goal_close_gate_shadow_goal
    ON goal_close_gate_shadow (goal_id);
-- Stage C lazy upgrade (mirrors migration 075): add `enforced` on an existing table when the migration
-- runner is unavailable. IF NOT EXISTS → no-op once 075 (or this) has run.
ALTER TABLE goal_close_gate_shadow ADD COLUMN IF NOT EXISTS enforced BOOLEAN NOT NULL DEFAULT false;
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


_INSERT_SQL = """
    INSERT INTO goal_close_gate_shadow
        (goal_id, owner_scope, resolved_status, closure_path, task_type, contract_status,
         is_leaf, latest_run_class, latest_run_at, n_run_rows, decision, would_block,
         reason, evidence_cause, classifier_version, objective_snapshot, source_type,
         evidence_asof, enforced)
    VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18,$19)
"""


async def _read_and_decide(conn, goal_id, resolved_status, closure_path, owner_scope, asof):
    """Shared read+classify+evaluate for BOTH the shadow observer and Stage-C enforcement, so the two
    can never drift. Reads goal meta (→ None if the goal vanished), the latest OWNER-MATCHED terminal
    run as-of ``asof`` (run-summary + its CALL rows, same timestamp — exposes the call-level
    empty_result the run summary collapses into swd), classifies the objective, and runs the pure
    ``evaluate_close_gate``. Returns ``(CloseDecision, fields)`` where ``fields`` is the ordered INSERT
    argument list MINUS the trailing ``enforced`` flag — or ``None`` when the goal row is gone."""
    meta = await conn.fetchrow(
        "SELECT objective, source_type, owner_agent, "
        "       NOT EXISTS(SELECT 1 FROM symbol_goals c WHERE c.parent_id = $1) AS is_leaf "
        "FROM symbol_goals WHERE id = $1", goal_id)
    if meta is None:
        return None
    is_leaf = bool(meta["is_leaf"])
    # owner for the evidence match: the resolution's owner_scope, else the goal row's owner.
    owner = owner_scope if owner_scope is not None else meta["owner_agent"]

    latest_run_class: str | None = None
    latest_run_at = None
    n_run_rows = 0
    conflict = False
    if owner is not None:   # Codex #6: a NULL owner can't isolate evidence → don't consult it.
        rows = await asyncio.wait_for(conn.fetch(
            """
            WITH latest_run AS (
                SELECT max(created_at) AS ts FROM outcome_evidence
                WHERE goal_id = $1 AND subject_kind = 'run'
                  AND owner_scope = $2 AND created_at <= $3
            )
            SELECT outcome_class,
                   (SELECT count(*) FROM outcome_evidence
                      WHERE goal_id = $1 AND subject_kind = 'run'
                        AND owner_scope = $2 AND created_at <= $3) AS n_total,
                   (SELECT ts FROM latest_run) AS latest_at
            FROM outcome_evidence
            WHERE goal_id = $1 AND owner_scope = $2
              AND subject_kind IN ('run', 'call')
              AND created_at = (SELECT ts FROM latest_run)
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
    fields = [
        goal_id, owner, resolved_status, closure_path, cls.task_type, cls.contract_status,
        is_leaf, latest_run_class, latest_run_at, n_run_rows, decision.action,
        decision.would_block, decision.reason, decision.evidence_cause, CLASSIFIER_VERSION,
        meta["objective"], meta["source_type"], asof,
    ]
    return decision, fields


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
            res = await _read_and_decide(conn, goal_id, resolved_status, closure_path, owner_scope, asof)
            if res is None:
                no_goal = True                  # book it AFTER the block exits cleanly (no double-count)
            else:
                decision, fields = res
                await conn.execute(_INSERT_SQL, *fields, False)   # enforced=False (observer row)
                result = {"decision": decision.action, "would_block": decision.would_block,
                          "task_type": fields[4], "contract_status": fields[5],
                          "latest_run_class": fields[7], "evidence_cause": decision.evidence_cause}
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


# ── Stage C: ENFORCE (NMEM_SYM_GOAL_CLOSE_GATE_ENFORCE) ─────────────────────────────────────────────
# The first behaviour-changing step. decide_close_gate() runs SYNCHRONOUSLY in resolve_goal BEFORE the
# status UPDATE (so a redirect can substitute the written status); it is bounded + fail-open (any error /
# timeout → the caller keeps the original 'achieved', NEVER blocks a close on a verifier hiccup). The
# audited row is written POST-commit by record_enforced_row() only when the close actually matched.
_enforce_counters = {"decided": 0, "redirected": 0, "allowed": 0, "errors": 0, "timeouts": 0,
                     "no_goal": 0, "recorded": 0}


def enforce_counters() -> dict:
    return dict(_enforce_counters)


async def decide_close_gate(
    pool, goal_id: int, resolved_status: str, *, closure_path: str,
    owner_scope: str | None = None, now: datetime | None = None,
) -> tuple[CloseDecision, list] | None:
    """SYNCHRONOUS pre-UPDATE enforcement decision. Returns ``(decision, fields)`` for the caller to act
    on (and later record), or ``None`` when the gate can't decide (no goal / read failure / timeout) —
    in which case the caller MUST fail open (leave the close as the agent asserted). Never raises."""
    try:
        asof = now or datetime.now(timezone.utc)

        async def _ensure_acquire_decide():
            # ensure_schema (DDL + an implicit pool acquire) MUST sit INSIDE the bound too: now that the
            # enforce is default-on and runs on EVERY achieved close, a cold-start schema lock / pool
            # exhaustion here would otherwise stall the close before the narrow predicate even runs — the
            # 'bounded + fail-open' guarantee has to cover schema init (codex MAJOR).
            await ensure_schema(pool)
            async with pool.acquire(timeout=_ACQUIRE_TIMEOUT) as conn:
                return await _read_and_decide(conn, goal_id, resolved_status, closure_path, owner_scope, asof)

        res = await asyncio.wait_for(_ensure_acquire_decide(), timeout=_EVIDENCE_TIMEOUT)
        if res is None:
            _enforce_counters["no_goal"] += 1
            return None
        _enforce_counters["decided"] += 1
        decision, _fields = res
        _enforce_counters["redirected" if decision.would_block else "allowed"] += 1
        return res
    except asyncio.TimeoutError:
        _enforce_counters["timeouts"] += 1
        log.debug("close-gate enforce decision for #%s timed out — failing open (allow)", goal_id)
        return None
    except Exception as e:  # noqa: BLE001 — enforcement must NEVER break a goal transition
        _enforce_counters["errors"] += 1
        log.debug("close-gate enforce decision for #%s failed — failing open (allow): %s", goal_id, e)
        return None


async def record_enforced_row(pool, fields: list) -> None:
    """Append ONE audited enforcement row (``enforced=True``) from the fields decide_close_gate already
    computed — called POST-commit so it only records closes that actually matched. Self-guarded."""
    try:
        async with pool.acquire(timeout=_ACQUIRE_TIMEOUT) as conn:
            await conn.execute(_INSERT_SQL, *fields, True)
        _enforce_counters["recorded"] += 1
    except Exception as e:  # noqa: BLE001 — audit write must never affect the (already committed) close
        _enforce_counters["errors"] += 1
        log.debug("close-gate enforce row for #%s failed (ignored): %s", fields[0] if fields else "?", e)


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
