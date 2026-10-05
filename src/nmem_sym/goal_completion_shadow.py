"""Bucket 5 — Phase 1: shadow resolution evaluation.

Goals close in nmem by `resolve_goal` flipping a goal to a terminal status. Two paths reach it: a
DIRECT close (an executor / pursuit / remedy asserting a goal is achieved — the dominant path on live
agents, and where "the announcement became the product" lives), and the child-status ROLLUP
(`update_goal_progress` auto-closing a parent from its children). Bucket 5 exists to replace
status-assertion with evidence. This module OBSERVES every confirmed resolution — at the single
chokepoint `resolve_goal` — and records, with ZERO effect on any goal, whether the close is backed by
admissible RUN evidence.

Evidence basis per goal shape (requirement contracts don't exist yet — later phases):
  * a LEAF (no children) is judged on its OWN run `outcome_evidence`: did the work that the goal is
    being marked `achieved` for actually ESTABLISH a deliverable (`success_with_deliverable`), vs run
    and establish none (announcement-not-receipt), vs leave no run evidence (a coverage hole);
  * a PARENT (has children) is judged on its CHILDREN's run evidence (the rollup question).
Per the spine's *missing≠zero* rule, "no evidence" is a DISTINCT verdict from "evidence says not a
deliverable" — never collapsed to agreement.

The decision is a pure function (:func:`evaluate_completion`) — DB-free, synchronous, never raises,
unit-testable with a list of strings. Observation is SCHEDULED fire-and-forget
(:func:`schedule_resolution_shadow`): a goal transition must NEVER await shadow I/O, so the recorder
runs on a detached, bounded, self-cancelling task. `resolve_goal` (direct or rollup) is the seam;
`closure_path` tags which. Additive and dormant until `NMEM_SYM_GOAL_COMPLETION_SHADOW`; flag OFF is
byte-identical. Schema: migration 072 (mirrored in schema.sql).
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime

log = logging.getLogger(__name__)

# per-unit evidence states (computed by the recorder, consumed by the pure policy)
DELIVERABLE = "deliverable"        # a run established a deliverable (success_with_deliverable)
NONDELIVERABLE = "nondeliverable"  # ran, but NO run established a deliverable (announcement-not-receipt)
NONE = "none"                      # no run evidence at all for this unit (a coverage hole, not a zero)
_UNIT_STATES = frozenset({DELIVERABLE, NONDELIVERABLE, NONE})

# evidence basis: what a "unit" is for this goal
OWN = "own"                        # a leaf judged on its own run evidence
CHILD_SET = "child_set"            # a parent judged on its children's run evidence

# how the goal reached resolve_goal
DIRECT = "direct"                  # an executor/pursuit/remedy asserted the terminal status
ROLLUP = "rollup"                  # update_goal_progress auto-closed a parent from child status


@dataclass(frozen=True, slots=True)
class ShadowVerdict:
    """What the resolution set the status to (``resolved_status``) vs what admissible run-evidence
    supports (``evidence``), and whether they ``agree``. A fresh instance per call — no shared
    singletons. The counts are the raw evidence breakdown so the stored metric is self-describing;
    ``n_units`` is the number of evidence units judged (children for a parent, 1 for a leaf)."""

    resolved_status: str
    evidence: str
    agree: bool
    reason: str
    n_units: int
    n_deliverable: int
    n_nondeliverable: int
    n_unknown: int


def evaluate_completion(resolved_status: str, unit_states: list[str]) -> ShadowVerdict:
    """Decide whether ``resolved_status`` (what ``resolve_goal`` just set the goal to) is backed by the
    evidence units' run evidence. ``unit_states`` is one of
    ``deliverable``/``nondeliverable``/``none`` per unit (a child, or the goal itself for a leaf).
    Pure; never raises — an unexpected status or state is reported as a disagreement with a
    diagnostic reason, never an exception."""
    states = [s if s in _UNIT_STATES else NONE for s in unit_states]
    n = len(states)
    n_deliv = sum(1 for s in states if s == DELIVERABLE)
    n_nondeliv = sum(1 for s in states if s == NONDELIVERABLE)
    n_unknown = sum(1 for s in states if s == NONE)

    def verdict(evidence: str, agree: bool, reason: str) -> ShadowVerdict:
        return ShadowVerdict(resolved_status=resolved_status, evidence=evidence, agree=agree,
                             reason=reason, n_units=n, n_deliverable=n_deliv,
                             n_nondeliverable=n_nondeliv, n_unknown=n_unknown)

    if resolved_status == "achieved":
        if n == 0:
            return verdict("insufficient_for_achieved", False,
                           "achieved with no evidence unit to back it")
        if n_nondeliv > 0:
            # POSITIVE evidence a unit was declared-done but established no deliverable.
            return verdict("insufficient_for_achieved", False,
                           f"{n_nondeliv}/{n} units ran but established no deliverable "
                           "(announcement-not-receipt)")
        if n_unknown > 0:
            # no proven announcement, but a coverage hole: can't confirm the close is backed.
            return verdict("unknown_for_achieved", False,
                           f"{n_unknown}/{n} units have no run evidence (coverage hole)")
        return verdict("supports_achieved", True,
                       f"all {n} units established a deliverable")

    if resolved_status in ("failed", "abandoned"):
        # attempts exhausting is not a requirement verdict — the goal needs another route /
        # suspension / authorized retirement, not auto-termination. (Carry n_deliverable so any
        # salvageable evidence under a failed/abandoned close is visible.)
        return verdict("attempts_ended_not_terminal", False,
                       f"resolved {resolved_status} from attempts ending; "
                       f"{n_deliv}/{n} units had deliverable evidence (not a requirement verdict)")

    # an unexpected status — record as a disagreement, never raise.
    return verdict("unexpected_status", False, f"unrecognised resolved status {resolved_status!r}")


# ── DB seam (self-gated by the caller; fail-open) ───────────────────────────────────────────────────

GOAL_COMPLETION_SHADOW_SCHEMA = """
CREATE TABLE IF NOT EXISTS goal_completion_shadow (
    id               BIGSERIAL PRIMARY KEY,
    goal_id          BIGINT      NOT NULL,
    owner_scope      TEXT,
    resolved_status  TEXT        NOT NULL,   -- achieved | failed | abandoned
    closure_path     TEXT        NOT NULL,   -- direct | rollup
    evidence_basis   TEXT        NOT NULL,   -- own (leaf) | child_set (parent)
    evidence_verdict TEXT        NOT NULL,   -- supports_achieved | insufficient_for_achieved | ...
    agree            BOOLEAN     NOT NULL,   -- resolved_status == evidence-supported
    reason           TEXT        NOT NULL,
    n_units          INT         NOT NULL,   -- children judged, or 1 for a leaf (own)
    n_deliverable    INT         NOT NULL,
    n_nondeliverable INT         NOT NULL,
    n_unknown        INT         NOT NULL,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_goal_completion_shadow_disagree
    ON goal_completion_shadow (created_at) WHERE agree = false;
CREATE INDEX IF NOT EXISTS idx_goal_completion_shadow_goal
    ON goal_completion_shadow (goal_id);
"""

_schema_lock = asyncio.Lock()
# readiness is scoped to the POOL (→ the database), not the process: a SECOND pool (e.g. a fresh
# database) has a different id, so it initializes independently rather than inheriting a process-wide
# "ready" bool. (asyncpg Pool isn't weak-referenceable, so this is a set of id(pool); a long-lived
# pool keeps a stable id, and the only residual is an id reused after a pool is GC'd — benign for a
# shadow observer, which fails open.) Tests clear it between pools.
_schema_ready: set[int] = set()

# per-unit run-evidence over an explicit id set (the children of a parent, or [goal_id] for a leaf).
# ``unnest`` + LEFT JOIN so a unit with no run evidence still returns one row (has_deliverable NULL,
# n_run 0) → preserved as 'unknown' (missing≠zero). Only RUN envelopes count (a call/verification
# envelope is not a run deliverable).
_UNITS_EVIDENCE_SQL = """
SELECT c.unit_id,
       bool_or(oe.outcome_class = 'success_with_deliverable') AS has_deliverable,
       count(oe.*) FILTER (WHERE oe.subject_kind = 'run') AS n_run
FROM unnest($1::bigint[]) AS c(unit_id)
LEFT JOIN outcome_evidence oe
       ON oe.goal_id = c.unit_id AND oe.subject_kind = 'run'
GROUP BY c.unit_id
"""


async def ensure_schema(pool) -> None:
    """Create the shadow table (idempotent) and, so the JOIN target exists on a DB opened without the
    outcome axis, ``outcome_evidence`` too. Runs once PER POOL (lock-guarded); a different pool /
    database initializes independently."""
    key = id(pool)
    if key in _schema_ready:
        return
    async with _schema_lock:
        if key in _schema_ready:
            return
        from . import outcome_store
        await outcome_store.ensure_schema(pool)        # the JOIN target (idempotent)
        async with pool.acquire() as conn:
            await conn.execute(GOAL_COMPLETION_SHADOW_SCHEMA)
        _schema_ready.add(key)


def _unit_state(has_deliverable: bool | None, n_run: int) -> str:
    if has_deliverable:
        return DELIVERABLE
    if n_run and n_run > 0:
        return NONDELIVERABLE
    return NONE


# ── fire-and-forget scheduling (the live-path-safe entry point) ──────────────────────────────────────
# A goal transition must NEVER await the shadow: `record_resolution_shadow` does pool I/O, and even a
# bounded `wait_for` can't cap asyncpg's shielded release-on-cancel, so an awaited shadow could stall
# the transition's return. So the seam SCHEDULES a detached task instead — it returns immediately and
# the observation runs independently. Backpressure (``_MAX_INFLIGHT``) drops observations rather than
# piling tasks up and starving the live path of pool connections (fail-open: it's a metric).
_inflight: set = set()
_MAX_INFLIGHT = 2          # bounded concurrent shadow DB ops → a stall can't occupy the whole pool
_SHADOW_TIMEOUT = 15.0     # a detached observer self-cancels after this, releasing its connection


async def _bounded_record(pool, goal_id, resolved_status, closure_path, owner_scope) -> None:
    """Run one observation under a timeout so a hung query can't hold a pool connection forever. This
    runs on a DETACHED task, so the timeout's cancellation is harmless to the live path (which never
    awaits it). Swallows everything — a detached task must not surface an unretrieved exception."""
    try:
        await asyncio.wait_for(
            record_resolution_shadow(pool, goal_id, resolved_status, closure_path=closure_path,
                                     owner_scope=owner_scope),
            timeout=_SHADOW_TIMEOUT)
    except Exception as e:  # noqa: BLE001
        log.debug("goal resolution shadow for #%s ended early (ignored): %s", goal_id, e)


def schedule_resolution_shadow(pool, goal_id: int, resolved_status: str, *, closure_path: str,
                               owner_scope: str | None = None) -> None:
    """Schedule (fire-and-forget) one shadow observation of a confirmed resolution on the running
    loop. Returns immediately; NEVER raises and NEVER blocks the caller. Drops the observation if
    ``_MAX_INFLIGHT`` are already running (bounded pool use) and self-cancels a stuck one after
    ``_SHADOW_TIMEOUT``. The task body swallows its own errors, so the detached task can't surface an
    unretrieved exception."""
    try:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return      # no running loop → nothing to schedule onto (never the async seam; this just
                        # stops a stray sync caller from building an un-awaited coroutine)
        if len(_inflight) >= _MAX_INFLIGHT:
            log.debug("goal resolution shadow: %d in flight — dropping observation for #%s",
                      len(_inflight), goal_id)
            return
        task = asyncio.ensure_future(
            _bounded_record(pool, goal_id, resolved_status, closure_path, owner_scope))
        _inflight.add(task)
        task.add_done_callback(_inflight.discard)
    except Exception as e:  # noqa: BLE001 — scheduling the observer must never affect resolution
        log.debug("goal resolution shadow scheduling for #%s failed (ignored): %s", goal_id, e)


async def record_resolution_shadow(
    pool, goal_id: int, resolved_status: str, *, closure_path: str,
    owner_scope: str | None = None, now: datetime | None = None,
) -> ShadowVerdict | None:
    """Observe one CONFIRMED resolution of ``goal_id`` to ``resolved_status`` and append a shadow row.
    A LEAF (no children) is judged on its OWN run evidence; a PARENT on its children's. Returns the
    verdict (or None if nothing was recorded). SHADOW ONLY — touches no goal. The CALLER gates this on
    ``config.settings.goal_completion_shadow`` and swallows errors (fail-open); this also guards
    itself so a direct call can't raise into a goal transition."""
    try:
        await ensure_schema(pool)
        async with pool.acquire() as conn:
            child_ids = [r["id"] for r in await conn.fetch(
                "SELECT id FROM symbol_goals WHERE parent_id = $1", goal_id)]
            if child_ids:
                basis, eval_ids = CHILD_SET, child_ids
            else:
                basis, eval_ids = OWN, [goal_id]
            rows = await conn.fetch(_UNITS_EVIDENCE_SQL, eval_ids)
            states = [_unit_state(r["has_deliverable"], r["n_run"]) for r in rows]
            v = evaluate_completion(resolved_status, states)
            await conn.execute(
                """
                INSERT INTO goal_completion_shadow
                    (goal_id, owner_scope, resolved_status, closure_path, evidence_basis,
                     evidence_verdict, agree, reason, n_units, n_deliverable, n_nondeliverable,
                     n_unknown, created_at)
                VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12, COALESCE($13, NOW()))
                """,
                goal_id, owner_scope, v.resolved_status, closure_path, basis, v.evidence, v.agree,
                v.reason, v.n_units, v.n_deliverable, v.n_nondeliverable, v.n_unknown, now,
            )
        return v
    except Exception as e:  # noqa: BLE001 — a shadow observation must NEVER break a goal transition
        log.debug("goal resolution shadow for #%s failed (ignored): %s", goal_id, e)
        return None


async def disagreement_stats(pool, *, owner_scope: str | None = None,
                             since: datetime | None = None) -> dict[str, int]:
    """Observability: counts of resolutions by evidence verdict (+ an ``agree`` / ``total`` summary
    and a direct/rollup split) — the `closes-without-evidence` disagreement-rate metric. ONE
    statement (one snapshot) so a concurrent append can't split the totals."""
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
            f"SELECT evidence_verdict, closure_path, agree, count(*) AS n FROM goal_completion_shadow"
            f"{where} GROUP BY evidence_verdict, closure_path, agree", *args)
    out: dict[str, int] = {}
    total = agree = direct = rollup = 0
    for r in rows:
        out[r["evidence_verdict"]] = out.get(r["evidence_verdict"], 0) + r["n"]
        total += r["n"]
        if r["agree"]:
            agree += r["n"]
        if r["closure_path"] == DIRECT:
            direct += r["n"]
        elif r["closure_path"] == ROLLUP:
            rollup += r["n"]
    out["_total"] = total
    out["_agree"] = agree
    out["_direct"] = direct
    out["_rollup"] = rollup
    return out


async def stranded_parents(pool, *, owner_scope: str | None = None) -> int:
    """Companion metric: OPEN parents whose children are ALL terminal but that never closed — the
    rollup-that-didn't-fire leak (a goal 'holding its breath'). The flip side of a missing shadow
    row: a close that should have happened and didn't. CAVEAT: this raw count also includes
    intentionally rollup-EXEMPT standing goals (PROTECT-frame / obligation / quest-root), which are
    *designed* not to auto-close from child status — so read it as 'open parents with all children
    terminal', and net those out when attributing it to a rollup bug."""
    clause = ""
    args: list = []
    if owner_scope is not None:
        args.append(owner_scope)
        clause = f" AND p.owner_agent = ${len(args)}"
    async with pool.acquire() as conn:
        return int(await conn.fetchval(
            f"""
            SELECT count(*) FROM (
              SELECT p.id
              FROM symbol_goals p JOIN symbol_goals c ON c.parent_id = p.id
              WHERE p.status IN ('active','pending','decomposed','pursuing'){clause}
              GROUP BY p.id
              HAVING count(c.*) = count(c.*) FILTER (
                  WHERE c.status IN ('achieved','failed','abandoned'))
            ) s
            """, *args) or 0)
