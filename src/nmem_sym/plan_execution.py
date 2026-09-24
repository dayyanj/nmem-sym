"""G2b plan-step execution — the sym-side step STATE MACHINE (T033, slice 1).

A validated plan (``goal_plans`` + ``goal_plan_steps``, written by :mod:`planning`) was never
executed: nothing advanced ``goal_plan_steps.state`` past ``pending`` or moved ``goal_plans.state``
past ``accepted``, so a planned goal was improvised from its objective instead of pursued by its
BOUND STEPS. This module is the state machine the host ``PlanStepExecutor`` drives to walk a plan:

    advance_ready_steps → next_ready_step → claim_step → complete_step / block_step
    (plan-level) mark_plan_executing → plan_progress → mark_plan_terminal

Execution model (design decision 2026-09-24): **LLM-per-step**. The host runs each step's
``requirement`` / ``invocation.expected_effect`` through the LLM tool-executor; a step's
``actuator`` / ``capability_id`` / ``expected_hash`` are planner HINTS, not execution bindings. So
this module only sequences the step lifecycle + ``depends_on`` gating; it does not dispatch actuators.

Owner scoping rides on the parent goal (``goal_plan_steps`` carries no owner column). A caller
resolves ``plan_for_goal`` for a goal it already claimed for its owner, then drives that plan_id.
All functions are best-effort and fail-open — a hiccup returns ``None`` / ``[]`` / ``False`` rather
than crashing a pursuit.

State machines:
  goal_plan_steps.state : pending → ready → running → done | failed | blocked
  goal_plans.state      : accepted → executing → done | failed
"""
from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass

log = logging.getLogger(__name__)


@dataclass
class Step:
    """One plan step the host executor is about to run (LLM-per-step)."""
    id: int
    step_index: int
    requirement: str
    actuator: str
    invocation: dict          # {args, expected_effect}
    expected_hash: str
    depends_on: list[int]
    state: str
    attempts: int

    @property
    def expected_effect(self) -> str:
        return (self.invocation or {}).get("expected_effect", "") or ""


_STEP_COLS = ("id, step_index, requirement, actuator, invocation, expected_hash, "
              "depends_on, state, attempts")

# Blocking propagates one dependency LEVEL per UPDATE (a statement sees only its snapshot), so a
# dead chain A→B→C needs repeated passes. Bounded by the DAG depth ≤ step count; 64 is a safe cap far
# above goal_plan_max_steps that also backstops a malformed depends_on cycle (which simply can't grow
# the blocked set, so the loop still terminates).
_MAX_BLOCK_PASSES = 64


def _rows_affected(command_tag: str) -> int:
    """Row count from an asyncpg command tag like ``"UPDATE 3"`` (0 if unparseable)."""
    try:
        return int((command_tag or "").split()[-1])
    except (ValueError, IndexError):
        return 0


def _row_to_step(row) -> Step:
    inv = row["invocation"]
    if isinstance(inv, str):
        try:
            inv = json.loads(inv)
        except (ValueError, TypeError):
            inv = {}
    return Step(
        id=row["id"], step_index=row["step_index"], requirement=row["requirement"] or "",
        actuator=row["actuator"] or "", invocation=inv or {},
        expected_hash=row["expected_hash"] or "", depends_on=list(row["depends_on"] or []),
        state=row["state"], attempts=row["attempts"],
    )


async def plan_for_goal(pool, goal_id: int) -> int | None:
    """The live plan id for a goal — the most recent ``accepted``/``executing`` plan (a superseded
    or terminal plan is ignored). None if the goal has no runnable plan or on error."""
    try:
        return await pool.fetchval(
            "SELECT id FROM goal_plans WHERE goal_id = $1 AND state IN ('accepted','executing') "
            "ORDER BY created_at DESC LIMIT 1", goal_id)
    except Exception as e:  # noqa: BLE001 — a missing table / hiccup ⇒ no plan, not a crash
        log.debug("plan_for_goal(%s) failed: %s", goal_id, e)
        return None


async def advance_ready_steps(pool, plan_id: int) -> None:
    """Fold ``depends_on`` gating into the step states for a plan (idempotent, safe to call each
    cycle): a ``pending`` step whose dependencies are all ``done`` becomes ``ready``; a ``pending``
    step with a ``failed``/``blocked`` dependency becomes ``blocked`` (it can never run). A step
    with an empty ``depends_on`` has no unmet dependency, so it goes ``ready`` immediately."""
    try:
        # BLOCK first, to a FIXPOINT: a pending step with a dead dependency (failed OR blocked) can't
        # run, so it too is blocked. One UPDATE only sees its own snapshot, so a chain A→B→C where A
        # failed would block B but NOT the B→C dependent in the same statement — leaving C pending and
        # the plan wrongly non-terminal. Repeat until no row changes so the WHOLE dead subtree blocks
        # and plan_outcome can see the plan is unrunnable. Blocked steps are excluded from ready below.
        for _ in range(_MAX_BLOCK_PASSES):
            tag = await pool.execute(
                """
                UPDATE goal_plan_steps s SET state = 'blocked', updated_at = NOW()
                WHERE s.plan_id = $1 AND s.state = 'pending'
                  AND EXISTS (SELECT 1 FROM goal_plan_steps d
                              WHERE d.plan_id = $1 AND d.step_index = ANY(s.depends_on)
                                AND d.state IN ('failed','blocked'))
                """, plan_id)
            if _rows_affected(tag) == 0:
                break
        # READY: a pending step with NO not-yet-done dependency (empty deps qualify) is dispatchable.
        await pool.execute(
            """
            UPDATE goal_plan_steps s SET state = 'ready', updated_at = NOW()
            WHERE s.plan_id = $1 AND s.state = 'pending'
              AND NOT EXISTS (SELECT 1 FROM goal_plan_steps d
                              WHERE d.plan_id = $1 AND d.step_index = ANY(s.depends_on)
                                AND d.state <> 'done')
            """, plan_id)
    except Exception as e:  # noqa: BLE001
        log.debug("advance_ready_steps(%s) failed: %s", plan_id, e)


async def next_ready_step(pool, plan_id: int) -> Step | None:
    """The lowest-index ``ready`` step for a plan (call :func:`advance_ready_steps` first). None if
    no step is ready (plan may be complete, blocked, or waiting on in-flight deps) or on error."""
    try:
        row = await pool.fetchrow(
            f"SELECT {_STEP_COLS} FROM goal_plan_steps "
            "WHERE plan_id = $1 AND state = 'ready' ORDER BY step_index ASC LIMIT 1", plan_id)
        return _row_to_step(row) if row else None
    except Exception as e:  # noqa: BLE001
        log.debug("next_ready_step(%s) failed: %s", plan_id, e)
        return None


async def claim_step(pool, step_id: int) -> bool:
    """Atomically claim a ``ready`` step for execution (``ready → running``, ``attempts += 1``). One
    statement, so two concurrent walkers can't both claim it. Returns True iff this call transitioned
    the row (False if already claimed/terminal or on error)."""
    try:
        got = await pool.fetchval(
            "UPDATE goal_plan_steps SET state = 'running', attempts = attempts + 1, updated_at = NOW() "
            "WHERE id = $1 AND state = 'ready' RETURNING id", step_id)
        return got is not None
    except Exception as e:  # noqa: BLE001
        log.debug("claim_step(%s) failed: %s", step_id, e)
        return False


async def complete_step(pool, step_id: int, *, ok: bool) -> None:
    """Close a ``running`` step: ``running → done`` when ``ok`` (the expected effect was judged
    achieved), else ``running → failed``. No-op if the row isn't running (idempotent)."""
    try:
        await pool.execute(
            "UPDATE goal_plan_steps SET state = $2, updated_at = NOW() "
            "WHERE id = $1 AND state = 'running'", step_id, "done" if ok else "failed")
    except Exception as e:  # noqa: BLE001
        log.debug("complete_step(%s, ok=%s) failed: %s", step_id, ok, e)


async def block_step(pool, step_id: int) -> None:
    """Mark a step ``blocked`` (e.g. its plan was found stale before running it). Moves a
    pending/ready/running row to ``blocked``; no-op if already terminal."""
    try:
        await pool.execute(
            "UPDATE goal_plan_steps SET state = 'blocked', updated_at = NOW() "
            "WHERE id = $1 AND state IN ('pending','ready','running')", step_id)
    except Exception as e:  # noqa: BLE001
        log.debug("block_step(%s) failed: %s", step_id, e)


async def plan_progress(pool, plan_id: int) -> dict[str, int]:
    """Step-state histogram for a plan: ``{pending, ready, running, done, failed, blocked, total}``
    (missing states are 0). Empty-ish ``{total: 0}`` on error."""
    counts = {s: 0 for s in ("pending", "ready", "running", "done", "failed", "blocked")}
    try:
        rows = await pool.fetch(
            "SELECT state, COUNT(*) AS n FROM goal_plan_steps WHERE plan_id = $1 GROUP BY state",
            plan_id)
    except Exception as e:  # noqa: BLE001
        log.debug("plan_progress(%s) failed: %s", plan_id, e)
        return {**counts, "total": 0}
    for r in rows:
        counts[r["state"]] = counts.get(r["state"], 0) + r["n"]
    counts["total"] = sum(counts.values())
    return counts


def plan_outcome(progress: dict[str, int]) -> str | None:
    """Terminal verdict for a plan from its step histogram, or None while it is still runnable:
      • ``done``   — every step is ``done``;
      • ``failed`` — no step can still make progress (none pending/ready/running) AND at least one
        step is ``failed``/``blocked``;
      • ``None``   — a step is still pending/ready/running (keep walking), or the plan has no steps.
    """
    total = progress.get("total", 0)
    if total <= 0:
        return None
    if progress.get("done", 0) == total:
        return "done"
    in_flight = progress.get("pending", 0) + progress.get("ready", 0) + progress.get("running", 0)
    if in_flight == 0 and (progress.get("failed", 0) + progress.get("blocked", 0)) > 0:
        return "failed"
    return None


async def mark_plan_executing(pool, plan_id: int) -> None:
    """Move a plan ``accepted → executing`` when its first step is claimed. Idempotent no-op once
    executing/terminal."""
    try:
        await pool.execute(
            "UPDATE goal_plans SET state = 'executing' WHERE id = $1 AND state = 'accepted'", plan_id)
    except Exception as e:  # noqa: BLE001
        log.debug("mark_plan_executing(%s) failed: %s", plan_id, e)


async def mark_plan_terminal(pool, plan_id: int, *, ok: bool) -> None:
    """Close a plan ``accepted|executing → done`` (ok) or ``failed``. Idempotent no-op if already
    terminal."""
    try:
        await pool.execute(
            "UPDATE goal_plans SET state = $2 WHERE id = $1 AND state IN ('accepted','executing')",
            plan_id, "done" if ok else "failed")
    except Exception as e:  # noqa: BLE001
        log.debug("mark_plan_terminal(%s, ok=%s) failed: %s", plan_id, ok, e)


# A plan has ≤ goal_plan_max_steps steps; the walk consumes one ready step per iteration, so this
# cap only backstops a degenerate never-terminalizing step (defensive) — well above any real plan.
_MAX_STEPS_PER_WALK = 64


async def reset_running_step(pool, step_id: int) -> None:
    """Hand one ``running`` step back to ``ready`` (a walk was cancelled mid-step). Best-effort; runs
    during cancellation cleanup, so it must not raise."""
    try:
        await pool.execute(
            "UPDATE goal_plan_steps SET state = 'ready', updated_at = NOW() "
            "WHERE id = $1 AND state = 'running'", step_id)
    except Exception as e:  # noqa: BLE001
        log.debug("reset_running_step(%s) failed: %s", step_id, e)


async def recover_stranded_steps(pool, plan_id: int) -> None:
    """Reset any ``running`` step back to ``ready`` so a plan can resume after a walk was killed
    mid-step (process crash, hard cancel). Pursuit serialises access to a goal's plan (GoalPursuit
    claims the goal atomically before executing, and a walk runs its steps sequentially), so at the
    START of a walk no step is *legitimately* running — a ``running`` row is a leftover from a walk
    that died before it could complete the step. Without this, a stranded step is never re-selected
    (``next_ready_step`` only takes ``ready``) and ``plan_outcome`` stays ``None`` forever."""
    try:
        await pool.execute(
            "UPDATE goal_plan_steps SET state = 'ready', updated_at = NOW() "
            "WHERE plan_id = $1 AND state = 'running'", plan_id)
    except Exception as e:  # noqa: BLE001
        log.debug("recover_stranded_steps(%s) failed: %s", plan_id, e)


async def walk_plan(pool, goal_id: int, *, run_step, judge_effect) -> dict:
    """G2b orchestration (LLM-per-step): walk ``goal_id``'s validated plan, running each ready step
    and grading it, advancing the step + plan state machines accordingly.

    ``run_step(step)`` (host callback) runs the step's requirement via the executor and returns an
    opaque outcome; ``judge_effect(step, outcome)`` (host callback) classifies it as one of:
      * ``"done"``  — the expected effect was achieved → step ``done``;
      * ``"failed"``— it ran but did not achieve → step ``failed`` (dependents block);
      * ``"infra"`` — the executor could not run it at all (sandbox down/busy/disabled) → the step is
        handed BACK to ``ready`` and the walk STOPS, leaving the plan runnable so pursuit retries it
        next cycle (NOT a failure — it must not burn the goal's attempt budget or block dependents).
    A callback that raises is a step FAILURE (not a plan crash); a cancellation resets the step and
    propagates.

    Returns ``{planned, verified, verdict, progress, ran}``. ``planned=False`` (goal has no runnable
    plan) tells the caller to fall back to generic objective pursuit. A ``None`` verdict means the
    plan is still runnable (an infra deferral, or the walk cap hit mid-flight) — the caller should
    DEFER, not fail. The plan is terminalized only on a real verdict; otherwise it stays
    ``executing`` to resume. Best-effort — the step functions are individually fail-open."""
    plan_id = await plan_for_goal(pool, goal_id)
    if plan_id is None:
        return {"planned": False, "verified": False, "verdict": None, "progress": {}, "ran": 0}
    await recover_stranded_steps(pool, plan_id)     # resume a step a prior crashed/cancelled walk left
    await mark_plan_executing(pool, plan_id)
    ran = 0
    for _ in range(_MAX_STEPS_PER_WALK):
        await advance_ready_steps(pool, plan_id)
        step = await next_ready_step(pool, plan_id)
        if step is None:
            break                                   # complete, blocked, or waiting on in-flight deps
        if not await claim_step(pool, step.id):
            continue                                # a concurrent walker took it; re-select
        ran += 1
        try:
            outcome = await run_step(step)
            status = await judge_effect(step, outcome)   # "done" | "failed" | "infra"
        except asyncio.CancelledError:
            # Shutdown mid-step: hand the claimed step back to 'ready' so the next walk resumes it,
            # then propagate the cancel (CancelledError is a BaseException — it must NOT be swallowed
            # by the `except Exception` below, and the step must not be left stranded 'running').
            await reset_running_step(pool, step.id)
            raise
        except Exception as e:  # noqa: BLE001 — a crashing step is a step failure, not a plan crash
            log.warning("walk_plan: step %s (%s) run/judge raised: %s", step.id, step.actuator, e)
            status = "failed"
        if status == "infra":
            # The executor couldn't run this step (e.g. the sandbox is down/busy) — NOT a failure.
            # Hand it back to 'ready' and STOP the walk; the plan stays runnable (a ready step ⇒
            # verdict None), so the caller DEFERS and pursuit retries next cycle without charging a
            # failure or blocking the step's dependents.
            await reset_running_step(pool, step.id)
            log.info("walk_plan: goal %s step %s deferred (infra) — resuming next cycle",
                     goal_id, step.id)
            break
        await complete_step(pool, step.id, ok=(status == "done"))
    else:
        log.warning("walk_plan: goal %s plan %s hit the %d-step walk cap",
                    goal_id, plan_id, _MAX_STEPS_PER_WALK)
    progress = await plan_progress(pool, plan_id)
    verdict = plan_outcome(progress)
    if verdict is not None:
        await mark_plan_terminal(pool, plan_id, ok=(verdict == "done"))
    return {"planned": True, "verified": verdict == "done", "verdict": verdict,
            "progress": progress, "ran": ran}
