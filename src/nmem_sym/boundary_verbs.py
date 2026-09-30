"""Curated plasticity — the boundary / feasibility OVERRIDE verbs (Phase B of
``docs/plasticity-deliberate-inhibit-scope.md``).

The **L2 layer**: an agent's deliberate lever over the DURABLE self-limits that wall its behaviour but are
NOT graph edges — the boundary give-up topics (``symbol_giveup_topics``: ``auth:web_fetch`` /
``net:unreachable`` / ``fs:outside-roots`` …) and the immutable feasibility ledger's
``unsupported: capability-gap`` verdicts (``goal_feasibility_assessments``). These are exactly the stores
that fixated Timmy — a mis-labelled fetch-404 became a phantom ``auth:web_fetch`` wall, which suppressed the
topic AND stamped an ``unsupported`` verdict that drove a tree of ungroundable "Acquire capability" goals.
``deprioritise_path`` cannot reach any of this (there is no edge); these verbs can.

  * :func:`lift_boundary` — the agent has VERIFIED a wall is false ("web_fetch needs no auth"): drop the
    boundary's futility counter AND lift the topic suppression, so previously-given-up topics can be pursued
    again. Reuses :func:`giveup.clear_boundary` (the "boundary recovered" primitive) — reversible in spirit:
    the wall re-arms only if the failure genuinely recurs.
  * :func:`list_boundaries` — read-only: which walls does the agent currently believe in? (the introspection
    Timmy had to do by hand in raw SQL). Reuses :func:`giveup.active_giveups`.
  * :func:`reopen_goal` — supersede an ``unsupported`` feasibility verdict with an ``unknown`` (defer, never
    self-limit — §23.6) and re-activate the goal for re-assessment. Owner-scoped; FAIL-CLOSED on a
    PROTECT/obligation goal; reversible (re-assessment re-walls a genuine block via ``next_assessment_at``).

Pure ``pool``-level coroutines; the gated MUTATING ``Action`` wrappers live in
``nmem.agent_core.plasticity_tools``.
"""
from __future__ import annotations

import json
import logging

log = logging.getLogger(__name__)


class ProtectedGoalRefusal(Exception):
    """reopen_goal refused because the goal is PROTECT/obligation (its lifecycle isn't agent-relitigable)."""


async def lift_boundary(pool, *, owner: str | None, boundary_key: str) -> dict:
    """Lift a boundary the agent has judged FALSE: clear its futility counter and delete its topic
    suppression rows (via :func:`giveup.clear_boundary`), so goals on those topics can be minted/pursued
    again. Returns what was lifted, or ``no_such_boundary`` if the agent believed in a wall that wasn't
    actually there (so the tool can say so honestly)."""
    from . import giveup
    boundary_key = (boundary_key or "").strip()
    if not boundary_key:
        return {"ok": False, "reason": "no_boundary_key"}
    count = await giveup.boundary_failure_count(pool, owner=owner, boundary_key=boundary_key)
    topics = [b for b in await giveup.active_giveups(pool, owner=owner)
              if b.get("boundary_key") == boundary_key]
    if count == 0 and not topics:
        return {"ok": False, "reason": "no_such_boundary", "boundary_key": boundary_key}
    await giveup.clear_boundary(pool, owner=owner, boundary_key=boundary_key)
    log.info("[boundary_verbs] lift_boundary %r (owner=%s): counter %d, %d topic(s) lifted",
             boundary_key, owner, count, len(topics))
    return {"ok": True, "boundary_key": boundary_key,
            "cleared_failure_count": count, "lifted_topics": len(topics)}


async def list_boundaries(pool, *, owner: str | None) -> dict:
    """Read-only: the non-lapsed boundary walls this agent currently believes in (boundary_key +
    representative_objective + seen_count + expiry). What the agent introspects before lifting one."""
    from . import giveup
    rows = await giveup.active_giveups(pool, owner=owner)
    out = []
    for r in rows:
        out.append({
            "boundary_key": r.get("boundary_key"),
            "objective": r.get("representative_objective"),
            "seen_count": r.get("seen_count"),
            "expires_at": str(r.get("expires_at")) if r.get("expires_at") is not None else None,
        })
    return {"boundaries": out, "count": len(out)}


async def reopen_goal(pool, *, owner: str | None, goal_id: int, reason: str = "") -> dict:
    """Re-open a goal the execution kernel marked ``unsupported`` (capability-gap) when the agent judges
    that verdict confabulated. Appends a superseding ``unknown`` feasibility assessment (defer, never
    self-limit) and flips the goal back to actionable (``pending``/``plan_state='none'``, impasse reset) so
    it is re-assessed and re-pursued. Owner-scoped; FAIL-CLOSED on a PROTECT/obligation goal. Reversible:
    if the wall is real, re-assessment/pursuit re-walls it."""
    from . import goals as _goals
    row = await pool.fetchrow(
        "SELECT id, status, owner_agent, source_type, source_ref, objective FROM symbol_goals WHERE id=$1",
        int(goal_id))
    if row is None:
        return {"ok": False, "reason": "no_such_goal", "goal_id": int(goal_id)}
    # Owner scope: an agent may only re-open its OWN goal (mirrors manage_goal's owner guard).
    if owner is not None and (row["owner_agent"] or None) not in (None, owner):
        return {"ok": False, "reason": "not_owner", "goal_id": int(goal_id)}
    sref = row["source_ref"]
    if isinstance(sref, str):
        try:
            sref = json.loads(sref)
        except (ValueError, TypeError):
            sref = {}
    if not isinstance(sref, dict):
        sref = {}
    if sref.get("frame") == "PROTECT" or row["source_type"] == "obligation":
        raise ProtectedGoalRefusal(
            f"goal #{goal_id} is PROTECT/obligation — its feasibility isn't agent-relitigable.")
    agent_id = row["owner_agent"] or (owner or "")
    # Append the superseding 'unknown' verdict (chains supersedes_id off the latest assessment).
    latest = await pool.fetchval(
        "SELECT id FROM goal_feasibility_assessments WHERE goal_id=$1 ORDER BY created_at DESC, id DESC LIMIT 1",
        int(goal_id))
    requirements = [{
        "requirement_id": "agent-override",
        "text": (reason or "agent judged the prior unsupported verdict confabulated")[:300],
        "bucket": "unknown",
        "basis": "agent-override",
        "reason_class": "override",
        "what_would_unblock": "",
        "evidence": {},
    }]
    try:
        fingerprint = await _goals._feasibility_fingerprint(pool, agent_id or None)
        await _goals._write_assessment(
            pool, goal_id=int(goal_id), agent_id=agent_id or "", verdict="unknown",
            requirements=requirements, confidence=0.0, fingerprint=fingerprint,
            supersedes_id=int(latest) if latest is not None else None,
            reassess_interval_s=None, assessor_version="agent-override")
    except Exception as e:  # noqa: BLE001 — the status flip is the load-bearing part; ledger write is audit
        log.warning("[boundary_verbs] reopen_goal assessment write failed for #%s: %s", goal_id, e)
    # Re-activate: only from a terminal/parked state; owner-scoped; clear the impasse + plan parking.
    res = await pool.execute(
        """UPDATE symbol_goals
              SET status='pending', impasse_cycles=0, impasse_type=NULL,
                  resolved_at=NULL, updated_at=NOW(),
                  plan_state = CASE WHEN plan_state IN ('deferred','blocked') THEN 'none' ELSE plan_state END
            WHERE id=$1
              AND status IN ('failed','abandoned','pending','active','decomposed')
              AND ($2::text IS NULL OR owner_agent IS NULL OR owner_agent = $2)""",
        int(goal_id), owner)
    n = int(res.rsplit(" ", 1)[-1]) if res else 0
    log.info("[boundary_verbs] reopen_goal #%s (owner=%s): reactivated=%d", goal_id, owner, n)
    return {"ok": n > 0, "goal_id": int(goal_id), "reactivated": n,
            "objective": (row["objective"] or "")[:80]}


async def inhibit_pursuit(pool, *, owner: str | None, goal_id: int, hours: float = 24.0,
                          cascade: bool = True) -> dict:
    """Break an in-flight PURSUIT stuck in a re-mint loop (Michelle's ask, Phase C1+C2): terminalize the
    goal AND wall its topic so the producer stops re-minting it. The topic wall — not concern suspension —
    is the durable lever: concerns are minted fresh per signal, so suppressing the stable TOPIC is what
    actually quiets the loop (this is why the existing ``inhibit`` verb, which parks one ephemeral concern,
    can't reach a pursuit). Reversible: the wall is TTL'd (``boundary_key='inhibit_pursuit:<goal_id>'``) and
    liftable early via :func:`lift_boundary`. Owner-scoped; FAIL-CLOSED on a PROTECT/obligation goal.

    Closes the CROSS-CYCLE loop (terminalize + suppress re-mint). A goal currently mid-execution in the
    nmem-act executor is additionally signalled by the C3 cooperative cancel flag (see
    ``nmem_act.pursuit_cancel``); here we return the topic key so the caller can raise that flag."""
    from . import giveup
    row = await pool.fetchrow(
        "SELECT id, status, owner_agent, source_type, source_ref, objective, parent_id "
        "FROM symbol_goals WHERE id=$1", int(goal_id))
    if row is None:
        return {"ok": False, "reason": "no_such_goal", "goal_id": int(goal_id)}
    if owner is not None and (row["owner_agent"] or None) not in (None, owner):
        return {"ok": False, "reason": "not_owner", "goal_id": int(goal_id)}
    sref = row["source_ref"]
    if isinstance(sref, str):
        try:
            sref = json.loads(sref)
        except (ValueError, TypeError):
            sref = {}
    if not isinstance(sref, dict):
        sref = {}
    if sref.get("frame") == "PROTECT" or row["source_type"] == "obligation":
        raise ProtectedGoalRefusal(f"goal #{goal_id} is PROTECT/obligation — inhibit refuses to abandon it.")
    # 1) Terminalize (claim: only while still open + ours) — mirrors give_up's abandon effects.
    claimed = await pool.fetchrow(
        "UPDATE symbol_goals SET status='abandoned', "
        "plan_state = CASE WHEN plan_state='executing' THEN 'failed' ELSE plan_state END, "
        "resolved_at=now(), updated_at=now() "
        "WHERE id=$1 AND ($2::text IS NULL OR owner_agent IS NULL OR owner_agent=$2) "
        "AND status IN ('pending','active','decomposed','pursuing') RETURNING id",
        int(goal_id), owner)
    if claimed is None:
        now_status = await pool.fetchval("SELECT status FROM symbol_goals WHERE id=$1", int(goal_id))
        return {"ok": False, "reason": "not_open", "goal_id": int(goal_id), "status": now_status}
    # 2) Wall the topic so the producer stops re-minting (durable across ephemeral concerns). TTL from
    #    hours (min 1 day — record_giveup_topic's TTL granularity is days; sub-day inhibits round up).
    boundary_key = f"inhibit_pursuit:{goal_id}"
    walled = False
    temb = sref.get("target_emb")
    ttl_days = max(1, round(float(hours) / 24.0))
    if temb:
        try:
            walled = await giveup.record_giveup_topic(
                pool, owner=owner, boundary_key=boundary_key,
                topic_emb=temb, objective=(row["objective"] or ""), ttl_days=ttl_days)
        except Exception as e:  # noqa: BLE001 — walling is best-effort; the abandon still stands
            log.debug("[boundary_verbs] inhibit_pursuit topic wall failed for #%s: %s", goal_id, e)
    # 3) Cascade to open non-protected children (a max_steps thrash spawns Establish: children).
    n_children = 0
    if cascade:
        try:
            res = await pool.execute(
                "UPDATE symbol_goals SET status='abandoned', resolved_at=now(), updated_at=now() "
                "WHERE parent_id=$1 AND ($2::text IS NULL OR owner_agent IS NULL OR owner_agent=$2) "
                "AND status IN ('pending','active','decomposed') "
                "AND source_ref->>'frame' IS DISTINCT FROM 'PROTECT' AND source_type <> 'obligation'",
                int(goal_id), owner)
            n_children = int((res or "UPDATE 0").split()[-1])
        except Exception as e:  # noqa: BLE001 — cascade is best-effort
            log.debug("[boundary_verbs] inhibit_pursuit cascade failed for #%s: %s", goal_id, e)
    log.info("[boundary_verbs] inhibit_pursuit #%s (owner=%s): walled=%s children=%d ttl=%dd",
             goal_id, owner, walled, n_children, ttl_days)
    return {"ok": True, "goal_id": int(goal_id), "boundary_key": boundary_key, "walled": walled,
            "ttl_days": ttl_days, "children_abandoned": n_children, "objective": (row["objective"] or "")[:80]}
