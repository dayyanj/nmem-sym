"""Stage A — failure post-mortem distillation.

Episodes record *that* an action failed (``symbol_episodes``) and — since Phase 0 —
carry the *evidence* the experiential sink used to drop (the true status, error, the
runner-stamped block provenance, the verifier's reason, the attempted strategy).
Neither says *why* it failed or what to do about it. This module is the reasoning
step that closes that gap: over recent failing episodes that haven't been analysed
yet, an LLM distils a transferable lesson — root cause, how to recover, how to avoid
it next time, and a remedy *class* — into ``symbol_failures`` (whose
``recovery_action``/``preventative_rule`` slots were designed for "later distillation"
and were, until now, always empty).

It runs as a graph-independent, gain-budgeted dreamstate step. Idempotent: it only
considers episodes with ``postmortem_at IS NULL`` and stamps that column on
completion, so a re-run never re-distils the same episode.

Gated by ``NMEM_SYM_POSTMORTEM_MODE``:
- ``off``    — no-op (default; byte-identical).
- ``canary`` — distil + log the lesson it *would* write; write nothing (still stamps
  ``postmortem_at`` so it doesn't re-spend LLM budget every cycle).
- ``active`` — write the lesson into ``symbol_failures`` (requires + coerces
  ``failure_memory_enabled``; see config validator).

SAFETY: a *governance* block (the autonomy gate / approval denied a capability the
agent otherwise has — Phase 0 stamps ``block_kind='governance'``) is NOT a capability
gap. Its ``failure_class`` is forced to ``policy_blocked`` *structurally* (never the
LLM's call) so a later remedy stage can never try to acquire a way around a guardrail.
"""
from __future__ import annotations

import json
import logging

from nmem_sym import config

log = logging.getLogger(__name__)

# The remedy taxonomy Stage B will branch on. `policy_blocked` is the governance-block
# class (never a capability gap); the rest are genuine failures/gaps.
FAILURE_CLASSES = (
    "external_precondition",  # an unmet external requirement (login/credential/etc.)
    "missing_capability",     # no owned tool can do this at all
    "wrong_strategy",         # the tools were adequate; the approach was not
    "transient_infra",        # a flaky/temporary infra fault; just retry
    "goal_ill_posed",         # the objective itself is unachievable/underspecified
    "policy_blocked",         # a governance/approval denial — respect it, do NOT acquire around it
)

_EPISODE_COLS = ("id, proposal_id, source, action_type, goal_id, status, "
                 "outcome_status, actual_outcome, error_text, block_kind, "
                 "verification_reason, attempted_strategy")

# Unscoped (no owner given → single-agent/legacy graph: distil all undistilled failures).
# Phase B.1 — deterministic remedy classification from failure_class. RECORDED for
# observation (symbol_failures.remedy); the ACTIONS (goal mutation) are Phase B.2, separately
# gated. Vocabulary mirrors the design's Stage B:
#   retry_differently — same tools, new approach (re-plan the goal with the lesson).
#   workaround        — a different OWNED capability achieves it (needs judgement → not
#                       deterministically derivable from one class; reserved for Phase B.2 LLM).
#   capability_gap    — no owned tool can do this → Stage C acquisition (Phase C).
#   abandon           — the objective is ill-posed/unobtainable.
#   respect_policy    — a governance denial; surface it, NEVER acquire around it.
REMEDY_FOR_CLASS = {
    "external_precondition": "capability_gap",
    "missing_capability": "capability_gap",
    "wrong_strategy": "retry_differently",
    "transient_infra": "retry_differently",
    "goal_ill_posed": "abandon",
    "policy_blocked": "respect_policy",
}

# WS3 (drive wheel-spin): the autonomy gate's denial grammar (nmem-act autonomy.py / chat_tools.py).
# A TIGHT set so an agent's prose ABOUT allowlists can't trip the reclassify guard below.
_GATE_DENIAL_PHRASES = (
    "not in allowlist",
    "denylisted",
    "not permitted right now",
    "blocked under read_only autonomy",
)


def _looks_like_gate_denial(ep: dict) -> bool:
    """True if a failing episode is an autonomy-gate denial (structured stamp or tight phrase)."""
    if (ep.get("block_kind") or "") == "governance":
        return True
    blob = f"{ep.get('actual_outcome') or ''} {ep.get('error_text') or ''}".lower()
    return any(p in blob for p in _GATE_DENIAL_PHRASES)


_SELECT_UNDISTILLED_SQL = f"""
SELECT {_EPISODE_COLS}
FROM symbol_episodes
WHERE status IN ('failure', 'error') AND postmortem_at IS NULL
ORDER BY created_at DESC
LIMIT $1
"""

# Owner-scoped (shared graph): distil only THIS agent's failures. Legacy rows with a NULL
# owner_agent are intentionally excluded — they predate owner tagging and must not be
# attributed to whoever happens to run the cycle.
_SELECT_OWNED_SQL = f"""
SELECT {_EPISODE_COLS}
FROM symbol_episodes
WHERE status IN ('failure', 'error') AND postmortem_at IS NULL AND owner_agent = $2
ORDER BY created_at DESC
LIMIT $1
"""

_STAMP_SQL = "UPDATE symbol_episodes SET postmortem_at = NOW() WHERE id = $1"

_SCHEMA = {
    "type": "object",
    "properties": {
        "reason_failed": {"type": "string"},
        "recovery_action": {"type": "string"},
        "preventative_rule": {"type": "string"},
        "failure_class": {"type": "string", "enum": list(FAILURE_CLASSES)},
    },
    # ALL required: the whole point of Stage A is to FILL recovery_action /
    # preventative_rule (the historically-empty slots). Left optional, the model returns
    # them empty (observed on Gemma) — so the schema forces them.
    "required": ["reason_failed", "recovery_action", "preventative_rule", "failure_class"],
}

_SYSTEM = (
    "You are a failure post-mortem analyst for an autonomous agent. Given ONE failed "
    "action attempt and its evidence, distil a transferable lesson. Find the ROOT cause "
    "(not the surface error text). Be honest, specific, and terse; do NOT be optimistic. "
    "Classify the failure into exactly one class:\n"
    "- external_precondition: an unmet external requirement blocked it (a login, "
    "credential, account, verification, quota).\n"
    "- missing_capability: the agent has no tool that could do this at all.\n"
    "- wrong_strategy: the tools were adequate but the approach was wrong; a different "
    "attempt with the SAME tools could work.\n"
    "- transient_infra: a temporary/flaky infrastructure fault; a plain retry may work.\n"
    "- goal_ill_posed: the objective itself is unachievable or underspecified.\n"
    "recovery_action = the single best next thing to try. preventative_rule = a short "
    "rule to avoid this next time. Output JSON only."
)


def _build_user_prompt(ep: dict, analogous: list) -> str:
    parts = [
        f"Action type: {ep.get('action_type') or '(unknown)'}",
        f"Attempted strategy: {ep.get('attempted_strategy') or ep.get('action_type') or '(unknown)'}",
        f"Goal id: {ep.get('goal_id')}" if ep.get("goal_id") is not None else "Goal: (none — drive-sourced)",
        f"Outcome status: {ep.get('outcome_status') or ep.get('status')}",
        f"What happened: {ep.get('actual_outcome') or '(no detail)'}",
    ]
    if ep.get("error_text"):
        parts.append(f"Error: {ep['error_text']}")
    if ep.get("verification_reason"):
        parts.append(f"Verifier reason: {ep['verification_reason']}")
    if analogous:
        prior = "; ".join(
            f"[{a.reason_failed or a.failure_signature}]"
            + (f" → recover: {a.recovery_action}" if a.recovery_action else "")
            for a in analogous[:3])
        parts.append(f"Prior analogous failures: {prior}")
    parts.append("Distil the lesson as JSON.")
    return "\n".join(parts)


async def _distill_one(ep: dict, analogous: list, *, backends, model, timeout_s: float) -> dict | None:
    """One LLM call → the distilled lesson dict, or None on any failure (fail-open)."""
    import httpx
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                f"{backends[0]}/chat/completions",
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": _SYSTEM},
                        {"role": "user", "content": _build_user_prompt(ep, analogous)},
                    ],
                    "temperature": 0.2, "max_tokens": 400,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "response_format": {"type": "json_schema", "json_schema": {
                        "name": "failure_postmortem", "schema": _SCHEMA}},
                },
                timeout=timeout_s,
            )
            resp.raise_for_status()
        content = resp.json()["choices"][0]["message"].get("content", "").strip()
        if content.startswith("```"):
            content = content.strip("`")
            if content.startswith("json"):
                content = content[4:]
        data = json.loads(content)
    except Exception as e:  # noqa: BLE001 — distillation must never break the dreamstate cycle
        log.warning("postmortem: distill LLM call failed for episode %s: %s", ep.get("id"), e)
        return None
    if not isinstance(data, dict) or not (data.get("reason_failed") or "").strip():
        return None
    fclass = data.get("failure_class")
    if fclass not in FAILURE_CLASSES:
        fclass = ""  # let the caller decide; an unknown class isn't trusted
    return {
        "reason_failed": (data.get("reason_failed") or "").strip(),
        "recovery_action": (data.get("recovery_action") or "").strip(),
        "preventative_rule": (data.get("preventative_rule") or "").strip(),
        "failure_class": fclass,
    }


async def distill_failures(
    pool,
    embedder,
    *,
    backends,
    model,
    agent_id: str = "",
    mode: str | None = None,
    max_per_cycle: int | None = None,
    timeout_s: float = 8.0,
) -> dict:
    """Stage A: distil undistilled failing episodes into ``symbol_failures`` lessons.

    Returns ``{"considered", "distilled", "written"}``. No-op (empty considered) unless
    ``mode`` is ``canary``/``active`` and a backend is configured. Best-effort throughout:
    a per-episode failure is logged and skipped; the episode is still stamped so a broken
    one episode can't wedge the pass. ``agent_id`` scopes BOTH episode selection (only this
    owner's failures — Phase 0 tags ``symbol_episodes.owner_agent``) and the written lesson.
    A falsy ``agent_id`` selects all undistilled failures (single-agent/legacy graph). Legacy
    episodes with a NULL owner are excluded when an owner is given, so a shared graph never
    misattributes a peer's failure to the running owner."""
    mode = mode if mode is not None else config.settings.postmortem_mode
    if mode not in ("canary", "active"):
        return {"considered": 0, "distilled": 0, "written": 0}
    if not backends:
        return {"considered": 0, "distilled": 0, "written": 0}
    limit = max_per_cycle if max_per_cycle is not None else config.settings.postmortem_max_per_cycle
    try:
        if agent_id:
            rows = await pool.fetch(_SELECT_OWNED_SQL, limit, agent_id)
        else:
            rows = await pool.fetch(_SELECT_UNDISTILLED_SQL, limit)
    except Exception as e:  # noqa: BLE001 — additive read; never a blocker
        log.warning("postmortem: episode select failed (fail-open): %s", e)
        return {"considered": 0, "distilled": 0, "written": 0}

    from .failures import find_analogous_failures, record_failure

    considered = distilled = written = 0
    for row in rows:
        ep = dict(row)
        considered += 1
        try:
            situation = (f"{ep.get('action_type') or 'action'}: "
                         f"{ep.get('actual_outcome') or ep.get('error_text') or 'failed'}")
            analogous = await find_analogous_failures(
                pool, embedder, situation, agent_id=agent_id, limit=3)
            lesson = await _distill_one(
                ep, analogous, backends=backends, model=model, timeout_s=timeout_s)
        except Exception as e:  # noqa: BLE001 — transient distill error
            log.warning("postmortem: distill failed for episode %s: %s", ep.get("id"), e)
            continue                     # DON'T stamp (codex P2) — retry a later cycle
        if lesson is None:
            continue                     # couldn't distil (transient/unparseable) — retry later
        distilled += 1
        # SAFETY (structural, not LLM-trusted): a governance block is never a capability gap —
        # force policy_blocked so no remedy stage acquires around it.
        if ep.get("block_kind") == "governance":
            lesson["failure_class"] = "policy_blocked"
        # WS3 defense-in-depth (drive wheel-spin): catch a free-text-only governance denial that
        # arrived with block_kind absent. If the LLM mislabelled an autonomy-gate denial of a tool
        # that ACTUALLY EXISTS in this agent's live registry as a capability gap, the remedy stage
        # would spawn acquisition goals around a merely-gated REAL tool (the confab-to-remedy
        # runaway). Reclassify to policy_blocked — but ONLY for a registered tool (a genuinely
        # missing tool stays missing_capability). Gated shadow/enforce; fail-open.
        elif (lesson.get("failure_class") in ("missing_capability", "external_precondition")
              and (config.settings.gate_denial_reclass_shadow
                   or config.settings.gate_denial_reclass_enforce)
              and _looks_like_gate_denial(ep)):
            gated_real = False
            try:
                from . import planning as _planning
                descs = await _planning.live_descriptors(pool, agent_id)
                gated_real = any((d.get("name") or "") == (ep.get("action_type") or "")
                                 for d in descs)
            except Exception:  # noqa: BLE001 — membership check is best-effort; never block the pass
                gated_real = False
            if gated_real and config.settings.gate_denial_reclass_enforce:
                lesson["failure_class"] = "policy_blocked"
            elif gated_real:
                log.info("postmortem[gate-denial-reclass SHADOW] ep=%s would reclassify "
                         "%s->policy_blocked (gated real tool %s)",
                         ep.get("id"), lesson.get("failure_class"), ep.get("action_type"))
        remedy = REMEDY_FOR_CLASS.get(lesson["failure_class"], "")   # Phase B.1 classification
        persisted = (mode == "canary")   # canary "persists" by observing (log below)
        # T073: a remedy that hit a TRANSIENT LLM outage (`transient_error` — timeout/transport/parse)
        # must not retire the episode — the goal is unchanged, so leave it undistilled to retry a later
        # cycle. Any legitimate terminal outcome (workaround/acquisition/capability_gap/…) AND a
        # DETERMINISTIC `error` (a poison row — retiring it bounds the retry, review Finding 1) still
        # stamp.
        remedy_transient_error = False
        try:
            if mode == "active":
                ok = await record_failure(
                    pool, embedder,
                    action_type=ep.get("action_type") or "",
                    goal_id=ep.get("goal_id"),
                    failure_signature=situation,
                    attempted_strategy=ep.get("attempted_strategy") or ep.get("action_type") or "",
                    reason_failed=lesson["reason_failed"],
                    recovery_action=lesson["recovery_action"],
                    preventative_rule=lesson["preventative_rule"],
                    failure_class=lesson["failure_class"],
                    episode_id=ep.get("id"),
                    remedy=remedy,
                    # This ENRICHES the row the outcome path already recorded for this situation —
                    # don't double-count the occurrence (codex P2).
                    bump_seen=False,
                    # T037: mark this an explicit DISTILLED write so the upsert's episode-time guard
                    # applies the lesson (a post-mortem may legitimately leave recovery_action empty,
                    # so recovery text can't be the discriminator — codex).
                    distilled=True,
                    agent_id=agent_id)
                if ok:
                    written += 1
                    persisted = True
                # Phase B.2: act on the remedy (mutate the goal). Best-effort; a remedy failure
                # does not block stamping (the lesson persisted).
                if config.settings.postmortem_remedy_goals and remedy:
                    from . import remedy as remedy_mod
                    act = await remedy_mod.apply_remedy(
                        pool, embedder, backends=backends, model=model,
                        agent_id=agent_id, goal_id=ep.get("goal_id"),
                        action_type=ep.get("action_type") or "",
                        failure_class=lesson["failure_class"], remedy=remedy,
                        lesson=lesson, timeout_s=timeout_s)
                    log.info("postmortem[remedy] goal=%s remedy=%s -> %s",
                             ep.get("goal_id"), remedy, act)
                    remedy_transient_error = (act == "transient_error")  # T073: retry, don't retire
            else:  # canary
                log.info("postmortem[canary] ep=%s class=%s remedy=%s reason=%s recover=%s",
                         ep.get("id"), lesson["failure_class"], remedy,
                         lesson["reason_failed"][:120], lesson["recovery_action"][:120])
        except Exception as e:  # noqa: BLE001 — one bad episode must not wedge the pass
            log.warning("postmortem: processing failed for episode %s: %s", ep.get("id"), e)
        # Stamp ONLY if the lesson actually persisted (active write ok) or was observed (canary) —
        # a transient write/LLM failure must not permanently retire the episode (codex P2) — AND the
        # remedy didn't hit a transient transport error (T073: the goal is unchanged, retry later).
        if persisted and not remedy_transient_error:
            try:
                await pool.execute(_STAMP_SQL, ep.get("id"))
            except Exception as e:  # noqa: BLE001
                log.debug("postmortem: stamp failed for episode %s: %s", ep.get("id"), e)

    if considered:
        log.info("postmortem[%s]: %d considered, %d distilled, %d written",
                 mode, considered, distilled, written)
    return {"considered": considered, "distilled": distilled, "written": written}
