"""Episodes — first-class action -> outcome -> attribution records (Slice C).

An *episode* is what an executor did and what happened: the proposal it ran, the
outcome, the achieved utility. This is where retrospective memory becomes
*experiential* — the loop's return path. ``record_action_outcome`` persists an
episode and feeds its achieved utility into procedure plasticity (A2), so acting in
the world reinforces the procedures that worked.

Decoupling: ``utility`` is a plain dict (the caller passes the executor's utility
vector as a dict), so nmem-sym never imports the executor package. The host calls
this after running an action; a drive system also discharges its pressure directly
via the ``on_intent`` handler's returned strength (A1), so recording here is about
persistence + learning, not discharge.
"""
from __future__ import annotations

import json
import logging

from nmem_sym import config
from nmem_sym.viz_events import viz_emit

log = logging.getLogger(__name__)


EPISODES_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS symbol_episodes (
    id                BIGSERIAL PRIMARY KEY,
    proposal_id       TEXT NOT NULL,
    source            TEXT NOT NULL DEFAULT '',   -- e.g. 'drive:coherence' / 'goal:42'
    action_type       TEXT NOT NULL DEFAULT '',
    status            TEXT NOT NULL,              -- success | failure | blocked | error
    goal_id           BIGINT,
    predicted_outcome TEXT NOT NULL DEFAULT '',
    actual_outcome    TEXT NOT NULL DEFAULT '',
    utility           JSONB NOT NULL DEFAULT '{}'::jsonb,
    confidence_before FLOAT NOT NULL DEFAULT 0.0,
    confidence_after  FLOAT NOT NULL DEFAULT 0.0,
    procedure_ids     JSONB NOT NULL DEFAULT '[]'::jsonb,
    lessons           TEXT NOT NULL DEFAULT '',
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_episodes_created ON symbol_episodes (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_episodes_source ON symbol_episodes (source);
-- proposal_id is the provenance key looked up by pending.hydrate_substance (Part II) to
-- attach an episode's substance to a candidate utterance; index it so that lookup on this
-- fast-growing table is not a sequential scan.
CREATE INDEX IF NOT EXISTS idx_episodes_proposal ON symbol_episodes (proposal_id);
-- Phase 0 (post-mortem evidence plumbing): additive nullable columns carrying the
-- failure evidence the experiential sink used to drop before it reached here — the
-- TRUE outcome status (blocked/error, vs the coarse verified success|failure kept in
-- `status`), the error text, the runner-stamped block provenance (governance vs a
-- precondition wall), the verifier's reason, and the attempted strategy — plus a
-- `postmortem_at` marker Stage A stamps so a distillation pass never re-processes an
-- episode. All nullable + ADD COLUMN IF NOT EXISTS → additive, no behaviour change.
ALTER TABLE symbol_episodes ADD COLUMN IF NOT EXISTS outcome_status      TEXT;
ALTER TABLE symbol_episodes ADD COLUMN IF NOT EXISTS error_text          TEXT;
ALTER TABLE symbol_episodes ADD COLUMN IF NOT EXISTS block_kind          TEXT;
ALTER TABLE symbol_episodes ADD COLUMN IF NOT EXISTS verification_reason TEXT;
ALTER TABLE symbol_episodes ADD COLUMN IF NOT EXISTS attempted_strategy  TEXT;
ALTER TABLE symbol_episodes ADD COLUMN IF NOT EXISTS postmortem_at       TIMESTAMPTZ;
-- Owner scoping: which agent acted. On a SHARED symbol graph (multiple agents, one DB)
-- the post-mortem must only distil its OWN failures, not attribute peers' failures to the
-- running owner. Nullable + defaulted → additive; legacy rows (owner_agent IS NULL) are
-- simply not owner-scoped. Populated by bridge.record_action_outcome (effective owner).
ALTER TABLE symbol_episodes ADD COLUMN IF NOT EXISTS owner_agent         TEXT;
CREATE INDEX IF NOT EXISTS idx_episodes_postmortem
    ON symbol_episodes (owner_agent) WHERE postmortem_at IS NULL;
-- Unrestricted owner+recency index for the agent-facing memory_episodes read (owner-scoped,
-- newest-first) — the partial idx above only covers un-postmortem'd rows, so this one keeps the
-- owner-scoped trajectory read off a full history scan.
CREATE INDEX IF NOT EXISTS idx_episodes_owner_created
    ON symbol_episodes (owner_agent, created_at DESC);
-- Thrash detection (remedy._is_thrashing, default-OFF): the goal-scoped newest-first reads it makes.
-- Two partial indexes matching its two reads, each keyed (goal_id, created_at DESC, id DESC) so the
-- (created_at,id)-tuple cutoff + ORDER BY are index-served and neither read walks unrelated history:
--   • failures — the same-way-repetition scan;
--   • successes — the last-success reset watermark (a never-successful goal must not scan all history).
CREATE INDEX IF NOT EXISTS idx_episodes_goal_fail
    ON symbol_episodes (goal_id, created_at DESC, id DESC) WHERE status IN ('failure', 'error');
CREATE INDEX IF NOT EXISTS idx_episodes_goal_success
    ON symbol_episodes (goal_id, created_at DESC, id DESC) WHERE status = 'success';
-- Source-monitoring (S2-pre): FTS GIN over the action text, matching the exact tsvector expression the
-- source_monitor action leg filters + ranks on, so `@@` is index-accelerated instead of a seq scan.
CREATE INDEX IF NOT EXISTS idx_episodes_fts ON symbol_episodes
    USING GIN (to_tsvector('english',
        coalesce(action_type,'') || ' ' || coalesce(actual_outcome,'') || ' ' || coalesce(lessons,'')));
"""


async def record_action_outcome(
    pool,
    *,
    proposal_id: str,
    status: str,
    action_type: str = "",
    source: str = "",
    goal_id: int | None = None,
    predicted_outcome: str = "",
    actual_outcome: str = "",
    utility: dict | None = None,
    confidence_before: float = 0.0,
    confidence_after: float = 0.0,
    procedure_ids: list[int] | None = None,
    lessons: str = "",
    outcome_strength: float | None = None,
    outcome_status: str = "",
    error: str | None = None,
    block_kind: str | None = None,
    verification_reason: str = "",
    attempted_strategy: str = "",
    owner_agent: str = "",
) -> int | None:
    """Persist a first-class action -> outcome Episode and feed its achieved utility
    into procedure plasticity (A2).

    ``status`` is the coarse verified outcome (``success | failure | blocked |
    error``). The optional Phase-0 post-mortem-evidence params — ``outcome_status``
    (the executor's TRUE status, which the sink otherwise flattens), ``error``,
    ``block_kind`` (runner-stamped ``governance`` for a gate/approval denial, else
    absent → a precondition/strategy failure), ``verification_reason``,
    ``attempted_strategy`` — are persisted to the additive nullable columns so a later
    distillation (Stage A) has the evidence to reason about *why* it failed. All
    default empty → NULL, so omitting them is byte-identical to the pre-Phase-0 write.
    ``utility`` is a plain dict of the achieved value (the host passes the executor's
    utility vector as a dict). When ``procedure_ids`` are supplied and utility-weighted plasticity
    is enabled, the procedures the action used are credited (on success) or recorded
    as a failed trial (otherwise), so real-world outcomes reinforce the procedures
    that produced them. Best-effort; returns the episode id, or None on failure.

    When ``config.settings.outcome_surprise_enabled``, the achieved outcome strength is also
    appraised against this ``(source, action_type)`` key's learned expectation (see
    surprise.appraise_outcome): a gap large enough emits an endogenous
    ``outcome.surprising`` drive event — the "worth saying" generator. ``actual``
    strength is ``outcome_strength`` when the caller supplies it (the same scalar it
    used for discharge), else derived from the outcome: ``task_success`` on success,
    ``0.0`` otherwise (a failure where success was expected IS the surprise).
    """
    util = utility or {}
    pids = procedure_ids or []
    try:
        episode_id = await pool.fetchval(
            """
            INSERT INTO symbol_episodes
                (proposal_id, source, action_type, status, goal_id,
                 predicted_outcome, actual_outcome, utility, confidence_before,
                 confidence_after, procedure_ids, lessons,
                 outcome_status, error_text, block_kind, verification_reason,
                 attempted_strategy, owner_agent)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8::jsonb, $9, $10, $11::jsonb, $12,
                    $13, $14, $15, $16, $17, $18)
            RETURNING id
            """,
            proposal_id, source, action_type, status, goal_id,
            predicted_outcome, actual_outcome, json.dumps(util),
            confidence_before, confidence_after, json.dumps(pids), lessons,
            outcome_status or None, error, block_kind,
            verification_reason or None, attempted_strategy or None,
            owner_agent or None,
        )
    except Exception as e:
        log.warning("record_action_outcome: persist failed for %s: %s", proposal_id, e)
        return None

    try:
        # A2: real-world outcome reinforces the procedures the action used.
        if pids and config.settings.utility_plasticity_enabled:
            from .procedural import reward_procedures
            success = status == "success"
            # A failed / blocked / errored action is a failed trial: force utility to
            # 0.0 regardless of what the caller reported, so a non-success can never
            # raise a procedure's reward EWMA (mirrors the goal-abandonment path).
            task = float(util.get("task_success", 1.0)) if success else 0.0
            await reward_procedures(pool, pids, task, success=success)
        await viz_emit("episode.recorded", {
            "episode_id": episode_id,
            "proposal_id": proposal_id,
            "action_type": action_type,
            "status": status,
            "source": source,
            "utility": util,
        })
    except Exception as e:
        log.warning("record_action_outcome: post-persist step failed for %s: %s",
                    proposal_id, e)

    # Endogenous surprise appraisal (the "worth saying" generator). Isolated in its
    # own best-effort block so a surprise failure never affects episode persistence.
    if config.settings.outcome_surprise_enabled and source:
        actual = outcome_strength if outcome_strength is not None else (
            float(util.get("task_success", 1.0)) if status == "success" else 0.0
        )
        try:
            from .surprise import appraise_outcome
            await appraise_outcome(
                pool, source=source, action_type=action_type,
                actual_strength=actual, proposal_id=proposal_id,
            )
        except Exception as e:
            log.warning("record_action_outcome: surprise appraisal failed for %s: %s",
                        proposal_id, e)

    return episode_id
