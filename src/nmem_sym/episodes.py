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
) -> int | None:
    """Persist a first-class action -> outcome Episode and feed its achieved utility
    into procedure plasticity (A2).

    ``status`` is one of ``success | failure | blocked | error``. ``utility`` is a
    plain dict of the achieved value (the host passes the executor's utility vector
    as a dict). When ``procedure_ids`` are supplied and utility-weighted plasticity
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
                 confidence_after, procedure_ids, lessons)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8::jsonb, $9, $10, $11::jsonb, $12)
            RETURNING id
            """,
            proposal_id, source, action_type, status, goal_id,
            predicted_outcome, actual_outcome, json.dumps(util),
            confidence_before, confidence_after, json.dumps(pids), lessons,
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
