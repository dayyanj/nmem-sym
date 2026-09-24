"""Structured failure memory (Slice D+) — negative-transfer protection.

Episodes record *that* something failed; consolidation aggregates per-situation
success/failure counts. Neither captures the *transferable lesson* of a failure —
"I tried strategy X in a situation like this, it failed because Y, recover via Z,
avoid it by W" — retrievable by ANALOGY to a new, differently-worded situation.

``symbol_failures`` is that store: one distilled record per failing situation, with a
semantic ``signature_embedding`` so ``find_analogous_failures`` can surface prior
failures that *look like* what the agent is about to attempt — even across different
goals/action_types. That's the substrate for "don't repeat this": the proposer sees
the analogous failure before acting; a predictor can lower its confidence.

Opt-in via ``NMEM_SYM_FAILURE_MEMORY`` (default off → no table, no behaviour change).
Best-effort throughout: recording never breaks the outcome path; retrieval fails open
to an empty list. ``recovery_action`` / ``preventative_rule`` are optional — populated
by later distillation (an LLM/dreamstate step or the host); a plain re-failure never
overwrites a previously-distilled rule.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass

from nmem_sym import config

log = logging.getLogger(__name__)

_table_ready = False

SYMBOL_FAILURES_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS symbol_failures (
    id                  BIGSERIAL PRIMARY KEY,
    agent_id            TEXT NOT NULL DEFAULT '',
    situation_key       TEXT NOT NULL,              -- action_type + goal signature (dedupe key)
    action_type         TEXT NOT NULL DEFAULT '',
    goal_id             BIGINT,
    failure_signature   TEXT NOT NULL,              -- semantic description of situation + failure
    signature_embedding vector(384),                -- for analogical (cross-situation) retrieval
    attempted_strategy  TEXT NOT NULL DEFAULT '',
    reason_failed       TEXT NOT NULL DEFAULT '',
    recovery_action     TEXT NOT NULL DEFAULT '',   -- how to recover (distilled later; may be empty)
    preventative_rule   TEXT NOT NULL DEFAULT '',   -- how to avoid next time (distilled later)
    seen_count          INT NOT NULL DEFAULT 1,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (agent_id, situation_key)
);
-- Stage A (post-mortem distillation): the LLM-assigned remedy class + the episode that
-- occasioned the distilled lesson. Additive nullable/defaulted → no behaviour change.
ALTER TABLE symbol_failures ADD COLUMN IF NOT EXISTS failure_class TEXT NOT NULL DEFAULT '';
ALTER TABLE symbol_failures ADD COLUMN IF NOT EXISTS episode_id    BIGINT;
-- Phase B.1 (remedy classification, observe-only): the recommended remedy derived from
-- failure_class (retry_differently | workaround | capability_gap | abandon | respect_policy).
-- RECORDED but NOT acted on until Phase B.2 (goal mutation, separately gated). Additive.
ALTER TABLE symbol_failures ADD COLUMN IF NOT EXISTS remedy        TEXT NOT NULL DEFAULT '';
-- T037: sticky "this row carries a distilled lesson" marker — set once a distilled write lands and
-- never cleared. The upsert's episode-time guard needs to tell an UNDISTILLED row from a distilled
-- lesson that happens to lack an episode_id (both would otherwise read episode_id IS NULL), so a raw
-- recurrence can't refresh reason_failed over distilled advice (codex).
ALTER TABLE symbol_failures ADD COLUMN IF NOT EXISTS distilled     BOOLEAN NOT NULL DEFAULT FALSE;
-- Backfill the marker for lessons distilled BEFORE this column existed (codex): pre-change, ONLY the
-- post-mortem path ever wrote episode_id / recovery_action / preventative_rule / failure_class /
-- remedy, so any row carrying one of those is a distilled lesson and must keep its protection.
-- Idempotent (WHERE NOT distilled) and a no-op on a fresh table.
UPDATE symbol_failures SET distilled = TRUE
 WHERE NOT distilled
   AND (episode_id IS NOT NULL OR recovery_action <> '' OR preventative_rule <> ''
        OR failure_class <> '' OR remedy <> '');
"""

# Preserve a previously-distilled recovery_action / preventative_rule when a plain
# re-failure (which supplies neither) upserts — else the lesson would be wiped.
_UPSERT_SQL = """
INSERT INTO symbol_failures
    (agent_id, situation_key, action_type, goal_id, failure_signature,
     signature_embedding, attempted_strategy, reason_failed, recovery_action,
     preventative_rule, failure_class, episode_id, remedy, seen_count, updated_at, distilled)
VALUES ($1, $2, $3, $4, $5, $6::vector, $7, $8, $9, $10, $11, $12, $13, 1, NOW(), $15)
-- $14 = seen-count increment on CONFLICT: 1 for a real recurrence (raw outcome path), 0 when
-- Stage A merely ENRICHES the row the outcome path already counted (no double-count, codex P2).
ON CONFLICT (agent_id, situation_key) DO UPDATE SET
    -- T037/FAIL-001. Undistilled failures are distilled NEWEST-first (postmortem.py: ORDER BY
    -- created_at DESC), but the upsert overwrote the lesson unconditionally, so the OLDER episode's
    -- distillation — applied LAST — clobbered the newer lesson. Guard every lesson field on the
    -- incoming distillation being newer-or-first. symbol_episodes.id is BIGSERIAL → a higher
    -- episode_id == a later failure. $15 is an EXPLICIT "this is a distilled write" flag from the
    -- caller (NOT inferred from recovery_action, which an accepted post-mortem may legitimately leave
    -- empty — codex). Inlined into every clause below, two conditions drive the whole block:
    --   recency := EXCLUDED.episode_id IS NOT NULL                      -- incoming must carry an episode
    --              AND (symbol_failures.episode_id IS NULL              -- ...and stored is unstamped
    --                   OR EXCLUDED.episode_id >= symbol_failures.episode_id).  -- ...or incoming is newer.
    --              stored-NULL and incoming-NULL handled SEPARATELY: an episode-backed distillation MAY
    --              replace an unstamped lesson, but an incoming distillation WITHOUT an episode can't be
    --              verified newer, so it never overrides an episode-backed lesson (codex).
    --   apply_lesson  = $15 AND (NOT symbol_failures.distilled OR recency). "distilled" is a STICKY
    --                   marker (set on the first distilled write; backfilled for pre-existing lessons in
    --                   the schema DDL) — NOT `episode_id IS NULL` — so a distilled lesson that lacks an
    --                   episode is still protected from a raw recurrence.
    --   stale_distill = $15 AND stored is distilled AND NOT recency. Its episode's
    --                   signature/embedding/strategy must NOT be written either, or retrieval would
    --                   surface the retained (newer) lesson via the OLDER failure's embedding + wrong
    --                   attempted_strategy (codex).
    -- A RAW recurrence ($15 = FALSE) is a real new occurrence: it refreshes the retrieval metadata +
    -- bumps seen_count, refreshes reason ONLY while the row is still undistilled, and never touches the
    -- lesson or episode_id. `distilled` is sticky (OR $15) so a later raw write can't un-distil the row.
    failure_signature   = CASE WHEN $15 AND symbol_failures.distilled
                                AND NOT (EXCLUDED.episode_id IS NOT NULL AND (symbol_failures.episode_id IS NULL OR EXCLUDED.episode_id >= symbol_failures.episode_id))
                               THEN symbol_failures.failure_signature ELSE EXCLUDED.failure_signature END,
    signature_embedding = CASE WHEN $15 AND symbol_failures.distilled
                                AND NOT (EXCLUDED.episode_id IS NOT NULL AND (symbol_failures.episode_id IS NULL OR EXCLUDED.episode_id >= symbol_failures.episode_id))
                               THEN symbol_failures.signature_embedding ELSE EXCLUDED.signature_embedding END,
    attempted_strategy  = CASE WHEN $15 AND symbol_failures.distilled
                                AND NOT (EXCLUDED.episode_id IS NOT NULL AND (symbol_failures.episode_id IS NULL OR EXCLUDED.episode_id >= symbol_failures.episode_id))
                               THEN symbol_failures.attempted_strategy ELSE EXCLUDED.attempted_strategy END,
    reason_failed       = CASE
        WHEN $15
             AND (NOT symbol_failures.distilled OR (EXCLUDED.episode_id IS NOT NULL AND (symbol_failures.episode_id IS NULL OR EXCLUDED.episode_id >= symbol_failures.episode_id)))
            THEN EXCLUDED.reason_failed                                          -- newer/first distillation
        WHEN NOT $15 AND NOT symbol_failures.distilled AND EXCLUDED.reason_failed <> ''
            THEN EXCLUDED.reason_failed                                          -- raw refresh of a not-yet-distilled row
        ELSE symbol_failures.reason_failed END,
    recovery_action     = CASE WHEN $15
             AND (NOT symbol_failures.distilled OR (EXCLUDED.episode_id IS NOT NULL AND (symbol_failures.episode_id IS NULL OR EXCLUDED.episode_id >= symbol_failures.episode_id)))
            THEN EXCLUDED.recovery_action ELSE symbol_failures.recovery_action END,
    preventative_rule   = CASE WHEN $15
             AND (NOT symbol_failures.distilled OR (EXCLUDED.episode_id IS NOT NULL AND (symbol_failures.episode_id IS NULL OR EXCLUDED.episode_id >= symbol_failures.episode_id)))
            THEN EXCLUDED.preventative_rule ELSE symbol_failures.preventative_rule END,
    failure_class       = CASE WHEN $15
             AND (NOT symbol_failures.distilled OR (EXCLUDED.episode_id IS NOT NULL AND (symbol_failures.episode_id IS NULL OR EXCLUDED.episode_id >= symbol_failures.episode_id)))
            THEN EXCLUDED.failure_class ELSE symbol_failures.failure_class END,
    remedy              = CASE WHEN $15
             AND (NOT symbol_failures.distilled OR (EXCLUDED.episode_id IS NOT NULL AND (symbol_failures.episode_id IS NULL OR EXCLUDED.episode_id >= symbol_failures.episode_id)))
            THEN EXCLUDED.remedy ELSE symbol_failures.remedy END,
    episode_id          = CASE WHEN $15
             AND (NOT symbol_failures.distilled OR (EXCLUDED.episode_id IS NOT NULL AND (symbol_failures.episode_id IS NULL OR EXCLUDED.episode_id >= symbol_failures.episode_id)))
            THEN EXCLUDED.episode_id ELSE symbol_failures.episode_id END,
    distilled           = symbol_failures.distilled OR $15,
    seen_count          = symbol_failures.seen_count + $14,
    updated_at          = NOW()
"""

_FETCH_COLS = ("id, agent_id, situation_key, action_type, goal_id, failure_signature, "
               "attempted_strategy, reason_failed, recovery_action, preventative_rule, "
               "failure_class, remedy, seen_count")

_FIND_SQL = f"""
SELECT {_FETCH_COLS}, 1 - (signature_embedding <=> $2::vector) AS similarity
FROM symbol_failures
WHERE agent_id = $1 AND signature_embedding IS NOT NULL
ORDER BY signature_embedding <=> $2::vector
LIMIT $3
"""


@dataclass
class Failure:
    """One distilled, analogically-retrievable failure lesson."""
    situation_key: str
    action_type: str
    goal_id: int | None
    failure_signature: str
    attempted_strategy: str
    reason_failed: str
    recovery_action: str
    preventative_rule: str
    seen_count: int
    failure_class: str = ""
    remedy: str = ""
    similarity: float = 0.0


def _situation_key(action_type: str, goal_id: int | None) -> str:
    return f"{action_type}|{goal_id if goal_id is not None else ''}"


def _embed(embedder, text: str) -> str:
    """Encode to a pgvector-text string for binding to ``$n::vector``. The codebase binds
    vector params as ``json.dumps(list)`` (NOT a raw list — asyncpg would otherwise send an
    array, which pgvector rejects). Handles numpy arrays and plain sequences."""
    vec = embedder.embed(text)
    return json.dumps(vec.tolist() if hasattr(vec, "tolist") else list(vec))


async def _ensure_table(pool) -> bool:
    """Idempotent lazy DDL so direct callers work without the migration runner."""
    global _table_ready
    if _table_ready:
        return True
    try:
        await pool.execute(SYMBOL_FAILURES_TABLE_SQL)
        _table_ready = True
    except Exception as e:  # noqa: BLE001
        log.warning("symbol_failures table ensure failed: %s", e)
        return False
    return True


def _row_to_failure(row) -> Failure:
    return Failure(
        situation_key=row["situation_key"],
        action_type=row["action_type"] or "",
        goal_id=row["goal_id"],
        failure_signature=row["failure_signature"] or "",
        attempted_strategy=row["attempted_strategy"] or "",
        reason_failed=row["reason_failed"] or "",
        recovery_action=row["recovery_action"] or "",
        preventative_rule=row["preventative_rule"] or "",
        seen_count=row["seen_count"],
        failure_class=(row["failure_class"] if "failure_class" in row else "") or "",
        remedy=(row["remedy"] if "remedy" in row else "") or "",
        similarity=float(row["similarity"]) if "similarity" in row and row["similarity"] is not None else 0.0,
    )


async def record_failure(
    pool,
    embedder,
    *,
    action_type: str,
    goal_id: int | None,
    failure_signature: str,
    attempted_strategy: str = "",
    reason_failed: str = "",
    recovery_action: str = "",
    preventative_rule: str = "",
    failure_class: str = "",
    episode_id: int | None = None,
    remedy: str = "",
    bump_seen: bool = True,
    distilled: bool = False,
    agent_id: str = "",
) -> bool:
    """Distil one failure into ``symbol_failures`` (one row per situation; a recurrence
    bumps ``seen_count`` and refreshes the signature/reason while PRESERVING any
    previously-distilled recovery_action/preventative_rule). ``failure_signature`` is
    embedded for analogical retrieval. No-op (returns False) unless
    ``FAILURE_MEMORY_ENABLED``; best-effort — never raises into the outcome path.

    ``distilled`` (T037): pass True from the post-mortem (Stage A) path — it declares this write
    carries a distilled LESSON, so the upsert's episode-time guard applies it (newest episode wins)
    and refreshes the retrieval metadata to match. The raw outcome path leaves it False: it only
    refreshes the signature + bumps seen_count and never overwrites a distilled lesson. It is an
    EXPLICIT flag rather than inferred from ``recovery_action`` because an accepted post-mortem may
    legitimately return an empty recovery_action (codex)."""
    if not getattr(config.settings, "failure_memory_enabled", False):
        return False
    if not failure_signature:
        return False
    if not await _ensure_table(pool):
        return False
    try:
        emb = _embed(embedder, failure_signature)
        await pool.execute(
            _UPSERT_SQL, agent_id, _situation_key(action_type, goal_id), action_type,
            goal_id, failure_signature, emb, attempted_strategy or action_type,
            reason_failed, recovery_action, preventative_rule, failure_class, episode_id,
            remedy, 1 if bump_seen else 0, distilled)
        return True
    except Exception as e:  # noqa: BLE001 — a failed failure-write must never break acting
        log.debug("record_failure failed (non-fatal): %s", e)
        return False


async def find_analogous_failures(
    pool,
    embedder,
    situation_text: str,
    *,
    agent_id: str = "",
    limit: int = 5,
    min_similarity: float = 0.6,
) -> list[Failure]:
    """Retrieve prior failures whose signature is semantically analogous to
    ``situation_text`` (cosine over ``signature_embedding``), most-similar first, above
    ``min_similarity``. This is the negative-transfer read: "what that looks like has
    failed before, here's why / how to recover." Best-effort: returns [] if disabled, the
    table is missing, ``situation_text`` is empty, or on any error (never raises)."""
    if not getattr(config.settings, "failure_memory_enabled", False):
        return []
    if not (situation_text or "").strip():
        return []
    try:
        emb = _embed(embedder, situation_text)
        rows = await pool.fetch(_FIND_SQL, agent_id, emb, limit)
    except Exception as e:  # noqa: BLE001 — additive read, never a blocker
        log.debug("find_analogous_failures failed (fail-open to empty): %s", e)
        return []
    out = [_row_to_failure(r) for r in rows]
    return [f for f in out if f.similarity >= min_similarity]
