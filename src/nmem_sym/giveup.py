"""Goal give-up — lever B, mechanism (a): capability-gap STOP (T123).

The goal producer has no give-up path, so an objective blocked on a *capability boundary*
(GitHub 403 / outside readable roots / no token) churns forever and mutates. The per-goal
reaper (`abandon_stale_goals`, needs `impasse_cycles >= threshold`) never fires because each
goal fails ONCE then a fresh sibling is minted — the disease is a *cluster of single-failure
goals*, not a single stuck goal. Diagnosed live via the `5-5-8-2` canary + the DJ-AI-config
fixation (see `_design/lever-b-goal-giveup.md`). This is the GOAL-producer analogue of T063
(`_retire_unfalsifiable`, the hypothesis-side give-up).

Two halves, split by what each has access to:

  * COUNT + SUPPRESS-REMEDY (remedy.py, pool-only): a boundary-futility counter keyed on a
    stable capability-boundary tag rides the existing `drive_backoff` ledger
    (`target_kind='capability_boundary'`, as T063/uncertainty ride it with corpus_revision=0).
    Past `capability_giveup_attempts` the boundary is EXHAUSTED: remedy stops emitting
    workaround/acquisition sub-goals and abandons the failing goal.

  * SUPPRESS-PRODUCER (this module, embedding-backed): when a boundary is exhausted, the TOPIC
    that fed it (the goal's stable `source_ref.target_emb` anchor — independent of how the
    objective is later worded) is recorded here. The drive-intent producer
    (`bridge._maybe_create_goal_from_intent`) then checks a new goal's topic against these
    given-up topics and SUPPRESSES the mint if it matches — durably quieting all the drives
    (recall/novelty/uncertainty/social) that keep re-pressurizing one unreachable topic. This is
    the concern-discharge adapted to the ephemeral-per-signal concern reality (the concerns are
    minted fresh per signal, so there is no single immortal concern to resolve — the topic is
    the stable object).

DEFAULT OFF (`capability_giveup_enabled`): a new terminal state, armed after a live check
(exactly as T063's `unfalsified` terminal was staged). Best-effort throughout: a store failure
never breaks the remedy or producer path. Suppression is bounded by a TTL and cleared when the
boundary recovers (a capability acquired) so a wall that later comes down reopens the topic.
"""
from __future__ import annotations

import json
import logging

log = logging.getLogger(__name__)

# drive_backoff key coordinates for the boundary-futility counter. Fixed so remedy.py (recorder)
# and any reader agree. corpus_revision is unused for boundaries (there is no memory-corpus that
# "reopens" a capability wall) → always 0, matching how uncertainty rides the ledger.
BOUNDARY_DRIVE = "remedy"
BOUNDARY_ACTION = "capability_gap"
BOUNDARY_TARGET_KIND = "capability_boundary"

# The boundary counter's backoff timing is secondary — the COUNT is the load-bearing signal — so
# fixed sensible values rather than new config knobs. A boundary that keeps failing accrues count
# regardless of the retry clock.
_BOUNDARY_BASE_SECONDS = 3600
_BOUNDARY_CAP_SECONDS = 86400

_ISOLATED_OWNER = "__isolated__"

_table_ready = False

SYMBOL_GIVEUP_TOPICS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS symbol_giveup_topics (
    id                     BIGSERIAL PRIMARY KEY,
    agent_id               TEXT NOT NULL DEFAULT '',
    boundary_key           TEXT NOT NULL,           -- the exhausted capability boundary (auth:github, fs:outside-roots, ...)
    topic_emb              vector(384) NOT NULL,    -- the stable target_emb anchor of a topic that fed the boundary
    representative_objective TEXT NOT NULL DEFAULT '',
    seen_count             INT NOT NULL DEFAULT 1,  -- how many goals mapped to this (boundary, topic) cluster
    created_at             TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at             TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    expires_at             TIMESTAMPTZ              -- NULL = no TTL; else suppression lapses after this
    -- NOTE: no UNIQUE(agent_id, boundary_key): a coarse boundary can carry SEVERAL distinct topics
    -- (deduped in code by embedding similarity), so one fixation's anchor never evicts another's.
);
CREATE INDEX IF NOT EXISTS idx_giveup_topics_agent ON symbol_giveup_topics (agent_id, expires_at);
CREATE INDEX IF NOT EXISTS idx_giveup_topics_boundary ON symbol_giveup_topics (agent_id, boundary_key);
"""


def _norm_owner(owner: str | None) -> str:
    return (owner or "").strip() or _ISOLATED_OWNER


def _vec_literal(emb) -> str:
    """pgvector text form for binding to ``$n::vector`` — the codebase binds vectors as
    ``json.dumps(list)`` (asyncpg would send a raw list as an array, which pgvector rejects)."""
    if emb is None:
        raise ValueError("empty embedding")
    seq = emb.tolist() if hasattr(emb, "tolist") else list(emb)
    if not seq:
        raise ValueError("empty embedding")
    return json.dumps(seq)


async def _ensure_table(pool) -> bool:
    """Idempotent lazy DDL so direct callers work without the migration runner."""
    global _table_ready
    if _table_ready:
        return True
    try:
        await pool.execute(SYMBOL_GIVEUP_TOPICS_TABLE_SQL)
        _table_ready = True
    except Exception as e:  # noqa: BLE001
        log.warning("symbol_giveup_topics table ensure failed: %s", e)
        return False
    return True


async def boundary_failure_count(pool, *, owner: str | None, boundary_key: str) -> int:
    """Current futility count for a boundary WITHOUT incrementing it (read-only pre-check)."""
    from . import drive_backoff  # local import avoids a cycle at module load
    row = await pool.fetchrow(
        """
        SELECT no_result_count FROM drive_backoff
        WHERE owner = $1 AND drive = $2 AND action = $3
          AND target_kind = $4 AND target_fingerprint = $5
        """,
        _norm_owner(owner), BOUNDARY_DRIVE, BOUNDARY_ACTION,
        BOUNDARY_TARGET_KIND, boundary_key,
    )
    return int(row["no_result_count"]) if row and row["no_result_count"] is not None else 0


async def record_boundary_failure(pool, *, owner: str | None, boundary_key: str) -> int:
    """Increment the boundary-futility counter (a corroborating capability-gap dead-end). Returns
    the resulting count. Rides `drive_backoff` — the single give-up ledger (I5: only real
    dead-ends call this)."""
    from . import drive_backoff
    row = await drive_backoff.record_no_match(
        pool, owner=owner, drive=BOUNDARY_DRIVE, action=BOUNDARY_ACTION,
        target_kind=BOUNDARY_TARGET_KIND, target_fingerprint=boundary_key,
        corpus_revision=0, base_seconds=_BOUNDARY_BASE_SECONDS, cap_seconds=_BOUNDARY_CAP_SECONDS)
    return int(row.get("no_result_count") or 0) if isinstance(row, dict) else 0


async def decay_boundary(pool, *, owner: str | None, boundary_key: str,
                         factor: float, floor: int = 1) -> int:
    """T123 v2 scout reopen: SOFTEN the boundary's futility count (× factor, floored) and make it
    eligible now — WITHOUT clearing it or lifting the topic suppression (a scout reopen is a second
    chance, not a full pardon; only a real success clears). Returns the resulting count."""
    from . import drive_backoff
    return await drive_backoff.decay(
        pool, owner=owner, drive=BOUNDARY_DRIVE, action=BOUNDARY_ACTION,
        target_kind=BOUNDARY_TARGET_KIND, target_fingerprint=boundary_key,
        factor=factor, floor=floor)


async def clear_boundary(pool, *, owner: str | None, boundary_key: str) -> None:
    """The boundary recovered (a capability was acquired / access granted): drop its futility row
    AND lift the topic suppression, so previously-given-up topics can be pursued again."""
    from . import drive_backoff
    await drive_backoff.clear(
        pool, owner=owner, drive=BOUNDARY_DRIVE, action=BOUNDARY_ACTION,
        target_kind=BOUNDARY_TARGET_KIND, target_fingerprint=boundary_key)
    try:
        if await _ensure_table(pool):
            await pool.execute(
                "DELETE FROM symbol_giveup_topics WHERE agent_id = $1 AND boundary_key = $2",
                (owner or "").strip(), boundary_key)
    except Exception as e:  # noqa: BLE001
        log.warning("giveup: clear_boundary topic wipe failed for %s: %s", boundary_key, e)


async def record_giveup_topic(
    pool, *, owner: str | None, boundary_key: str, topic_emb, objective: str,
    ttl_days: int, dedup_similarity: float = 0.9, per_boundary_cap: int = 8,
) -> bool:
    """Record that TOPIC (its stable target_emb anchor) has been given up because it repeatedly
    hit an exhausted BOUNDARY. Returns True on write.

    A coarse boundary can be fed by SEVERAL genuinely-distinct topics, so this keeps one row per
    distinct topic-cluster (NOT one row per boundary): if the incoming topic is within
    ``dedup_similarity`` cosine of an existing row for this boundary, that row is refreshed
    (seen_count++, TTL extended) — else a NEW row is inserted. This is the fix for the eviction bug
    where a give-up triggered by an unrelated topic B would overwrite the real fixation A's anchor
    and let A resume churning. Bounded: at ``per_boundary_cap`` distinct topics the OLDEST row is
    evicted."""
    if topic_emb is None:
        return False
    try:
        vec = _vec_literal(topic_emb)
    except ValueError:
        return False
    if not await _ensure_table(pool):
        return False
    agent = (owner or "").strip()
    ttl = int(ttl_days) if (ttl_days and ttl_days > 0) else 0   # 0 → no TTL (see CASE below)
    obj = (objective or "")[:300]
    # $2 (ttl) is always referenced (CASE), so no unbound-param error whether or not a TTL is set.
    _TTL = "CASE WHEN $2 > 0 THEN NOW() + make_interval(days => $2) ELSE NULL END"
    try:
        # 1) Nearest existing topic on this boundary — merge if it's the same cluster.
        near = await pool.fetchrow(
            """
            SELECT id, 1 - (topic_emb <=> $2::vector) AS sim FROM symbol_giveup_topics
            WHERE agent_id = $1 AND boundary_key = $3
            ORDER BY topic_emb <=> $2::vector LIMIT 1
            """,
            agent, vec, boundary_key)
        if near is not None and near["sim"] is not None and float(near["sim"]) >= dedup_similarity:
            await pool.execute(
                f"UPDATE symbol_giveup_topics SET seen_count = seen_count + 1, updated_at = NOW(), "
                f"representative_objective = $3, expires_at = {_TTL} WHERE id = $1",
                near["id"], ttl, obj)
            return True
        # 2) Distinct topic → INSERT, evicting the oldest first if at the per-boundary cap.
        await pool.execute(
            """
            DELETE FROM symbol_giveup_topics WHERE id IN (
                SELECT id FROM symbol_giveup_topics
                WHERE agent_id = $1 AND boundary_key = $2
                ORDER BY updated_at DESC OFFSET GREATEST($3 - 1, 0)
            )
            """,
            agent, boundary_key, int(per_boundary_cap))
        await pool.execute(
            f"""
            INSERT INTO symbol_giveup_topics
                (agent_id, boundary_key, topic_emb, representative_objective, seen_count,
                 created_at, updated_at, expires_at)
            VALUES ($1, $3, $4::vector, $5, 1, NOW(), NOW(), {_TTL})
            """,
            agent, ttl, boundary_key, vec, obj)
        return True
    except Exception as e:  # noqa: BLE001 — suppression is best-effort; never block the remedy pass
        log.warning("giveup: record_giveup_topic failed for %s: %s", boundary_key, e)
        return False


async def is_topic_given_up(
    pool, *, owner: str | None, topic_emb, threshold: float,
) -> tuple[bool, str | None]:
    """Has a topic like this been given up (and not yet lapsed)? Returns (given_up, boundary_key).
    Fails OPEN to (False, None) — a suppression-store hiccup must never block goal creation."""
    if topic_emb is None or threshold >= 1.0:
        return (False, None)
    try:
        vec = _vec_literal(topic_emb)
    except ValueError:
        return (False, None)
    try:
        if not await _ensure_table(pool):
            return (False, None)
        row = await pool.fetchrow(
            """
            SELECT boundary_key, 1 - (topic_emb <=> $2::vector) AS sim
            FROM symbol_giveup_topics
            WHERE agent_id = $1
              AND (expires_at IS NULL OR expires_at > NOW())
            ORDER BY topic_emb <=> $2::vector
            LIMIT 1
            """,
            (owner or "").strip(), vec,
        )
    except Exception as e:  # noqa: BLE001 — fail open
        log.debug("giveup: is_topic_given_up check failed (→ allow): %s", e)
        return (False, None)
    if row is not None and row["sim"] is not None and float(row["sim"]) >= threshold:
        return (True, row["boundary_key"])
    return (False, None)


async def active_giveups(pool, *, owner: str | None) -> list[dict]:
    """Non-lapsed give-up topics for this agent (for surfacing / observability)."""
    try:
        if not await _ensure_table(pool):
            return []
        rows = await pool.fetch(
            """
            SELECT boundary_key, representative_objective, seen_count, created_at, expires_at
            FROM symbol_giveup_topics
            WHERE agent_id = $1 AND (expires_at IS NULL OR expires_at > NOW())
            ORDER BY updated_at DESC
            """,
            (owner or "").strip(),
        )
    except Exception:  # noqa: BLE001
        return []
    return [dict(r) for r in rows]
