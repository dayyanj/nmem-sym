"""Episode consolidation (Slice D) — distil accumulated action episodes into higher-level
learning: what *works* (strategies) and what *keeps failing* (failure memory).

``record_action_outcome`` already applies per-episode plasticity (A2). Consolidation adds
the *cross-episode* layer: it sweeps unconsolidated ``symbol_episodes`` and maintains a
per-situation ledger in ``symbol_consolidated_patterns`` — for each ``(action_type, goal)``
situation, how often it has succeeded vs failed and its mean task-success. That ledger is
the distilled memory a proposer can query BEFORE acting: reuse a situation whose track
record is strong (a *strategy*), steer away from one that keeps failing (*failure memory*).

Opt-in via ``NMEM_SYM_CONSOLIDATION_ENABLED`` (default off → no table, no behaviour change).
It does NOT re-reward procedures (that would double-count the per-episode plasticity); its
job is the aggregate ledger. Runs both nightly (a consolidation step) and pressure-driven
(when unconsolidated experience accumulates) — see the trigger wiring.
"""
from __future__ import annotations

import json
import logging
from collections import defaultdict
from dataclasses import dataclass

from nmem_sym import config

log = logging.getLogger(__name__)

_table_ready = False

CONSOLIDATED_PATTERNS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS symbol_consolidated_patterns (
    id                BIGSERIAL PRIMARY KEY,
    agent_id          TEXT NOT NULL DEFAULT '',
    situation_key     TEXT NOT NULL,                 -- action_type + goal signature
    action_type       TEXT NOT NULL DEFAULT '',
    goal_id           BIGINT,
    kind              TEXT NOT NULL,                 -- strategy | failure | mixed
    success_count     INT NOT NULL DEFAULT 0,
    failure_count     INT NOT NULL DEFAULT 0,
    mean_task_success FLOAT NOT NULL DEFAULT 0.0,
    episodes_seen     INT NOT NULL DEFAULT 0,
    description       TEXT NOT NULL DEFAULT '',
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (agent_id, situation_key)
);
CREATE INDEX IF NOT EXISTS idx_patterns_kind ON symbol_consolidated_patterns (agent_id, kind);
-- Watermark: consolidation consumes each episode exactly once.
ALTER TABLE symbol_episodes ADD COLUMN IF NOT EXISTS consolidated BOOLEAN NOT NULL DEFAULT FALSE;
CREATE INDEX IF NOT EXISTS idx_episodes_unconsolidated
    ON symbol_episodes (id) WHERE NOT consolidated;
"""

_UPSERT_SQL = """
INSERT INTO symbol_consolidated_patterns
    (agent_id, situation_key, action_type, goal_id, kind,
     success_count, failure_count, mean_task_success, episodes_seen, description, updated_at)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, NOW())
ON CONFLICT (agent_id, situation_key) DO UPDATE SET
    success_count = symbol_consolidated_patterns.success_count + EXCLUDED.success_count,
    failure_count = symbol_consolidated_patterns.failure_count + EXCLUDED.failure_count,
    mean_task_success = (
        (symbol_consolidated_patterns.mean_task_success * symbol_consolidated_patterns.episodes_seen
         + EXCLUDED.mean_task_success * EXCLUDED.episodes_seen)
        / NULLIF(symbol_consolidated_patterns.episodes_seen + EXCLUDED.episodes_seen, 0)
    ),
    episodes_seen = symbol_consolidated_patterns.episodes_seen + EXCLUDED.episodes_seen,
    kind = CASE
        WHEN symbol_consolidated_patterns.success_count + EXCLUDED.success_count
             > symbol_consolidated_patterns.failure_count + EXCLUDED.failure_count THEN 'strategy'
        WHEN symbol_consolidated_patterns.failure_count + EXCLUDED.failure_count
             > symbol_consolidated_patterns.success_count + EXCLUDED.success_count THEN 'failure'
        ELSE 'mixed' END,
    description = EXCLUDED.description,
    updated_at = NOW()
"""

# Claim a batch atomically: mark rows consolidated AND return them in one statement, with
# FOR UPDATE SKIP LOCKED so concurrent runs take DISJOINT batches (exactly-once even under
# overlapping nightly + pressure-driven triggers or multiple workers).
#
# T028: the claim is OWNER-SCOPED. The old form claimed every agent's unconsolidated episodes
# and attributed the mined patterns to the caller — so on a shared graph one agent's run swallowed
# a peer's opposite-outcome episodes (and marked them consumed, starving the rightful owner). The
# inner SELECT now filters to a single owner partition so each owner's experience consolidates
# under its own key. `consolidate_all_owners` drives this per owner; a truthy owner claims exactly
# that owner ($2), the '' bucket claims the legacy/unowned partition (owner_agent NULL or '').
def _claim_sql(owner_scoped: bool) -> str:
    owner_pred = ("AND owner_agent = $2" if owner_scoped
                  else "AND (owner_agent IS NULL OR owner_agent = '')")
    return f"""
UPDATE symbol_episodes SET consolidated = TRUE
WHERE id IN (
    SELECT id FROM symbol_episodes WHERE NOT consolidated {owner_pred}
    ORDER BY id LIMIT $1 FOR UPDATE SKIP LOCKED
)
RETURNING id, action_type, status, goal_id, utility
"""


@dataclass
class Pattern:
    """One distilled per-situation record (cumulative counts accrue across runs)."""
    situation_key: str
    action_type: str
    goal_id: int | None
    kind: str                 # strategy | failure | mixed
    success_count: int
    failure_count: int
    mean_task_success: float
    episodes_seen: int
    description: str


def _situation_key(action_type: str, goal_id: int | None) -> str:
    return f"{action_type}|{goal_id if goal_id is not None else ''}"


def _mine_patterns(episodes: list[dict]) -> list[Pattern]:
    """Group episodes by situation and distil each into a Pattern. Pure — no I/O — so the
    strategy/failure classification is unit-testable in isolation."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for ep in episodes:
        groups[_situation_key(ep["action_type"], ep["goal_id"])].append(ep)

    patterns: list[Pattern] = []
    for key, eps in groups.items():
        success = sum(1 for e in eps if e["status"] == "success")
        failure = sum(1 for e in eps if e["status"] in ("failure", "error"))
        # blocked episodes count as experience seen but neither success nor failure.
        task_vals = [float((e.get("utility") or {}).get("task_success", 0.0)) for e in eps]
        mean_ts = sum(task_vals) / len(task_vals) if task_vals else 0.0
        kind = ("strategy" if success > failure
                else "failure" if failure > success else "mixed")
        action_type = eps[0]["action_type"]
        goal_id = eps[0]["goal_id"]
        desc = (f"{action_type or 'action'}"
                + (f" for goal {goal_id}" if goal_id is not None else "")
                + f": {success}/{len(eps)} succeeded, {failure} failed"
                + f" (mean task {mean_ts:.2f})")
        patterns.append(Pattern(key, action_type, goal_id, kind, success, failure,
                                mean_ts, len(eps), desc))
    return patterns


async def _ensure_table(pool) -> bool:
    """Idempotent lazy DDL so direct callers work without the migration runner. Best-effort."""
    global _table_ready
    if _table_ready:
        return True
    try:
        await pool.execute(CONSOLIDATED_PATTERNS_TABLE_SQL)
        _table_ready = True
    except Exception as e:
        log.warning("consolidated_patterns table ensure failed: %s", e)
        return False
    return True


def _row_to_episode(row) -> dict:
    util = row["utility"]
    if isinstance(util, str):
        try:
            util = json.loads(util)
        except (ValueError, TypeError):
            util = {}
    return {"id": row["id"], "action_type": row["action_type"] or "",
            "status": row["status"], "goal_id": row["goal_id"], "utility": util or {}}


async def consolidate_episodes(pool, *, agent_id: str = "", batch_limit: int = 1000) -> dict:
    """Sweep ONE owner's unconsolidated episodes into the per-situation pattern ledger, then
    mark them consumed (exactly once). ``agent_id`` scopes BOTH the claim (only this owner's
    episodes) AND the attribution (patterns written under this owner) — so a shared graph never
    lets one agent consume/attribute a peer's episodes (T028). A falsy ``agent_id`` claims the
    legacy/unowned partition (``owner_agent`` NULL or ''). Use :func:`consolidate_all_owners` to
    sweep every owner. Returns a summary dict. No-op (``enabled=False``) unless
    ``NMEM_SYM_CONSOLIDATION_ENABLED``. Best-effort; never raises."""
    if not getattr(config.settings, "consolidation_enabled", False):
        return {"enabled": False, "episodes": 0, "patterns": 0}
    if not await _ensure_table(pool):
        return {"episodes": 0, "patterns": 0, "error": "ensure_failed"}

    owner_scoped = bool(agent_id)
    claim_sql = _claim_sql(owner_scoped)
    episodes: list[dict] = []
    patterns: list[Pattern] = []
    try:
        # Claim + record in ONE transaction: the claim (UPDATE … RETURNING, with FOR
        # UPDATE SKIP LOCKED) marks the batch consumed atomically, so concurrent triggers
        # take disjoint batches; a failure rolls back the claim too — exactly-once, no
        # double-count.
        async with pool.acquire() as conn:
            async with conn.transaction():
                rows = (await conn.fetch(claim_sql, batch_limit, agent_id) if owner_scoped
                        else await conn.fetch(claim_sql, batch_limit))
                episodes = [_row_to_episode(r) for r in rows]
                if episodes:
                    patterns = _mine_patterns(episodes)
                    for p in patterns:
                        await conn.execute(
                            _UPSERT_SQL, agent_id, p.situation_key, p.action_type, p.goal_id,
                            p.kind, p.success_count, p.failure_count, p.mean_task_success,
                            p.episodes_seen, p.description)
    except Exception as e:
        log.warning("consolidate_episodes: failed: %s", e)
        return {"episodes": 0, "patterns": 0, "error": "write_failed"}

    if not episodes:
        return {"episodes": 0, "patterns": 0}

    result = {
        "episodes": len(episodes),
        "patterns": len(patterns),
        "strategies": sum(1 for p in patterns if p.kind == "strategy"),
        "failures": sum(1 for p in patterns if p.kind == "failure"),
    }
    log.info("consolidated %d episodes → %d patterns (%d strategy, %d failure)",
             result["episodes"], result["patterns"], result["strategies"], result["failures"])
    return result


async def consolidate_all_owners(pool, *, batch_limit: int = 1000) -> dict:
    """Consolidate EVERY owner's unconsolidated episodes, each under its own owner (T028).

    The keeper's dreamstate runs one graph-global consolidation pass, but episodes belong to
    different agents — so this enumerates the distinct owner partitions among unconsolidated
    episodes and consolidates each with its own ``agent_id``. That replaces the old single
    unscoped sweep that attributed everyone's patterns to '' (and, on a hive, let the keeper
    swallow peers' episodes). The '' bucket covers legacy/postmortem-off episodes whose
    ``owner_agent`` is NULL/''. Returns an aggregate summary. Best-effort; never raises."""
    if not getattr(config.settings, "consolidation_enabled", False):
        return {"enabled": False, "episodes": 0, "patterns": 0, "owners": 0}
    if not await _ensure_table(pool):
        return {"episodes": 0, "patterns": 0, "owners": 0, "error": "ensure_failed"}
    try:
        owner_rows = await pool.fetch(
            "SELECT DISTINCT COALESCE(owner_agent, '') AS owner "
            "FROM symbol_episodes WHERE NOT consolidated")
    except Exception as e:  # noqa: BLE001 — enumeration failure is non-fatal
        log.warning("consolidate_all_owners: owner enumeration failed: %s", e)
        return {"episodes": 0, "patterns": 0, "owners": 0, "error": "enumerate_failed"}

    agg = {"episodes": 0, "patterns": 0, "strategies": 0, "failures": 0, "owners": 0}
    for row in owner_rows:
        r = await consolidate_episodes(pool, agent_id=row["owner"], batch_limit=batch_limit)
        if r.get("episodes"):
            agg["owners"] += 1
        for k in ("episodes", "patterns", "strategies", "failures"):
            agg[k] += r.get(k, 0)
    return agg


# ── Consumption side ──────────────────────────────────────────────────────────
# The write side above is only half the loop: distilling episodes into a ledger
# changes nothing until a proposer READS it before acting. These queries are that
# read side — surface a situation's track record so the caller can reuse what works
# (strategies) and steer away from what keeps failing (failure memory).
#
# Both are best-effort and fail-open: they return empty ([]/None) if consolidation
# is disabled or the table doesn't exist yet, so a proposer can call them
# unconditionally without a cycle-breaking dependency on the ledger being populated.

# Whitelisted ORDER BY clauses — keyed by a safe name so the SQL is never built
# from caller-supplied text (no injection surface). "experience" = most-established
# first; "success" = best strategies first; "failure" = worst offenders first.
_ORDERINGS = {
    "experience": "episodes_seen DESC, updated_at DESC",
    "success": "mean_task_success DESC, success_count DESC, episodes_seen DESC",
    "failure": "failure_count DESC, mean_task_success ASC, episodes_seen DESC",
}

_FETCH_COLS = ("situation_key, action_type, goal_id, kind, success_count, "
               "failure_count, mean_task_success, episodes_seen, description")


def _row_to_pattern(row) -> Pattern:
    return Pattern(
        situation_key=row["situation_key"],
        action_type=row["action_type"] or "",
        goal_id=row["goal_id"],
        kind=row["kind"],
        success_count=row["success_count"],
        failure_count=row["failure_count"],
        mean_task_success=float(row["mean_task_success"]),
        episodes_seen=row["episodes_seen"],
        description=row["description"] or "",
    )


async def fetch_patterns(
    pool,
    *,
    agent_id: str = "",
    kinds: tuple[str, ...] | None = None,
    min_episodes: int = 2,
    order: str = "experience",
    limit: int = 12,
) -> list[Pattern]:
    """Read distilled per-situation patterns for a proposer to consult before acting.

    ``kinds`` filters to e.g. ``("strategy",)`` or ``("failure",)`` (None = all).
    ``min_episodes`` drops one-off situations so a single fluke isn't surfaced as a
    "strategy". ``order`` is a whitelisted key into :data:`_ORDERINGS`. Best-effort:
    returns ``[]`` if consolidation is disabled, the table is missing, or on any error.

    Note: consolidation now writes the ledger PER OWNER (T028 — see
    :func:`consolidate_all_owners`), so a reader must pass the acting agent's
    ``effective_owner()`` to see its own patterns; the '' default reads only the
    legacy/unowned bucket.
    """
    if not getattr(config.settings, "consolidation_enabled", False):
        return []
    order_by = _ORDERINGS.get(order, _ORDERINGS["experience"])
    sql = (
        f"SELECT {_FETCH_COLS} FROM symbol_consolidated_patterns "
        "WHERE agent_id = $1 AND episodes_seen >= $2 "
        "AND ($3::text[] IS NULL OR kind = ANY($3::text[])) "
        f"ORDER BY {order_by} LIMIT $4"
    )
    try:
        # None ⇒ all kinds (NULL branch); an (even empty) tuple ⇒ filter to exactly
        # those kinds, so kinds=() correctly matches nothing rather than everything.
        kinds_arg = None if kinds is None else list(kinds)
        rows = await pool.fetch(sql, agent_id, min_episodes, kinds_arg, limit)
        return [_row_to_pattern(r) for r in rows]
    except Exception as e:  # noqa: BLE001 — additive read, never a cycle-breaker
        log.debug("fetch_patterns failed (fail-open to empty): %s", e)
        return []


async def lookup_pattern(
    pool,
    action_type: str,
    goal_id: int | None,
    *,
    agent_id: str = "",
) -> Pattern | None:
    """Targeted lookup of the ONE ledger row for a specific ``(action_type, goal_id)``
    situation — for a dispatch-time check on the exact action about to fire ("this
    situation has failed N/N times"). Best-effort: returns ``None`` if disabled,
    missing, or on error."""
    if not getattr(config.settings, "consolidation_enabled", False):
        return None
    sql = (f"SELECT {_FETCH_COLS} FROM symbol_consolidated_patterns "
           "WHERE agent_id = $1 AND situation_key = $2 LIMIT 1")
    try:
        row = await pool.fetchrow(sql, agent_id, _situation_key(action_type, goal_id))
        return _row_to_pattern(row) if row else None
    except Exception as e:  # noqa: BLE001
        log.debug("lookup_pattern failed (fail-open to None): %s", e)
        return None
