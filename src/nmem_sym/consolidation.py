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
_CLAIM_SQL = """
UPDATE symbol_episodes SET consolidated = TRUE
WHERE id IN (
    SELECT id FROM symbol_episodes WHERE NOT consolidated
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
    """Sweep unconsolidated episodes into the per-situation pattern ledger, then mark them
    consumed (exactly once). Returns a summary dict. No-op (``enabled=False``) unless
    ``NMEM_SYM_CONSOLIDATION_ENABLED``. Best-effort; never raises."""
    if not getattr(config, "CONSOLIDATION_ENABLED", False):
        return {"enabled": False, "episodes": 0, "patterns": 0}
    if not await _ensure_table(pool):
        return {"episodes": 0, "patterns": 0, "error": "ensure_failed"}

    episodes: list[dict] = []
    patterns: list[Pattern] = []
    try:
        # Claim + record in ONE transaction: the claim (UPDATE … RETURNING, with FOR
        # UPDATE SKIP LOCKED) marks the batch consumed atomically, so concurrent triggers
        # take disjoint batches; a failure rolls back the claim too — exactly-once, no
        # double-count.
        async with pool.acquire() as conn:
            async with conn.transaction():
                rows = await conn.fetch(_CLAIM_SQL, batch_limit)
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
