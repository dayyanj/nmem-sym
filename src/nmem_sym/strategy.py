"""Strategy memory above procedures (Slice D+) — portable meta-patterns.

A procedure is a concrete compiled reasoning pattern (a specific ``edge_type_sequence`` over
specific node types). A *strategy* is the meta-pattern ABOVE procedures: the abstract shape
(the ``edge_type_sequence`` alone) that recurs across several concrete procedures. Because
the shape is node-agnostic, it TRANSFERS — "reproduce → isolate → fix" is one strategy whether
the bug is in billing or in auth.

Procedures are deduped by edge-type shape (``procedural._compile_pattern`` reinforces the
existing row rather than inserting a second), so recurrence never shows up as duplicate rows —
it shows up as **source-trace breadth**: each time the same shape recompiles from a new trace,
that trace is merged into the procedure's ``source_trace_ids``. So ``induce_strategies``
promotes each active procedure whose shape has generalized across ≥ ``min_instances`` distinct
source traces (that breadth IS the transfer evidence) into ``symbol_strategies``, carrying its
track record. That lets a proposer reach for a *proven way of approaching things* by its
abstract shape, distinct from the concrete procedure row (node types, preconditions, …).

Opt-in via ``NMEM_SYM_STRATEGY_MEMORY`` (default off → no table, no induction, byte-identical).
Best-effort throughout. Strategies are re-derived from the current procedure set each sweep
(a full per-signature refresh), so a strategy always reflects its live instances.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass

from nmem_sym import config
from nmem_sym.viz_events import viz_emit

log = logging.getLogger(__name__)

_table_ready = False

SYMBOL_STRATEGIES_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS symbol_strategies (
    id             BIGSERIAL PRIMARY KEY,
    agent_id       TEXT NOT NULL DEFAULT '',
    meta_signature TEXT NOT NULL,               -- the edge-type shape (dedupe key)
    name           TEXT NOT NULL DEFAULT '',
    description    TEXT NOT NULL DEFAULT '',
    instance_count INT NOT NULL DEFAULT 0,       -- procedures sharing this shape
    procedure_ids  JSONB NOT NULL DEFAULT '[]',
    total_success  INT NOT NULL DEFAULT 0,
    total_trials   INT NOT NULL DEFAULT 0,
    mean_reward    FLOAT NOT NULL DEFAULT 0.0,   -- trial-weighted across instances
    updated_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (agent_id, meta_signature)
);
"""

# Full refresh per signature — a strategy always reflects its current instances.
_UPSERT_SQL = """
INSERT INTO symbol_strategies
    (agent_id, meta_signature, name, description, instance_count, procedure_ids,
     total_success, total_trials, mean_reward, updated_at)
VALUES ($1, $2, $3, $4, $5, $6::jsonb, $7, $8, $9, NOW())
ON CONFLICT (agent_id, meta_signature) DO UPDATE SET
    name           = EXCLUDED.name,
    description    = EXCLUDED.description,
    instance_count = EXCLUDED.instance_count,
    procedure_ids  = EXCLUDED.procedure_ids,
    total_success  = EXCLUDED.total_success,
    total_trials   = EXCLUDED.total_trials,
    mean_reward    = EXCLUDED.mean_reward,
    updated_at     = NOW()
"""


@dataclass
class Strategy:
    meta_signature: str
    name: str
    description: str
    instance_count: int
    procedure_ids: list[int]
    total_success: int
    total_trials: int
    mean_reward: float


def _as_list(raw) -> list:
    if isinstance(raw, str):
        try:
            return json.loads(raw) or []
        except (ValueError, TypeError):
            return []
    return list(raw or [])


def _mine_strategies(procedures: list[dict], *, min_instances: int = 2,
                     min_length: int = 2) -> list[Strategy]:
    """Promote each procedure whose edge-type shape generalized across ≥ min_instances
    distinct source traces (breadth = transfer evidence). Pure (no I/O) so it's unit-testable.
    A shape shorter than min_length isn't a transferable strategy (a single step is just an
    action). Procedures are unique per edge shape, so recurrence is source-trace breadth, not
    duplicate rows (see module docstring)."""
    strategies: list[Strategy] = []
    for p in procedures:
        seq = _as_list(p.get("edge_type_sequence"))
        if len(seq) < min_length:
            continue
        breadth = len(_as_list(p.get("source_trace_ids")))
        if breadth < min_instances:
            continue
        sig = "→".join(str(e) for e in seq)
        success = int(p.get("success_count") or 0)
        trials = int(p.get("trial_count") or 0)
        reward = float(p.get("reward") or 0.0)
        desc = (f"[{sig}] generalized across {breadth} contexts: "
                f"{success}/{trials} succeeded (reward {reward:.2f})")
        strategies.append(Strategy(sig, f"strategy: {sig}", desc, breadth, [p["id"]],
                                   success, trials, reward))
    return strategies


async def _ensure_table(pool) -> bool:
    global _table_ready
    if _table_ready:
        return True
    try:
        await pool.execute(SYMBOL_STRATEGIES_TABLE_SQL)
        _table_ready = True
    except Exception as e:  # noqa: BLE001
        log.warning("symbol_strategies table ensure failed: %s", e)
        return False
    return True


async def induce_strategies(pool, *, agent_id: str = "", min_instances: int = 2,
                            min_length: int = 2) -> dict:
    """Sweep active procedures → promote recurring edge-type shapes into symbol_strategies.
    No-op (``enabled=False``) unless ``STRATEGY_MEMORY_ENABLED``. Best-effort; never raises."""
    if not getattr(config.settings, "strategy_memory_enabled", False):
        return {"enabled": False, "strategies": 0}
    if not await _ensure_table(pool):
        return {"strategies": 0, "error": "ensure_failed"}
    try:
        rows = await pool.fetch(
            "SELECT id, name, description, edge_type_sequence, source_trace_ids, "
            "success_count, trial_count, reward FROM symbol_procedures WHERE status = 'active'")
        strategies = _mine_strategies([dict(r) for r in rows],
                                      min_instances=min_instances, min_length=min_length)
        for s in strategies:
            await pool.execute(
                _UPSERT_SQL, agent_id, s.meta_signature, s.name, s.description,
                s.instance_count, json.dumps(s.procedure_ids),
                s.total_success, s.total_trials, s.mean_reward)
        # Prune stale strategies: a shape that dropped below min_instances (e.g. one of its
        # procedures went inactive) must not keep being surfaced. Delete rows for this agent
        # whose signature isn't in the freshly-mined set (empty set → clear them all).
        await pool.execute(
            "DELETE FROM symbol_strategies WHERE agent_id = $1 "
            "AND NOT (meta_signature = ANY($2::text[]))",
            agent_id, [s.meta_signature for s in strategies])
    except Exception as e:  # noqa: BLE001
        log.warning("induce_strategies failed: %s", e)
        return {"strategies": 0, "error": "write_failed"}
    if strategies:
        log.info("induced %d portable strategies from procedures", len(strategies))
        await viz_emit("strategy.induced", {"count": len(strategies)})
    return {"strategies": len(strategies)}


async def format_strategy_context(pool, *, agent_id: str = "", limit: int = 5) -> str:
    """Surface the best portable strategies (trial-weighted reward, then breadth) so a
    proposer can reuse a proven way of approaching things. '' if disabled/empty/error."""
    if not getattr(config.settings, "strategy_memory_enabled", False):
        return ""
    try:
        rows = await pool.fetch(
            "SELECT description FROM symbol_strategies WHERE agent_id = $1 "
            "ORDER BY mean_reward DESC, instance_count DESC LIMIT $2", agent_id, limit)
    except Exception as e:  # noqa: BLE001
        log.debug("format_strategy_context failed: %s", e)
        return ""
    if not rows:
        return ""
    lines = ["## Portable strategies (meta-patterns that transfer across tasks)"]
    lines += [f"- {r['description']}" for r in rows]
    return "\n".join(lines)
