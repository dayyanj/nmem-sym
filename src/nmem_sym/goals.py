"""
Goal-directed reasoning for nmem-sym.

Decomposes high-level objectives into sub-goals using the knowledge graph,
tracks progress, detects impasses (like SOAR), and resolves them.

Goals are the planning layer between drives ("why") and procedures ("how"):
  Drives → Goals → Procedures → Action → Self-model observes → Drives

Goals come from four sources:
1. Drive intents — when a drive fires, the intent becomes a goal
2. External injection — human-directed via bridge.inject_goal()
3. Self-model gaps — coverage/capability gaps auto-generate goals
4. Prediction failures — refuted predictions generate investigation goals

Opt-in via NMEM_SYM_GOALS_ENABLED=1.
"""
from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from . import config
from .viz_events import viz_emit

if TYPE_CHECKING:
    from .api import SymbolGraph
    from .bridge import SymbolBridge
    from .drives import DriveAccumulator, Intent

log = logging.getLogger(__name__)


# ── Table SQL (idempotent) ──────────────────────────────────

GOALS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS symbol_goals (
    id                    BIGSERIAL PRIMARY KEY,
    objective             TEXT NOT NULL,
    objective_embedding   vector(384),
    priority              FLOAT NOT NULL DEFAULT 0.5,
    deadline              TIMESTAMP WITH TIME ZONE,
    parent_id             BIGINT REFERENCES symbol_goals(id) ON DELETE SET NULL,
    depth                 INTEGER NOT NULL DEFAULT 0,
    status                TEXT NOT NULL DEFAULT 'pending',
    progress              FLOAT NOT NULL DEFAULT 0.0,
    impasse_cycles        INTEGER NOT NULL DEFAULT 0,
    impasse_type          TEXT,
    procedure_ids         JSONB NOT NULL DEFAULT '[]',
    source_type           TEXT NOT NULL DEFAULT 'external',
    source_ref            JSONB NOT NULL DEFAULT '{}',
    created_at            TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    updated_at            TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    resolved_at           TIMESTAMP WITH TIME ZONE,
    metadata              JSONB NOT NULL DEFAULT '{}',
    owner_agent           TEXT
);
-- Backfill for a pre-B-i table (CREATE TABLE IF NOT EXISTS is a no-op if it already exists,
-- so the owner index below would fail on the missing column). Idempotent; mirrors migration 017.
ALTER TABLE symbol_goals ADD COLUMN IF NOT EXISTS owner_agent TEXT;
CREATE INDEX IF NOT EXISTS idx_goals_status
    ON symbol_goals (status)
    WHERE status IN ('pending', 'active', 'decomposed', 'pursuing');
CREATE INDEX IF NOT EXISTS idx_goals_owner_status
    ON symbol_goals (owner_agent, status)
    WHERE status IN ('pending', 'active', 'decomposed', 'pursuing');
CREATE INDEX IF NOT EXISTS idx_goals_parent
    ON symbol_goals (parent_id) WHERE parent_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_goals_priority
    ON symbol_goals (priority DESC)
    WHERE status IN ('pending', 'active', 'decomposed', 'pursuing');
CREATE INDEX IF NOT EXISTS idx_goals_objective_emb
    ON symbol_goals USING hnsw (objective_embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
"""

# Active statuses for filtering
ACTIVE_STATUSES = ('pending', 'active', 'decomposed', 'pursuing')


# ── Data types ──────────────────────────────────────────────

@dataclass
class Goal:
    """A goal in the system."""
    id: int
    objective: str
    priority: float
    status: str
    parent_id: int | None
    depth: int
    progress: float
    impasse_cycles: int
    impasse_type: str | None
    procedure_ids: list[int]
    source_type: str
    source_ref: dict


@dataclass
class GoalDecomposition:
    """Result of decomposing a goal into sub-goals."""
    parent_goal_id: int
    sub_goals_created: int = 0
    procedures_matched: int = 0
    gaps: int = 0


@dataclass
class GoalStats:
    """Aggregate goal statistics."""
    total: int = 0
    by_status: dict[str, int] = field(default_factory=dict)
    active: int = 0
    achieved: int = 0
    impasses: int = 0
    avg_depth: float = 0


# ── Goal lifecycle ─────────────────────────────────────────


async def create_goal(
    pool,
    embedder,
    objective: str,
    priority: float = 0.5,
    source_type: str = "external",
    source_ref: dict | None = None,
    parent_id: int | None = None,
    deadline=None,
    owner_agent: str | None = None,
) -> int:
    """Create a new goal.

    `deadline` (a timezone-aware datetime) is finally wired here (0.9.0) so
    obligation-sourced goals carry their due date.

    `owner_agent` (Path B / B-i) stamps the goal's owner so a shared-graph agent's
    owner-scoped pursuit sees only its own goals; `None` = unscoped/legacy (additive).

    Returns the goal ID.
    """
    embedding = embedder.encode(objective).tolist()

    # Determine depth from parent
    depth = 0
    if parent_id is not None:
        parent_depth = await pool.fetchval(
            "SELECT depth FROM symbol_goals WHERE id = $1", parent_id,
        )
        if parent_depth is not None:
            depth = parent_depth + 1

    # Enforce max depth
    if depth >= config.settings.goal_max_depth:
        log.warning("Goal depth %d >= max %d, skipping: %s",
                    depth, config.settings.goal_max_depth, objective[:80])
        return -1

    row = await pool.fetchrow("""
        INSERT INTO symbol_goals
            (objective, objective_embedding, priority, parent_id, depth,
             source_type, source_ref, deadline, owner_agent)
        VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb, $8, $9)
        RETURNING id
    """,
        objective,
        json.dumps(embedding),
        priority,
        parent_id,
        depth,
        source_type,
        json.dumps(source_ref or {}),
        deadline,
        owner_agent,
    )

    goal_id = row["id"]

    await viz_emit("goal.created", {
        "goal_id": goal_id,
        "objective": objective[:120],
        "priority": round(priority, 3),
        "source_type": source_type,
        "parent_id": parent_id,
        "depth": depth,
    })

    log.info("Created goal #%d (depth=%d, priority=%.2f): %s",
             goal_id, depth, priority, objective[:80])
    return goal_id


# Concern kinds eligible for semantic goal reinforcement (dedup). ONLY ephemeral free-text topic
# concerns, whose near-duplicate descriptions genuinely mean "the same topic re-detected" (the
# churn source). Identity-bound kinds (prediction/entity/obligation) are EXCLUDED — their
# descriptions are degenerate id-only strings that embed near-identically to siblings and would be
# wrongly merged. Used symmetrically: the producer only stores target_emb for these kinds (so
# identity-bound goals never enter the candidate set) AND only reinforces for these incoming kinds.
REINFORCE_TOPIC_KINDS = frozenset({"curiosity_signal", "recall_query", "self_coverage"})


async def create_goal_from_intent(
    pool, embedder, intent: "Intent", *, objective: str | None = None,
    owner_agent: str | None = None,
) -> int:
    """Create a goal from a drive intent (A5 — reconnects the drives->goals edge).

    Revived from dead code: the arbiter now calls this (gated by
    DRIVES_CREATE_GOALS) so a persistent, targeted drive becomes a durable goal.
    When the intent carries a targeting concern, its key is stored in ``source_ref``
    so callers can dedup goals per concern.

    ``objective`` optionally overrides the templated objective (DRIVES_GOAL_LLM_ENRICH
    passes an LLM-enriched, actuator-appropriate one); source_type/source_ref/priority
    are unchanged so concern-dedup and the drive linkage are preserved either way.
    """
    context = intent.context or {}
    objective = objective or f"Satisfy {intent.drive_name} drive: {context.get('reason', intent.action)}"
    source_ref = {
        "drive": intent.drive_name,
        "action": intent.action,
        "pressure": intent.pressure,
    }
    target = context.get("target")
    if target and target.get("key"):
        source_ref["target_key"] = target["key"]
    # Persist the TARGET-DESCRIPTION embedding (a stable topic anchor, independent of how the
    # objective is later worded/enriched) so the producer can dedup near-duplicate drive goals
    # apples-to-apples (target-emb vs target-emb) rather than target-desc vs enriched-objective,
    # which scores low even for identical concerns. See bridge._maybe_create_goal_from_intent.
    # Prefer the FULL activation text over the display 'description' (which is truncated to
    # summary[:80] for curiosity signals) — otherwise distinct signals sharing the first 80
    # chars would embed identically and wrongly dedup each other's goals (codex P2). Must match
    # the precedence used by the producer's dedup query in bridge._maybe_create_goal_from_intent.
    desc = ((target or {}).get("activation") or (target or {}).get("description")
            or context.get("reason") or "").strip()
    # Only topic concerns get a target_emb — so identity-bound goals (prediction/entity) never
    # become semantic-dedup candidates (symmetric with the producer's incoming-kind gate).
    if desc and (target or {}).get("kind") in REINFORCE_TOPIC_KINDS:
        source_ref["target_desc"] = desc[:300]
        try:
            source_ref["target_emb"] = embedder.encode(desc).tolist()
        except Exception:  # noqa: BLE001 — embedding is best-effort; goal still created
            pass
    return await create_goal(
        pool, embedder,
        objective=objective,
        priority=intent.pressure,
        source_type="drive_intent",
        source_ref=source_ref,
        owner_agent=owner_agent,
    )


async def decompose_goal(pool, graph: "SymbolGraph", goal_id: int) -> GoalDecomposition:
    """Decompose a goal into sub-goals using spreading activation.

    Uses causal activation to find the gap between current state and goal.
    Creates sub-goals for each stepping stone, and matches procedures.
    """
    from .activation import ActivationParams, spread_activation
    from .prediction import CAUSAL_EDGE_TYPES

    result = GoalDecomposition(parent_goal_id=goal_id)

    goal = await pool.fetchrow(
        "SELECT objective, objective_embedding, depth, owner_agent FROM symbol_goals WHERE id = $1",
        goal_id,
    )
    if not goal:
        return result

    if goal["depth"] >= config.settings.goal_max_depth - 1:
        log.debug("Goal #%d at max depth, skipping decomposition", goal_id)
        return result

    # Run causal activation from goal embedding
    goal_emb = json.loads(goal["objective_embedding"]) if isinstance(
        goal["objective_embedding"], str
    ) else goal["objective_embedding"]

    params = ActivationParams(
        max_hops=3,
        decay_factor=0.7,
        max_activated_nodes=30,
        timeout_ms=500,
        threshold_scale=0.7,
        edge_type_filter=frozenset(CAUSAL_EDGE_TYPES),
        interventional=True,
    )

    activation_result = await spread_activation(
        graph.pool, goal_emb, goal["objective"], params=params,
    )

    if not activation_result.activated_nodes:
        log.debug("Goal #%d: no activated nodes for decomposition", goal_id)
        return result

    # Identify stepping stones — nodes not directly matching the goal
    # but on the causal path toward it
    sub_goal_candidates = []
    for node in activation_result.activated_nodes:
        # Skip seeds (they're the starting point, not stepping stones)
        if node.hop == 0:
            continue
        # Skip if too many sub-goals already
        if len(sub_goal_candidates) >= config.settings.goal_max_sub_goals:
            break
        sub_goal_candidates.append(node)

    # Create sub-goals ordered by hop distance
    sub_goal_candidates.sort(key=lambda n: n.hop)

    for node in sub_goal_candidates:
        sub_objective = f"Establish: {node.label}"
        sub_id = await create_goal(
            pool, graph._embedder,
            objective=sub_objective,
            priority=goal.get("priority", 0.5) if hasattr(goal, "get") else 0.5,
            source_type="decomposition",
            source_ref={"parent_goal_id": goal_id, "target_node_id": node.id},
            parent_id=goal_id,
            owner_agent=goal["owner_agent"],
        )
        if sub_id > 0:
            result.sub_goals_created += 1

            # Try to match a procedure for this sub-goal
            from .procedural import find_matching_procedures
            sub_emb = graph._embedder.encode(sub_objective).tolist()
            procs = await find_matching_procedures(pool, sub_emb, limit=1)
            if procs:
                result.procedures_matched += 1
                await pool.execute("""
                    UPDATE symbol_goals
                    SET status = 'pursuing',
                        procedure_ids = $2::jsonb,
                        updated_at = NOW()
                    WHERE id = $1
                """, sub_id, json.dumps([p.id for p in procs]))
            else:
                result.gaps += 1

    # Update parent goal status
    if result.sub_goals_created > 0:
        await pool.execute("""
            UPDATE symbol_goals
            SET status = 'decomposed', updated_at = NOW()
            WHERE id = $1
        """, goal_id)

        await viz_emit("goal.decomposed", {
            "goal_id": goal_id,
            "sub_goal_count": result.sub_goals_created,
            "procedures_matched": result.procedures_matched,
            "gaps": result.gaps,
        })

    return result


async def update_goal_progress(pool, goal_id: int, owner_agent: str | None = None) -> float:
    """Recompute goal progress from sub-goal status.

    Progress = achieved_sub_goals / total_sub_goals.
    Returns the new progress value.

    Hive agency scoping (Path B / B-i): `owner_agent` is carried into the terminal
    `resolve_goal` so recursive parent-of-parent propagation stays owner-scoped — a scoped
    child can never resolve a foreign/NULL-owner ancestor up the chain. `None` = unscoped
    (byte-identical)."""
    rows = await pool.fetch("""
        SELECT status FROM symbol_goals WHERE parent_id = $1
    """, goal_id)

    if not rows:
        return 0.0

    total = len(rows)
    achieved = sum(1 for r in rows if r["status"] == "achieved")
    progress = achieved / total

    await pool.execute("""
        UPDATE symbol_goals
        SET progress = $2, updated_at = NOW()
        WHERE id = $1
    """, goal_id, progress)

    await viz_emit("goal.progress", {
        "goal_id": goal_id,
        "progress": round(progress, 3),
    })

    # If all sub-goals achieved, mark parent as achieved (owner-scoped so the resolve's own
    # upward propagation cannot cross into a foreign ancestor).
    if progress >= 1.0:
        await resolve_goal(pool, goal_id, "achieved", owner_agent=owner_agent)

    return progress


async def resolve_goal(
    pool, goal_id: int, status: str,
    procedure_ids: list[int] | None = None,
    *,
    credit_procedures: bool = True,
    owner_agent: str | None = None,
) -> None:
    """Mark a goal as achieved, failed, or abandoned.

    ``credit_procedures=False`` suppresses the A2 utility-plasticity trial (both the
    success and failed paths). Use it when the resolution is NOT an actuator outcome —
    e.g. the orphan reaper resolving a goal because its target prediction was pruned or
    ground elsewhere: crediting/penalising the goal's stored procedures there would train
    A2 on retention/grounding, not on what a procedure actually did. Note ``procedure_ids=
    None`` PRESERVES any IDs already on the row (see the CASE below), so a stored-ID goal
    would otherwise be rewarded from ``_reward_goal_procedures`` reading them off the row —
    the flag is the safe way to say "resolve, but do not touch A2".
    """
    # Hive agency scoping (Path B / B-i): when `owner_agent` is given, only the owning
    # agent may resolve its goal; if the row isn't ours the UPDATE matches nothing and we
    # emit/reward/propagate NOTHING. `owner_agent=None` = legacy unscoped (byte-identical:
    # the UPDATE runs the same and we always proceed).
    resolved = await pool.fetchrow("""
        UPDATE symbol_goals
        SET status = $2,
            procedure_ids = CASE WHEN $3::jsonb IS NOT NULL
                            THEN $3::jsonb ELSE procedure_ids END,
            resolved_at = NOW(),
            updated_at = NOW()
        WHERE id = $1
          AND ($4::text IS NULL OR owner_agent = $4)
        RETURNING id
    """, goal_id, status,
        json.dumps(procedure_ids) if procedure_ids else None,
        owner_agent,
    )
    if owner_agent is not None and resolved is None:
        return   # not our goal on the shared graph — resolve/emit/reward nothing

    if status == "achieved":
        await viz_emit("goal.achieved", {
            "goal_id": goal_id,
            "procedure_ids": procedure_ids or [],
        })
        # A2 — utility-weighted plasticity: credit the procedures that achieved
        # this goal (success, utility = progress). Off by default (byte-identical);
        # never lets a plasticity error break resolution.
        if credit_procedures and config.settings.utility_plasticity_enabled:
            await _reward_goal_procedures(pool, goal_id, success=True)
    elif status in ("abandoned", "failed"):
        # Both are non-success outcomes for the procedures pursued toward the goal: a goal
        # abandoned (priority decayed / gave up) OR actively failed (an actuator ran and did
        # not achieve it) is a FAILED TRIAL. Recording it (success=False, utility=0) is what
        # makes A2's `reward` track the achieved-utility RATE rather than cumulative credit,
        # so greedy retrieval can't lock onto a procedure that merely got lucky once — and it
        # closes the actuation bridge's failure path (a pursued-but-failed goal must teach A2,
        # not silently store procedure_ids). Emit the matching viz event either way.
        if status == "abandoned":
            await viz_emit("goal.abandoned", {
                "goal_id": goal_id, "reason": "priority_below_threshold",
            })
        else:
            await viz_emit("goal.failed", {
                "goal_id": goal_id, "procedure_ids": procedure_ids or [],
            })
        if credit_procedures and config.settings.utility_plasticity_enabled:
            await _reward_goal_procedures(pool, goal_id, success=False)

    # Propagate to parent — but NEVER across owners on a shared graph. When this resolve is
    # owner-scoped, only propagate into a parent WE own; a foreign (or NULL-owner) parent must not
    # have its progress mutated or be auto-resolved by our child. `owner_agent=None` = legacy
    # unscoped → propagate unconditionally (byte-identical). Owner-preserved trees (decompose
    # stamps children with the parent's owner) satisfy the same-owner check and propagate as before.
    parent = await pool.fetchrow(
        "SELECT parent_id, (SELECT owner_agent FROM symbol_goals p WHERE p.id = g.parent_id) "
        "AS parent_owner FROM symbol_goals g WHERE g.id = $1", goal_id,
    )
    if parent and parent["parent_id"] is not None:
        if owner_agent is None or parent["parent_owner"] == owner_agent:
            await update_goal_progress(pool, parent["parent_id"], owner_agent=owner_agent)


async def _reward_goal_procedures(pool, goal_id: int, *, success: bool) -> None:
    """Record a goal OUTCOME for the procedures pursued toward it (A2).

    On achievement (``success=True``) the achieved utility is the goal's
    ``progress`` (defaulting to full credit for a directly-achieved goal with no
    sub-goal accounting); on abandonment (``success=False``) it is 0.0, marking a
    failed trial so ``reward`` tracks the achieved-utility RATE. Best-effort — a
    plasticity failure never breaks goal resolution.
    """
    try:
        row = await pool.fetchrow(
            "SELECT procedure_ids, progress FROM symbol_goals WHERE id = $1",
            goal_id,
        )
        if row is None:
            return
        raw = row["procedure_ids"]
        pids = json.loads(raw) if isinstance(raw, str) else (raw or [])
        if not pids:
            return
        if success:
            progress = row["progress"] or 0.0
            utility = progress if progress > 0 else 1.0
        else:
            utility = 0.0
        from .procedural import reward_procedures  # lazy: avoid import cycle
        await reward_procedures(pool, pids, utility, success=success)
    except Exception as e:
        log.warning("utility reinforcement for goal #%s failed: %s", goal_id, e)


async def abandon_stale_goals(pool, max_impasse_cycles: int | None = None,
                              owner_agent: str | None = None) -> int:
    """Abandon goals that have been in impasse too long.

    Hive agency scoping (Path B / B-ii, driven per-agent by run_goal_lifecycle): when owner_agent is
    set, only THAT agent's stale goals are abandoned. None = unscoped = today's behavior (additive)."""
    threshold = max_impasse_cycles or config.settings.goal_impasse_threshold
    abandon_priority = config.settings.goal_priority_abandon_threshold

    rows = await pool.fetch("""
        SELECT id, objective, priority, impasse_cycles
        FROM symbol_goals
        WHERE status IN ('active', 'decomposed', 'pursuing')
          AND impasse_cycles >= $1
          AND priority < $2
          AND ($3::text IS NULL OR owner_agent = $3)
    """, threshold, abandon_priority, owner_agent)

    for row in rows:
        await resolve_goal(pool, row["id"], "abandoned", owner_agent=owner_agent)
        log.info("Abandoned stale goal #%d (impasse_cycles=%d, priority=%.2f): %s",
                 row["id"], row["impasse_cycles"], row["priority"],
                 row["objective"][:80])

    return len(rows)


# ── Impasse detection and resolution ──────────────────────


async def detect_impasses(pool, owner_agent: str | None = None) -> list[Goal]:
    """Find goals in impasse (active but not progressing).

    Hive agency scoping (Path B / B-ii): when owner_agent is set, only THAT agent's impassed goals
    are returned. None = unscoped = today's behavior (additive)."""
    rows = await pool.fetch("""
        SELECT id, objective, priority, status, parent_id, depth,
               progress, impasse_cycles, impasse_type, procedure_ids,
               source_type, source_ref
        FROM symbol_goals
        WHERE status IN ('active', 'decomposed', 'pursuing')
          AND impasse_cycles >= $1
          AND ($2::text IS NULL OR owner_agent = $2)
        ORDER BY priority DESC
        LIMIT 20
    """, config.settings.goal_impasse_threshold, owner_agent)

    result = []
    for r in rows:
        result.append(Goal(
            id=r["id"],
            objective=r["objective"],
            priority=r["priority"],
            status=r["status"],
            parent_id=r["parent_id"],
            depth=r["depth"],
            progress=r["progress"],
            impasse_cycles=r["impasse_cycles"],
            impasse_type=r["impasse_type"],
            procedure_ids=json.loads(r["procedure_ids"])
                if isinstance(r["procedure_ids"], str)
                else r["procedure_ids"],
            source_type=r["source_type"],
            source_ref=json.loads(r["source_ref"])
                if isinstance(r["source_ref"], str)
                else r["source_ref"],
        ))
    return result


async def resolve_impasse(
    pool, graph: "SymbolGraph", goal: Goal,
    drives: "DriveAccumulator | None" = None,
    owner_agent: str | None = None,
) -> str:
    """Attempt to resolve a goal impasse.

    Returns the resolution strategy used. Hive agency scoping (Path B / B-ii): `owner_agent` is
    forwarded into the abandon path's `resolve_goal` so a scoped lifecycle can't resolve/propagate
    into a foreign-owned goal. None = unscoped = today's behavior (additive)."""
    # Classify impasse
    sub_goals = await pool.fetch("""
        SELECT id, status, procedure_ids
        FROM symbol_goals
        WHERE parent_id = $1
    """, goal.id)

    has_procedures = any(
        (json.loads(sg["procedure_ids"]) if isinstance(sg["procedure_ids"], str)
         else sg["procedure_ids"])
        for sg in sub_goals
    )

    if not has_procedures:
        # No procedure impasse — inject exploration pressure
        impasse_type = "no_procedure"
        if drives is not None:
            drives.inject_pressure("novelty", 0.15,
                          f"goal #{goal.id} has no matching procedures")
            drives.inject_pressure("competence", 0.1,
                          f"need capability for: {goal.objective[:60]}")

        await viz_emit("goal.impasse", {
            "goal_id": goal.id,
            "objective": goal.objective[:120],
            "impasse_type": impasse_type,
            "impasse_cycles": goal.impasse_cycles,
        })

        # Update impasse type
        await pool.execute("""
            UPDATE symbol_goals
            SET impasse_type = $2, updated_at = NOW()
            WHERE id = $1
        """, goal.id, impasse_type)

        return impasse_type

    # Stalled impasse — progress hasn't changed
    impasse_type = "stalled"

    if goal.priority < config.settings.goal_priority_abandon_threshold:
        # Priority too low — abandon
        await resolve_goal(pool, goal.id, "abandoned", owner_agent=owner_agent)
        return "abandoned"

    # Otherwise — re-decompose (try again with fresh activation)
    await pool.execute("""
        UPDATE symbol_goals
        SET status = 'active',
            impasse_type = $2,
            updated_at = NOW()
        WHERE id = $1
    """, goal.id, impasse_type)

    await decompose_goal(pool, graph, goal.id)

    await viz_emit("goal.impasse", {
        "goal_id": goal.id,
        "objective": goal.objective[:120],
        "impasse_type": impasse_type,
        "impasse_cycles": goal.impasse_cycles,
    })

    return "re-decomposed"


# ── Search augmentation ────────────────────────────────────


async def find_active_goals(
    pool, query_embedding: list[float], *, limit: int = 3,
    owner_agent: str | None = None,
) -> list[Goal]:
    """Find active goals relevant to a query.

    Hive agency scoping (Path B / B-i): when `owner_agent` is given, only that agent's
    goals surface into its context — never another agent's on a shared graph.
    `owner_agent=None` = unscoped = today's behavior (additive)."""
    rows = await pool.fetch("""
        SELECT id, objective, priority, status, parent_id, depth,
               progress, impasse_cycles, impasse_type, procedure_ids,
               source_type, source_ref,
               1 - (objective_embedding <=> $1::vector) AS similarity
        FROM symbol_goals
        WHERE status IN ('pending', 'active', 'decomposed', 'pursuing')
          AND objective_embedding IS NOT NULL
          AND ($3::text IS NULL OR owner_agent = $3)
        ORDER BY (1 - (objective_embedding <=> $1::vector)) DESC
        LIMIT $2
    """, json.dumps(query_embedding), limit, owner_agent)

    result = []
    for r in rows:
        if r["similarity"] < config.settings.goal_decomposition_min_similarity:
            continue
        result.append(Goal(
            id=r["id"],
            objective=r["objective"],
            priority=r["priority"],
            status=r["status"],
            parent_id=r["parent_id"],
            depth=r["depth"],
            progress=r["progress"],
            impasse_cycles=r["impasse_cycles"],
            impasse_type=r["impasse_type"],
            procedure_ids=json.loads(r["procedure_ids"])
                if isinstance(r["procedure_ids"], str)
                else r["procedure_ids"],
            source_type=r["source_type"],
            source_ref=json.loads(r["source_ref"])
                if isinstance(r["source_ref"], str)
                else r["source_ref"],
        ))
    return result


async def get_actionable_goals(
    pool, *, source_type: str | None = None, limit: int = 5, min_priority: float = 0.0,
    owner_agent: str | None = None,
) -> list[Goal]:
    """Actionable goals for a host actuator to pursue, ranked by PRIORITY (not query
    similarity, unlike find_active_goals). Filters to the active status set and, optionally,
    a single source_type (e.g. 'drive_intent' for the executive-loop actuation bridge).

    Excludes 'pursuing' so a goal already in flight isn't picked up again — the actuator
    should transition a goal to 'pursuing' while it works and resolve() it when done.

    Hive agency scoping (Path B / B-i): when `owner_agent` is given, returns ONLY that
    agent's goals (strict `= :me`); `None` = unscoped = today's behavior (additive).
    """
    rows = await pool.fetch("""
        SELECT id, objective, priority, status, parent_id, depth, progress,
               impasse_cycles, impasse_type, procedure_ids, source_type, source_ref
        FROM symbol_goals
        WHERE status IN ('pending', 'active', 'decomposed')
          AND priority >= $1
          AND ($2::text IS NULL OR source_type = $2)
          AND ($4::text IS NULL OR owner_agent = $4)
        ORDER BY priority DESC, created_at ASC
        LIMIT $3
    """, min_priority, source_type, limit, owner_agent)

    return [
        Goal(
            id=r["id"], objective=r["objective"], priority=r["priority"],
            status=r["status"], parent_id=r["parent_id"], depth=r["depth"],
            progress=r["progress"], impasse_cycles=r["impasse_cycles"],
            impasse_type=r["impasse_type"],
            procedure_ids=json.loads(r["procedure_ids"])
                if isinstance(r["procedure_ids"], str) else r["procedure_ids"],
            source_type=r["source_type"],
            source_ref=json.loads(r["source_ref"])
                if isinstance(r["source_ref"], str) else r["source_ref"],
        )
        for r in rows
    ]


async def mark_goal_pursuing(pool, goal_id: int, owner_agent: str | None = None) -> bool:
    """Atomically claim a goal for pursuit (pending/active/decomposed -> pursuing).

    Returns True iff this caller won the claim (the row transitioned); False if the goal
    was already pursuing or resolved — so concurrent/overlapping actuator cycles never
    double-pursue the same goal. The actuator then does the work and calls resolve_goal().

    Hive agency scoping (Path B / B-i): when `owner_agent` is given, the claim also requires
    the goal to be owned by that agent — one agent can never claim another's goal. `None` =
    unscoped = today's behavior (additive).
    """
    row = await pool.fetchrow("""
        UPDATE symbol_goals SET status = 'pursuing', updated_at = NOW()
        WHERE id = $1 AND status IN ('pending', 'active', 'decomposed')
          AND ($2::text IS NULL OR owner_agent = $2)
        RETURNING id
    """, goal_id, owner_agent)
    return row is not None


async def reap_orphaned_drive_goals(pool, owner_agent: str | None = None) -> int:
    """Resolve drive_intent verify goals whose target prediction is gone or already resolved.

    Hive agency scoping (Path B / B-ii): when owner_agent is set, only THAT agent's orphaned verify
    goals are reaped. None = unscoped = today's behavior (additive).

    A5 mints an uncertainty/verify goal when a prediction goes overdue, but the prediction can
    then be pruned by retention (pending TTL) or resolved by grounding — leaving the goal pointing
    at a prediction that no longer needs (or can be) verified, where an actuator would only thrash.
    Reap them so the goal pool stays actionable-and-real:
      - prediction RESOLVED (confirmed/refuted/expired) -> 'achieved' (the uncertainty WAS resolved)
      - prediction GONE (pruned)                         -> 'abandoned' (moot; never verified)
    Both resolve with credit_procedures=False -> no A2 signal, no false credit (the resolution
    reflects retention/grounding, not an actuator trial, even for a goal already 'pursuing').
    Returns the count reaped. v1 handles the dominant type keyed by source_ref.target_key
    ('...prediction_id=<n>'); a still-'pending' prediction is left alone (genuinely actionable).
    """
    try:
        rows = await pool.fetch("""
            SELECT id, source_ref->>'target_key' AS tk
            FROM symbol_goals
            WHERE source_type = 'drive_intent'
              AND status IN ('pending', 'active', 'decomposed', 'pursuing')
              AND source_ref->>'target_key' LIKE '%prediction_id=%'
              AND ($1::text IS NULL OR owner_agent = $1)
        """, owner_agent)
    except Exception as e:
        log.warning("reap_orphaned_drive_goals: fetch failed: %s", e)
        return 0

    reaped = 0
    for r in rows:
        m = re.search(r"prediction_id=(\d+)", r["tk"] or "")
        if not m:
            continue
        st = await pool.fetchval(
            "SELECT status FROM symbol_predictions WHERE id = $1", int(m.group(1)))
        if st == "pending":
            continue  # still a live, verifiable prediction — leave the goal actionable
        # gone (None) or resolved (confirmed/refuted/expired) → no longer actionable.
        # credit_procedures=False: this is a retention/grounding outcome, not an actuator
        # trial — never let a reaped goal's stored procedure_ids earn/lose A2 credit.
        await resolve_goal(pool, r["id"], "achieved" if st else "abandoned",
                           credit_procedures=False, owner_agent=owner_agent)
        reaped += 1

    if reaped:
        log.info("Reaped %d orphaned/resolved drive_intent verify goal(s)", reaped)
    return reaped


async def run_goal_lifecycle(pool, graph, *, owner_agent: str | None = None) -> dict:
    """Per-agent goal-lifecycle tick (Path B / B-ii Decision 2).

    Runs ONE agent's goal maintenance, owner-scoped, in the EXACT order the pre-D2 dreamstate
    cycle ran it: reap orphaned verify goals → impasse-cycle tick → decompose pending →
    detect + resolve impasses → abandon stale. This is the single entrypoint the runtime drives
    per-agent (agent_core `_lifecycle_loop`), so goal-lifecycle is AGENCY (per-agent) — it no
    longer rides the keeper's global dreamstate cycle.

    ORDER IS LOAD-BEARING (reap FIRST): pre-D2, the reap ran inside `dreamstate_once()` (Step 9b,
    dreamstate.py) and `_dreamstate_goals` ran AFTER it as a post-dreamstate hook — so reap
    resolved orphaned verify goals BEFORE the tick/detect/abandon could touch them. Reaping last
    would let `abandon_stale`/`resolve_impasse` grab a low-priority impassed verify goal (whose
    prediction resolved) and abandon it — `abandoned` (credit_procedures=True → a false A2 failure
    trial) instead of the old `achieved` (credit_procedures=False). The §7 parity gate
    (`test_lifecycle_parity_unscoped_equals_old_dreamstate_set`) asserts this equivalence.

    `owner_agent=None` runs the EXACT unscoped set that runs inside dreamstate today (isolated /
    legacy, byte-identical). Returns a small stats dict. Idempotent-safe EXCEPT the impasse-cycle
    tick (a monotonic counter): this must be the SOLE driver of that increment — the dreamstate-
    embedded copy is removed in the same round the runtime starts calling this (co-land)."""
    # 1. reap this agent's orphaned/resolved verify goals FIRST (as Step 9b did, pre-tick).
    #    Bounded EXACTLY as pre-D2 Step 9b was (dreamstate.py: try/except around the reap): a reap
    #    failure must NOT abort the rest of the lifecycle — pre-D2 the tick/decompose/detect/abandon
    #    (the _dreamstate_goals post-hook) still ran after a caught reap error, so we preserve that.
    try:
        reaped = await reap_orphaned_drive_goals(pool, owner_agent=owner_agent)
    except Exception as e:
        log.warning("run_goal_lifecycle: reap failed, continuing lifecycle: %s", e)
        reaped = 0

    # 2. impasse-cycle tick on this agent's active goals (reaped goals are now terminal → excluded)
    await pool.execute("""
        UPDATE symbol_goals
        SET impasse_cycles = impasse_cycles + 1, updated_at = NOW()
        WHERE status IN ('active', 'decomposed', 'pursuing')
          AND ($1::text IS NULL OR owner_agent = $1)
    """, owner_agent)

    # 3. activate + decompose this agent's pending goals (children inherit the parent's owner)
    pending = await pool.fetch("""
        SELECT id FROM symbol_goals
        WHERE status = 'pending'
          AND ($1::text IS NULL OR owner_agent = $1)
        ORDER BY priority DESC
        LIMIT 5
    """, owner_agent)
    for row in pending:
        await pool.execute(
            "UPDATE symbol_goals SET status='active', updated_at=NOW() WHERE id=$1", row["id"])
        await decompose_goal(pool, graph, row["id"])

    # 4. detect + resolve this agent's impasses
    impasses = await detect_impasses(pool, owner_agent=owner_agent)
    for goal in impasses:
        await resolve_impasse(pool, graph, goal, owner_agent=owner_agent)

    # 5. abandon this agent's stale goals
    abandoned = await abandon_stale_goals(pool, owner_agent=owner_agent)

    return {"decomposed": len(pending), "impasses": len(impasses),
            "abandoned": abandoned, "reaped": reaped}


def format_goal_context(goals: list[Goal]) -> str:
    """Format active goals for LLM context injection."""
    if not goals:
        return ""

    lines = ["## Active Goals\n"]
    for g in goals:
        status_icon = {
            "pending": "[ ]",
            "active": "[~]",
            "decomposed": "[>]",
            "pursuing": "[>>]",
        }.get(g.status, "[?]")
        impasse_tag = f" [IMPASSE: {g.impasse_type}]" if g.impasse_type else ""
        lines.append(
            f"- {status_icon} **{g.objective[:100]}**{impasse_tag} "
            f"(priority: {g.priority:.2f}, progress: {g.progress:.0%})"
        )
        if g.procedure_ids:
            lines.append(f"  Using procedures: {g.procedure_ids}")
        lines.append("")

    return "\n".join(lines)


# ── Statistics ─────────────────────────────────────────────


async def goal_stats(pool) -> GoalStats:
    """Get aggregate goal statistics."""
    rows = await pool.fetch("""
        SELECT status, COUNT(*) as cnt FROM symbol_goals GROUP BY status
    """)
    by_status = {r["status"]: r["cnt"] for r in rows}

    avg_depth = await pool.fetchval("""
        SELECT COALESCE(AVG(depth), 0) FROM symbol_goals
        WHERE status IN ('pending', 'active', 'decomposed', 'pursuing')
    """)

    impasses = await pool.fetchval("""
        SELECT COUNT(*) FROM symbol_goals
        WHERE status IN ('active', 'decomposed', 'pursuing')
          AND impasse_cycles >= $1
    """, config.settings.goal_impasse_threshold)

    return GoalStats(
        total=sum(by_status.values()),
        by_status=by_status,
        active=sum(by_status.get(s, 0) for s in ACTIVE_STATUSES),
        achieved=by_status.get("achieved", 0),
        impasses=impasses or 0,
        avg_depth=float(avg_depth or 0),
    )


# ── Plugin class ──────────────────────────────────────────


class GoalPlugin:
    """Goal-directed reasoning plugin for nmem-sym.

    Hooks into dreamstate to evaluate goals, detect impasses, and
    resolve them. Follows the SchemaInductionPlugin pattern.
    """

    def __init__(self, graph: "SymbolGraph"):
        self._graph = graph

    async def setup(self):
        """Create tables if needed (idempotent)."""
        await self._graph.pool.execute(GOALS_TABLE_SQL)
        log.info("Goal-directed reasoning: tables ready")

    def register_dreamstate(self, bridge: "SymbolBridge"):
        """Register as a post-dreamstate hook.

        Depends on procedure_compile so we have fresh procedures
        for matching during goal decomposition.
        """
        bridge.register_post_dreamstate(
            "goal_evaluate",
            self._dreamstate_goals,
            depends_on="procedure_compile",
        )
        log.info("Goal-directed reasoning: registered dreamstate hook")

    async def _dreamstate_goals(self):
        """Evaluate active goals during dreamstate.

        1. Increment impasse_cycles on non-progressing goals
        2. Decompose pending goals
        3. Detect and resolve impasses
        4. Abandon stale goals

        B-ii D2: when an EXTERNAL per-agent driver owns goal-lifecycle (agent_core `_lifecycle_loop`
        → `bridge.run_goal_lifecycle`, owner-scoped), the dreamstate-embedded copy MUST NOT also run
        — the impasse-tick is a monotonic counter, so double-running double-increments it. Default
        (goal_lifecycle_external=False) keeps today's behavior; a non-agent_core consumer (e.g. DJ-AI)
        or a loop-off process never sets the flag and is unchanged.
        """
        if config.settings.goal_lifecycle_external:
            return
        pool = self._graph.pool
        t0 = time.monotonic()

        # 1. Increment impasse cycles on all active goals
        await pool.execute("""
            UPDATE symbol_goals
            SET impasse_cycles = impasse_cycles + 1,
                updated_at = NOW()
            WHERE status IN ('active', 'decomposed', 'pursuing')
        """)

        # 2. Decompose any pending goals
        pending = await pool.fetch("""
            SELECT id FROM symbol_goals
            WHERE status = 'pending'
            ORDER BY priority DESC
            LIMIT 5
        """)
        for row in pending:
            await pool.execute("""
                UPDATE symbol_goals
                SET status = 'active', updated_at = NOW()
                WHERE id = $1
            """, row["id"])
            await decompose_goal(pool, self._graph, row["id"])

        # 3. Detect and resolve impasses
        impasses = await detect_impasses(pool)
        for goal in impasses:
            await resolve_impasse(pool, self._graph, goal)

        # 4. Abandon stale, low-priority goals
        abandoned = await abandon_stale_goals(pool)

        elapsed = (time.monotonic() - t0) * 1000
        log.info(
            "Goal dreamstate: decomposed %d pending, %d impasses detected, "
            "%d abandoned (%.1fms)",
            len(pending), len(impasses), abandoned, elapsed,
        )
