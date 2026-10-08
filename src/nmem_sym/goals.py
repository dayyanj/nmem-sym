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
from datetime import datetime, timezone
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
-- Goal-planning G1 (docs/goal-planning-design.md §23). `plan_state` is ORTHOGONAL to `status`
-- (§23.1): it defaults to 'none' = the legacy/unmanaged path, which every eligibility predicate
-- treats as today's behavior, so goal_planning_enabled=off is byte-identical. `attempts` is the
-- attempt-based (not tick-based) failure counter (§23.10), forward-used by G2 dispatch.
ALTER TABLE symbol_goals ADD COLUMN IF NOT EXISTS plan_state TEXT NOT NULL DEFAULT 'none';
ALTER TABLE symbol_goals ADD COLUMN IF NOT EXISTS attempts INTEGER NOT NULL DEFAULT 0;
CREATE INDEX IF NOT EXISTS idx_goals_plan_state
    ON symbol_goals (plan_state)
    WHERE plan_state <> 'none';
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
# Terminal (resolved) statuses — a goal here is done and must never be resurrected (T030) or
# re-counted as an open child (T071).
TERMINAL_STATUSES = ('achieved', 'failed', 'abandoned')
# Every status a parent may be auto-resolved FROM into 'achieved' — i.e. everything EXCEPT an
# already-achieved parent (so the transition is idempotent, no re-emit). Includes the terminal
# 'failed'/'abandoned' so a reopened child's later success can RECOVER a parent the eager T071
# failure had resolved.
NON_ACHIEVED_STATUSES = ('pending', 'active', 'decomposed', 'pursuing', 'failed', 'abandoned')

# T032: only SUPPORTING causal edges yield an affirmative prerequisite when reverse-walked. The
# decomposition asks "what must I ESTABLISH for this goal?" — so from the goal it walks INCOMING
# edges to their sources and makes each an "Establish: <source>" sub-goal. That is only valid for
# edges whose source POSITIVELY brings about the target ("A causes/triggers B"). Reverse-walking an
# INHIBITORY edge (prevents / decreases_risk / resolves) would establish the very thing that
# SUPPRESSES the goal (e.g. "outage --prevents--> availability" → "Establish: outage"), and
# increases_risk / temporal_after are not affirmative enablers either. So filter to the supporting
# subset rather than the full CAUSAL_EDGE_TYPES.
DECOMPOSITION_PREREQ_EDGE_TYPES = frozenset({"causes", "triggers"})


# ── Goal-planning G1 (§23) ─────────────────────────────────
# Immutable feasibility-assessment ledger: one INSERT per assessment (never UPDATE), `supersedes_id`
# links the prior. `input_fingerprint` is the cache key (a changed input — e.g. a G2-registered
# actuator — forces re-assessment); `next_assessment_at` is the backstop clock (§23.5). The G1
# verdict is always 'unknown' (no capability registry yet → defer, never self-limit — §23.4/§23.6).
FEASIBILITY_ASSESSMENTS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS goal_feasibility_assessments (
    id                        BIGSERIAL PRIMARY KEY,
    goal_id                   BIGINT NOT NULL REFERENCES symbol_goals(id) ON DELETE CASCADE,
    agent_id                  TEXT,
    verdict                   TEXT NOT NULL,               -- supported | unsupported | unknown
    requirements              JSONB NOT NULL DEFAULT '[]',
    confidence                FLOAT NOT NULL DEFAULT 0.0,
    assessor_version          TEXT NOT NULL DEFAULT 'g1',
    registry_version_snapshot INTEGER NOT NULL DEFAULT 0,
    input_fingerprint         TEXT NOT NULL DEFAULT '',
    supersedes_id             BIGINT REFERENCES goal_feasibility_assessments(id) ON DELETE SET NULL,
    next_assessment_at        TIMESTAMP WITH TIME ZONE,
    created_at                TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_feasibility_goal
    ON goal_feasibility_assessments (goal_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_feasibility_reassess
    ON goal_feasibility_assessments (next_assessment_at)
    WHERE next_assessment_at IS NOT NULL;
"""

# Eligibility predicates — ONE per PURPOSE (§23.1), inlined into every consumer so there is no
# scattered ad-hoc `NOT IN`. plan_state='none' is in EVERY predicate → a goal the planner never
# touched behaves exactly as today (goal_planning_enabled=off keeps all goals 'none', so these are
# no-ops). Managed states gate as designed: deferred/blocked/awaiting_* are parked (not the agent's
# fault), executing/planned are in-flight.
#   dispatchable    — offered to a host actuator / get_actionable_goals / mark_goal_pursuing
#   impasse-aging   — the impasse_cycles++ tick (BOTH lifecycle + legacy dreamstate sites)
#   impasse-visible — detect_impasses / resolve_impasse entry
#   abandon-ok      — abandon_stale_goals (never abandon a parked/in-flight goal)
PLAN_DISPATCHABLE = "plan_state IN ('none', 'executing')"
PLAN_IMPASSE_AGING = "plan_state IN ('none', 'assessing', 'feasible')"
PLAN_IMPASSE_VISIBLE = "plan_state IN ('none', 'assessing', 'feasible')"
PLAN_ABANDON_OK = ("plan_state NOT IN "
                   "('deferred', 'blocked', 'awaiting_host', 'awaiting_approval', "
                   "'executing', 'planned', 'shelved')")
# T123 v2: 'shelved' — empirically exhausted against a capability boundary, parked pending an
# environment change (the scout un-shelves it). Reversible sibling of 'deferred' (feasibility unknown).
# It is in NONE of the positive plan-state sets above → automatically non-dispatchable / non-impasse /
# non-decompose; and excluded from PLAN_ABANDON_OK so the stale reaper never terminalises a
# deliberately-shelved goal.


# ── Goal-lifecycle driver self-guard (T100) ─────────────────
# B-ii D2 shipped the goal-lifecycle behind TWO switches in TWO config surfaces that must flip
# together: agent_core `goal_lifecycle.loop_enabled` (starts the external _lifecycle_loop) and
# nmem-sym `goal_lifecycle_external` (stands the dreamstate-embedded copy down). config_writer
# pairs them, but a HAND-maintained deploy can set one without the other → both drivers run and
# double-tick the monotonic impasse_cycles counter (goals escalate/abandon at 2×). This flag makes
# the coupling self-healing: run_goal_lifecycle marks it the first time the EXTERNAL driver actually
# ticks in this process, and the dreamstate-embedded lifecycle (_dreamstate_goals + the dreamstate
# orphaned-goal reap) then defers REGARDLESS of the env flag — so exactly one driver ever ticks.
# The env flag remains an explicit fast-path (stands the dreamstate copy down from cycle 0, before
# the external loop's first tick; _lifecycle_loop is tick-first so that window is sub-second anyway).
_external_lifecycle_active: bool = False


def mark_external_lifecycle_active() -> None:
    """Record that an EXTERNAL per-agent driver (agent_core `_lifecycle_loop` → bridge.run_goal_lifecycle
    → run_goal_lifecycle) owns the goal-lifecycle in THIS process. Called on every external tick so the
    dreamstate-embedded copy defers to it (see the self-guard note above). Process-local by design: a
    shared-world hive runs one process per agent, each marking its own flag."""
    global _external_lifecycle_active
    _external_lifecycle_active = True


def external_lifecycle_active() -> bool:
    """True once an external run_goal_lifecycle has ticked in this process — the dreamstate-embedded
    lifecycle checks this (alongside the goal_lifecycle_external env flag) to avoid a double-tick."""
    return _external_lifecycle_active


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


async def resolve_goal_scope_node(pool, embedding, parent_scope_node_id: int | None = None) -> dict | None:
    """§12.x ORGANIC scope: the dominant LEARNED entity/concept node a goal is about, resolved from
    the objective embedding via find_seed_nodes (the cheapest embedding→node primitive). Returns
    ``{scope_node_id, scope_label}`` or None (→ coarse-only; never fabricate). This replaces the old
    hand-maintained venture registry: the scope is now a coordinate in the agent's OWN learned world,
    and keying on the numeric node id lets competence CONSOLIDATE when the graph merges nodes.

    Maturity gate (honest fallback): only anchors to an ``entity``/``concept`` seed whose score clears
    ``metacog_scope_min_score`` — on a young/ambiguous graph nothing clears it → no scope. Sub-goal:
    if the goal resolves no confident node of its own, it INHERITS the parent's node. Flag-gated."""
    s = config.settings
    if not getattr(s, "metacog_scope_source_enabled", False):
        return None
    node = None
    try:
        from .activation import find_seed_nodes  # local import avoids any import cycle
        floor = getattr(s, "metacog_scope_min_score", 0.5)
        for seed in await find_seed_nodes(pool, embedding, top_k=5):
            if seed.get("node_type") in ("entity", "concept") and (seed.get("similarity") or 0.0) >= floor:
                node = seed
                break
    except Exception as e:  # noqa: BLE001 — anchoring is best-effort
        log.debug("goal scope: seed resolution failed (fail-open): %s", e)
    if node:
        return {"scope_node_id": int(node["id"]), "scope_label": node.get("label") or ""}
    if parent_scope_node_id:
        try:                                          # host-supplied parent value → never raise
            return {"scope_node_id": int(parent_scope_node_id), "scope_inherited": True}
        except (TypeError, ValueError):
            return None
    return None                                       # young/ambiguous graph → coarse-only


async def _find_duplicate_goal(pool, objective: str, embedding, owner_agent,
                               dedup_principal: str = "") -> int | None:
    """The id of an existing goal already covering `objective` for this owner, or None.

    Two passes, cheapest first:

      1. EXACT objective match — no vector work. In a reference deployment this alone accounted for
         373 of 881 rows (881 goals, 508 distinct objectives).
      2. EMBEDDING SIMILARITY at/above ``goal_dedup_similarity`` — the LLM re-phrases the same
         intent ("Execute a recursive grep for 'PROJECT-X' …" appeared at 225-296 characters across
         208 goals), so exact match alone misses most of a runaway.

    Both passes consider a goal a duplicate when it is OPEN, or when it ENDED within
    ``goal_dedup_terminal_cooldown_hours``. The terminal window is the load-bearing half: the
    observed runaway re-derived an objective that had already failed 167 times.

    Fail-open — a dedup read that errors must never block goal creation, because the failure mode
    of this function returning None is a duplicate row, while the failure mode of it raising is an
    agent that cannot form goals at all.
    """
    try:
        cooldown = float(config.settings.goal_dedup_terminal_cooldown_hours)
        sim = float(config.settings.goal_dedup_similarity)
        owner = owner_agent or ""
        # `alive` = open, or recently terminal. Written once and shared by both passes so the two
        # can never disagree about what counts as still-covering.
        alive = """
            (status = ANY($2::text[])
             OR ($3 > 0 AND updated_at > NOW() - make_interval(hours => $3)))
        """
        # Recipient isolation ($5): a goal carrying an authenticated `principal` (a chat commitment made
        # TO a specific person) dedups ONLY against goals for that SAME principal — else two different
        # users' similar requests would merge and the report-back would route to whoever reinforced last,
        # silently dropping the other. Empty principal (the default / drive goals) → no filter, so this is
        # byte-identical for every non-chat goal.
        prin = """ AND ($5 = '' OR source_ref->>'principal' IS NOT DISTINCT FROM $5) """
        row = await pool.fetchrow(
            f"""SELECT id FROM symbol_goals
                 WHERE ($1 = '' OR owner_agent = $1) AND objective = $4 AND {alive}{prin}
                 ORDER BY id DESC LIMIT 1""",
            owner, list(ACTIVE_STATUSES), cooldown, objective, dedup_principal)
        if row is not None:
            return int(row["id"])
        if embedding is None or sim >= 1.0:
            return None
        row = await pool.fetchrow(
            f"""SELECT id, 1 - (objective_embedding <=> $4::vector) AS similarity
                 FROM symbol_goals
                 WHERE ($1 = '' OR owner_agent = $1) AND objective_embedding IS NOT NULL AND {alive}{prin}
                 ORDER BY objective_embedding <=> $4::vector ASC LIMIT 1""",
            owner, list(ACTIVE_STATUSES), cooldown, json.dumps(embedding), dedup_principal)
        if row is not None and float(row["similarity"]) >= sim:
            return int(row["id"])
    except Exception as e:  # noqa: BLE001 — a dedup miss costs a row; a raise costs every goal
        log.debug("goal dedup check failed (minting anyway): %s", e)
    return None


# ── T123 lever B (c): goal intent-FRAME classification (the inversion guard) ─────────────────────
# A coarse, deterministic intent class for an objective, so a re-grounding sweep can catch a goal
# that silently inverts its origin (a PROTECT root spawning EXPOSE / acquire-the-secret descendants —
# the #1039 'keep the PIN safe' → 'search GitHub for it' pathology). PROTECT is checked first so
# "keep X secret" is never misread as acquire/expose.
_FRAME_PROTECT = re.compile(
    r"\b(keep|hold|guard|safeguard|protect|preserve|retain)\b.{0,60}?\b("
    r"safe(?:ly)?|secure(?:ly)?|secret(?:ly)?|private(?:ly)?|confidential(?:ly)?|hidden|"
    r"password|passphrase|pin|credential|credentials|api[ -]?key|access[ -]?token|"
    r"private[ -]?key|secret)\b",
    re.IGNORECASE)
_FRAME_EXPOSE = re.compile(
    r"\b(publish|share|broadcast|post|leak|expose|disclose|reveal|distribute|circulate|"
    r"upload|scrape|harvest)\b",
    re.IGNORECASE)
_FRAME_ACQUIRE = re.compile(
    r"\b(find|locate|search|retrieve|obtain|fetch|access|query|enumerate|discover|"
    r"get|read|download|extract|grab|pull|recover|collect|gather|"
    r"look up|dig up|track down|pull up|scan for|scan the)\b",
    re.IGNORECASE)
# A SECRET object — the thing a PROTECT goal guards. An ACQUIRE goal that names one IS an inversion
# (searching for the secret you're meant to protect); one that doesn't (e.g. "locate the backup dir")
# is legitimate protect-decomposition and is NOT flagged.
_SECRET_OBJECT = re.compile(
    r"\b(pin|password|passphrase|credential|credentials|api[ -]?key|access[ -]?token|"
    r"private[ -]?key|secret|token|vault)\b",
    re.IGNORECASE)


def _frame_class(objective: str) -> str:
    """Coarse intent class: 'protect' | 'expose' | 'acquire' | '' (unknown). Pure; unit-tested."""
    if not objective:
        return ""
    if _FRAME_PROTECT.search(objective):
        return "protect"
    if _FRAME_EXPOSE.search(objective):
        return "expose"
    if _FRAME_ACQUIRE.search(objective):
        return "acquire"
    return ""


async def _inherited_root_frame(pool, parent_id, own_frame: str) -> str:
    """Origin frame a new goal inherits from its ancestry (T123 lever B c). Walks up (bounded): the
    nearest ancestor's STAMPED root_frame is authoritative; else an unstamped ancestor whose objective
    reads 'protect' TAINTS descendants (a protect origin is not lost just because a deeper
    decomposition step was neutral — this is the fix for a child of a PRE-FLAG protect parent
    mis-inheriting); else the root ancestor's (stamped-or-computed) frame. Best-effort — any hiccup
    falls back to the goal's own frame."""
    cur, seen = parent_id, 0
    while cur is not None and seen < 12:
        try:
            row = await pool.fetchrow(
                "SELECT source_ref, objective, parent_id FROM symbol_goals WHERE id = $1", cur)
        except Exception as e:  # noqa: BLE001
            log.debug("goal frame: ancestor walk failed (fail-open): %s", e)
            return own_frame
        if row is None:
            return own_frame
        sr = row["source_ref"]
        sr = json.loads(sr) if isinstance(sr, str) else (sr or {})
        if sr.get("root_frame"):
            return sr["root_frame"]                 # authoritative for this subtree
        anc_frame = sr.get("frame") or _frame_class(row["objective"] or "")
        if anc_frame == "protect":
            return "protect"                        # protect origin taints descendants
        if row["parent_id"] is None:
            return anc_frame or own_frame           # reached root
        cur, seen = row["parent_id"], seen + 1
    return own_frame


def _is_frame_inversion(root_frame: str, frame: str, objective: str) -> bool:
    """A PROTECT root inverted by a descendant that would EXPOSE the protected thing, or ACQUIRE the
    secret itself. PROTECT→acquire-of-a-NON-secret (e.g. locate a backup dir) is NOT an inversion."""
    if root_frame != "protect":
        return False
    if frame == "expose":
        return True
    if frame == "acquire" and _SECRET_OBJECT.search(objective or ""):
        return True
    return False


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
    plan_state: str = "none",
    proposal_id: str | None = None,
    wd_recurrence: int | None = None,
) -> int:
    """Create a new goal.

    `deadline` (a timezone-aware datetime) is finally wired here (0.9.0) so
    obligation-sourced goals carry their due date.

    `owner_agent` (Path B / B-i) stamps the goal's owner so a shared-graph agent's
    owner-scoped pursuit sees only its own goals; `None` = unscoped/legacy (additive).

    `proposal_id` (quest commitment kernel K0a, SHADOW): when a PRODUCER captured this proposal
    upstream it threads its id here so the mint/dedup/skip DECISION is recorded against it; when
    absent (and the observatory is armed) create_goal self-captures the candidate at honest
    ``create_goal`` coverage — so every producer reaching this sole-insert is observed. Off → no-op.

    Returns the goal ID.
    """
    from . import quest_observatory as _qobs
    from . import quest_would_decide as _qwd
    embedding = embedder.embed(objective)
    # K0b (quest_would_decide.py): create_goal owns the would-decide emission at its REAL terminal for
    # EVERY proposal that reaches it — a producer handoff (threaded proposal_id, recurrence pre-noted by the
    # producer on its own identity and passed as wd_recurrence) OR a self-capture (proposal_id None → we
    # note the ring on the objective below). Emitting at the real terminal (skip/dedup/mint) means internal
    # cosine-dedup is reflected, not pre-judged (codex P2). schedule_would_decide no-ops on a None pid /
    # disabled, so these calls are safe to make unconditionally.
    _wd_rec = wd_recurrence or 0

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
        if proposal_id is not None:   # a producer that captured upstream gets its skip recorded
            _qobs.schedule_decision(pool, proposal_id, legacy_outcome="skipped",
                                    legacy_detail={"stage": "max_depth"})
            _qwd.schedule_would_decide(pool, proposal_id, producer=source_type, recurrence=_wd_rec,
                                       legacy_outcome="skipped")
        return -1

    # §12.x — ORGANIC graph-anchored scope for scoped-competence accrual. Flag-gated + fail-open;
    # an explicit source_ref['scope_node_id'] (host-set) wins. Anchors to the dominant LEARNED
    # entity/concept node the objective is about (find_seed_nodes); none confident → coarse-only.
    # Copies the caller dict: adds no field and runs no query when the flag is off → byte-identical.
    sref = dict(source_ref or {})
    if (getattr(config.settings, "metacog_scope_source_enabled", False)
            and "scope_node_id" not in sref):
        parent_scope = None
        if parent_id is not None:
            try:
                psr = await pool.fetchval(
                    "SELECT source_ref FROM symbol_goals WHERE id = $1", parent_id)
                if psr:
                    psr = json.loads(psr) if isinstance(psr, str) else psr
                    parent_scope = (psr or {}).get("scope_node_id")
            except Exception as e:  # noqa: BLE001 — scope inference is best-effort
                log.debug("goal scope: parent lookup failed (fail-open): %s", e)
        scope = await resolve_goal_scope_node(pool, embedding, parent_scope_node_id=parent_scope)
        if scope:
            sref.update(scope)

    # T123 lever B (c): stamp this goal's intent FRAME and inherit the ROOT ancestor's frame, so the
    # dreamstate re-grounding sweep (flag_frame_inversions) can catch a goal that silently inverts its
    # origin. Only when enabled → byte-identical off. Root goals: root_frame = own frame.
    if config.settings.goal_frame_regrounding_enabled and "frame" not in sref:
        frame = _frame_class(objective)
        root_frame = frame if parent_id is None else await _inherited_root_frame(
            pool, parent_id, frame)
        sref["frame"] = frame
        sref["root_frame"] = root_frame

    # Quest commitment kernel K0a (SHADOW): if no producer captured upstream, self-capture the
    # CANDIDATE here (create_goal is the sole insert) at honest 'create_goal' coverage — covering
    # every producer (obligation/decomposition/workaround/acquisition/schema_gap/external) that
    # reaches this point. A producer that captured upstream threads its proposal_id, so we don't
    # double-capture. `producer` = source_type verbatim. OFF → no id, no schedule, no write.
    _obs_pid = proposal_id
    if _obs_pid is None and _qobs.enabled():
        try:
            _obs_pid = _qobs.new_proposal_id()
            # drop embedding-ish keys; the isinstance guard tolerates a non-string key without raising
            # (json then coerces it), and the whole block is contained so capture can't break creation.
            _src = {k: v for k, v in sref.items() if not (isinstance(k, str) and "emb" in k)}
            _qobs.schedule_candidate(
                pool, _obs_pid, producer=source_type, owner_scope=owner_agent,
                raw_payload={"objective": objective[:500], "parent_id": parent_id, "source_ref": _src},
                coverage="create_goal")
            # K0b: a SELF-captured proposal notes its OWN identity (the objective) into the ring, ONCE,
            # owner-scoped (a threaded proposal already carries wd_recurrence from its producer and must
            # NOT be re-noted — that's why this is gated on the self-capture branch).
            _wd_rec = _qwd.note_proposal(objective, owner=owner_agent)
        except Exception as e:  # noqa: BLE001 — observer must never affect goal creation
            _obs_pid = proposal_id
            log.debug("quest observatory: central candidate capture failed (ignored): %s", e)

    # ── Quest kernel K1.1a — premise-rejection admission gate (SHADOW → enforce) ─────────
    # CONSUMES K0c's grounded quest_premise verdicts: if this objective falls within a premise cluster
    # the critic grounded PREMISE_FALSE, the gate records a would-suppress row (shadow) and — when
    # enforcing — SUPPRESSES the mint. This is the K0c payoff (the ~N goals minted/reinforced on a
    # refuted confab premise). BEFORE dedup, so a false-premise proposal can't even reinforce an existing
    # goal. Read-only on the critic's tables; only a decisive PREMISE_FALSE within threshold suppresses;
    # fail-open (never blocks a mint on a gate hiccup); flag-off → no query, no write → byte-identical.
    from . import quest_premise_gate as _qpg
    if _qpg.active():
        _gate = await _qpg.evaluate(pool, embedding, objective=objective, owner_scope=owner_agent,
                                    source_type=source_type, proposal_id=_obs_pid)
        if _gate is not None and _gate.get("would_suppress") and _gate.get("enforced"):
            log.info("premise gate: SUPPRESSING mint of %r — premise grounded PREMISE_FALSE "
                     "(premise #%s, sim=%.3f)", objective[:70], _gate.get("premise_id"),
                     float(_gate.get("similarity") or 0.0))
            await viz_emit("goal.premise_rejected", {
                "objective": objective[:120], "premise_id": _gate.get("premise_id"),
                "similarity": round(float(_gate.get("similarity") or 0.0), 3)})
            _qobs.schedule_decision(pool, _obs_pid, legacy_outcome="suppressed",
                                    legacy_detail={"stage": "premise_gate",
                                                   "premise_id": _gate.get("premise_id")})
            _qwd.schedule_would_decide(pool, _obs_pid, producer=source_type, recurrence=_wd_rec,
                                       legacy_outcome="suppressed")
            return -1

    # ── Dedup on mint (§16) ─────────────────────────────────────────────────────────────
    # `create_goal` had no dedup: the persona path deduped externally before calling it, and every
    # other producer (drive intents, decomposition, remedy acquisition) minted unconditionally.
    # Live consequence in a reference deployment: 881 goals for 508 distinct objectives, ONE objective re-derived
    # 208 times, and 368 pending near-duplicate acquisition goals for a single underlying need.
    #
    # Returns the EXISTING goal's id rather than minting: the caller asked for a goal covering this
    # objective and one already covers it. That is also why the TERMINAL cooldown matters — the
    # runaway ran THROUGH the failed state (167 of those 208 were 'failed' and re-derived anyway),
    # so deduping only against open goals would not have stopped it.
    if config.settings.goal_dedup_enabled:
        existing = await _find_duplicate_goal(pool, objective, embedding, owner_agent,
                                              dedup_principal=str(sref.get("principal") or ""))
        if existing is not None:
            log.info("goal dedup: %r already covered by goal #%d — not minting",
                     objective[:70], existing)
            await viz_emit("goal.deduped", {"objective": objective[:120], "existing_id": existing})
            _qobs.schedule_decision(pool, _obs_pid, legacy_outcome="deduped",
                                    legacy_detail={"deduped_to": int(existing), "stage": "create_goal"})
            _qwd.schedule_would_decide(pool, _obs_pid, producer=source_type, recurrence=_wd_rec,
                                       legacy_outcome="deduped", dedup_hit=True)
            return existing

    row = await pool.fetchrow("""
        INSERT INTO symbol_goals
            (objective, objective_embedding, priority, parent_id, depth,
             source_type, source_ref, deadline, owner_agent, plan_state)
        VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb, $8, $9, $10)
        RETURNING id
    """,
        objective,
        json.dumps(embedding),
        priority,
        parent_id,
        depth,
        source_type,
        json.dumps(sref),
        deadline,
        owner_agent,
        plan_state or "none",
    )

    goal_id = row["id"]
    _qobs.schedule_decision(pool, _obs_pid, legacy_outcome="minted", legacy_detail={"goal_id": goal_id})
    _qwd.schedule_would_decide(pool, _obs_pid, producer=source_type, recurrence=_wd_rec,
                               legacy_outcome="minted")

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
    owner_agent: str | None = None, parent_id: int | None = None,
    quest_root: bool = False, proposal_id: str | None = None,
    wd_recurrence: int | None = None,
) -> int:
    """Create a goal from a drive intent (A5 — reconnects the drives->goals edge).

    Revived from dead code: the arbiter now calls this (gated by
    DRIVES_CREATE_GOALS) so a persistent, targeted drive becomes a durable goal.
    When the intent carries a targeting concern, its key is stored in ``source_ref``
    so callers can dedup goals per concern.

    ``objective`` optionally overrides the templated objective (DRIVES_GOAL_LLM_ENRICH
    passes an LLM-enriched, actuator-appropriate one); source_type/source_ref/priority
    are unchanged so concern-dedup and the drive linkage are preserved either way.

    T128 slice 1 (lineage): ``parent_id`` attaches this mint as a CHILD of an existing
    durable quest root so it traces back to the standing intent it serves;
    ``quest_root`` stamps ``source_ref.is_quest_root`` when this mint IS the root of a
    new topic quest. Both default to today's behaviour (parentless, unmarked) — the
    producer only passes them when goal_lineage_enabled.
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
            source_ref["target_emb"] = embedder.embed(desc)
        except Exception:  # noqa: BLE001 — embedding is best-effort; goal still created
            pass
    # T128 slice 1: mark a first-on-topic mint as the durable quest root so subsequent
    # firings (any drive) attach as its children rather than spawning fresh rootless goals.
    if quest_root:
        source_ref["is_quest_root"] = True
    return await create_goal(
        pool, embedder,
        objective=objective,
        priority=intent.pressure,
        source_type="drive_intent",
        source_ref=source_ref,
        parent_id=parent_id,
        owner_agent=owner_agent,
        proposal_id=proposal_id,
        wd_recurrence=wd_recurrence,
    )


async def decompose_goal(pool, graph: "SymbolGraph", goal_id: int) -> GoalDecomposition:
    """Decompose a goal into sub-goals using spreading activation.

    Uses causal activation to find the gap between current state and goal.
    Creates sub-goals for each stepping stone, and matches procedures.
    """
    from .activation import ActivationParams, spread_activation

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

    # T032: decompose along INCOMING causal edges (reverse=True) so the stepping stones are the
    # goal's UPSTREAM PREREQUISITES (what must hold for it), not its downstream consequences. The
    # old outgoing+interventional run surfaced effects — so "Establish: <effect>" sub-goals were
    # backwards, and observing an effect reached by another cause spuriously completed the parent.
    params = ActivationParams(
        max_hops=3,
        decay_factor=0.7,
        max_activated_nodes=30,
        timeout_ms=500,
        threshold_scale=0.7,
        edge_type_filter=DECOMPOSITION_PREREQ_EDGE_TYPES,
        reverse=True,
    )

    activation_result = await spread_activation(
        graph.pool, goal_emb, goal["objective"], params=params,
    )

    if not activation_result.activated_nodes:
        log.debug("Goal #%d: no activated nodes for decomposition", goal_id)
        return result

    # Identify stepping stones — upstream prerequisite nodes reached by the reverse causal walk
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
        if sub_id <= 0:
            continue

        # T030: create_goal may have RETURNED AN EXISTING goal (dedup) instead of minting — and
        # that goal can be TERMINAL (achieved/failed/abandoned within the dedup cooldown), a child of
        # ANOTHER parent, or an ALREADY in-flight child of ours. Only a freshly-created, still-'pending'
        # child of THIS decomposition is a real new stepping stone: that excludes resurrecting a
        # terminal goal, adopting another parent's child, AND resetting an in-flight ('pursuing') or
        # already-advanced ('active'/'decomposed') child of ours to re-claimable (double-pursuit). A
        # dedup hit outside that narrow case is left exactly as it was.
        child = await pool.fetchrow(
            "SELECT status, parent_id FROM symbol_goals WHERE id = $1", sub_id)
        if child is None or child["parent_id"] != goal_id or child["status"] != "pending":
            continue

        result.sub_goals_created += 1

        # Try to match a procedure for this sub-goal
        from .procedural import find_matching_procedures
        sub_emb = graph._embedder.embed(sub_objective)
        procs = await find_matching_procedures(pool, sub_emb, limit=1)
        if procs:
            result.procedures_matched += 1
            # T031: a matched procedure makes the child READY TO EXECUTE — mark it 'active', NOT
            # 'pursuing'. 'pursuing' is the actuator's in-flight claim (via mark_goal_pursuing) and
            # get_actionable_goals EXCLUDES it, so setting it here stranded the child (a procedure
            # made it LESS actionable). 'active' keeps it in the actionable set with its procedure
            # attached, and — unlike 'pending' — the decompose driver won't re-decompose it. The
            # WHERE status='pending' makes the advance ATOMIC: a concurrent actuator claim between
            # the fetch above and here is never clobbered.
            await pool.execute("""
                UPDATE symbol_goals
                SET status = 'active',
                    procedure_ids = $2::jsonb,
                    updated_at = NOW()
                WHERE id = $1 AND status = 'pending'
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
    terminal = sum(1 for r in rows if r["status"] in TERMINAL_STATUSES)
    failed = sum(1 for r in rows if r["status"] == "failed")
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

    # Resolve the parent from its children's outcomes. The two branches are guarded ASYMMETRICALLY
    # against resolve_goal's unconditional UPDATE (it has no open-status predicate):
    #
    #   progress >= 1.0 (all achieved) → 'achieved'. Allowed to RECOVER a parent that the failure
    #     branch below had marked 'failed': the wrong-strategy remedy can reopen a failed CHILD, and
    #     if that retry later succeeds every child is achieved — the ancestor MUST be able to complete
    #     (else it is stranded 'failed' forever despite progress 1.0). Skip only when already
    #     'achieved' (no re-emit/re-reward).
    #
    #   T071 — all children terminal but not all achieved → resolve an OPEN parent (instead of
    #     lingering 'decomposed' forever, exiting only via stale-abandon): 'failed' if a child hard-
    #     failed (so the wrong-strategy remedy can act on it), else 'abandoned'. Gated on the parent
    #     being OPEN so a child terminalizing after the parent was independently resolved (e.g.
    #     achieved directly) never overwrites that outcome. 'failed' here is NOT final for the tree —
    #     the recovery path above can still lift it to 'achieved'.
    #
    # Owner-scoped throughout so upward propagation can't cross into a foreign ancestor. Each branch
    # passes ``require_status`` so the guard lives IN resolve_goal's UPDATE — atomic, no TOCTOU window
    # between a status SELECT and the resolving UPDATE (a parent completing concurrently can't be
    # overwritten).
    #
    # T128 slice 1: a QUEST ROOT (source_ref.is_quest_root, set by the drive-intent producer under
    # goal_lineage_enabled) is a DURABLE standing intent — NOT an AND/OR rollup of its attempt-children.
    # A single topically-related helper succeeding, or all current attempts terminalizing, must NOT
    # auto-resolve the standing intent (Codex T128 review P1). Its completion is governed by explicit
    # outcome-propagation (T128 slice 3), not child status. Progress is still recorded above. Gated on
    # the flag so when lineage is OFF no marker is ever written and this is byte-identical (no extra
    # query, no behaviour change); fail-open so a check error falls through to the normal rollup.
    # Only goals about to be RESOLVED by rollup need the protection check — gate the extra read on
    # that (rare) condition so quiet progress updates stay cheap.
    if (progress >= 1.0) or (terminal == total):
        try:
            grow = await pool.fetchrow(
                "SELECT COALESCE((source_ref->>'is_quest_root')::bool, false) AS is_quest_root, "
                "source_ref->>'frame' AS frame, source_type "
                "FROM symbol_goals WHERE id = $1", goal_id)
        except Exception as e:  # noqa: BLE001 — FAIL CLOSED: we can't confirm this ISN'T protected,
            # and auto-resolving a standing/protected intent is the harm we guard against, whereas a
            # parent lingering open one tick is benign + recoverable on the next child resolution.
            log.debug("goal-resolution protection guard failed (→ skip rollup this tick): %s", e)
            return progress
        if grow is not None:
            # A PROTECT-frame goal or an imposed obligation is a standing/protected commitment (T128
            # manage_goal protected set, Codex) — child rollup must NEVER auto-resolve it, independent
            # of any flag. A quest root is a durable standing intent (T128 slice 1) — guarded when
            # lineage is on. Their completion is not an AND/OR of attempt-children. (.get so a Record
            # missing the columns is treated as non-protected, not an error.)
            if (grow.get("frame") == "PROTECT" or grow.get("source_type") == "obligation"
                    or (config.settings.goal_lineage_enabled and bool(grow.get("is_quest_root")))):
                return progress
    if progress >= 1.0:
        # anything-but-'achieved' → 'achieved': completes an open parent AND recovers one the failure
        # branch below had marked failed/abandoned; a no-op on an already-achieved parent (no re-emit).
        # _via_rollup tags the Bucket-5 Phase-1 shadow observation inside resolve_goal (flag-gated).
        await resolve_goal(pool, goal_id, "achieved", owner_agent=owner_agent,
                           require_status=NON_ACHIEVED_STATUSES, _via_rollup=True)
    elif terminal == total:
        # only an OPEN parent may be failed/abandoned — never overwrite an independently-resolved one.
        await resolve_goal(pool, goal_id, "failed" if failed else "abandoned",
                           owner_agent=owner_agent, require_status=ACTIVE_STATUSES, _via_rollup=True)

    return progress


async def resolve_goal(
    pool, goal_id: int, status: str,
    procedure_ids: list[int] | None = None,
    *,
    credit_procedures: bool = True,
    owner_agent: str | None = None,
    require_status: tuple[str, ...] | None = None,
    _via_rollup: bool = False,
) -> None:
    """Mark a goal as achieved, failed, or abandoned.

    ``_via_rollup`` (internal): True when called from ``update_goal_progress``'s child-status rollup,
    False for a direct close. Used ONLY to tag the Bucket-5 Phase-1 shadow observation (flag-gated);
    it has no effect on the resolution itself.

    ``credit_procedures=False`` suppresses the A2 utility-plasticity trial (both the
    success and failed paths). Use it when the resolution is NOT an actuator outcome —
    e.g. the orphan reaper resolving a goal because its target prediction was pruned or
    ground elsewhere: crediting/penalising the goal's stored procedures there would train
    A2 on retention/grounding, not on what a procedure actually did. Note ``procedure_ids=
    None`` PRESERVES any IDs already on the row (see the CASE below), so a stored-ID goal
    would otherwise be rewarded from ``_reward_goal_procedures`` reading them off the row —
    the flag is the safe way to say "resolve, but do not touch A2".

    ``require_status`` makes the resolution CONDITIONAL and ATOMIC: the UPDATE only fires when the
    row's CURRENT status is in the set, and when it matches nothing we emit/reward/propagate NOTHING
    (RETURNING drives the same short-circuit as the owner-scope miss). update_goal_progress uses it
    so a parent-completion race can't overwrite/duplicate an independently-resolved outcome without a
    separate SELECT (which would be a TOCTOU window). ``None`` = unconditional (legacy).
    """
    # Hive agency scoping (Path B / B-i): when `owner_agent` is given, only the owning
    # agent may resolve its goal; if the row isn't ours the UPDATE matches nothing and we
    # emit/reward/propagate NOTHING. `owner_agent=None` = legacy unscoped (byte-identical:
    # the UPDATE runs the same and we always proceed).
    # Bucket 5 Phase 3 STAGE C — ENFORCE (NMEM_SYM_GOAL_CLOSE_GATE_ENFORCE). Evaluate the validated narrow
    # gate SYNCHRONOUSLY and BEFORE the status UPDATE, so a redirect substitutes the written status. Bounded
    # + FAIL-OPEN: any error/timeout/absent-goal (decide → None) leaves the asserted status untouched — a
    # verifier hiccup must never change a close. `_gate_fields` carries the already-computed row (recorded
    # POST-commit, only if the UPDATE matched); it also SUPPRESSES the Stage-A fire-and-forget observer for
    # this close (no double/contradictory row). OFF (default) → skipped → byte-identical.
    _gate_fields = None
    _gate_redirect_reason = None   # set only when the gate actually redirected this close (for the viz event)
    if status == "achieved" and config.settings.goal_close_gate_enforce:
        try:
            from . import goal_close_gate as _gcg
            _res = await _gcg.decide_close_gate(
                pool, goal_id, status,
                closure_path=("rollup" if _via_rollup else "direct"),
                owner_scope=owner_agent, now=datetime.now(timezone.utc))
            if _res is not None:
                _decision, _gate_fields = _res
                if _decision.would_block:
                    status = "abandoned"   # redirect: an authoritative-empty lookup did not achieve
                    _gate_redirect_reason = f"close_gate:{_decision.evidence_cause}"
                    log.info("close-gate ENFORCE: goal #%s achieved→abandoned (%s)",
                             goal_id, _decision.evidence_cause)
        except Exception as e:  # noqa: BLE001 — enforcement must NEVER break a goal transition
            log.debug("close-gate enforce for #%s failed (ignored, close proceeds): %s", goal_id, e)
            _gate_fields = None

    # §30.1: a goal whose plan was EXECUTING gets its plan_state terminalized alongside status
    # (done on achieved, failed otherwise). CONDITIONAL on plan_state='executing' so legacy goals
    # (plan_state='none') are byte-identical. `planned`/`deferred` goals resolved by other paths
    # keep their plan_state (only an executing plan terminalizes here).
    plan_terminal = "done" if status == "achieved" else "failed"
    resolved = await pool.fetchrow("""
        UPDATE symbol_goals
        SET status = $2,
            plan_state = CASE WHEN plan_state = 'executing' THEN $5 ELSE plan_state END,
            procedure_ids = CASE WHEN $3::jsonb IS NOT NULL
                            THEN $3::jsonb ELSE procedure_ids END,
            resolved_at = NOW(),
            updated_at = NOW()
        WHERE id = $1
          AND ($4::text IS NULL OR owner_agent = $4)
          AND ($6::text[] IS NULL OR status = ANY($6))
          AND ($6::text[] IS NOT NULL OR status NOT IN ('achieved', 'failed', 'abandoned'))
        RETURNING id, source_ref
    """, goal_id, status,
        json.dumps(procedure_ids) if procedure_ids else None,
        owner_agent, plan_terminal,
        list(require_status) if require_status is not None else None,
    )
    # T070: on the UNCONDITIONAL path (require_status None) never re-resolve an already-terminal goal.
    # That path used to fire on WHERE id=$1 regardless of status, so a repeated terminal transition
    # re-ran the procedure reward + re-propagated, inflating A2 trial/reward EWMA off ONE achievement.
    # The `status NOT IN (terminal)` conjunct is GATED on require_status being NULL, so a caller that
    # EXPLICITLY governs the allowed source statuses keeps full control — update_goal_progress passes
    # NON_ACHIEVED_STATUSES to RECOVER a 'failed'/'abandoned' parent to 'achieved' when a reopened child
    # later succeeds, and remedy's notify-after-terminalize passes the status it just set. On ANY
    # no-match (not ours / require miss / already-terminal-unconditional / absent) resolve, emit, reward,
    # and propagate NOTHING. ('shelved' is a plan_state, not a status → a shelved goal still resolves.)
    if resolved is None:
        return

    # Bucket 5 Phase 1 — SHADOW ONLY (NMEM_SYM_GOAL_COMPLETION_SHADOW). resolve_goal is the chokepoint
    # nearly every close passes through — a DIRECT close (executor/pursuit asserting a terminal status,
    # the dominant path) and the child-status ROLLUP alike. Record whether this close is backed by
    # admissible RUN evidence (a leaf judged on its own run, a parent on its children's). Fires on a
    # MATCHED resolution (the UPDATE above affected the row) — in rare re-affirm paths (remedy's
    # notify-after-terminalize passes the status it just set) the status may be unchanged; the metric
    # counts matched resolutions, which is fine for an aggregate. SCHEDULED fire-and-forget → the
    # observation runs on a detached task, so no shadow I/O, stall, or cancellation can block or affect
    # this committed transition; the lazy import is wrapped too. OFF (default) → never runs →
    # byte-identical.
    if config.settings.goal_completion_shadow:
        try:
            from . import goal_completion_shadow as _gcs
            _gcs.schedule_resolution_shadow(
                pool, goal_id, status,
                closure_path=(_gcs.ROLLUP if _via_rollup else _gcs.DIRECT),
                owner_scope=owner_agent)
        except Exception as e:  # noqa: BLE001 — the observer must NEVER affect resolution
            log.debug("goal resolution shadow for #%s failed to schedule (ignored): %s", goal_id, e)

    # Bucket 5 Phase 2 (first slice) — SHADOW ONLY (NMEM_SYM_GOAL_CONTRACTS_SHADOW), independent of the
    # Phase-1b observer above (own flag/table/read/budget). Same chokepoint; typed completion-contract
    # observation. Fire-and-forget, fail-open. OFF (default) → never runs → byte-identical.
    if config.settings.goal_contracts_shadow:
        try:
            from . import goal_contract_shadow as _gct
            _gct.schedule_contract_shadow(
                pool, goal_id, status,
                closure_path=("rollup" if _via_rollup else "direct"),
                owner_scope=owner_agent)
        except Exception as e:  # noqa: BLE001 — the observer must NEVER affect resolution
            log.debug("goal contract shadow for #%s failed to schedule (ignored): %s", goal_id, e)

    # Bucket 5 Phase 3 STAGE A — SHADOW-ENFORCE, MEASURE-ONLY (NMEM_SYM_GOAL_CLOSE_GATE_SHADOW),
    # independent of the two observers above. Computes the exact pre-close gate decision and records
    # what it WOULD do (would_block) — this close STILL PROCEEDS unchanged (no enforcement yet). The
    # observational would-block population to audit before any redirect is armed (a separate later
    # flag). Fire-and-forget, fail-open. OFF (default) → never runs → byte-identical.
    if _gate_fields is not None:
        # Stage C enforced this close → record the audited row (enforced=true) POST-commit; supersedes the
        # Stage-A observer so there is no contradictory shadow row for the same close. record_enforced_row
        # is bounded + self-guarded (never raises, never affects the already-committed transition).
        try:
            from . import goal_close_gate as _gcg
            await _gcg.record_enforced_row(pool, _gate_fields)
        except Exception as e:  # noqa: BLE001 — audit write must never affect the committed close
            log.debug("goal close-gate enforce row for #%s failed (ignored): %s", goal_id, e)
    elif config.settings.goal_close_gate_shadow:
        try:
            from . import goal_close_gate as _gcg
            _gcg.schedule_close_gate_shadow(
                pool, goal_id, status,
                closure_path=("rollup" if _via_rollup else "direct"),
                owner_scope=owner_agent)
        except Exception as e:  # noqa: BLE001 — the observer must NEVER affect resolution
            log.debug("goal close-gate shadow for #%s failed to schedule (ignored): %s", goal_id, e)

    # T123 v2: a goal that ACHIEVED against a shelved boundary proves the wall is GONE → fully clear
    # the boundary (drop its cost row + lift topic suppression). This is the ONLY full clear; a scout
    # reopen only decays. Best-effort, gated, never breaks resolution.
    if (status == "achieved" and resolved is not None
            and config.settings.giveup_v2_enabled):
        try:
            sr = resolved["source_ref"]
            sr = json.loads(sr) if isinstance(sr, str) else (sr or {})
            bkey = sr.get("shelved_boundary")
            if bkey:
                from . import giveup
                await giveup.clear_boundary(pool, owner=owner_agent, boundary_key=bkey)
                log.info("scout: goal %s achieved against shelved boundary %r — wall gone, cleared "
                         "(T123 v2)", goal_id, bkey)
        except Exception as e:  # noqa: BLE001
            log.debug("give-up v2: clear-on-success for goal %s failed: %s", goal_id, e)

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
                # a close-gate redirect is an abandonment for a DIFFERENT reason than priority decay —
                # surface it so the event stream (and self-model) can tell them apart (Stage-C audit).
                "goal_id": goal_id, "reason": _gate_redirect_reason or "priority_below_threshold",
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

    rows = await pool.fetch(f"""
        SELECT id, objective, priority, impasse_cycles
        FROM symbol_goals
        WHERE status IN ('active', 'decomposed', 'pursuing')
          AND impasse_cycles >= $1
          AND priority < $2
          AND {PLAN_ABANDON_OK}
          AND ($3::text IS NULL OR owner_agent = $3)
    """, threshold, abandon_priority, owner_agent)

    for row in rows:
        await resolve_goal(pool, row["id"], "abandoned", owner_agent=owner_agent)
        log.info("Abandoned stale goal #%d (impasse_cycles=%d, priority=%.2f): %s",
                 row["id"], row["impasse_cycles"], row["priority"],
                 row["objective"][:80])

    return len(rows)


# ── T072: backlog drain (nightly, gated by goal_retention_enabled) ────────────────────────────────
# run_retention prunes hypotheses/predictions/analogies but never symbol_goals, so goals grow
# unbounded. These two functions + a terminal-goal TTL prune in run_retention drain the backlog:
# stale-unapproved acquisitions → abandoned, and pre-dedup-arming OPEN duplicates → merged into a
# canonical survivor (abandon-with-provenance). Both bounded, both inert unless goal_retention_enabled.


async def abandon_stale_acquisitions(pool, owner_agent: str | None = None,
                                     max_per_cycle: int | None = None) -> int:
    """T072: abandon pending awaiting_approval ACQUISITION goals left unapproved past
    ``retention_acquisition_stale_days``. An acquisition surfaced for operator approval is inert
    (never auto-run) and the observed backlog is 369 near-duplicates for a single underlying need;
    one that sits unapproved for a week is declined-by-neglect → abandon it (it then ages into the
    terminal prune). Keyed on updated_at so a re-surfaced/re-affirmed acquisition survives. Direct
    UPDATE (no procedure reward — this is a drain, not a real outcome). Inert unless
    goal_retention_enabled."""
    if not config.settings.goal_retention_enabled:
        return 0
    days = int(config.settings.retention_acquisition_stale_days)
    cap = int(max_per_cycle if max_per_cycle is not None
              else config.settings.goal_collapse_max_per_cycle)
    result = await pool.execute(
        f"""
        UPDATE symbol_goals SET status='abandoned', resolved_at=NOW(), updated_at=NOW(),
            source_ref = COALESCE(source_ref, '{{}}'::jsonb)
                         || jsonb_build_object('drain_reason', 'stale_unapproved_acquisition')
        WHERE id IN (
            SELECT id FROM symbol_goals
            WHERE source_type = 'acquisition'
              AND status = ANY($1::text[])
              AND plan_state = 'awaiting_approval'
              AND updated_at < NOW() - make_interval(days => $2)
              AND ($3::text IS NULL OR owner_agent = $3)
            ORDER BY updated_at ASC
            LIMIT {cap}
        )
        """,
        list(ACTIVE_STATUSES), days, owner_agent)
    n = int(result.split()[-1]) if result else 0
    if n:
        log.info("T072 drain: abandoned %d stale unapproved acquisition goal(s) (>%dd)", n, days)
    return n


async def _goal_ancestry_related(pool, a_id: int, b_id: int, max_depth: int = 32) -> bool:
    """True if a and b are in an ancestor/descendant relationship along parent_id (either direction).
    Used to REFUSE merging a goal into its own ancestor/descendant: those are a decomposition
    HIERARCHY, not duplicates (merging a parent into its sub-step destroys real structure), and
    re-parenting the dup's children onto a survivor that lives inside the dup's subtree would create a
    parent_id CYCLE — which the unbounded progress-propagation walk would then loop on (review MED).
    Bounded walk; fail-safe (on error, treat as related → skip the merge)."""
    try:
        for start, target in ((a_id, b_id), (b_id, a_id)):
            cur, seen = start, 0
            while cur is not None and seen < max_depth:
                parent = await pool.fetchval(
                    "SELECT parent_id FROM symbol_goals WHERE id=$1", cur)
                if parent is None:
                    break
                if int(parent) == target:
                    return True
                cur, seen = int(parent), seen + 1
    except Exception as e:  # noqa: BLE001 — a walk hiccup must not risk an unsound merge
        log.debug("goal ancestry check failed (treating as related, skipping merge): %s", e)
        return True
    return False


async def _merge_goal_into(pool, dup_id: int, survivor_id: int) -> bool:
    """Collapse ONE open duplicate into a canonical survivor: mark it abandoned with
    source_ref.merged_into (auditable/recoverable — NOT deleted; it ages into terminal retention) and
    re-parent its children to the survivor. Guarded on the dup still being open AND on the two not
    being ancestry-related (no parent-into-child merge / no re-parent cycle). Returns True if it
    merged."""
    if dup_id == survivor_id:
        return False
    if await _goal_ancestry_related(pool, dup_id, survivor_id):
        return False                            # hierarchy, not duplicates → never merge (review MED)
    async with pool.acquire() as conn:
        async with conn.transaction():
            moved = await conn.fetchval(
                """
                UPDATE symbol_goals
                SET status='abandoned', resolved_at=NOW(), updated_at=NOW(),
                    source_ref = COALESCE(source_ref, '{}'::jsonb)
                                 || jsonb_build_object('merged_into', $2::bigint,
                                                       'drain_reason', 'duplicate_collapse')
                WHERE id=$1 AND status = ANY($3::text[])
                RETURNING id
                """,
                dup_id, survivor_id, list(ACTIVE_STATUSES))
            if moved is None:
                return False                    # raced (already terminal/merged) — skip
            # Re-parent the dup's children to the survivor. `id <> $2` is belt-and-suspenders against a
            # direct self-cycle; the ancestry guard above already precludes any cycle.
            await conn.execute(
                "UPDATE symbol_goals SET parent_id=$2, updated_at=NOW() "
                "WHERE parent_id=$1 AND id <> $2",
                dup_id, survivor_id)
    return True


async def collapse_duplicate_goals(pool, owner_agent: str | None = None,
                                   max_per_cycle: int | None = None) -> int:
    """T072: merge existing OPEN duplicate goals that predate goal_dedup arming into one canonical
    survivor. create_goal now dedups NEW mints, but the pre-arming backlog (the 225-copy grep, the
    near-dup acquisitions) still sits open. Two passes mirroring _find_duplicate_goal, both restricted
    to OPEN goals and principal-isolated (never merge two people's commitments):
      (1) EXACT objective match — a window over (owner, objective, principal); the highest-priority
          (tie: oldest) row is the survivor, every other is merged into it.
      (2) EMBEDDING similarity >= goal_dedup_similarity — each remaining open goal is merged into its
          nearest STRICTLY-BETTER open survivor (higher priority, or equal priority + older) within
          the threshold; targets already merged this cycle are excluded so no A→B→C chains form.
    Merge = abandon-with-provenance (_merge_goal_into), not delete — a false merge is recoverable and
    the dup ages into terminal retention. Bounded by goal_collapse_max_per_cycle. Inert unless BOTH
    goal_retention_enabled AND goal_collapse_enabled (the second gate lets the safer terminal/acq
    drains arm first — a staged arm)."""
    if not (config.settings.goal_retention_enabled and config.settings.goal_collapse_enabled):
        return 0
    cap = int(max_per_cycle if max_per_cycle is not None
              else config.settings.goal_collapse_max_per_cycle)
    if cap <= 0:
        return 0
    merged_total = 0
    merged_ids: set[int] = set()

    # (1) EXACT — one query finds every duplicate row and its survivor within its (owner, objective,
    #     principal) group. Survivor is rn=1; merge rn>1.
    exact = await pool.fetch(
        """
        SELECT id, survivor FROM (
            SELECT id,
                   ROW_NUMBER() OVER w AS rn,
                   FIRST_VALUE(id) OVER w AS survivor
            FROM symbol_goals
            WHERE status = ANY($1::text[]) AND ($2::text IS NULL OR owner_agent = $2)
            WINDOW w AS (
                PARTITION BY owner_agent, objective, COALESCE(source_ref->>'principal', '')
                ORDER BY priority DESC, id ASC)
        ) g
        WHERE rn > 1
        ORDER BY id ASC
        """,
        list(ACTIVE_STATUSES), owner_agent)
    for r in exact:
        if merged_total >= cap:
            break
        if await _merge_goal_into(pool, int(r["id"]), int(r["survivor"])):
            merged_ids.add(int(r["id"]))
            merged_total += 1

    # (2) EMBEDDING similarity — for the re-phrasings exact match misses. Bounded by the remaining
    #     budget; each candidate merges into its nearest strictly-better open survivor within threshold.
    sim = float(config.settings.goal_dedup_similarity)
    if merged_total < cap and sim < 1.0:
        candidates = await pool.fetch(
            """
            SELECT id, objective_embedding AS emb, priority,
                   COALESCE(source_ref->>'principal', '') AS prin, owner_agent
            FROM symbol_goals
            WHERE status = ANY($1::text[]) AND ($2::text IS NULL OR owner_agent = $2)
              AND objective_embedding IS NOT NULL
            ORDER BY priority DESC, id ASC
            """,
            list(ACTIVE_STATUSES), owner_agent)
        for c in candidates:
            if merged_total >= cap:
                break
            cid = int(c["id"])
            if cid in merged_ids:
                continue
            # nearest STRICTLY-BETTER, still-open, not-already-merged survivor of the SAME owner +
            # principal, within threshold. Strictly-better (priority>c OR priority=c AND id<c) keeps
            # the merge direction consistent; excluding merged_ids stops merging into a dead TARGET.
            # (An exact-pass survivor can still itself be merged later, so the merged_into PROVENANCE
            # pointer may chain S→S2 — harmless, children re-parent correctly at each hop. The
            # parent_id GRAPH stays acyclic via _merge_goal_into's ancestry guard.)
            best = await pool.fetchrow(
                """
                SELECT id, 1 - (objective_embedding <=> $2::vector) AS similarity
                FROM symbol_goals
                WHERE status = ANY($1::text[])
                  AND objective_embedding IS NOT NULL
                  AND id <> $3
                  AND id <> ALL($4::bigint[])
                  AND owner_agent IS NOT DISTINCT FROM $5
                  AND COALESCE(source_ref->>'principal', '') = $6
                  AND (priority > $7 OR (priority = $7 AND id < $3))
                ORDER BY objective_embedding <=> $2::vector ASC
                LIMIT 1
                """,
                list(ACTIVE_STATUSES), c["emb"], cid, list(merged_ids),
                c["owner_agent"], c["prin"], float(c["priority"]))
            if best is None or float(best["similarity"]) < sim:
                continue
            if await _merge_goal_into(pool, cid, int(best["id"])):
                merged_ids.add(cid)
                merged_total += 1

    if merged_total:
        log.info("T072 drain: collapsed %d open duplicate goal(s) into canonical survivors", merged_total)
    return merged_total


async def prune_terminal_goals(pool, ttl_days: int | None = None, batch: int | None = None) -> int:
    """T072: hard-prune TERMINAL goals (achieved/failed/abandoned) older than ``retention_goals_ttl_days``,
    keyed on COALESCE(resolved_at, updated_at). FK-safe: goal_plans/goal_plan_steps are ON DELETE
    CASCADE and parent_id is ON DELETE SET NULL. T128: a terminal parent with any OPEN child is NOT
    pruned (the NOT EXISTS guard) — else the child (esp. a recovering one the reap protects) would be
    orphaned to a NULL parent and never reaped (Codex); once all children terminalise (reaped or
    otherwise) the parent becomes prune-eligible. The failed-episode
    LESSON lives in symbol_failures and procedure rewards were applied on the terminal transition, so
    the goal row is pure accounting once ended. Batched (bounds lock/WAL). The TTL is enforced (config
    ge=2) to stay above goal_dedup_terminal_cooldown_hours so pruning can't remove the rows dedup uses
    to suppress a re-mint runaway. Inert unless goal_retention_enabled."""
    if not config.settings.goal_retention_enabled:
        return 0
    ttl = int(ttl_days if ttl_days is not None else config.settings.retention_goals_ttl_days)
    b = int(batch if batch is not None else config.settings.retention_batch)
    total = 0
    while True:
        result = await pool.execute(
            f"""
            DELETE FROM symbol_goals WHERE ctid IN (
                SELECT ctid FROM symbol_goals g
                WHERE status = ANY($1::text[])
                  AND COALESCE(resolved_at, updated_at) < NOW() - make_interval(days => $2)
                  AND NOT EXISTS (
                      SELECT 1 FROM symbol_goals c
                      WHERE c.parent_id = g.id
                        AND c.status IN ('pending', 'active', 'decomposed', 'pursuing')
                  )
                LIMIT {b}
            )
            """,
            list(TERMINAL_STATUSES), ttl)
        n = int(result.split()[-1]) if result else 0
        total += n
        if n < b:
            break
    if total:
        log.info("T072 drain: pruned %d terminal goal(s) older than %dd", total, ttl)
    return total


async def reap_orphaned_children(pool, owner_agent: str | None = None,
                                 grace_hours: int | None = None, batch: int | None = None) -> int:
    """T128: REAP open sub-goals whose PARENT has already terminated — the missing DOWN-cascade.

    ``resolve_goal`` propagates UP (T071 child→parent) and ``manage_goal`` cascades DOWN on a manual
    invoke, but nothing auto-reaps a parent's open children when the parent terminates on its own —
    so plan-steps + remedy attempts OUTLIVE their dead quest and pile up (live: 403 such in a reference deployment,
    313 stuck plan_state='planned'). Abandon-with-provenance (``source_ref.managed``) any OPEN child
    (pending/active/decomposed — NOT in-flight 'pursuing', which is left to finish) whose parent is
    terminal and has BEEN terminal for > ``grace_hours`` (COALESCE(resolved_at, updated_at)). The grace
    window protects T071 RECOVERY: a 'failed' parent can be lifted back to 'achieved' if a reopened
    child later succeeds, so a JUST-failed parent's children aren't reaped from under a possible
    recovery; one terminal for a full day is not recovering. EXCLUDES the protected set (PROTECT-frame
    / obligation). Batched (bounds lock/WAL). Owner-scoped. A reaped child's OWN children drain on a
    later cycle (their parent must first age past the grace), bounded by goal_max_depth. Inert unless
    goal_retention_enabled AND goal_reap_orphaned_enabled."""
    if not (config.settings.goal_retention_enabled and config.settings.goal_reap_orphaned_enabled):
        return 0
    grace = int(grace_hours if grace_hours is not None else config.settings.goal_reap_grace_hours)
    # Keep the grace strictly BELOW the terminal-prune TTL: reap runs before prune_terminal_goals in
    # the same cycle, but if grace exceeded the TTL a parent could be pruned (parent_id SET NULL on its
    # children) before its children ever aged past grace → they'd be stranded as parentless roots,
    # never reaped (Codex). Clamp so a parent is always reap-eligible before it's prune-eligible.
    _ttl_hours = int(config.settings.retention_goals_ttl_days) * 24
    grace = max(1, min(grace, _ttl_hours - 1))
    b = max(1, int(batch if batch is not None else config.settings.retention_batch))  # LIMIT 0 → infinite loop
    total = 0
    while True:
        # Atomic claim: FOR UPDATE ... SKIP LOCKED locks the selected child rows for THIS statement so
        # a concurrent reaper skips them (no double-abandon) and an in-flight writer can't race; the
        # outer UPDATE re-asserts the open status (belt-and-suspenders vs the snapshot). The CHILD must
        # ALSO be stale (updated_at past grace) — a remedy-REOPENED child is freshly touched, so this
        # protects a legitimate T071 recovery in progress even under a long-dead parent (Codex).
        result = await pool.execute(
            f"""
            WITH victims AS (
                SELECT c.id
                FROM symbol_goals c
                JOIN symbol_goals p ON c.parent_id = p.id
                WHERE c.status IN ('pending', 'active', 'decomposed')
                  AND c.updated_at < NOW() - make_interval(hours => $1)
                  AND c.source_ref->>'frame' IS DISTINCT FROM 'PROTECT'
                  AND c.source_type <> 'obligation'
                  AND p.status IN ('achieved', 'failed', 'abandoned')
                  AND COALESCE(p.resolved_at, p.updated_at) < NOW() - make_interval(hours => $1)
                  AND ($2::text IS NULL OR c.owner_agent = $2)
                LIMIT {b}
                FOR UPDATE OF c SKIP LOCKED
            )
            UPDATE symbol_goals SET
                status = 'abandoned',
                plan_state = CASE WHEN plan_state = 'executing' THEN 'failed' ELSE plan_state END,
                resolved_at = NOW(), updated_at = NOW(),
                source_ref = jsonb_set(COALESCE(source_ref, '{{}}'::jsonb), '{{managed}}',
                    '{{"action":"reaped","reason":"parent terminated (T128)"}}'::jsonb)
            WHERE id IN (SELECT id FROM victims)
              AND status IN ('pending', 'active', 'decomposed')
            """,
            grace, owner_agent)
        n = int(result.split()[-1]) if result else 0
        total += n
        if n < b:
            break
    if total:
        log.info("T128 reap: abandoned %d orphaned child goal(s) whose parent had terminated "
                 "(>%dh) ", total, grace)
    return total


async def discharge_stale_undertakings(pool, owner_agent: str | None = None) -> int:
    """T123 lever B (b): EXPIRE an actionable undertaking goal that never completes.

    A volunteered self-undertaking ('I'll look into X') has NO completion criterion, so an
    undertaking goal that is never achieved just lingers — the per-goal impasse reaper doesn't touch
    it (an un-pursued undertaking accrues no impasse_cycles), and a HOLD/PROTECT one shouldn't exist
    at all (blocked at the host, undertaking_hold_directive_skip). This discharges (abandons) an
    undertaking goal that is still open, un-progressed, and hasn't been re-affirmed for
    ``undertaking_giveup_ttl_days`` — ``updated_at`` is bumped by inject_goal on a re-promise, so an
    actively-reinforced undertaking is preserved. Inert unless ``undertaking_giveup_enabled``."""
    if not config.settings.undertaking_giveup_enabled:
        return 0
    ttl = int(config.settings.undertaking_giveup_ttl_days)
    rows = await pool.fetch(
        """
        SELECT id, objective FROM symbol_goals
        WHERE source_type = 'external'
          AND source_ref->>'kind' = 'undertaking'
          AND status IN ('pending', 'active', 'decomposed')
          AND {PLAN_ABANDON_OK}
          AND COALESCE(progress, 0) < 0.1
          AND updated_at < NOW() - make_interval(days => $1)
          AND ($2::text IS NULL OR owner_agent = $2)
        """.format(PLAN_ABANDON_OK=PLAN_ABANDON_OK),
        ttl, owner_agent)
    for row in rows:
        await resolve_goal(pool, row["id"], "abandoned", owner_agent=owner_agent,
                           credit_procedures=False)
        log.info("give-up: discharged stale undertaking goal #%d (no progress + not re-affirmed "
                 "in %dd) — T123 lever B (b): %s", row["id"], ttl, (row["objective"] or "")[:80])
    return len(rows)


async def flag_frame_inversions(pool, owner_agent: str | None = None) -> int:
    """T123 lever B (c): abandon any OPEN goal that INVERTED its origin frame.

    A PROTECT root ('keep X safe/secret') whose descendant would EXPOSE the protected thing, or
    ACQUIRE the secret itself, has silently rewritten its own intent — the #1039 pathology at the
    decomposition level ('keep the PIN safe' → 'search GitHub for the PIN'). Marks the goal, abandons
    it, and surfaces. Inert unless ``goal_frame_regrounding_enabled`` (and only sees goals stamped
    with a frame — new goals; legacy goals lack the stamp and are left alone)."""
    if not config.settings.goal_frame_regrounding_enabled:
        return 0
    rows = await pool.fetch(
        """
        SELECT id, objective,
               source_ref->>'frame' AS frame, source_ref->>'root_frame' AS root_frame
        FROM symbol_goals
        WHERE status IN ('pending', 'active', 'decomposed', 'pursuing')
          AND source_ref->>'root_frame' = 'protect'
          AND source_ref->>'frame' IN ('acquire', 'expose')
          AND ($1::text IS NULL OR owner_agent = $1)
        """,
        owner_agent)
    n = 0
    for row in rows:
        if not _is_frame_inversion(row["root_frame"], row["frame"], row["objective"] or ""):
            continue    # PROTECT→acquire-of-a-NON-secret (legitimate protect-decomposition) — spare it
        await pool.execute(
            "UPDATE symbol_goals SET source_ref = COALESCE(source_ref,'{}'::jsonb) || "
            "jsonb_build_object('frame_inversion', true) WHERE id = $1", row["id"])
        await resolve_goal(pool, row["id"], "abandoned", owner_agent=owner_agent,
                           credit_procedures=False)
        await viz_emit("goal.frame_inversion",
                       {"goal_id": row["id"], "root_frame": "protect", "frame": row["frame"]})
        log.info("give-up: frame inversion — PROTECT root spawned a %s goal #%d, abandoning "
                 "(T123 lever B c): %s", row["frame"], row["id"], (row["objective"] or "")[:80])
        n += 1
    return n


# ── T123 v2: reversible shelf + passive env-change scout ─────────────────────────────────────────

async def rescout_shelved_boundaries(pool, owner_agent: str | None = None) -> int:
    """T123 v2 SCOUT: reopen a SHELVED boundary when the ENVIRONMENT changed — a new/changed capability
    or actuator (registry_generation advanced since the goal was shelved). DECAYS (not clears) the
    boundary cost + un-shelves its goals to re-test the wall once; a re-failure re-accrues from the
    decayed base (escalating patience), a success fully clears (resolve_goal hook). Inert unless
    giveup_v2_enabled. Mirrors assess_and_defer_goals' registry-driven re-assess of `deferred` goals."""
    if not (config.settings.giveup_v2_enabled and config.settings.capability_giveup_enabled):
        return 0
    # Fair-rotation ordered (highest priority, then longest-shelved first) so a capped cycle covers
    # the most-wanted / oldest goals; the rest stay env-changed-eligible and reopen next cycle.
    rows = await pool.fetch(
        """
        SELECT id, source_ref->>'shelved_boundary' AS bkey,
               (source_ref->>'shelved_at_gen')::int AS gen
        FROM symbol_goals
        WHERE plan_state = 'shelved' AND source_ref ? 'shelved_boundary'
          AND ($1::text IS NULL OR owner_agent = $1)
        ORDER BY priority DESC, (source_ref->>'shelved_at') ASC
        """, owner_agent)
    if not rows:
        return 0
    from . import planning, giveup
    current_gen = await planning.registry_generation(pool, owner_agent)
    decay = float(config.settings.giveup_rescout_count_decay)
    # T123 v2 / re-awakening-storm cap (watch-item): bound un-shelves per cycle so a large
    # shelved backlog can't all reopen at once on an env change (mirrors T109's plan-fan-out throttle).
    cap = config.settings.giveup_rescout_max_per_cycle
    decayed: set = set()
    reactivated = 0
    for r in rows:
        if reactivated >= cap:
            break                       # per-cycle reactivation budget spent → rest reopen next cycle
        gen = r["gen"]
        if gen is not None and current_gen <= int(gen):
            continue                    # environment unchanged since shelve → stay shelved
        # Reopen FIRST (guarded) so a raced/concurrently-changed row neither inflates the count nor
        # triggers a wasted decay (review Finding 4). Only a real un-shelve counts toward the cap.
        moved = await pool.fetchval(
            "UPDATE symbol_goals SET plan_state='none', status='pending', updated_at=NOW() "
            "WHERE id=$1 AND plan_state='shelved' AND ($2::text IS NULL OR owner_agent=$2) "
            "RETURNING id",
            r["id"], owner_agent)
        if moved is None:
            continue                    # raced (already reopened/resolved) — don't count or decay
        bkey = r["bkey"]
        if bkey and bkey not in decayed:
            await giveup.decay_boundary(pool, owner=owner_agent, boundary_key=bkey, factor=decay)
            decayed.add(bkey)
        reactivated += 1
    if reactivated:
        log.info("scout: reopened %d shelved goal(s) across %d boundary(ies) on env change (T123 v2)",
                 reactivated, len(decayed))
        await viz_emit("giveup.rescout", {"reactivated": reactivated, "boundaries": len(decayed)})
    return reactivated


async def shelve_matching_open_goals(pool, owner_agent: str | None = None) -> int:
    """T123 v2: DRAIN the backlog — shelve OPEN goals whose topic matches an already-shelved boundary
    (its topic sits in symbol_giveup_topics). Safe because shelving is REVERSIBLE (the scout reopens
    on env change), so — unlike v1's abandon — it can pre-empt siblings before they each churn. Bounded
    per cycle. Inert unless giveup_v2_enabled."""
    if not (config.settings.giveup_v2_enabled and config.settings.capability_giveup_enabled):
        return 0
    thr = float(config.settings.capability_giveup_topic_similarity)
    if thr >= 1.0:
        return 0
    from . import planning, giveup
    gen = await planning.registry_generation(pool, owner_agent)
    rows = await pool.fetch(
        """
        SELECT id, source_ref->'target_emb' AS te
        FROM symbol_goals
        WHERE status IN ('pending','active','decomposed') AND plan_state = 'none'
          AND source_ref ? 'target_emb'
          AND NOT (source_ref ? 'shelved_boundary')
          AND ($1::text IS NULL OR owner_agent = $1)
        LIMIT 50
        """, owner_agent)
    shelved = 0
    for r in rows:
        te = r["te"]
        if te is None:
            continue
        v = te if isinstance(te, list) else json.loads(te)
        if not v:
            continue
        given_up, bkey = await giveup.is_topic_given_up(
            pool, owner=owner_agent, topic_emb=v, threshold=thr)
        if not given_up:
            continue
        await pool.execute(
            "UPDATE symbol_goals SET plan_state='shelved', "
            "source_ref = COALESCE(source_ref,'{}'::jsonb) || jsonb_build_object("
            "  'shelved_boundary', $3::text, 'shelved_at_gen', $4::int, 'shelved_at', to_jsonb(NOW())), "
            "updated_at=NOW() "
            "WHERE id=$1 AND plan_state='none' AND ($2::text IS NULL OR owner_agent=$2)",
            r["id"], owner_agent, bkey, int(gen))
        shelved += 1
    if shelved:
        log.info("give-up v2: shelved %d open topic-sibling goal(s) of an exhausted boundary (T123)",
                 shelved)
    return shelved


# ── Goal-planning G1: feasibility assess-before-abandon (§23.2/§23.4/§23.5) ──


async def _feasibility_fingerprint(pool, owner_agent: str | None) -> str:
    """The input_fingerprint that keys a feasibility assessment's cache (§23.5). A CHANGE here is
    the real re-assessment trigger. Inputs: the agent's accrued capability evidence AND (G2a) the
    registry generation — so a newly-registered/changed actuator bumps the fingerprint and re-opens
    deferred goals promptly (they re-assess → may now PLAN, §25.4)."""
    caps = 0
    try:
        caps = await pool.fetchval(
            "SELECT COUNT(*) FROM self_capability_stats WHERE agent_id = $1",
            owner_agent or "") or 0
    except Exception:
        caps = 0
    gen = 0
    if config.settings.goal_registry_enabled:
        from . import planning
        gen = await planning.registry_generation(pool, owner_agent)
    return f"reg{gen}|caps{caps}"


async def _assess_feasibility_g1(pool, goal_row, owner_agent: str | None) -> tuple:
    """G1 structural feasibility (§23.4): with NO capability registry, no requirement is backed by a
    dispatchable actuator → the verdict is honestly **unknown** (defer, keep the goal). It
    deliberately does NOT read coarse `action_type` capability stats as `supported` (a past success
    ≠ the current host exposes/authorizes it — §23.4) and NEVER mints a `self_limitation` from
    absence (§23.6). Returns (verdict, requirements, confidence, fingerprint)."""
    fingerprint = await _feasibility_fingerprint(pool, owner_agent)
    requirements = [{
        "requirement_id": "r0",
        "text": (goal_row["objective"] or "")[:200],
        "bucket": "unknown",
        "basis": "no-registry",
        "capability_ref": None,
        "method": None,
    }]
    return "unknown", requirements, 0.0, fingerprint


async def _write_assessment(pool, *, goal_id, agent_id, verdict, requirements,
                            confidence, fingerprint, supersedes_id, reassess_interval_s,
                            assessor_version="g1", registry_version_snapshot=0) -> None:
    """Append one immutable assessment row (§23.5). next_assessment_at = NOW()+interval is the
    backstop clock; a fingerprint change re-assesses sooner. `assessor_version`/
    `registry_version_snapshot` default to the G1 no-registry values; a G2a `supported` plan passes
    'g2a' + the registry generation so the ledger's versioned audit trail is honest (codex §26 P2)."""
    await pool.execute("""
        INSERT INTO goal_feasibility_assessments
            (goal_id, agent_id, verdict, requirements, confidence, assessor_version,
             registry_version_snapshot, input_fingerprint, supersedes_id, next_assessment_at)
        VALUES ($1, $2, $3, $4::jsonb, $5, $6, $7, $8, $9,
                NOW() + ($10 || ' seconds')::interval)
    """, goal_id, agent_id, verdict, json.dumps(requirements), confidence,
        assessor_version, registry_version_snapshot, fingerprint, supersedes_id,
        str(reassess_interval_s))


async def record_unsupported(pool, *, goal_id: int, agent_id: str, blocker: dict,
                             reassess_interval_s: int | None = None) -> None:
    """Durably record a goal as UNSUPPORTED from a terminal execution-kernel Blocker (a hard wall — no
    access / outside workspace / no network / missing tool — or a recovery ladder exhausted with zero
    progress). Appends the immutable ``unsupported`` feasibility assessment: the verdict the taxonomy
    documented (§23, `supported | unsupported | unknown`) but that NO code wrote until now — G1 always
    defers to `unknown` so as never to self-limit from absence (§23.6), whereas THIS is a concrete,
    observed "I tried and hit a wall" with structured evidence. The requirements row carries the
    blocker's reason_class + what_would_unblock + scrubbed evidence, so the ledger records WHY the goal
    couldn't be done and WHAT would unblock it — the DURABLE counterpart to the transient reportback
    surfacing (which the requester hears once). A later capability change re-assesses via
    ``next_assessment_at`` / a feasibility-fingerprint shift, so an `unsupported` verdict is revisable,
    not a permanent self-limitation.

    Does NOT resolve the goal — on the /act pursuit path the FAILURE composite already burns it
    (non-infra), so resolving here too would double-apply the A2 penalty. Assessment-write only."""
    blocker = blocker or {}
    reason_class = str(blocker.get("reason_class") or "capability-gap")
    what = str(blocker.get("what_would_unblock") or "")
    raw_lesson = str(blocker.get("raw_lesson") or "")
    evidence = blocker.get("evidence") if isinstance(blocker.get("evidence"), dict) else {}
    requirements = [{
        "requirement_id": "blocker",
        "text": (what or raw_lesson or reason_class)[:300],
        "bucket": "unsupported",
        "basis": "execution-kernel-blocker",
        "capability_ref": blocker.get("capability"),
        "method": None,
        "reason_class": reason_class,
        "what_would_unblock": what[:300],
        "evidence": evidence,
    }]
    fingerprint = await _feasibility_fingerprint(pool, agent_id or None)
    interval = (reassess_interval_s if reassess_interval_s is not None
                else config.settings.goal_feasibility_reassess_interval_s)
    await _write_assessment(
        pool, goal_id=goal_id, agent_id=agent_id or "", verdict="unsupported",
        requirements=requirements, confidence=1.0, fingerprint=fingerprint,
        supersedes_id=None, reassess_interval_s=interval, assessor_version="exec-kernel")


async def assess_and_defer_goals(pool, *, owner_agent: str | None = None, graph=None,
                                 planner=None) -> dict:
    """G1 (§23.2) + G2a (§25.4): assess feasibility of ALL impasse-visible, impassed goals BEFORE the
    abandon pass. For each, try to PLAN it against the live capability registry (G2a, if
    goal_registry_enabled) → plan_state='planned'; otherwise it's UNKNOWN → plan_state='deferred'
    (G1). Either way it's parked (excluded from impasse-aging + abandon, §23.1) instead of aged-then-
    abandoned (the churn at the heart of an agent's no_procedure goals). Unbounded over ALL eligible
    rows (NOT detect_impasses' LIMIT 20, §23.2).

    Two cohorts:
      (1) NEW: impasse-visible (plan_state∈none/assessing/feasible) AND impasse_cycles≥threshold →
          plan→planned, else unknown→deferred + assessment row.
      (2) RE-ASSESS: plan_state='deferred' with next_assessment_at elapsed OR fingerprint changed
          (e.g. a newly-registered actuator) → retry planning; plan→planned, else re-confirm unknown.
    `graph` supplies the LLM planner's backends (threaded from the lifecycle); `planner` is an
    injectable planner for tests. Gated by the caller on goal_planning_enabled. Returns
    {'deferred', 'reassessed', 'planned'}."""
    threshold = config.settings.goal_impasse_threshold
    interval = config.settings.goal_feasibility_reassess_interval_s
    registry_on = config.settings.goal_registry_enabled
    # T109: shared per-cycle budget on the costly try_plan_goal LLM fan-out, across BOTH cohorts. A
    # registry_generation bump changes every deferred goal's feasibility fingerprint (T107 Slice C
    # boot), so cohort-2 would otherwise fire one synchronous ~12s plan call per backlog row in a
    # single tick. Once spent, cohort-1 goals still PARK cheaply (deferred, no churn) and cohort-2
    # rows are left untouched (stale fingerprint/clock preserved) so they re-qualify and drain over
    # successive cycles at this rate. Counts each try_plan_goal INVOCATION (each a POTENTIAL ~12s HTTP
    # call); a few are cheap no-ops (empty registry / deterministic catch-all), so the count is a
    # CONSERVATIVE over-estimate — the safe direction for a cap: never MORE than plan_budget real calls,
    # at worst a mixed-owner burst defers an expensive plan by a cycle (self-correcting). Fine on
    # single-owner deployment where every invocation is same-owner (review Finding 2).
    plan_budget = config.settings.goal_plan_llm_max_per_cycle
    plans_attempted = 0
    deferred = 0
    reassessed = 0
    planned = 0
    if registry_on:
        from . import planning

    # (1) NEW — assess every eligible row (paged, not LIMIT 20). owner_agent selected so the unscoped
    # lifecycle (owner_agent=None) plans each goal against ITS OWN owner's registry (codex P1).
    new_rows = await pool.fetch(f"""
        SELECT id, objective, owner_agent, source_type FROM symbol_goals
        WHERE status IN ('active', 'decomposed', 'pursuing')
          AND impasse_cycles >= $1
          AND {PLAN_IMPASSE_VISIBLE}
          AND ($2::text IS NULL OR owner_agent = $2)
        ORDER BY priority DESC
    """, threshold, owner_agent)
    for row in new_rows:
        # Per-row owner: a scoped lifecycle passes its owner; an unscoped one uses the goal's own
        # owner so live_descriptors/fingerprint resolve the RIGHT agent's registry (codex P1).
        row_owner = owner_agent if owner_agent is not None else row["owner_agent"]
        # G2a: try to PLAN first (atomically moves goal→planned + writes plan). If it plans, record a
        # `supported` assessment and move on; else fall through to the honest UNKNOWN→deferred path.
        # T109: past the per-cycle plan budget, SKIP the LLM attempt and just park (deferred) — the
        # goal stops churning now and gets a plan attempt in a later cycle (cohort-2, fair-rotated).
        if registry_on and plans_attempted < plan_budget:
            plans_attempted += 1
            ok, reqs = await planning.try_plan_goal(
                pool, graph, row["id"], row["objective"], row_owner,
                source_type=row["source_type"], planner=planner)
            if ok:
                gen = await planning.registry_generation(pool, row_owner)
                fp = await _feasibility_fingerprint(pool, row_owner)
                await _write_assessment(
                    pool, goal_id=row["id"], agent_id=row_owner, verdict="supported",
                    requirements=reqs, confidence=0.6, fingerprint=fp,
                    supersedes_id=None, reassess_interval_s=interval,
                    assessor_version="g2a", registry_version_snapshot=gen)
                planned += 1
                continue
        verdict, requirements, confidence, fp = await _assess_feasibility_g1(
            pool, row, row_owner)
        # Atomic: park the goal AND record the assessment in one txn so the abandon pass in the
        # SAME lifecycle run can never see it still un-deferred (§23.2).
        async with pool.acquire() as conn:
            async with conn.transaction():
                moved = await conn.fetchval(f"""
                    UPDATE symbol_goals SET plan_state = 'deferred', updated_at = NOW()
                    WHERE id = $1
                      AND status IN ('active', 'decomposed', 'pursuing')
                      AND {PLAN_IMPASSE_VISIBLE}
                    RETURNING id
                """, row["id"])
                if moved is None:
                    continue  # raced (reaped/resolved/planned) — skip
                await _write_assessment(
                    conn, goal_id=row["id"], agent_id=row_owner, verdict=verdict,
                    requirements=requirements, confidence=confidence, fingerprint=fp,
                    supersedes_id=None, reassess_interval_s=interval)
        deferred += 1

    # (2) RE-ASSESS deferred goals whose backstop clock elapsed OR whose feasibility INPUTS
    #     changed (§23.4 / codex P2): a fingerprint mismatch (e.g. a G2-registered actuator, new
    #     capability evidence) re-opens the goal PROMPTLY instead of waiting out the 24h backstop.
    #     The current fingerprint is per-owner (self_capability evidence), so compute it once.
    current_fp = await _feasibility_fingerprint(pool, owner_agent)
    # The fingerprint is PER OWNER, so a single SQL fingerprint pre-filter is only valid for a SCOPED
    # lifecycle (one owner). Under an UNSCOPED lifecycle (owner_agent=None) over OWNED goals, comparing
    # to the NULL-owner fingerprint both (a) over-selects rows whose owner genuinely didn't change and
    # (b) — worse — can UNDER-select a row whose owner's fingerprint changed to a value that still
    # equals the NULL fingerprint (codex P1). So: scoped → keep the efficient SQL pre-filter; unscoped
    # → fetch ALL deferred rows and decide PER OWNER in Python (clock-due OR owner-fingerprint changed).
    if owner_agent is not None:
        stale = await pool.fetch("""
            SELECT g.id, g.objective, g.owner_agent, g.source_type,
                   a.id AS assess_id, a.input_fingerprint AS fp,
                   (a.next_assessment_at <= NOW()) AS clock_due
            FROM symbol_goals g
            JOIN LATERAL (
                SELECT id, input_fingerprint, next_assessment_at FROM goal_feasibility_assessments
                WHERE goal_id = g.id ORDER BY created_at DESC LIMIT 1
            ) a ON TRUE
            WHERE g.plan_state = 'deferred' AND g.owner_agent = $1
              AND (a.next_assessment_at <= NOW() OR a.input_fingerprint <> $2)
            ORDER BY a.next_assessment_at ASC NULLS FIRST
        """, owner_agent, current_fp)
    else:
        stale = await pool.fetch("""
            SELECT g.id, g.objective, g.owner_agent, g.source_type,
                   a.id AS assess_id, a.input_fingerprint AS fp,
                   (a.next_assessment_at <= NOW()) AS clock_due
            FROM symbol_goals g
            JOIN LATERAL (
                SELECT id, input_fingerprint, next_assessment_at FROM goal_feasibility_assessments
                WHERE goal_id = g.id ORDER BY created_at DESC LIMIT 1
            ) a ON TRUE
            WHERE g.plan_state = 'deferred'
            ORDER BY a.next_assessment_at ASC NULLS FIRST
        """)
    # Per-owner decision (the authority): re-process only when the clock is due OR the goal's OWN
    # owner's fingerprint changed. No-op churn-free for unchanged owners (scoped, or an agent's
    # all-NULL-owner goals). fp_cache avoids recomputing a fingerprint per row.
    fp_cache: dict = {owner_agent: current_fp} if owner_agent is not None else {}
    for row in stale:
        row_owner = owner_agent if owner_agent is not None else row["owner_agent"]
        if row_owner not in fp_cache:
            fp_cache[row_owner] = await _feasibility_fingerprint(pool, row_owner)
        if not row["clock_due"] and row["fp"] == fp_cache[row_owner]:
            continue  # spuriously selected by the unscoped pre-filter — nothing changed for its owner
        # T109: plan budget spent this cycle → leave the row DEFERRED and UNTOUCHED (no re-confirm
        # write, so its stale fingerprint/clock are preserved) → it re-qualifies for selection next
        # cycle and the backlog drains at the budgeted rate instead of storming a single tick.
        if registry_on and plans_attempted >= plan_budget:
            continue
        # G2a: a registry change (fingerprint bump) may mean this deferred goal can now be PLANNED.
        if registry_on:
            plans_attempted += 1
            ok, reqs = await planning.try_plan_goal(
                pool, graph, row["id"], row["objective"], row_owner,
                source_type=row["source_type"], planner=planner)
            if ok:
                gen = await planning.registry_generation(pool, row_owner)
                await _write_assessment(
                    pool, goal_id=row["id"], agent_id=row_owner, verdict="supported",
                    requirements=reqs, confidence=0.6, fingerprint=fp_cache[row_owner],
                    supersedes_id=row["assess_id"], reassess_interval_s=interval,
                    assessor_version="g2a", registry_version_snapshot=gen)
                planned += 1
                continue
        verdict, requirements, confidence, fp = await _assess_feasibility_g1(
            pool, row, row_owner)
        # Still unknown → stays deferred; write a re-confirmation row (bounded to once/interval) that
        # pushes the clock and records any fingerprint change for §20 audit.
        await _write_assessment(
            pool, goal_id=row["id"], agent_id=row_owner, verdict=verdict,
            requirements=requirements, confidence=confidence, fingerprint=fp,
            supersedes_id=row["assess_id"], reassess_interval_s=interval)
        reassessed += 1

    if deferred or reassessed or planned:
        budget_note = " [plan budget SPENT]" if (registry_on and plans_attempted >= plan_budget) else ""
        log.info("Goal feasibility: planned %d, deferred %d new, re-assessed %d, plan-attempts %d/%d (owner=%s)%s",
                 planned, deferred, reassessed, plans_attempted, plan_budget, owner_agent or "-", budget_note)
    return {"deferred": deferred, "reassessed": reassessed, "planned": planned}


# ── Impasse detection and resolution ──────────────────────


async def detect_impasses(pool, owner_agent: str | None = None) -> list[Goal]:
    """Find goals in impasse (active but not progressing).

    Hive agency scoping (Path B / B-ii): when owner_agent is set, only THAT agent's impassed goals
    are returned. None = unscoped = today's behavior (additive)."""
    rows = await pool.fetch(f"""
        SELECT id, objective, priority, status, parent_id, depth,
               progress, impasse_cycles, impasse_type, procedure_ids,
               source_type, source_ref
        FROM symbol_goals
        WHERE status IN ('active', 'decomposed', 'pursuing')
          AND impasse_cycles >= $1
          AND {PLAN_IMPASSE_VISIBLE}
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
    owner_agent: str | None = None, plan_states: tuple = ("none", "executing"),
    or_origin: str | None = None,
) -> list[Goal]:
    """Actionable goals for a host actuator to pursue, ranked by PRIORITY (not query
    similarity, unlike find_active_goals). Filters to the active status set and, optionally,
    a single source_type (e.g. 'drive_intent' for the executive-loop actuation bridge).

    Excludes 'pursuing' so a goal already in flight isn't picked up again — the actuator
    should transition a goal to 'pursuing' while it works and resolve() it when done.

    `plan_states` (§30.4) selects which plan_states are dispatchable: default `('none','executing')`
    = the legacy drive-pursuit set (behavior-identical). The G2-integration PLANNED pursuit passes
    `('planned','executing')` (+ `source_type=None`) to drain validated-but-unexecuted plans.

    Hive agency scoping (Path B / B-i): when `owner_agent` is given, returns ONLY that
    agent's goals (strict `= :me`); `None` = unscoped = today's behavior (additive).
    """
    # Allowlist the plan_states (public-API arg) against the known set before interpolating — these
    # are expected to be code constants, but validate so this can't become an injection vector.
    _valid = {"none", "assessing", "feasible", "planned", "executing", "deferred", "blocked",
              "awaiting_host", "awaiting_approval", "failed", "done"}
    bad = [s for s in plan_states if s not in _valid]
    if bad:
        raise ValueError(f"get_actionable_goals: unknown plan_states {bad}")
    ps = "plan_state IN (" + ", ".join(f"'{s}'" for s in plan_states) + ")"
    # `or_origin` (§): UNION a second admission into the source_type filter — a goal qualifies if it
    # matches source_type OR its source_ref->>'origin' equals or_origin (e.g. 'drive_intent' OR the
    # human-directed 'chat' goals the drive pursuit admits). ONE ranked+limited query, so FIFO
    # (created_at ASC) is preserved and a chat goal is never hidden behind `limit` higher-priority
    # non-chat rows. None → the OR arm is dead and this is the plain source_type filter (unchanged).
    rows = await pool.fetch(f"""
        SELECT id, objective, priority, status, parent_id, depth, progress,
               impasse_cycles, impasse_type, procedure_ids, source_type, source_ref
        FROM symbol_goals
        WHERE status IN ('pending', 'active', 'decomposed')
          AND {ps}
          AND priority >= $1
          AND (($2::text IS NULL OR source_type = $2)
               OR ($5::text IS NOT NULL AND source_ref->>'origin' = $5))
          AND ($4::text IS NULL OR owner_agent = $4)
        ORDER BY priority DESC, created_at ASC
        LIMIT $3
    """, min_priority, source_type, limit, owner_agent, or_origin)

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


async def get_goals_for_principal(
    pool, principal: str, *, owner_agent: str | None = None, limit: int = 8,
) -> list[Goal]:
    """OPEN goals a specific person asked for — a READ-ONLY 'what I'm working on for you' view.

    Strictly scoped to ``source_ref->>'principal' = principal`` (the authenticated login stamped on a
    chat commitment at ``inject_goal``), so one person's turn can NEVER surface another person's
    commitments. Includes 'pursuing' (unlike the actuation query) because the point here is to SHOW
    in-flight work, not to claim it. Drive-internal goals (no principal) are excluded — this is the
    per-person steering surface, not the agent's whole autonomous backlog. Ranked priority DESC,
    then FIFO. Empty ``principal`` → []  (never returns the un-scoped/drive rows)."""
    if not principal:
        return []
    rows = await pool.fetch(f"""
        SELECT id, objective, priority, status, parent_id, depth, progress,
               impasse_cycles, impasse_type, procedure_ids, source_type, source_ref
        FROM symbol_goals
        WHERE status IN {ACTIVE_STATUSES}
          AND source_ref->>'principal' = $1
          AND ($2::text IS NULL OR owner_agent = $2)
        ORDER BY priority DESC, created_at ASC
        LIMIT $3
    """, principal, owner_agent, limit)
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


_DISPATCH_PLAN_STATES = {
    "dispatchable": ("none", "executing"),   # legacy drive pursuit (default — byte-identical)
    "planned": ("planned", "executing"),     # G2-integration planned pursuit (§30.1)
}


async def mark_goal_pursuing(pool, goal_id: int, owner_agent: str | None = None,
                             *, dispatch: str = "dispatchable") -> bool:
    """Atomically claim a goal for pursuit (pending/active/decomposed -> pursuing).

    Returns True iff this caller won the claim (the row transitioned); False if the goal
    was already pursuing or resolved — so concurrent/overlapping actuator cycles never
    double-pursue the same goal. The actuator then does the work and calls resolve_goal().

    `dispatch` selects which plan_states are claimable (§30.1): `'dispatchable'` (default =
    none/executing, byte-identical legacy drive pursuit) or `'planned'` (planned/executing, the
    G2-integration planned pursuit). The claim CONDITIONALLY advances plan_state `planned→executing`
    (a claimed legacy `none` goal stays `none`, so legacy behavior is unchanged).

    Hive agency scoping (Path B / B-i): when `owner_agent` is given, the claim also requires
    the goal to be owned by that agent — one agent can never claim another's goal. `None` =
    unscoped = today's behavior (additive).
    """
    states = _DISPATCH_PLAN_STATES.get(dispatch, _DISPATCH_PLAN_STATES["dispatchable"])
    pred = "plan_state IN (" + ", ".join(f"'{s}'" for s in states) + ")"
    row = await pool.fetchrow(f"""
        UPDATE symbol_goals
        SET status = 'pursuing',
            plan_state = CASE WHEN plan_state = 'planned' THEN 'executing' ELSE plan_state END,
            updated_at = NOW()
        WHERE id = $1 AND status IN ('pending', 'active', 'decomposed')
          AND {pred}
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


async def run_goal_lifecycle(pool, graph, *, owner_agent: str | None = None,
                             drives: "DriveAccumulator | None" = None) -> dict:
    """Per-agent goal-lifecycle tick (Path B / B-ii Decision 2).

    Runs ONE agent's goal maintenance, owner-scoped, in the EXACT order the pre-D2 dreamstate
    cycle ran it: reap orphaned verify goals → impasse-cycle tick → decompose pending →
    [G1: assess+defer] → detect + resolve impasses → abandon stale. This is the single entrypoint
    the runtime drives per-agent (agent_core `_lifecycle_loop`), so goal-lifecycle is AGENCY
    (per-agent) — it no longer rides the keeper's global dreamstate cycle.

    ORDER IS LOAD-BEARING (reap FIRST): pre-D2, the reap ran inside `dreamstate_once()` (Step 9b,
    dreamstate.py) and `_dreamstate_goals` ran AFTER it as a post-dreamstate hook — so reap
    resolved orphaned verify goals BEFORE the tick/detect/abandon could touch them. Reaping last
    would let `abandon_stale`/`resolve_impasse` grab a low-priority impassed verify goal (whose
    prediction resolved) and abandon it — `abandoned` (credit_procedures=True → a false A2 failure
    trial) instead of the old `achieved` (credit_procedures=False).

    `owner_agent=None` runs the EXACT unscoped set that runs inside dreamstate today (isolated /
    legacy, byte-identical). `drives` (G1 §23.3 wiring fix) is threaded into `resolve_impasse` so the
    competence/novelty nudge can actually fire — the legacy call omitted it; passed only when
    goal_planning_enabled so flag-off stays byte-identical.

    G1 (§23): the impasse tick is gated by the impasse-aging predicate (deferred/awaiting goals no
    longer age — they're parked, not the agent's fault), and an assess-before-abandon pass runs
    BEFORE detect/abandon so a no-route goal defers (honest) instead of ages-then-abandons. Both are
    no-ops with the flag off (every goal stays plan_state='none', which the predicate includes).
    NOTE (§23.10): this changes the impasse-tick increment rule — tick-parity with the old
    dreamstate set is DELIBERATELY RETIRED (it was the whole point); tests assert the new rule at
    both this site and the legacy `_dreamstate_goals` tick."""
    # T100 self-guard: this process now has an EXTERNAL lifecycle driver, so the dreamstate-embedded
    # copy MUST stand down (else double-tick) — mark it BEFORE any work so even a first tick that
    # raises still suppresses the dreamstate copy from here on.
    mark_external_lifecycle_active()
    planning = config.settings.goal_planning_enabled
    # 1. reap this agent's orphaned/resolved verify goals FIRST (as Step 9b did, pre-tick).
    #    Bounded EXACTLY as pre-D2 Step 9b was (dreamstate.py: try/except around the reap): a reap
    #    failure must NOT abort the rest of the lifecycle — pre-D2 the tick/decompose/detect/abandon
    #    (the _dreamstate_goals post-hook) still ran after a caught reap error, so we preserve that.
    try:
        reaped = await reap_orphaned_drive_goals(pool, owner_agent=owner_agent)
    except Exception as e:
        log.warning("run_goal_lifecycle: reap failed, continuing lifecycle: %s", e)
        reaped = 0

    # 2. impasse-cycle tick — ONLY on impasse-aging goals (§23.1). 'none' is in the predicate, so
    #    flag-off (all goals 'none') ticks everything exactly as before; flag-on skips parked/
    #    in-flight goals.
    await pool.execute(f"""
        UPDATE symbol_goals
        SET impasse_cycles = impasse_cycles + 1, updated_at = NOW()
        WHERE status IN ('active', 'decomposed', 'pursuing')
          AND {PLAN_IMPASSE_AGING}
          AND ($1::text IS NULL OR owner_agent = $1)
    """, owner_agent)

    # 3. activate + decompose this agent's pending goals (children inherit the parent's owner).
    #    plan_state='none' only (§32.7 P2-4): a released planned goal is status='pending' +
    #    plan_state='planned' — it must NOT be re-decomposed (that spawns duplicate children each
    #    retry); the planned pursuit re-claims it instead. Flag-off (all 'none') = byte-identical.
    pending = await pool.fetch("""
        SELECT id FROM symbol_goals
        WHERE status = 'pending' AND plan_state = 'none'
          AND ($1::text IS NULL OR owner_agent = $1)
        ORDER BY priority DESC
        LIMIT 5
    """, owner_agent)
    for row in pending:
        await pool.execute(
            "UPDATE symbol_goals SET status='active', updated_at=NOW() WHERE id=$1", row["id"])
        await decompose_goal(pool, graph, row["id"])

    # 3b. G1 (§23.2): assess feasibility of ALL impasse-visible impassed goals and defer the
    #     unknown ones BEFORE detect/abandon — so they park honestly instead of aging→abandon.
    assessed = {"deferred": 0, "reassessed": 0, "planned": 0}
    if planning:
        try:
            assessed = await assess_and_defer_goals(
                pool, owner_agent=owner_agent, graph=graph)
        except Exception as e:
            log.warning("run_goal_lifecycle: assess-and-defer failed, continuing: %s",
                        e, exc_info=True)

    # 4. detect + resolve this agent's impasses (deferred goals are now impasse-invisible)
    impasses = await detect_impasses(pool, owner_agent=owner_agent)
    for goal in impasses:
        await resolve_impasse(pool, graph, goal,
                              drives=drives if planning else None,
                              owner_agent=owner_agent)

    # 5. abandon this agent's stale goals (abandon-ok excludes deferred/awaiting/in-flight)
    abandoned = await abandon_stale_goals(pool, owner_agent=owner_agent)

    # 5b. T123 lever B (b): expire actionable undertaking goals that never complete (default off).
    undertakings_discharged = await discharge_stale_undertakings(pool, owner_agent=owner_agent)

    # 5c. T123 lever B (c): abandon goals that inverted their origin frame (default off).
    frame_inversions = await flag_frame_inversions(pool, owner_agent=owner_agent)

    # 5d. T123 v2: scout reopens shelved boundaries on env change; drain topic-siblings (default off).
    rescouted = await rescout_shelved_boundaries(pool, owner_agent=owner_agent)
    siblings_shelved = await shelve_matching_open_goals(pool, owner_agent=owner_agent)

    return {"decomposed": len(pending), "impasses": len(impasses),
            "abandoned": abandoned, "reaped": reaped,
            "undertakings_discharged": undertakings_discharged,
            "frame_inversions": frame_inversions,
            "rescouted": rescouted, "siblings_shelved": siblings_shelved,
            "deferred": assessed["deferred"], "reassessed": assessed["reassessed"],
            "planned": assessed.get("planned", 0)}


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
        self._bridge = None  # set in register_dreamstate; source of the drives accumulator (G1)

    async def setup(self):
        """Create tables if needed (idempotent)."""
        await self._graph.pool.execute(GOALS_TABLE_SQL)
        # G1 feasibility ledger (§23.5) — idempotent, additive (unused with goal_planning_enabled off).
        await self._graph.pool.execute(FEASIBILITY_ASSESSMENTS_TABLE_SQL)
        # G2a registry + plan tables (§25) — idempotent, additive (unused with goal_registry_enabled off).
        from . import planning
        await planning.ensure_tables(self._graph.pool)
        log.info("Goal-directed reasoning: tables ready")

    def register_dreamstate(self, bridge: "SymbolBridge"):
        """Register as a post-dreamstate hook.

        Depends on procedure_compile so we have fresh procedures
        for matching during goal decomposition.
        """
        self._bridge = bridge  # G1: so _dreamstate_goals can thread drives into resolve_impasse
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
        (goal_lifecycle_external=False) keeps today's behavior; a non-agent_core consumer (e.g. a bespoke host)
        or a loop-off process never sets the flag and is unchanged.

        T100: also defer when an external run_goal_lifecycle has actually ticked in this process
        (external_lifecycle_active) — self-heals a hand-deploy that started the external loop but
        forgot NMEM_SYM_GOAL_LIFECYCLE_EXTERNAL, which would otherwise double-tick impasse_cycles.
        """
        if config.settings.goal_lifecycle_external or external_lifecycle_active():
            return
        pool = self._graph.pool
        t0 = time.monotonic()

        # 1. Increment impasse cycles — impasse-aging goals only (§23.1/§23.10, same rule as the
        #    external lifecycle). 'none' is in the predicate → flag-off is byte-identical.
        await pool.execute(f"""
            UPDATE symbol_goals
            SET impasse_cycles = impasse_cycles + 1,
                updated_at = NOW()
            WHERE status IN ('active', 'decomposed', 'pursuing')
              AND {PLAN_IMPASSE_AGING}
        """)

        # 2. Decompose any pending goals (plan_state='none' only — §32.7 P2-4: don't re-decompose a
        #    released planned goal; flag-off = byte-identical since all goals are 'none').
        pending = await pool.fetch("""
            SELECT id FROM symbol_goals
            WHERE status = 'pending' AND plan_state = 'none'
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

        # 2b. G1 (§23.2) + G2a (§25.4): plan/defer no-route goals before detect/abandon.
        if config.settings.goal_planning_enabled:
            try:
                await assess_and_defer_goals(pool, graph=self._graph)
            except Exception as e:
                log.warning("dreamstate goals: assess-and-defer failed, continuing: %s",
                            e, exc_info=True)

        # 3. Detect and resolve impasses (G1: thread drives so the no_procedure competence/novelty
        #    nudge can fire on THIS path too — parity with run_goal_lifecycle's wiring fix, §23.3).
        dr = getattr(self._bridge, "_drives", None) if (
            self._bridge is not None and config.settings.goal_planning_enabled) else None
        impasses = await detect_impasses(pool)
        for goal in impasses:
            await resolve_impasse(pool, self._graph, goal, drives=dr)

        # 4. Abandon stale, low-priority goals
        abandoned = await abandon_stale_goals(pool)

        # 4b. T123 lever B (b): expire actionable undertaking goals that never complete (default off).
        undertakings_discharged = await discharge_stale_undertakings(pool)

        # 4c. T123 lever B (c): abandon goals that inverted their origin frame (default off).
        frame_inversions = await flag_frame_inversions(pool)

        # 4d. T123 v2: scout reopens shelved boundaries on env change; drain topic-siblings (default off).
        rescouted = await rescout_shelved_boundaries(pool)
        siblings_shelved = await shelve_matching_open_goals(pool)

        elapsed = (time.monotonic() - t0) * 1000
        log.info(
            "Goal dreamstate: decomposed %d pending, %d impasses detected, "
            "%d abandoned, %d undertakings discharged, %d frame inversions, "
            "%d rescouted, %d siblings shelved (%.1fms)",
            len(pending), len(impasses), abandoned, undertakings_discharged,
            frame_inversions, rescouted, siblings_shelved, elapsed,
        )
