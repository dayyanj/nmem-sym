"""Goal-lifecycle state-machine fixes — T030/T031/T032/T034/T036/T071.

Mock-pool / monkeypatch tests (house style). These functions were previously untested; the
suite pins the state-machine contracts the cluster restored:

  T030 decompose never resurrects a terminal goal or adopts another parent's child (dedup return).
  T031 a procedure-matched child is left ACTIONABLE ('active'), not stranded in 'pursuing'.
  T032 decomposition traverses INCOMING causal edges (prerequisites), not outgoing effects.
  T034 the wrong-strategy remedy reopens the planned lane to a state a selector actually admits.
  T036 the stashed post-mortem lesson REACHES the planner (was write-only).
  T071 a parent whose children are all terminal resolves instead of lingering 'decomposed'.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from nmem_sym import activation as activation_mod
from nmem_sym import goals as goals_mod
from nmem_sym import procedural as procedural_mod
from nmem_sym import config as sym_config


def _node(node_id: int, label: str, hop: int):
    return SimpleNamespace(id=node_id, label=label, hop=hop)


class _DecomposePool:
    """Answers the two fetchrow shapes decompose_goal issues (the goal row, then each child's
    status/parent) and records executes so the status transition can be asserted."""
    def __init__(self, *, child_status: str, child_parent: int, goal_id: int = 1):
        self.child_status = child_status
        self.child_parent = child_parent
        self.goal_id = goal_id
        self.execs: list[tuple] = []

    async def fetchrow(self, sql, *a):
        if "objective_embedding, depth, owner_agent" in sql:      # the goal being decomposed
            return {"objective": "ship it", "objective_embedding": [0.1, 0.2],
                    "depth": 0, "owner_agent": "", "priority": 0.5}
        if "SELECT status, parent_id" in sql:                     # T030 guard re-fetch of the child
            return {"status": self.child_status, "parent_id": self.child_parent}
        return None

    async def execute(self, sql, *a):
        self.execs.append((sql, a))


def _patch_decompose(monkeypatch, *, created_id: int, procs: list):
    """Wire spread_activation → one non-seed prereq node, create_goal → created_id,
    find_matching_procedures → procs, and capture the ActivationParams decompose builds."""
    captured = {}

    async def fake_spread(pool, emb, text, *, params):
        captured["params"] = params
        return SimpleNamespace(activated_nodes=[_node(7, "auth configured", hop=1)])

    async def fake_create_goal(*args, **kwargs):
        captured["create_kwargs"] = kwargs
        return created_id

    async def fake_find_procs(pool, emb, limit=1):
        return procs

    monkeypatch.setattr(activation_mod, "spread_activation", fake_spread)
    monkeypatch.setattr(goals_mod, "create_goal", fake_create_goal)
    monkeypatch.setattr(procedural_mod, "find_matching_procedures", fake_find_procs)
    return captured


def _graph():
    return SimpleNamespace(pool=object(), _embedder=SimpleNamespace(embed=lambda t: [0.1, 0.2]))


# ── T032: decomposition traverses prerequisites (incoming), not effects ───────────────

@pytest.mark.asyncio
async def test_decompose_uses_reverse_causal_traversal(monkeypatch):
    cap = _patch_decompose(monkeypatch, created_id=99, procs=[])
    pool = _DecomposePool(child_status="pending", child_parent=1)
    await goals_mod.decompose_goal(pool, _graph(), 1)
    params = cap["params"]
    assert params.reverse is True            # walk incoming causal edges (upstream causes)
    assert params.interventional is False    # do-operator is wrong for finding prerequisites


@pytest.mark.asyncio
async def test_get_incoming_edges_sql_is_the_mirror():
    """get_incoming_edges must select the SOURCE node as the far/'target' node and filter on
    e.target_id (the frontier) — the exact reverse of get_outgoing_edges."""
    captured = {}

    class _P:
        async def fetch(self, sql, *a):
            captured["sql"] = sql
            return []

    await activation_mod.get_incoming_edges(_P(), [1], edge_type_filter=frozenset({"causes"}))
    sql = captured["sql"]
    assert "JOIN symbol_nodes n ON n.id = e.source_id" in sql      # far node is the cause
    assert "WHERE e.target_id = ANY($1)" in sql                    # frontier are the effects
    assert "e.source_id AS target_id" in sql                       # cause exposed as the 'next' node


def test_decomposition_prereq_edges_exclude_inhibitory():
    """T032 (codex): reverse-walking an inhibitory edge would establish the goal's SUPPRESSOR, so
    the decomposition edge filter must be the supporting subset, not all causal edge types."""
    from nmem_sym.goals import DECOMPOSITION_PREREQ_EDGE_TYPES
    assert "causes" in DECOMPOSITION_PREREQ_EDGE_TYPES
    for inhibitory in ("prevents", "decreases_risk", "resolves", "increases_risk", "temporal_after"):
        assert inhibitory not in DECOMPOSITION_PREREQ_EDGE_TYPES


# ── T030: no resurrect / no steal on a dedup return ───────────────────────────────────

@pytest.mark.asyncio
@pytest.mark.parametrize("child_status,child_parent", [
    ("achieved", 1),    # terminal → must NOT be resurrected
    ("failed", 1),
    ("abandoned", 1),
    ("pending", 2),     # another parent's child → must NOT be stolen
    ("pursuing", 1),    # our child, but in-flight → must NOT be reset to re-claimable (double-pursuit)
    ("active", 1),      # our child, already advanced → must NOT be re-processed
])
async def test_decompose_skips_terminal_or_foreign_dedup_hit(monkeypatch, child_status, child_parent):
    # create_goal returns an EXISTING goal (dedup): terminal, or a child of parent #2.
    cap = _patch_decompose(monkeypatch, created_id=55,
                           procs=[SimpleNamespace(id=3)])
    pool = _DecomposePool(child_status=child_status, child_parent=child_parent)
    result = await goals_mod.decompose_goal(pool, _graph(), 1)
    assert result.sub_goals_created == 0                 # not counted as a new stepping stone
    # No status mutation ran on the deduped goal (no resurrect to 'active'/'pursuing', no
    # 'decomposed' stamp on the parent since nothing was created).
    assert not any("SET status" in e[0] for e in pool.execs)


# ── T031: a procedure-matched child is left ACTIONABLE ('active'), not 'pursuing' ─────

@pytest.mark.asyncio
async def test_procedure_matched_child_is_active_not_pursuing(monkeypatch):
    cap = _patch_decompose(monkeypatch, created_id=42,
                           procs=[SimpleNamespace(id=9)])
    pool = _DecomposePool(child_status="pending", child_parent=1)   # fresh, ours, non-terminal
    result = await goals_mod.decompose_goal(pool, _graph(), 1)
    assert result.sub_goals_created == 1
    assert result.procedures_matched == 1
    child_updates = [e for e in pool.execs if "procedure_ids" in e[0]]
    assert len(child_updates) == 1
    sql = child_updates[0][0]
    assert "status = 'active'" in sql          # actionable
    assert "'pursuing'" not in sql             # never the actuator's in-flight claim


# ── T071: parent resolves when all children terminal (not only all-achieved) ─────────

class _ProgressPool:
    def __init__(self, child_statuses, parent_status="decomposed"):
        self._children = [{"status": s} for s in child_statuses]
        self._parent_status = parent_status

    async def fetch(self, sql, *a):
        if "SELECT status FROM symbol_goals WHERE parent_id" in sql:
            return self._children
        return []

    async def fetchval(self, sql, *a):
        if "SELECT status FROM symbol_goals WHERE id" in sql:   # T071 parent-open guard
            return self._parent_status
        return None

    async def fetchrow(self, sql, *a):
        # T128 protection guard reads frame/source_type/is_quest_root before a rollup resolution.
        if "is_quest_root" in sql:
            return {"is_quest_root": False, "frame": None, "source_type": "drive_intent"}
        return None

    async def execute(self, sql, *a):
        pass


@pytest.mark.asyncio
@pytest.mark.parametrize("statuses,expected,guard", [
    # all achieved → 'achieved', guarded to recover-or-complete (anything but already-achieved).
    (["achieved", "achieved"], "achieved", goals_mod.NON_ACHIEVED_STATUSES),
    # all terminal, ≥1 failed → 'failed'; abandoned-only → 'abandoned'. Guarded to OPEN parents only.
    (["achieved", "failed"], "failed", goals_mod.ACTIVE_STATUSES),
    (["achieved", "abandoned"], "abandoned", goals_mod.ACTIVE_STATUSES),
    (["failed", "abandoned"], "failed", goals_mod.ACTIVE_STATUSES),
])
async def test_parent_resolves_with_correct_status_and_atomic_guard(monkeypatch, statuses, expected, guard):
    seen = {}

    async def fake_resolve(pool, goal_id, status, **kw):
        seen["status"] = status
        seen["require_status"] = kw.get("require_status")

    monkeypatch.setattr(goals_mod, "resolve_goal", fake_resolve)
    await goals_mod.update_goal_progress(_ProgressPool(statuses), 1)
    assert seen.get("status") == expected
    # The open-status guard lives IN resolve_goal's UPDATE (atomic, no TOCTOU) — assert the right
    # guard is delegated: recovery set for achieved, open-only set for the failure branch.
    assert seen.get("require_status") == guard


@pytest.mark.asyncio
async def test_parent_not_resolved_while_a_child_is_open(monkeypatch):
    seen = {}

    async def fake_resolve(pool, goal_id, status, **kw):
        seen["status"] = status

    monkeypatch.setattr(goals_mod, "resolve_goal", fake_resolve)
    # one child still pursuing → NOT all terminal → parent must stay open
    await goals_mod.update_goal_progress(_ProgressPool(["achieved", "pursuing"]), 1)
    assert "status" not in seen


@pytest.mark.asyncio
async def test_resolve_goal_require_status_short_circuits(monkeypatch):
    """T071 (codex): with require_status set, a non-matching current status (the UPDATE returns no
    row — an already-resolved/concurrently-completed parent) must emit/reward/propagate NOTHING."""
    calls = {"update": 0, "parent_lookup": 0}

    class _P:
        async def fetchrow(self, sql, *a):
            if sql.strip().startswith("UPDATE symbol_goals"):
                calls["update"] += 1
                return None                      # guard didn't match → no row resolved
            if "parent_id" in sql:               # the upward-propagation lookup
                calls["parent_lookup"] += 1
                return {"parent_id": 9, "parent_owner": None}
            return None

        async def execute(self, sql, *a):
            pass

    # require_status set + UPDATE matched nothing → must return before the parent-propagation lookup.
    await goals_mod.resolve_goal(_P(), 1, "failed", require_status=goals_mod.ACTIVE_STATUSES)
    assert calls["update"] == 1
    assert calls["parent_lookup"] == 0


@pytest.mark.asyncio
async def test_resolve_goal_terminal_is_idempotent(monkeypatch):
    """T070: re-resolving an ALREADY-TERMINAL goal must reward/propagate NOTHING — even UNSCOPED (no
    owner_agent, no require_status), the path that previously fired on WHERE id=$1 regardless of
    status and double-rewarded the goal's procedures (parent propagation could also revisit a terminal
    ancestor). The UPDATE's `status NOT IN (terminal)` guard returns no row → short-circuit."""
    calls = {"update": 0, "reward": 0, "parent_lookup": 0}

    class _P:
        async def fetchrow(self, sql, *a):
            if sql.strip().startswith("UPDATE symbol_goals"):
                calls["update"] += 1
                assert "status NOT IN ('achieved', 'failed', 'abandoned')" in sql
                return None                      # already terminal → guard matched nothing
            if "parent_id" in sql:
                calls["parent_lookup"] += 1
                return {"parent_id": 9, "parent_owner": None}
            return None

        async def execute(self, sql, *a):
            pass

    async def _count_reward(*a, **k):
        calls["reward"] += 1
    monkeypatch.setattr(goals_mod, "_reward_goal_procedures", _count_reward)

    # UNSCOPED terminal re-resolve — the exact double-reward path T070 fixes.
    await goals_mod.resolve_goal(_P(), 1, "achieved")
    assert calls["update"] == 1
    assert calls["reward"] == 0          # no double-reward
    assert calls["parent_lookup"] == 0   # no re-propagation


@pytest.mark.asyncio
async def test_resolve_goal_recovery_with_require_status_bypasses_terminal_guard(monkeypatch):
    """T070 (codex): the terminal guard is GATED on require_status being NULL, so a caller that
    EXPLICITLY governs source status keeps control — update_goal_progress recovers a 'failed' parent
    to 'achieved' with require_status=NON_ACHIEVED_STATUSES (which includes 'failed'/'abandoned'). That
    genuine recovery transition must still fire (+ reward)."""
    calls = {"update": 0, "reward": 0}

    class _P:
        async def fetchrow(self, sql, *a):
            if sql.strip().startswith("UPDATE symbol_goals"):
                calls["update"] += 1
                assert "$6::text[] IS NOT NULL OR status NOT IN" in sql  # guard is require_status-gated
                return {"id": 1, "source_ref": None}       # recovery matched (failed ∈ NON_ACHIEVED)
            if "parent_id" in sql:
                return {"parent_id": None, "parent_owner": None}
            return None

        async def execute(self, sql, *a):
            pass

    async def _count(*a, **k):
        calls["reward"] += 1
    monkeypatch.setattr(goals_mod, "_reward_goal_procedures", _count)
    monkeypatch.setattr(sym_config.settings, "utility_plasticity_enabled", True)
    await goals_mod.resolve_goal(_P(), 1, "achieved", require_status=goals_mod.NON_ACHIEVED_STATUSES)
    assert calls["update"] == 1
    assert calls["reward"] == 1          # recovery is a genuine transition → DID reward


@pytest.mark.asyncio
async def test_resolve_goal_notify_only_on_already_terminal_with_require_status(monkeypatch):
    """T070 (codex): remedy._abandon/_give_up_boundary terminalize with their OWN atomic UPDATE, then
    call resolve_goal purely for viz + parent propagation. Passing require_status=(the set status,)
    bypasses the unconditional terminal guard so those side-effects still fire (credit_procedures=False
    → no reward)."""
    calls = {"update": 0, "parent_lookup": 0}

    class _P:
        async def fetchrow(self, sql, *a):
            if sql.strip().startswith("UPDATE symbol_goals"):
                calls["update"] += 1
                return {"id": 1, "source_ref": None}       # already 'abandoned' + require matched
            if "parent_id" in sql:
                calls["parent_lookup"] += 1
                return {"parent_id": None, "parent_owner": None}   # no parent → stop after lookup
            return None

        async def execute(self, sql, *a):
            pass

    await goals_mod.resolve_goal(_P(), 1, "abandoned", credit_procedures=False,
                                 require_status=("abandoned",))
    assert calls["update"] == 1
    # Reached the parent-propagation step (didn't short-circuit) → the notify side-effects are preserved.
    assert calls["parent_lookup"] == 1


# ── T036: the stashed lesson reaches the planner ─────────────────────────────────────

@pytest.mark.asyncio
async def test_replan_feeds_stashed_lesson_to_planner(monkeypatch):
    from nmem_sym import planning as planning_mod

    captured = {}

    async def fake_plan_llm(backends, model, objective, descriptors, *, max_steps, lesson=None):
        captured["lesson"] = lesson
        return None      # returning no steps is fine; we only assert the lesson was passed

    async def fake_live_descriptors(pool, owner):
        return [{"name": "shell", "action_schema": {}}]

    monkeypatch.setattr(planning_mod, "plan_goal_llm", fake_plan_llm)
    monkeypatch.setattr(planning_mod, "live_descriptors", fake_live_descriptors)
    monkeypatch.setattr(sym_config.settings, "goal_registry_enabled", True)
    monkeypatch.setattr(sym_config.settings, "goal_planner_llm_enabled", True)

    class _P:
        async def fetchval(self, sql, *a):
            if "source_ref->'postmortem'" in sql:
                return {"preventative_rule": "don't retry the same auth",
                        "recovery_action": "use the service token"}
            return None

    graph = SimpleNamespace(vllm_backends=["http://x"], vllm_model="m")
    ok, _ = await planning_mod.try_plan_goal(_P(), graph, 1, "ship it", "", source_type="drive")
    assert ok is False
    assert captured["lesson"] == {"preventative_rule": "don't retry the same auth",
                                  "recovery_action": "use the service token"}
