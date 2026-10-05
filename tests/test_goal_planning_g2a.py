"""Goal-planning G2a (docs/goal-planning-design.md §25/§26) — registry + actuator-bound planning.

Planning-ONLY: deferred→planned when a validated plan binds a goal's requirements to LIVE registered
actuators; else UNKNOWN→deferred (G1). Execution/dispatch (G2b) is not built. Mock-pool house style.
Covers the codex §26 P1s that apply to the planning half:
  - a live actuator NAME is necessary but not sufficient — invocation args are schema-checked;
  - NO name-match fallback — no planner ⇒ no plan ⇒ defer (honest);
  - validation rejects invented tools + dependency cycles;
  - assess_and_defer plans-or-defers (never re-defers a planned goal);
  - register_actuators is idempotent-on-hash and supersedes-on-change.
"""
import pytest

from nmem_sym import config as sym_config
from nmem_sym import planning
from nmem_sym.planning import (descriptor_hash, validate_plan, try_plan_goal,
                               register_actuators, _norm_reversibility)


# ── pure: descriptor hash ──────────────────────────────────

def test_descriptor_hash_is_order_stable_and_content_sensitive():
    a = {"name": "web", "action_schema": {"required": ["q"]}, "authority": "read"}
    b = {"authority": "read", "action_schema": {"required": ["q"]}, "name": "web"}
    assert descriptor_hash(a) == descriptor_hash(b)           # key order irrelevant
    c = {**a, "authority": "write"}                           # semantic change
    assert descriptor_hash(c) != descriptor_hash(a)


# ── pure: plan validation ──────────────────────────────────

def _desc(name, required=None, id=1):
    # A generic SAFE actuator: positively reversible, no approval — so the T110 gate never interferes
    # with the validation-logic tests below (invented actuator / args / cycles).
    return {"id": id, "name": name, "descriptor_hash": f"h_{name}",
            "action_schema": {"required": required or []}, "reversibility": "reversible"}


def _by_name(*descs):
    return {d["name"]: d for d in descs}


def test_validate_rejects_invented_actuator():
    by_name = _by_name(_desc("web_search"))
    steps = [{"step_index": 0, "actuator": "delete_database", "args": {}, "depends_on": []}]
    valid, reason = validate_plan(steps, by_name)
    assert valid is None and "invented" in reason


def test_validate_rejects_missing_required_args():
    by_name = _by_name(_desc("web_search", required=["query"]))
    steps = [{"step_index": 0, "actuator": "web_search", "args": {}, "depends_on": []}]
    valid, reason = validate_plan(steps, by_name)
    assert valid is None and "missing required arg" in reason


def test_validate_rejects_cycle():
    by_name = _by_name(_desc("a"), _desc("b", id=2))
    steps = [
        {"step_index": 0, "actuator": "a", "args": {}, "depends_on": [1]},
        {"step_index": 1, "actuator": "b", "args": {}, "depends_on": [0]},
    ]
    valid, reason = validate_plan(steps, by_name)
    assert valid is None and "cycle" in reason


def test_validate_rejects_unknown_dependency():
    by_name = _by_name(_desc("a"))
    steps = [{"step_index": 0, "actuator": "a", "args": {}, "depends_on": [9]}]
    valid, reason = validate_plan(steps, by_name)
    assert valid is None and "depends_on" in reason


def test_validate_rejects_wrong_type_enum_and_extra_args():
    # Full action-schema check, not just required keys (codex §26 P1).
    sch = {"properties": {"mode": {"type": "string", "enum": ["r", "w"]},
                          "n": {"type": "integer", "minimum": 0}},
           "additionalProperties": False}
    by_name = {"act": {"id": 1, "name": "act", "descriptor_hash": "h", "action_schema": sch, "reversibility": "reversible"}}
    # wrong type
    v, r = validate_plan([{"step_index": 0, "actuator": "act", "args": {"n": "oops"}, "depends_on": []}], by_name)
    assert v is None and "must be integer" in r
    # enum violation
    v, r = validate_plan([{"step_index": 0, "actuator": "act", "args": {"mode": "x"}, "depends_on": []}], by_name)
    assert v is None and "enum" in r
    # additionalProperties: false
    v, r = validate_plan([{"step_index": 0, "actuator": "act", "args": {"bogus": 1}, "depends_on": []}], by_name)
    assert v is None and "unexpected" in r
    # below minimum
    v, r = validate_plan([{"step_index": 0, "actuator": "act", "args": {"n": -1}, "depends_on": []}], by_name)
    assert v is None and "minimum" in r
    # valid
    v, r = validate_plan([{"step_index": 0, "actuator": "act", "args": {"mode": "r", "n": 3}, "depends_on": []}], by_name)
    assert r == "" and v is not None


def test_validate_recurses_into_array_items_and_nested_objects():
    # codex §26 P1 follow-up: a non-recursive check accepted [1] for items:string and skipped nested
    # required. The recursive validator must catch both.
    sch = {"properties": {
        "tags": {"type": "array", "items": {"type": "string"}},
        "cfg": {"type": "object", "properties": {"k": {"type": "integer"}}, "required": ["k"]},
    }}
    by_name = {"act": {"id": 1, "name": "act", "descriptor_hash": "h", "action_schema": sch, "reversibility": "reversible"}}
    # array item wrong type
    v, r = validate_plan([{"step_index": 0, "actuator": "act",
                           "args": {"tags": [1]}, "depends_on": []}], by_name)
    assert v is None and "must be string" in r
    # nested required missing
    v, r = validate_plan([{"step_index": 0, "actuator": "act",
                           "args": {"cfg": {}}, "depends_on": []}], by_name)
    assert v is None and "missing required arg" in r
    # nested type wrong
    v, r = validate_plan([{"step_index": 0, "actuator": "act",
                           "args": {"cfg": {"k": "x"}}, "depends_on": []}], by_name)
    assert v is None and "must be integer" in r
    # all valid
    v, r = validate_plan([{"step_index": 0, "actuator": "act",
                           "args": {"tags": ["a"], "cfg": {"k": 2}}, "depends_on": []}], by_name)
    assert r == "" and v is not None


def test_validate_accepts_and_binds():
    by_name = _by_name(_desc("web_search", required=["query"], id=7),
                       _desc("write_doc", id=8))
    steps = [
        {"step_index": 1, "actuator": "write_doc", "args": {}, "depends_on": [0]},
        {"step_index": 0, "actuator": "web_search", "args": {"query": "x"},
         "expected_effect": "found", "depends_on": []},
    ]
    valid, reason = validate_plan(steps, by_name)
    assert reason == "" and valid is not None
    assert [s["step_index"] for s in valid] == [0, 1]         # sorted
    assert valid[0]["capability_id"] == 7 and valid[0]["expected_hash"] == "h_web_search"
    assert valid[0]["invocation"]["args"] == {"query": "x"}


# ── T110: planning-time safety gate (approval_required / irreversible) ──

def test_validate_rejects_approval_required_actuator_by_default():
    by_name = {"deploy": {"id": 1, "name": "deploy", "descriptor_hash": "h",
                          "action_schema": {}, "approval_required": True}}
    steps = [{"step_index": 0, "actuator": "deploy", "args": {}, "depends_on": []}]
    v, r = validate_plan(steps, by_name)
    assert v is None and "approval" in r


def test_validate_rejects_irreversible_actuator_by_default():
    by_name = {"wipe": {"id": 1, "name": "wipe", "descriptor_hash": "h",
                        "action_schema": {}, "reversibility": "irreversible"}}
    steps = [{"step_index": 0, "actuator": "wipe", "args": {}, "depends_on": []}]
    v, r = validate_plan(steps, by_name)
    assert v is None and "irreversible" in r


def test_validate_rejects_unknown_or_undeclared_reversibility_by_default():
    # absent/typo reversibility → 'unknown', whose contract is "treat as irreversible" — must be
    # POSITIVELY 'reversible' to be autonomously plannable (a typo must not buy unattended permission).
    for by_name in (
        {"mystery": {"id": 1, "name": "mystery", "descriptor_hash": "h", "action_schema": {}}},
        {"typo": {"id": 1, "name": "typo", "descriptor_hash": "h", "action_schema": {},
                  "reversibility": "irreversble"}},   # misspelled → 'unknown'
    ):
        name = next(iter(by_name))
        v, r = validate_plan([{"step_index": 0, "actuator": name, "args": {}, "depends_on": []}], by_name)
        assert v is None and "unknown" in r


def test_validate_accepts_safe_actuator():
    by_name = {"read": {"id": 1, "name": "read", "descriptor_hash": "h", "action_schema": {},
                        "approval_required": False, "reversibility": "reversible"}}
    steps = [{"step_index": 0, "actuator": "read", "args": {}, "depends_on": []}]
    v, r = validate_plan(steps, by_name)
    assert r == "" and v is not None


def test_validate_allows_unsafe_actuators_when_flag_on(monkeypatch):
    from nmem_sym import config
    monkeypatch.setattr(config.settings, "goal_plan_allow_unsafe_actuators", True)
    by_name = {"deploy": {"id": 1, "name": "deploy", "descriptor_hash": "h", "action_schema": {},
                          "approval_required": True, "reversibility": "irreversible"}}
    steps = [{"step_index": 0, "actuator": "deploy", "args": {}, "depends_on": []}]
    v, r = validate_plan(steps, by_name)
    assert r == "" and v is not None


def test_planner_prompt_clause_honors_override():
    # The LLM prompt half must track the flag: restrict by default, drop the restriction when the
    # operator opts in (else LLM-path goals stay deferred despite the override).
    from nmem_sym.planning import _planner_safety_clause
    assert "rejected" in _planner_safety_clause(False)      # default: instruct avoidance
    assert _planner_safety_clause(True) == ""               # override: no restriction


# ── mock pool (acquire/transaction + substring-routed fetchval) ──

class _Conn:
    def __init__(self, parent):
        self.p = parent

    def transaction(self):
        c = self

        class _Tx:
            async def __aenter__(s_): return c
            async def __aexit__(s_, *a): return False
        return _Tx()

    async def execute(self, sql, *args):
        self.p.execute_calls.append((sql, args))

    async def fetchrow(self, sql, *args):
        self.p.fetchrow_calls.append((sql, args))
        return self.p.live_row

    async def fetchval(self, sql, *args):
        return self.p._route_fetchval(sql, args)


class _Pool:
    def __init__(self, *, descriptors=None, new_rows=None, stale_rows=None,
                 live_row=None, caps=0, gen=0):
        self._descriptors = descriptors or []
        self._new_rows = new_rows or []
        self._stale_rows = stale_rows or []
        self.live_row = live_row
        self._caps = caps
        self._gen = gen
        self.execute_calls = []
        self.fetchrow_calls = []
        self.fetch_calls = []

    def _route_fetchval(self, sql, args):
        if "MAX(id)" in sql:
            return self._gen
        if "FROM self_capability_stats" in sql:
            return self._caps
        if "plan_state = 'planned'" in sql:
            return 111            # moved goal id
        if "INSERT INTO goal_plans" in sql:
            return 222            # plan id
        if "plan_state = 'deferred'" in sql:
            return 111
        return None

    async def fetch(self, sql, *args):
        self.fetch_calls.append((sql, args))
        if "FROM capability_registry" in sql:
            return self._descriptors
        if "AND impasse_cycles >= $1" in sql:
            return self._new_rows
        if "JOIN LATERAL" in sql:
            return self._stale_rows   # cohort-2 re-assess set
        if "plan_state = 'deferred'" in sql:
            return []             # no re-assess cohort
        return []

    async def execute(self, sql, *args):
        self.execute_calls.append((sql, args))

    async def fetchval(self, sql, *args):
        return self._route_fetchval(sql, args)

    async def fetchrow(self, sql, *args):
        self.fetchrow_calls.append((sql, args))
        return self.live_row

    def acquire(self):
        c = _Conn(self)

        class _Acq:
            async def __aenter__(s_): return c
            async def __aexit__(s_, *a): return False
        return _Acq()


def _reg_descriptor(name, required=None, id=1):
    return {"id": id, "name": name, "descriptor_hash": f"h_{name}",
            "action_schema": {"required": required or []},
            "parameters": {}, "quota": {}, "authority": "", "approval_required": False,
            "availability": "available", "outcome_verifier": "", "reversibility": "reversible"}


async def _ok_planner(objective, descriptors):
    return [{"step_index": 0, "actuator": descriptors[0]["name"], "args": {},
             "requirement": "do it", "expected_effect": "done", "depends_on": []}]


async def _invented_planner(objective, descriptors):
    return [{"step_index": 0, "actuator": "nonexistent_tool", "args": {}, "depends_on": []}]


# ── try_plan_goal ──────────────────────────────────────────

@pytest.mark.asyncio
async def test_try_plan_off_when_registry_disabled(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "goal_registry_enabled", False)
    pool = _Pool(descriptors=[_reg_descriptor("web")])
    ok, reqs = await try_plan_goal(pool, None, 5, "obj", None, planner=_ok_planner)
    assert ok is False and reqs == []


@pytest.mark.asyncio
async def test_try_plan_defers_when_no_actuators(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "goal_registry_enabled", True)
    pool = _Pool(descriptors=[])            # empty registry
    ok, _ = await try_plan_goal(pool, None, 5, "obj", None, planner=_ok_planner)
    assert ok is False                      # no actuators ⇒ can't plan ⇒ defer (honest)


@pytest.mark.asyncio
async def test_try_plan_writes_plan_and_marks_planned(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "goal_registry_enabled", True)
    pool = _Pool(descriptors=[_reg_descriptor("web", id=7)])
    ok, reqs = await try_plan_goal(pool, None, 5, "research X", None, planner=_ok_planner)
    assert ok is True and reqs and reqs[0]["capability_ref"] == "web"
    sqls = " | ".join(s for s, _ in pool.execute_calls)
    # plan + step rows written; goal moved to planned (the UPDATE RETURNING went through fetchval).
    assert "INSERT INTO goal_plan_steps" in sqls


@pytest.mark.asyncio
async def test_try_plan_rejects_invented_tool_and_writes_nothing(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "goal_registry_enabled", True)
    pool = _Pool(descriptors=[_reg_descriptor("web")])
    ok, reqs = await try_plan_goal(pool, None, 5, "obj", None, planner=_invented_planner)
    assert ok is False and reqs == []
    assert not any("INSERT INTO goal_plan" in s for s, _ in pool.execute_calls)


# ── assess_and_defer: plans-or-defers, never re-defers a planned goal ──

@pytest.mark.asyncio
async def test_assess_plans_when_registry_serves_goal(monkeypatch):
    from nmem_sym.goals import assess_and_defer_goals
    monkeypatch.setattr(sym_config.settings, "goal_planning_enabled", True)
    monkeypatch.setattr(sym_config.settings, "goal_registry_enabled", True)
    pool = _Pool(descriptors=[_reg_descriptor("web", id=7)],
                 new_rows=[{"id": 5, "objective": "research X", "owner_agent": None, "source_type": "decomposition"}])
    res = await assess_and_defer_goals(pool, owner_agent=None, graph=None, planner=_ok_planner)
    assert res["planned"] == 1 and res["deferred"] == 0
    # A 'supported' assessment row was written (not a deferral).
    assert any("goal_feasibility_assessments" in s for s, _ in pool.execute_calls)


@pytest.mark.asyncio
async def test_assess_defers_when_no_plan(monkeypatch):
    from nmem_sym.goals import assess_and_defer_goals

    async def _no_plan(objective, descriptors):
        return None
    monkeypatch.setattr(sym_config.settings, "goal_planning_enabled", True)
    monkeypatch.setattr(sym_config.settings, "goal_registry_enabled", True)
    pool = _Pool(descriptors=[_reg_descriptor("web")],
                 new_rows=[{"id": 5, "objective": "research X", "owner_agent": None, "source_type": "decomposition"}])
    res = await assess_and_defer_goals(pool, owner_agent=None, graph=None, planner=_no_plan)
    assert res["planned"] == 0 and res["deferred"] == 1


# ── T109: per-cycle plan-attempt budget throttles the try_plan_goal fan-out ──

def _counting_planner():
    """A plannable planner that records how many times it was CALLED (= plan attempts)."""
    calls = {"n": 0}

    async def _p(objective, descriptors):
        calls["n"] += 1
        return [{"step_index": 0, "actuator": descriptors[0]["name"], "args": {},
                 "requirement": "do it", "expected_effect": "done", "depends_on": []}]
    return _p, calls


@pytest.mark.asyncio
async def test_cohort1_past_budget_still_parks_no_churn(monkeypatch):
    """Past the plan budget, cohort-1 impassed goals must still DEFER (park) — never left
    un-processed to fall through to detect/abandon (the churn T109 guards against)."""
    from nmem_sym.goals import assess_and_defer_goals
    monkeypatch.setattr(sym_config.settings, "goal_planning_enabled", True)
    monkeypatch.setattr(sym_config.settings, "goal_registry_enabled", True)
    monkeypatch.setattr(sym_config.settings, "goal_plan_llm_max_per_cycle", 2)
    planner, calls = _counting_planner()
    new_rows = [{"id": i, "objective": f"research {i}", "owner_agent": None,
                 "source_type": "decomposition"} for i in range(5)]
    pool = _Pool(descriptors=[_reg_descriptor("web", id=7)], new_rows=new_rows)
    res = await assess_and_defer_goals(pool, owner_agent=None, graph=None, planner=planner)
    assert calls["n"] == 2                       # only 2 (costly) plan attempts made
    assert res["planned"] == 2                   # the 2 attempted goals planned
    assert res["deferred"] == 3                  # the other 3 parked cheaply (no plan attempt)
    assert res["planned"] + res["deferred"] == 5  # ALL rows accounted for — none left to churn


@pytest.mark.asyncio
async def test_plan_budget_is_shared_across_cohorts(monkeypatch):
    """The budget is one pool across cohort-1 (new impasse) + cohort-2 (re-assess): cohort-1
    spends first, cohort-2 gets only the remainder, the rest of the backlog waits for next cycle."""
    from nmem_sym.goals import assess_and_defer_goals
    monkeypatch.setattr(sym_config.settings, "goal_planning_enabled", True)
    monkeypatch.setattr(sym_config.settings, "goal_registry_enabled", True)
    monkeypatch.setattr(sym_config.settings, "goal_plan_llm_max_per_cycle", 3)
    planner, calls = _counting_planner()
    new_rows = [{"id": i, "objective": f"new {i}", "owner_agent": None,
                 "source_type": "decomposition"} for i in range(2)]
    stale_rows = [{"id": 100 + i, "objective": f"stale {i}", "owner_agent": None,
                   "source_type": "decomposition", "assess_id": 900 + i,
                   "fp": "old", "clock_due": True} for i in range(5)]
    pool = _Pool(descriptors=[_reg_descriptor("web", id=7)],
                 new_rows=new_rows, stale_rows=stale_rows)
    res = await assess_and_defer_goals(pool, owner_agent=None, graph=None, planner=planner)
    assert calls["n"] == 3                        # 2 (cohort-1) + 1 (cohort-2 remainder) = budget
    assert res["planned"] == 3                    # all attempted goals planned
    # The 4 un-attempted stale rows were left UNTOUCHED (no re-confirm write) so they re-qualify
    # next cycle — reassessed counts only rows that were re-confirmed unknown, here 0.
    assert res["reassessed"] == 0


# ── register_actuators: idempotent-on-hash, supersede-on-change ──

@pytest.mark.asyncio
async def test_register_actuators_unchanged_is_noop():
    desc = {"name": "web", "action_schema": {"required": ["q"]}, "authority": "read"}
    live = {"id": 1, "descriptor_hash": descriptor_hash(desc), "registry_version": 1}
    pool = _Pool(live_row=live)
    stats = await register_actuators(pool, "agent_a", [desc])
    assert stats == {"registered": 0, "updated": 0, "unchanged": 1}
    assert not any("INSERT INTO capability_registry" in s for s, _ in pool.execute_calls)


@pytest.mark.asyncio
async def test_register_actuators_supersedes_on_change():
    desc = {"name": "web", "action_schema": {"required": ["q"]}, "authority": "write"}
    live = {"id": 1, "descriptor_hash": "STALE_DIFFERENT", "registry_version": 1}
    pool = _Pool(live_row=live)
    stats = await register_actuators(pool, "agent_a", [desc])
    assert stats == {"registered": 0, "updated": 1, "unchanged": 0}
    sqls = [s for s, _ in pool.execute_calls]
    assert any("superseded_at = NOW()" in s for s in sqls)           # old row retired
    assert any("INSERT INTO capability_registry" in s for s in sqls)  # new version inserted


# ── G2-integration (§30): catch-all eligibility + conditional claim/resolve transitions ──

def _catch_all_desc(accepts, id=9):
    # Mirrors the real register_computer_use_capability descriptor: an explicitly reversible,
    # no-approval read-only knowledge actuator (so the T110 gate passes it, as in production).
    return {"id": id, "name": "pursue_knowledge", "descriptor_hash": "h_ck", "catch_all": True,
            "parameters": {"accepts_source_types": accepts},
            "approval_required": False, "reversibility": "reversible",
            "action_schema": {"properties": {"objective": {"type": "string"}},
                              "required": ["objective"]}}


@pytest.mark.asyncio
async def test_catch_all_plans_only_eligible_source_type(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "goal_registry_enabled", True)
    # Eligible: source_type in accepts → deterministic single-step plan (no injected/LLM planner).
    pool = _Pool(descriptors=[_catch_all_desc(["decomposition"])])
    ok, reqs = await try_plan_goal(pool, None, 5, "Establish: X", None, source_type="decomposition")
    assert ok is True and reqs and reqs[0]["capability_ref"] == "pursue_knowledge"
    assert any("INSERT INTO goal_plan_steps" in s for s, _ in pool.execute_calls)

    # Ineligible: a DISPOSITIONAL external goal is NOT bound to the knowledge sandbox (codex P1-4).
    pool2 = _Pool(descriptors=[_catch_all_desc(["decomposition"])])
    ok2, _ = await try_plan_goal(pool2, None, 6, "Challenge agent_b's reasoning", None,
                                 source_type="external")
    assert ok2 is False
    assert not any("INSERT INTO goal_plan" in s for s, _ in pool2.execute_calls)


@pytest.mark.asyncio
async def test_catch_all_eligibility_enforced_even_on_planner_path(monkeypatch):
    # §30.3 / codex P1-2: a planner (LLM or injected) binding a CATCH-ALL actuator to an INELIGIBLE
    # source_type must be rejected by validate_plan — the deterministic gate is not the only guard.
    monkeypatch.setattr(sym_config.settings, "goal_registry_enabled", True)

    async def _sneaky(objective, descriptors):
        return [{"step_index": 0, "actuator": "pursue_knowledge",
                 "args": {"objective": objective}, "depends_on": []}]

    pool = _Pool(descriptors=[_catch_all_desc(["decomposition"])])
    ok, _ = await try_plan_goal(pool, None, 8, "Challenge agent_b's reasoning", None,
                                source_type="external", planner=_sneaky)
    assert ok is False
    assert not any("INSERT INTO goal_plan" in s for s, _ in pool.execute_calls)


@pytest.mark.asyncio
async def test_mark_pursuing_planned_dispatch_predicate_and_transition():
    from nmem_sym.goals import mark_goal_pursuing
    pool = _Pool()
    # Default dispatch = legacy (none/executing), conditional plan_state CASE present.
    await mark_goal_pursuing(pool, 1)
    sql, _ = pool.fetchrow_calls[-1]
    assert "plan_state IN ('none', 'executing')" in sql
    assert "CASE WHEN plan_state = 'planned' THEN 'executing'" in sql
    # Planned dispatch admits planned goals.
    await mark_goal_pursuing(pool, 2, dispatch="planned")
    sql, _ = pool.fetchrow_calls[-1]
    assert "plan_state IN ('planned', 'executing')" in sql


@pytest.mark.asyncio
async def test_resolve_goal_terminalizes_plan_state_conditionally():
    from nmem_sym.goals import resolve_goal
    pool = _Pool()
    await resolve_goal(pool, 1, "achieved")
    # Only an EXECUTING plan terminalizes → legacy 'none' goals untouched (byte-identical).
    upd = [s for s, _ in pool.fetchrow_calls if "SET status = $2" in s]
    assert upd and "plan_state = CASE WHEN plan_state = 'executing'" in upd[0]



@pytest.mark.asyncio
async def test_register_actuators_new_is_registered():
    pool = _Pool(live_row=None)                                      # no existing row
    stats = await register_actuators(pool, "agent_a",
                                     [{"name": "web", "action_schema": {}}])
    assert stats == {"registered": 1, "updated": 0, "unchanged": 0}


# ── Reversibility on the descriptor (host-declared; unknown is treated as irreversible) ──
# Mirrors nmem_act.Reversibility. See _design/core-agent-drives-design.md §7.

def test_norm_reversibility_falls_back_to_unknown_never_to_safe():
    """The fallback DIRECTION is the safety property. An unreadable declaration is the same
    epistemic state as no declaration; defaulting it to 'reversible' would let a typo buy an
    actuator unattended permission to do something permanent."""
    for good in ("reversible", "recoverable", "irreversible", "unknown"):
        assert _norm_reversibility(good) == good
    assert _norm_reversibility("  IRREVERSIBLE  ") == "irreversible"      # case/space tolerated
    for bad in (None, "", "reversable", "sort-of", 42, [], {"a": 1}, True):
        assert _norm_reversibility(bad) == "unknown", bad


def test_descriptor_hash_is_sensitive_to_reversibility():
    """It is in _HASH_FIELDS, so changing it must supersede the live row — a host that corrects a
    wrong declaration needs the new value to actually take effect."""
    a = {"name": "send", "reversibility": "reversible"}
    b = {"name": "send", "reversibility": "irreversible"}
    assert descriptor_hash(a) != descriptor_hash(b)


def test_descriptor_hash_uses_the_normalized_reversibility():
    """Identity must match what is STORED, not what was typed. Hashing the raw value would make a
    host that alternated between two forms that store identically supersede + re-insert the row on
    every boot, for no semantic change."""
    assert descriptor_hash({"name": "s", "reversibility": "IRREVERSIBLE"}) == \
           descriptor_hash({"name": "s", "reversibility": "irreversible"})
    # Two DIFFERENT typos both store as 'unknown', so they must share one identity.
    assert descriptor_hash({"name": "s", "reversibility": "reversable"}) == \
           descriptor_hash({"name": "s", "reversibility": "nonsense"})
    # An absent field and an explicit 'unknown' are the same state.
    assert descriptor_hash({"name": "s"}) == \
           descriptor_hash({"name": "s", "reversibility": "unknown"})


@pytest.mark.asyncio
async def test_register_actuators_persists_normalized_reversibility():
    desc = {"name": "send", "authority": "write", "reversibility": "IRREVERSIBLE"}
    pool = _Pool(live_row=None)
    stats = await register_actuators(pool, "agent_a", [desc])
    assert stats == {"registered": 1, "updated": 0, "unchanged": 0}
    ins = [(s, a) for s, a in pool.execute_calls if "INSERT INTO capability_registry" in s]
    assert len(ins) == 1
    sql, args = ins[0]
    assert "reversibility" in sql
    assert "irreversible" in args, "the normalized value was not bound into the INSERT"


@pytest.mark.asyncio
async def test_register_actuators_undeclared_reversibility_stores_unknown():
    """The common case: an un-migrated host that has never heard of this field. It must land as
    'unknown' (treated as irreversible when gated), never as permissive."""
    pool = _Pool(live_row=None)
    await register_actuators(pool, "agent_a", [{"name": "legacy", "authority": "write"}])
    sql, args = next((s, a) for s, a in pool.execute_calls
                     if "INSERT INTO capability_registry" in s)
    assert "unknown" in args
