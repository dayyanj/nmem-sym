"""Goal-planning G1 (docs/goal-planning-design.md §23) — pure/unit-testable pieces.

Covers the honest-G1 substrate that ships before the capability registry (G2):
  - §23.1 eligibility predicates are wired into EVERY consumer (no status×plan_state escape hatch);
  - §23.2/§23.4 assess-before-abandon defers UNKNOWN goals (all of them, unbounded) instead of
    aging→abandoning them, writing an immutable feasibility row (verdict='unknown', never a
    self_limitation);
  - §23.3 dominance is anchored on ABSOLUTE verified-advancement events — ungameable by abandon/defer
    (the whole point), and the legacy formula is untouched when the flag is off;
  - §23.10 the impasse tick is impasse-aging-gated at BOTH sites;
  - flag-off is byte-identical (every goal stays plan_state='none', which every predicate includes).

Mock-pool house style (see test_actionable_goals) — no DB.
"""
import math

import pytest

from nmem_sym import config as sym_config
import nmem_sym.goals as goals_mod
from nmem_sym.goals import (
    PLAN_ABANDON_OK,
    PLAN_DISPATCHABLE,
    PLAN_IMPASSE_AGING,
    PLAN_IMPASSE_VISIBLE,
    abandon_stale_goals,
    assess_and_defer_goals,
    detect_impasses,
    get_actionable_goals,
    mark_goal_pursuing,
    run_goal_lifecycle,
)


# ── Mocks ──────────────────────────────────────────────────

class _Conn:
    """A connection that records execute/fetchval and offers a no-op transaction()."""
    def __init__(self, parent):
        self._parent = parent

    def transaction(self):
        conn = self

        class _Tx:
            async def __aenter__(self_):
                return conn

            async def __aexit__(self_, *a):
                return False
        return _Tx()

    async def execute(self, sql, *args):
        self._parent.execute_calls.append((sql, args))

    async def fetchval(self, sql, *args):
        self._parent.fetchval_calls.append((sql, args))
        # The UPDATE ... RETURNING id inside assess_and_defer returns a truthy id (moved).
        if "UPDATE symbol_goals SET plan_state = 'deferred'" in sql:
            return 999
        return self._parent._fetchval_ret


class _Pool:
    def __init__(self, fetch_map=None, fetchval_ret=0):
        # fetch_map: match by substring → rows list; falls back to []
        self._fetch_map = fetch_map or {}
        self._fetchval_ret = fetchval_ret
        self.fetch_calls = []
        self.execute_calls = []
        self.fetchval_calls = []
        self.fetchrow_calls = []

    async def fetch(self, sql, *args):
        self.fetch_calls.append((sql, args))
        for needle, rows in self._fetch_map.items():
            if needle in sql:
                return rows
        return []

    async def execute(self, sql, *args):
        self.execute_calls.append((sql, args))

    async def fetchval(self, sql, *args):
        self.fetchval_calls.append((sql, args))
        return self._fetchval_ret

    async def fetchrow(self, sql, *args):
        self.fetchrow_calls.append((sql, args))
        return None

    def acquire(self):
        pool = self
        conn = _Conn(self)

        class _Acq:
            async def __aenter__(self_):
                return conn

            async def __aexit__(self_, *a):
                return False
        return _Acq()


def _last(sql_calls, needle):
    for sql, args in reversed(sql_calls):
        if needle in sql:
            return sql, args
    return None, None


# ── §23.1 eligibility predicates wired into every consumer ──

@pytest.mark.asyncio
async def test_dispatchable_predicate_in_get_actionable_and_mark_pursuing():
    pool = _Pool()
    await get_actionable_goals(pool, limit=5)
    sql, _ = pool.fetch_calls[-1]
    assert PLAN_DISPATCHABLE in sql          # deferred/awaiting goals never offered to an actuator

    await mark_goal_pursuing(pool, 42)
    sql, _ = _last(pool.fetchrow_calls, "status = 'pursuing'")
    assert sql is not None and PLAN_DISPATCHABLE in sql


@pytest.mark.asyncio
async def test_impasse_visible_predicate_in_detect_impasses():
    pool = _Pool()
    await detect_impasses(pool)
    sql, _ = pool.fetch_calls[-1]
    assert PLAN_IMPASSE_VISIBLE in sql


@pytest.mark.asyncio
async def test_abandon_ok_predicate_in_abandon_stale():
    pool = _Pool()
    await abandon_stale_goals(pool)
    sql, _ = pool.fetch_calls[-1]
    assert PLAN_ABANDON_OK in sql
    # A deferred/awaiting goal must be excluded from abandonment.
    assert "'deferred'" in PLAN_ABANDON_OK and "NOT IN" in PLAN_ABANDON_OK


def test_predicates_all_include_none_so_flag_off_is_byte_identical():
    # 'none' (unmanaged / flag-off) is in every INCLUSIVE predicate and NOT excluded by the
    # abandon predicate → with the flag off (all goals 'none') behavior is unchanged.
    assert "'none'" in PLAN_DISPATCHABLE
    assert "'none'" in PLAN_IMPASSE_AGING
    assert "'none'" in PLAN_IMPASSE_VISIBLE
    assert "'none'" not in PLAN_ABANDON_OK  # exclusion list; 'none' absent = allowed


# ── §23.10 impasse tick gated at the external lifecycle site ──

@pytest.mark.asyncio
async def test_impasse_tick_is_aging_gated(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "goal_planning_enabled", False)
    pool = _Pool()
    # graph unused on this path (no pending rows) — pass a stub.
    await run_goal_lifecycle(pool, graph=object(), owner_agent="agent_a")
    sql, _ = _last(pool.execute_calls, "impasse_cycles = impasse_cycles + 1")
    assert sql is not None and PLAN_IMPASSE_AGING in sql


@pytest.mark.asyncio
async def test_flag_off_skips_assess_pass(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "goal_planning_enabled", False)
    pool = _Pool()
    res = await run_goal_lifecycle(pool, graph=object(), owner_agent="agent_a")
    assert res["deferred"] == 0 and res["reassessed"] == 0
    # No feasibility INSERT happened.
    assert not any("goal_feasibility_assessments" in s for s, _ in pool.execute_calls)


# ── §23.2/§23.4 assess-before-abandon defers UNKNOWN goals ──

@pytest.mark.asyncio
async def test_assess_defers_all_impassed_goals_unknown_unbounded(monkeypatch):
    # Three impassed, un-managed goals — G1 has no registry → all UNKNOWN → all deferred.
    # v1.0.0 defaults the registry/planner on; this test isolates the G1 no-registry path.
    monkeypatch.setattr(sym_config.settings, "goal_registry_enabled", False)
    monkeypatch.setattr(sym_config.settings, "goal_planner_llm_enabled", False)
    new_rows = [{"id": i, "objective": f"establish X{i}"} for i in (1, 2, 3)]
    pool = _Pool(fetch_map={
        "AND impasse_cycles >= $1": new_rows,   # the NEW-deferral SELECT
        "plan_state = 'deferred'": [],           # the RE-ASSESS SELECT (none yet)
    })
    res = await assess_and_defer_goals(pool, owner_agent="agent_a")

    assert res["deferred"] == 3
    # The NEW-deferral SELECT must be UNBOUNDED (no LIMIT 20) — else only the top 20 of agent_a's
    # 112 defer before abandon reaps the rest (§23.2).
    sel_sql, _ = _last(pool.fetch_calls, "AND impasse_cycles >= $1")
    assert "LIMIT" not in sel_sql

    # Each goal was parked AND an immutable assessment row written with verdict='unknown'.
    parked = [a for s, a in pool.execute_calls
              if "goal_feasibility_assessments" in s]
    assert len(parked) == 3
    for _sql, args in [(s, a) for s, a in pool.execute_calls
                       if "goal_feasibility_assessments" in s]:
        assert "unknown" in args        # verdict positional arg
    # Honesty invariant (§23.6): NEVER writes a self_limitation node from absence of evidence.
    assert not any("self_limitation" in s for s, _ in pool.execute_calls)


# ── §23.3 dominance anchored on absolute verified-advancement ──

def _io():
    from nmem_sym.interoception import Interoceptor
    return Interoceptor()


def test_dominance_legacy_formula_when_flag_off(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "goal_planning_enabled", False)
    io = _io()
    # Legacy: high impasse_rate depresses dominance (the OLD behavior we keep when off).
    hi = io._compute_dominance({"myelination_ratio": 0.0, "procedure_match_rate": 0.0,
                                "impasse_rate": 1.0, "guilt_pressure": 0.0})
    lo = io._compute_dominance({"myelination_ratio": 0.0, "procedure_match_rate": 0.0,
                                "impasse_rate": 0.0, "guilt_pressure": 0.0})
    assert hi < lo


def test_dominance_rises_only_with_verified_advancement(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "goal_planning_enabled", True)
    io = _io()
    none = io._compute_dominance({"myelination_ratio": 0.0,
                                  "verified_advancement_events": 0.0, "guilt_pressure": 0.0})
    some = io._compute_dominance({"myelination_ratio": 0.0,
                                  "verified_advancement_events": 5.0, "guilt_pressure": 0.0})
    assert none == pytest.approx(0.0, abs=1e-9)      # zero-actuator agent: honestly floored
    # 1 - e^{-0.5*5} ≈ 0.918 → weighted 0.65
    assert some == pytest.approx(0.65 * (1 - math.exp(-0.5 * 5)), abs=1e-6)
    assert some > none


def test_dominance_ungameable_by_abandon_or_defer(monkeypatch):
    # The redesign's core claim (§23.3): dominance depends ONLY on verified-advancement events, NOT
    # on how many goals are active/deferred/abandoned. So abandoning or deferring goals — which
    # changes NO advancement event — cannot move dominance. (Contrast the legacy active-goal ratio.)
    monkeypatch.setattr(sym_config.settings, "goal_planning_enabled", True)
    io = _io()
    base = {"myelination_ratio": 0.2, "verified_advancement_events": 2.0, "guilt_pressure": 0.0}
    # Adding fields that a ratio-based formula would react to (impasse_rate/active counts) has NO
    # effect here — the anchor is absolute.
    gamed = {**base, "impasse_rate": 0.0, "stuck_rate": 0.0, "deferred_count": 100}
    assert io._compute_dominance(base) == pytest.approx(io._compute_dominance(gamed), abs=1e-12)
