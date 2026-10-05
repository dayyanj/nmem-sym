"""Actuation-bridge surface API (goals.get_actionable_goals + mark_goal_pursuing).

These are the read/claim primitives a host actuator uses to pursue drive_intent goals and
close A5 -> achievement -> A2. Mock-pool house style (see test_utility_plasticity).
"""
import pytest

import nmem_sym.goals as goals_mod
from nmem_sym.goals import (get_actionable_goals, get_goals_for_principal, mark_goal_pursuing,
                            reap_orphaned_drive_goals)


class _Pool:
    def __init__(self, fetch_ret=None, fetchrow_ret=None):
        self._fetch_ret = fetch_ret or []
        self._fetchrow_ret = fetchrow_ret
        self.fetch_calls = []
        self.execute_calls = []

    async def fetch(self, sql, *args):
        self.fetch_calls.append((sql, args))
        return self._fetch_ret

    async def fetchrow(self, sql, *args):
        self.execute_calls.append((sql, args))
        return self._fetchrow_ret


def _row(id, priority, source_ref, procedure_ids="[]", status="pending"):
    return {
        "id": id, "objective": f"g{id}", "priority": priority, "status": status,
        "parent_id": None, "depth": 0, "progress": 0.0, "impasse_cycles": 0,
        "impasse_type": None, "procedure_ids": procedure_ids,
        "source_type": "drive_intent", "source_ref": source_ref,
    }


@pytest.mark.asyncio
async def test_get_actionable_goals_maps_filters_and_parses_json():
    rows = [
        _row(1, 0.9, {"drive": "uncertainty", "action": "verify"}, "[3, 4]"),  # procedure_ids as JSON str
        _row(2, 0.5, '{"drive": "coherence"}'),                                # source_ref as JSON str
    ]
    pool = _Pool(fetch_ret=rows)
    goals = await get_actionable_goals(pool, source_type="drive_intent", limit=5, min_priority=0.1)

    assert [g.id for g in goals] == [1, 2]
    assert goals[0].procedure_ids == [3, 4]                 # JSON string parsed to list
    assert goals[0].source_ref["action"] == "verify"        # dict passthrough
    assert goals[1].source_ref["drive"] == "coherence"      # JSON string parsed to dict
    sql, args = pool.fetch_calls[0]
    # actionable set only: excludes 'pursuing' (in-flight) and terminal statuses
    assert "status IN ('pending', 'active', 'decomposed')" in sql
    assert "ORDER BY priority DESC" in sql
    assert args == (0.1, "drive_intent", 5, None, None)   # owner_agent $4 + or_origin $5 default None


@pytest.mark.asyncio
async def test_get_actionable_goals_source_type_none_passes_null():
    pool = _Pool(fetch_ret=[])
    await get_actionable_goals(pool, source_type=None, limit=3)
    _, args = pool.fetch_calls[0]
    assert args == (0.0, None, 3, None, None)   # NULL source_type; owner_agent $4 + or_origin $5 None


@pytest.mark.asyncio
async def test_mark_goal_pursuing_wins_claim_when_row_transitions():
    pool = _Pool(fetchrow_ret={"id": 7})
    assert await mark_goal_pursuing(pool, 7) is True
    sql, args = pool.execute_calls[0]
    assert "status = 'pursuing'" in sql and args == (7, None)   # owner_agent $2 defaults None


@pytest.mark.asyncio
async def test_mark_goal_pursuing_loses_claim_when_already_taken_or_resolved():
    pool = _Pool(fetchrow_ret=None)   # WHERE status IN (pending/active/decomposed) matched nothing
    assert await mark_goal_pursuing(pool, 7) is False


# ── reap_orphaned_drive_goals: verify goals whose prediction is gone/resolved ──

class _ReapPool:
    """Pool where fetch() returns goals and fetchval() maps a prediction id -> status."""
    def __init__(self, goals, statuses):
        self._goals, self._statuses = goals, statuses

    async def fetch(self, sql, *a):
        return self._goals

    async def fetchval(self, sql, *a):
        return self._statuses.get(a[0])   # SELECT status FROM symbol_predictions WHERE id=$1


@pytest.mark.asyncio
async def test_reap_orphaned_drive_goals(monkeypatch):
    goals = [
        {"id": 1, "tk": "uncertainty:prediction:prediction_id=100"},  # gone      -> abandoned
        {"id": 2, "tk": "uncertainty:prediction:prediction_id=200"},  # confirmed -> achieved
        {"id": 3, "tk": "uncertainty:prediction:prediction_id=300"},  # pending   -> KEEP
        {"id": 4, "tk": "uncertainty:prediction:prediction_id=400"},  # refuted   -> achieved
    ]
    statuses = {100: None, 200: "confirmed", 300: "pending", 400: "refuted"}
    pool = _ReapPool(goals, statuses)

    calls = []

    async def fake_resolve(pool, goal_id, status, procedure_ids=None, *,
                           credit_procedures=True, owner_agent=None):
        calls.append((goal_id, status, procedure_ids, credit_procedures))

    monkeypatch.setattr(goals_mod, "resolve_goal", fake_resolve)
    n = await reap_orphaned_drive_goals(pool)

    assert n == 3
    assert (1, "abandoned", None, False) in calls   # gone  -> abandoned, no procedure credit
    assert (2, "achieved", None, False) in calls    # resolved -> achieved (uncertainty resolved)
    assert (4, "achieved", None, False) in calls
    assert all(c[0] != 3 for c in calls)            # still-pending prediction -> goal left alone
    # every reap suppresses A2: a retention/grounding outcome must never train procedures
    assert all(c[3] is False for c in calls)


@pytest.mark.asyncio
async def test_reap_skips_goals_without_prediction_id(monkeypatch):
    goals = [{"id": 9, "tk": "novelty:region:region=content"}]   # not a prediction target
    calls = []

    async def fake_resolve(pool, *a, **k):
        calls.append(a)

    monkeypatch.setattr(goals_mod, "resolve_goal", fake_resolve)
    n = await reap_orphaned_drive_goals(_ReapPool(goals, {}))
    assert n == 0 and calls == []


# ── get_goals_for_principal — the read behind the chat "working on" strip (Phase B) ─────────────
@pytest.mark.asyncio
async def test_get_goals_for_principal_scopes_by_principal_and_shows_open():
    rows = [_row(1, 0.9, {"origin": "chat", "principal": "Operator"}, status="pursuing"),
            _row(2, 0.4, {"origin": "chat", "principal": "Operator"}, status="active")]
    pool = _Pool(fetch_ret=rows)
    got = await get_goals_for_principal(pool, "Operator", owner_agent="agent_m", limit=8)
    assert [g.id for g in got] == [1, 2]
    sql, args = pool.fetch_calls[0]
    assert "source_ref->>'principal' = $1" in sql              # strictly principal-scoped
    assert "status IN ('pending', 'active', 'decomposed', 'pursuing')" in sql   # OPEN incl in-flight
    assert args == ("Operator", "agent_m", 8)


@pytest.mark.asyncio
async def test_get_goals_for_principal_empty_principal_never_queries():
    """No principal → [] WITHOUT a query, so it can never fall through to the unscoped/drive rows."""
    pool = _Pool(fetch_ret=[_row(1, 0.9, {"principal": "X"})])
    got = await get_goals_for_principal(pool, "", owner_agent="agent_m")
    assert got == [] and pool.fetch_calls == []
