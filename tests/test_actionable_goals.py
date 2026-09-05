"""Actuation-bridge surface API (goals.get_actionable_goals + mark_goal_pursuing).

These are the read/claim primitives a host actuator uses to pursue drive_intent goals and
close A5 -> achievement -> A2. Mock-pool house style (see test_utility_plasticity).
"""
import pytest

from nmem_sym.goals import get_actionable_goals, mark_goal_pursuing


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
    assert args == (0.1, "drive_intent", 5)


@pytest.mark.asyncio
async def test_get_actionable_goals_source_type_none_passes_null():
    pool = _Pool(fetch_ret=[])
    await get_actionable_goals(pool, source_type=None, limit=3)
    _, args = pool.fetch_calls[0]
    assert args == (0.0, None, 3)   # NULL source_type -> no filter (the $2 IS NULL branch)


@pytest.mark.asyncio
async def test_mark_goal_pursuing_wins_claim_when_row_transitions():
    pool = _Pool(fetchrow_ret={"id": 7})
    assert await mark_goal_pursuing(pool, 7) is True
    sql, args = pool.execute_calls[0]
    assert "status = 'pursuing'" in sql and args == (7,)


@pytest.mark.asyncio
async def test_mark_goal_pursuing_loses_claim_when_already_taken_or_resolved():
    pool = _Pool(fetchrow_ret=None)   # WHERE status IN (pending/active/decomposed) matched nothing
    assert await mark_goal_pursuing(pool, 7) is False
