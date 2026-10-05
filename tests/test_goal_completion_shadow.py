"""Bucket 5 — Phase 1: shadow resolution evaluation.

Four layers:
  (1) the PURE policy evaluate_completion — a resolved status vs admissible run-evidence, decided from
      a list of unit states (no DB): announcement-not-receipt, the missing≠zero distinction,
      attempts-ended-is-not-a-verdict;
  (2) the SEAM in goals.resolve_goal — mock-pool / monkeypatch (house style): flag OFF never schedules
      and the resolution is unchanged; flag ON schedules exactly on a CONFIRMED transition, tagging
      closure_path direct vs rollup; a no-op resolution schedules nothing;
  (3) fire-and-forget scheduling (live-path-safe; no DB);
  (4) the DB recorder (real pgvector) — own (leaf) vs child_set (parent) evidence basis, closure_path,
      disagreement_stats, and the stranded_parents companion metric.
Layers (1)/(2)/(3) run anywhere; (4) needs NMEM_SYM_TEST_DSN + nmem core."""
from __future__ import annotations

import os
from datetime import datetime, timezone

import pytest

from nmem_sym import config as sym_config
from nmem_sym import goal_completion_shadow as gcs
from nmem_sym import goals as goals_mod


# ── (1) pure policy ─────────────────────────────────────────────────────────────────────────────────

def test_achieved_all_deliverable_agrees():
    v = gcs.evaluate_completion("achieved", [gcs.DELIVERABLE, gcs.DELIVERABLE])
    assert v.evidence == "supports_achieved" and v.agree is True
    assert (v.n_units, v.n_deliverable, v.n_nondeliverable, v.n_unknown) == (2, 2, 0, 0)


def test_achieved_with_a_nondeliverable_unit_is_insufficient():
    v = gcs.evaluate_completion("achieved", [gcs.DELIVERABLE, gcs.NONDELIVERABLE])
    assert v.evidence == "insufficient_for_achieved" and v.agree is False
    assert v.n_nondeliverable == 1 and "announcement" in v.reason


def test_achieved_with_only_missing_evidence_is_unknown_not_insufficient():
    v = gcs.evaluate_completion("achieved", [gcs.DELIVERABLE, gcs.NONE])
    assert v.evidence == "unknown_for_achieved" and v.agree is False and v.n_unknown == 1


def test_insufficient_dominates_unknown():
    v = gcs.evaluate_completion("achieved", [gcs.NONDELIVERABLE, gcs.NONE])
    assert v.evidence == "insufficient_for_achieved" and v.agree is False


def test_own_basis_single_unit_achieved_deliverable():
    # a leaf is judged as ONE unit = itself.
    v = gcs.evaluate_completion("achieved", [gcs.DELIVERABLE])
    assert v.evidence == "supports_achieved" and v.n_units == 1 and v.agree is True


def test_achieved_with_no_units_is_insufficient():
    v = gcs.evaluate_completion("achieved", [])
    assert v.evidence == "insufficient_for_achieved" and v.agree is False and v.n_units == 0


@pytest.mark.parametrize("status", ["failed", "abandoned"])
def test_failed_or_abandoned_is_attempts_ended(status):
    v = gcs.evaluate_completion(status, [gcs.DELIVERABLE, gcs.NONE])
    assert v.evidence == "attempts_ended_not_terminal" and v.agree is False
    assert v.resolved_status == status and v.n_deliverable == 1


def test_unexpected_status_is_a_disagreement_not_a_raise():
    v = gcs.evaluate_completion("weird", [gcs.DELIVERABLE])
    assert v.evidence == "unexpected_status" and v.agree is False


def test_unknown_unit_state_coerces_to_none():
    v = gcs.evaluate_completion("achieved", ["garbage"])
    assert v.n_unknown == 1 and v.evidence == "unknown_for_achieved"


def test_pure_policy_never_raises_on_odd_input():
    for status in ("achieved", "failed", "abandoned", "", "x"):
        for states in ([], [gcs.DELIVERABLE], ["?", None], [gcs.NONE] * 3):  # type: ignore[list-item]
            assert isinstance(gcs.evaluate_completion(status, states), gcs.ShadowVerdict)


# ── (2) the seam in resolve_goal (mock pool; byte-identical when OFF) ──────────────────────────────────

class _ResolvePool:
    """Answers resolve_goal's two fetchrow shapes: the atomic UPDATE…RETURNING (transition confirmed
    or not) and the parent lookup (no parent → no recursion). Records executes."""
    def __init__(self, transitioned=True):
        self.transitioned = transitioned
        self.executes: list[str] = []

    async def fetchrow(self, sql, *a):
        if "RETURNING id, source_ref" in sql:
            return {"id": a[0], "source_ref": None} if self.transitioned else None
        if "parent_owner" in sql:
            return {"parent_id": None, "parent_owner": None}
        return None

    async def execute(self, sql, *a):
        self.executes.append(sql)

    async def fetch(self, sql, *a):
        return []


@pytest.fixture
def seam(monkeypatch):
    """Isolate resolve_goal: no-op viz, capture shadow schedule calls, flags off except the one under
    test."""
    scheduled: list[tuple] = []

    async def fake_viz(*a, **k):
        return None

    def fake_schedule(pool, goal_id, resolved_status, *, closure_path, owner_scope=None):
        scheduled.append((goal_id, resolved_status, closure_path, owner_scope))

    monkeypatch.setattr(goals_mod, "viz_emit", fake_viz)
    monkeypatch.setattr(gcs, "schedule_resolution_shadow", fake_schedule)
    monkeypatch.setattr(sym_config.settings, "giveup_v2_enabled", False)
    monkeypatch.setattr(sym_config.settings, "utility_plasticity_enabled", False)
    return scheduled


@pytest.mark.asyncio
async def test_seam_off_is_byte_identical(seam, monkeypatch):
    scheduled = seam
    monkeypatch.setattr(sym_config.settings, "goal_completion_shadow", False)
    await goals_mod.resolve_goal(_ResolvePool(), 42, "achieved")
    assert scheduled == []                                 # transitioned, but observer never touched


@pytest.mark.asyncio
async def test_seam_on_direct_close_schedules_with_direct_path(seam, monkeypatch):
    scheduled = seam
    monkeypatch.setattr(sym_config.settings, "goal_completion_shadow", True)
    await goals_mod.resolve_goal(_ResolvePool(), 42, "achieved", owner_agent="agent_m")
    assert scheduled == [(42, "achieved", gcs.DIRECT, "agent_m")]


@pytest.mark.asyncio
async def test_seam_on_rollup_close_schedules_with_rollup_path(seam, monkeypatch):
    scheduled = seam
    monkeypatch.setattr(sym_config.settings, "goal_completion_shadow", True)
    await goals_mod.resolve_goal(_ResolvePool(), 7, "failed", _via_rollup=True)
    assert scheduled == [(7, "failed", gcs.ROLLUP, None)]


@pytest.mark.asyncio
async def test_seam_does_not_schedule_a_no_op_resolution(seam, monkeypatch):
    # the UPDATE matched nothing (already-terminal / owner-miss) → resolve_goal returns False and the
    # observer is never scheduled.
    scheduled = seam
    monkeypatch.setattr(sym_config.settings, "goal_completion_shadow", True)
    await goals_mod.resolve_goal(_ResolvePool(transitioned=False), 99, "achieved")
    assert scheduled == []                                 # no row claimed → nothing scheduled


# ── (3) fire-and-forget scheduling (live-path-safe; no DB) ─────────────────────────────────────────────

@pytest.mark.asyncio
async def test_scheduler_runs_the_observation_detached(monkeypatch):
    seen = []

    async def fake_record(pool, goal_id, resolved_status, *, closure_path, owner_scope=None):
        seen.append((goal_id, resolved_status, closure_path))

    monkeypatch.setattr(gcs, "record_resolution_shadow", fake_record)
    gcs._inflight.clear()
    gcs.schedule_resolution_shadow("pool", 1, "achieved", closure_path=gcs.DIRECT)  # returns at once
    assert seen == []                                                                # not run yet
    await __import__("asyncio").gather(*gcs._inflight)                               # let it finish
    assert seen == [(1, "achieved", gcs.DIRECT)]


@pytest.mark.asyncio
async def test_scheduler_drops_under_backpressure(monkeypatch):
    import asyncio as _a
    calls = []

    async def fake_record(pool, goal_id, resolved_status, *, closure_path, owner_scope=None):
        calls.append(goal_id)

    monkeypatch.setattr(gcs, "record_resolution_shadow", fake_record)
    gcs._inflight.clear()
    blockers = [_a.get_event_loop().create_future() for _ in range(gcs._MAX_INFLIGHT)]
    gcs._inflight.update(blockers)                                      # saturate the in-flight set
    gcs.schedule_resolution_shadow("pool", 99, "achieved", closure_path=gcs.DIRECT)  # DROPPED
    for b in blockers:
        b.set_result(None)
    await _a.gather(*blockers)
    gcs._inflight.clear()
    assert calls == []


# ── (4) DB recorder (real pgvector) ───────────────────────────────────────────────────────────────────

asyncpg = pytest.importorskip("asyncpg")
pytest_asyncio = pytest.importorskip("pytest_asyncio")

_DSN = os.environ.get("NMEM_SYM_TEST_DSN")
_T0 = datetime(2026, 10, 2, 12, 0, 0, tzinfo=timezone.utc)


# This suite SHARES the throwaway DB with other real-DB suites, so it must NOT drop the canonical
# symbol_goals (a goal_plans FK depends on it) or use a divergent shape. It uses the real
# GOALS_TABLE_SQL and scopes everything to a unique owner tag so cleanup is a DELETE, never a DROP.
_OWN = "b5shadowtest"


async def _clean(c):
    await c.execute("DELETE FROM goal_completion_shadow WHERE owner_scope = $1 OR owner_scope IS NULL", _OWN)
    await c.execute("DELETE FROM outcome_evidence WHERE owner_scope = $1", _OWN)
    await c.execute("DELETE FROM symbol_goals WHERE owner_agent = $1", _OWN)


@pytest_asyncio.fixture
async def pool():
    from nmem_sym.goals import GOALS_TABLE_SQL
    p = await asyncpg.create_pool(_DSN, min_size=1, max_size=4)
    gcs._schema_ready.discard(id(p))
    async with p.acquire() as c:
        await c.execute("CREATE EXTENSION IF NOT EXISTS vector")   # GOALS_TABLE_SQL has a vector column
        await c.execute(GOALS_TABLE_SQL)                 # canonical symbol_goals (IF NOT EXISTS)
    await gcs.ensure_schema(p)                            # creates outcome_evidence + the shadow table
    async with p.acquire() as c:
        await _clean(c)
    try:
        yield p
    finally:
        async with p.acquire() as c:
            await _clean(c)
        gcs._schema_ready.discard(id(p))
        await p.close()


async def _goal(pool, parent_id=None, status="active"):
    async with pool.acquire() as c:
        return await c.fetchval(
            "INSERT INTO symbol_goals (parent_id, status, owner_agent, objective) "
            "VALUES ($1,$2,$3,'b5 shadow test goal') RETURNING id", parent_id, status, _OWN)


async def _run_outcome(pool, goal_id, outcome_class, *, eid):
    async with pool.acquire() as c:
        await c.execute(
            "INSERT INTO outcome_evidence (event_id, owner_scope, subject_kind, outcome_class, "
            "goal_id, created_at, envelope) VALUES ($1,$2,'run',$3,$4,$5,'{}'::jsonb)",
            eid, _OWN, outcome_class, goal_id, _T0)


async def _last_row(pool, goal_id):
    async with pool.acquire() as c:
        return await c.fetchrow(
            "SELECT * FROM goal_completion_shadow WHERE goal_id=$1 ORDER BY id DESC LIMIT 1", goal_id)


@pytest.mark.skipif(not _DSN, reason="set NMEM_SYM_TEST_DSN to a throwaway Postgres")
@pytest.mark.asyncio
class TestDbRecorder:
    async def test_leaf_own_deliverable_supports(self, pool):
        leaf = await _goal(pool)                                        # no children → own basis
        await _run_outcome(pool, leaf, "success_with_deliverable", eid="o-1")
        v = await gcs.record_resolution_shadow(pool, leaf, "achieved", closure_path=gcs.DIRECT,
                                               owner_scope=_OWN)
        assert v.evidence == "supports_achieved" and v.agree is True
        row = await _last_row(pool, leaf)
        assert row["evidence_basis"] == "own" and row["closure_path"] == "direct"
        assert row["n_units"] == 1 and row["n_deliverable"] == 1

    async def test_leaf_own_announcement_is_insufficient(self, pool):
        leaf = await _goal(pool)
        await _run_outcome(pool, leaf, "success_no_deliverable", eid="o-2")   # ran, no deliverable
        v = await gcs.record_resolution_shadow(pool, leaf, "achieved", closure_path=gcs.DIRECT)
        assert v.evidence == "insufficient_for_achieved" and v.n_nondeliverable == 1

    async def test_leaf_own_no_evidence_is_unknown(self, pool):
        leaf = await _goal(pool)                                        # no run evidence at all
        v = await gcs.record_resolution_shadow(pool, leaf, "achieved", closure_path=gcs.DIRECT)
        assert v.evidence == "unknown_for_achieved" and v.n_unknown == 1 and v.n_units == 1

    async def test_parent_child_set_basis(self, pool):
        parent = await _goal(pool)
        c1 = await _goal(pool, parent_id=parent)
        c2 = await _goal(pool, parent_id=parent)
        await _run_outcome(pool, c1, "success_with_deliverable", eid="c-1")
        await _run_outcome(pool, c2, "success_with_deliverable", eid="c-2")
        v = await gcs.record_resolution_shadow(pool, parent, "achieved", closure_path=gcs.ROLLUP)
        assert v.evidence == "supports_achieved" and v.n_units == 2
        row = await _last_row(pool, parent)
        assert row["evidence_basis"] == "child_set" and row["closure_path"] == "rollup"

    async def test_failed_close_is_attempts_ended(self, pool):
        leaf = await _goal(pool)
        await _run_outcome(pool, leaf, "budget_exhausted", eid="f-1")
        v = await gcs.record_resolution_shadow(pool, leaf, "failed", closure_path=gcs.DIRECT)
        assert v.evidence == "attempts_ended_not_terminal" and v.agree is False

    async def test_disagreement_stats_with_path_split(self, pool):
        g1 = await _goal(pool)
        await _run_outcome(pool, g1, "success_with_deliverable", eid="s-1")
        await gcs.record_resolution_shadow(pool, g1, "achieved", closure_path=gcs.DIRECT,
                                           owner_scope=_OWN)                 # agree / direct
        g2 = await _goal(pool)
        await _run_outcome(pool, g2, "success_no_deliverable", eid="s-2")
        await gcs.record_resolution_shadow(pool, g2, "achieved", closure_path=gcs.ROLLUP,
                                           owner_scope=_OWN)                 # insuff / rollup
        stats = await gcs.disagreement_stats(pool, owner_scope=_OWN)
        assert stats["_total"] == 2 and stats["_agree"] == 1
        assert stats["_direct"] == 1 and stats["_rollup"] == 1
        assert stats["supports_achieved"] == 1 and stats["insufficient_for_achieved"] == 1

    async def test_stranded_parents_metric(self, pool):
        # a parent whose children are ALL terminal but is itself still open = stranded.
        stranded = await _goal(pool, status="decomposed")
        await _goal(pool, parent_id=stranded, status="achieved")
        await _goal(pool, parent_id=stranded, status="failed")
        # a parent with an OPEN child is NOT stranded.
        live = await _goal(pool, status="active")
        await _goal(pool, parent_id=live, status="active")
        assert await gcs.stranded_parents(pool, owner_scope=_OWN) == 1
