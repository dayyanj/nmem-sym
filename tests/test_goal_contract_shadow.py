"""Bucket 5 — Phase 2 (first slice): shadow completion contracts.

Layers: (1) pure classify_goal (deterministic task-type from objective text, incl. the real
"Establish: <gerund>" backlog shapes); (2) pure assess — THE INVERSION (empty_result → lookup
unsatisfied / negative_search satisfied; deliverable → lookup satisfied / negative unsatisfied;
indeterminate→unknown; non-leaf & inquiry/artifact → deferred); (3) coarse pairing; (4) the
resolve_goal seam (flag-gated, byte-identical off); (5) fire-and-forget; (6) DB recorder + cross-tab.
(1)/(2)/(3)/(4)/(5) run anywhere; (6) needs NMEM_SYM_TEST_DSN + nmem core."""
from __future__ import annotations

import os
from datetime import datetime, timezone

import pytest

from nmem_sym import config as sym_config
from nmem_sym import goal_contract_shadow as gct
from nmem_sym import goals as goals_mod


# ── (1) classifier ────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("objective,expect", [
    ("Identify the specific file path or content of the persona config", gct.LOOKUP),
    ("Establish: locating findings-tracker.md", gct.LOOKUP),              # gerund + establish prefix
    ("Establish: identifying repo_list_dir", gct.LOOKUP),
    ("Establish: Spwig codebase search", gct.LOOKUP),
    ("Determine the specific environment variable name", gct.LOOKUP),
    ("Confirm there are no .py scripts containing the secret", gct.NEGATIVE_SEARCH),
    ("Verify no credentials are committed to the repo", gct.NEGATIVE_SEARCH),
    ("Synthesize a formal document outlining the architecture", gct.INQUIRY),
    ("Establish: synthesis of architectural needs", gct.INQUIRY),
    ("Examine the file structure", gct.INQUIRY),
    ("Create a tests/ directory and implement a check", gct.ARTIFACT),
    ("Feel vaguely better about things", gct.UNKNOWN_TYPE),
])
def test_classify_task_type(objective, expect):
    assert gct.classify_goal(objective).task_type == expect


def test_classify_contract_status_and_needs_spec():
    assert gct.classify_goal("Locate the config").contract_status == gct.CONTRACTED
    # unmatched + external source → needs_spec (ambiguous ask, don't guess a contract)
    c = gct.classify_goal("do the thing", source_type="obligation")
    assert c.contract_status == gct.NEEDS_SPEC
    # unmatched + internal source → uncontracted
    assert gct.classify_goal("do the thing", source_type="drive_intent").contract_status == gct.UNCONTRACTED


def test_classify_records_candidates():
    c = gct.classify_goal("Define and implement a telemetry schema")   # inquiry (define) + artifact (implement)
    assert gct.ARTIFACT in c.candidate_types and gct.INQUIRY in c.candidate_types


def test_classify_never_raises_incl_nonstring_source():
    for bad in (None, "", 123, "   "):
        assert gct.classify_goal(bad).contract_status == gct.UNCONTRACTED  # type: ignore[arg-type]
    assert gct.classify_goal("do the thing", 123).contract_status == gct.UNCONTRACTED  # type: ignore[arg-type]


@pytest.mark.parametrize("objective,expect_type", [
    ("Confirm normal startup of the service", gct.UNKNOWN_TYPE),   # 'confirm no' must NOT match 'normal'
    ("Allocate a memory buffer for the frame", gct.UNKNOWN_TYPE),  # 'locat' must NOT match 'allocate'
    ("Research the failure mode of the parser", gct.UNKNOWN_TYPE),  # 'search' must NOT match 'research'
])
def test_classify_word_boundaries_no_false_positives(objective, expect_type):
    assert gct.classify_goal(objective).task_type == expect_type


@pytest.mark.parametrize("objective", [
    "Establish: failure to locate the GitHub username",   # the Stage-A false-block example
    "failure to identify the specific commit hash",
    "inability to retrieve the contributor list",
    "unable to determine the service port",
    "unable to locate the deployment config",
])
def test_meta_failure_frame_not_gated_as_lookup(objective):
    # Bucket-5 prereq-2 (c): "<incapacity> TO <verb>" META goals embed a lookup verb ("failure to
    # LOCATE") but are reflective meta-cognition, not acquisitions → must NOT be a gated lookup
    # (they'd false-block, since a meta goal legitimately closes with no deliverable).
    c = gct.classify_goal(objective)
    assert c.task_type == gct.INQUIRY and c.contract_status == gct.UNCONTRACTED
    assert c.reason == "meta-failure-or-prediction-frame"


@pytest.mark.parametrize("objective,expect_type", [
    ("Identify the failure mode of the parser", gct.LOOKUP),       # 'failure' as a NOUN, not 'failure to'
    ("Confirm there are no open PRs", gct.NEGATIVE_SEARCH),         # explicit negation still wins over meta
    ("Retrieve the list of past failures", gct.LOOKUP),            # 'failures' noun, no meta frame
    # the meta guard must NOT catch prediction/anticipation words used as noun/adjective TARGET modifiers
    # (reviewer-found false-demotion): these stay genuine, gateable lookups.
    ("Identify the anticipated delivery date", gct.LOOKUP),
    ("Locate the anticipated budget shortfall", gct.LOOKUP),
    ("Retrieve the model predicting churn", gct.LOOKUP),
])
def test_meta_frame_does_not_over_exclude(objective, expect_type):
    assert gct.classify_goal(objective).task_type == expect_type


def test_classify_tightened_negation():
    # a quoted/descriptive 'no' is NOT a negative-search; an explicit absence-check IS.
    assert gct.classify_goal("Retrieve the no such file error log").task_type == gct.LOOKUP
    assert gct.classify_goal("Confirm there are no credentials in the repo").task_type == gct.NEGATIVE_SEARCH


def test_classify_composite_is_needs_spec():
    # two coordinated heterogeneous requirements → don't contract one as the whole.
    c = gct.classify_goal("Locate the config and implement a validator")
    assert c.contract_status == gct.NEEDS_SPEC and c.reason == "composite-requirements"
    assert set(c.candidate_types) >= {gct.LOOKUP, gct.ARTIFACT}


def test_composite_detection_runs_before_negation_precedence():
    # an absence-check coordinated with another requirement must NOT be assessed off the one clause.
    c = gct.classify_goal("Confirm no credentials exist and create a report")
    assert c.contract_status == gct.NEEDS_SPEC   # not a bare negative_search → satisfied
    assert gct.NEGATIVE_SEARCH in c.candidate_types and gct.ARTIFACT in c.candidate_types


def test_design_noun_does_not_false_match_inquiry():
    # "design a" must not match the NOUN "design artifact" (would wrongly force a composite).
    c = gct.classify_goal("Retrieve the design artifact and its checksum")
    assert c.task_type == gct.LOOKUP and c.contract_status == gct.CONTRACTED


# ── (2) assessment — the inversion ────────────────────────────────────────────────────────────────────

def test_inversion_empty_result():
    assert gct.assess(gct.LOOKUP, {"empty_result": 1}, is_leaf=True)[0] == gct.UNSATISFIED
    assert gct.assess(gct.NEGATIVE_SEARCH, {"empty_result": 1}, is_leaf=True)[0] == gct.SATISFIED


def test_inversion_deliverable():
    assert gct.assess(gct.LOOKUP, {"success_with_deliverable": 1}, is_leaf=True)[0] == gct.SATISFIED
    assert gct.assess(gct.NEGATIVE_SEARCH, {"success_with_deliverable": 1}, is_leaf=True)[0] == gct.UNSATISFIED


def test_no_deliverable_run_is_lookup_unsatisfied():
    assert gct.assess(gct.LOOKUP, {"success_no_deliverable": 2}, is_leaf=True)[0] == gct.UNSATISFIED


def test_indeterminate_maps_to_unknown_not_unsatisfied():
    assert gct.assess(gct.LOOKUP, {"indeterminate": 3}, is_leaf=True)[0] == gct.UNKNOWN
    assert gct.assess(gct.NEGATIVE_SEARCH, {"error": 1}, is_leaf=True)[0] == gct.UNKNOWN


def test_no_runs_is_unknown():
    assert gct.assess(gct.LOOKUP, {}, is_leaf=True)[0] == gct.UNKNOWN


def test_conflicting_evidence_is_unknown():
    rc = {"success_with_deliverable": 1, "empty_result": 1}
    assert gct.assess(gct.LOOKUP, rc, is_leaf=True)[0] == gct.UNKNOWN
    assert gct.assess(gct.NEGATIVE_SEARCH, rc, is_leaf=True)[0] == gct.UNKNOWN


def test_negative_search_needs_explicit_empty_not_just_no_deliverable():
    # a bare no-deliverable run does NOT prove scoped absence (Codex): unknown, not satisfied.
    assert gct.assess(gct.NEGATIVE_SEARCH, {"success_no_deliverable": 1}, is_leaf=True)[0] == gct.UNKNOWN
    # lookup still treats no-deliverable as unsatisfied (ran, obtained nothing).
    assert gct.assess(gct.LOOKUP, {"success_no_deliverable": 1}, is_leaf=True)[0] == gct.UNSATISFIED


def test_bool_counts_are_not_evidence():
    # {empty_result: True} must NOT count as a run (bool is an int subclass).
    assert gct.assess(gct.LOOKUP, {"empty_result": True}, is_leaf=True)[0] == gct.UNKNOWN


def test_non_leaf_and_coverage_types_are_deferred():
    assert gct.assess(gct.LOOKUP, {"empty_result": 1}, is_leaf=False)[0] == gct.DEFERRED
    assert gct.assess(gct.INQUIRY, {"success_with_deliverable": 1}, is_leaf=True)[0] == gct.DEFERRED
    assert gct.assess(gct.ARTIFACT, {"success_with_deliverable": 1}, is_leaf=True)[0] == gct.DEFERRED


def test_assess_never_raises_on_odd_input():
    for tt in (gct.LOOKUP, gct.NEGATIVE_SEARCH, gct.INQUIRY, "weird"):
        for rc in ({}, {"x": 1}, {"empty_result": "bad"}, None, [1], "junk"):  # type: ignore[arg-type]
            v = gct.assess(tt, rc, is_leaf=True)  # type: ignore[arg-type]
            assert v[0] in (gct.SATISFIED, gct.UNSATISFIED, gct.UNKNOWN, gct.DEFERRED)


# ── (3) coarse pairing ────────────────────────────────────────────────────────────────────────────────

def test_coarse_matches_phase1b_semantics():
    assert gct.coarse_verdict("achieved", {"success_with_deliverable": 1}, is_leaf=True) == "supports_achieved"
    assert gct.coarse_verdict("achieved", {"success_no_deliverable": 1}, is_leaf=True) == "insufficient_for_achieved"
    assert gct.coarse_verdict("achieved", {}, is_leaf=True) == "unknown_for_achieved"
    assert gct.coarse_verdict("failed", {"error": 1}, is_leaf=True) == "attempts_ended_not_terminal"
    assert gct.coarse_verdict("achieved", {}, is_leaf=False) == "child_set_deferred"


# ── (4) the resolve_goal seam (mock pool; byte-identical off) ─────────────────────────────────────────

class _ResolvePool:
    def __init__(self, transitioned=True):
        self.transitioned = transitioned

    async def fetchrow(self, sql, *a):
        if "RETURNING id, source_ref" in sql:
            return {"id": a[0], "source_ref": None} if self.transitioned else None
        if "parent_owner" in sql:
            return {"parent_id": None, "parent_owner": None}
        return None

    async def execute(self, sql, *a):
        return None

    async def fetch(self, sql, *a):
        return []


@pytest.fixture
def seam(monkeypatch):
    scheduled: list[tuple] = []

    async def fake_viz(*a, **k):
        return None

    def fake_schedule(pool, goal_id, resolved_status, *, closure_path, owner_scope=None):
        scheduled.append((goal_id, resolved_status, closure_path, owner_scope))

    monkeypatch.setattr(goals_mod, "viz_emit", fake_viz)
    monkeypatch.setattr(gct, "schedule_contract_shadow", fake_schedule)
    monkeypatch.setattr(sym_config.settings, "giveup_v2_enabled", False)
    monkeypatch.setattr(sym_config.settings, "utility_plasticity_enabled", False)
    monkeypatch.setattr(sym_config.settings, "goal_completion_shadow", False)  # isolate Phase 2
    return scheduled


@pytest.mark.asyncio
async def test_seam_off_is_byte_identical(seam, monkeypatch):
    monkeypatch.setattr(sym_config.settings, "goal_contracts_shadow", False)
    await goals_mod.resolve_goal(_ResolvePool(), 42, "achieved")
    assert seam == []


@pytest.mark.asyncio
async def test_seam_on_direct(seam, monkeypatch):
    monkeypatch.setattr(sym_config.settings, "goal_contracts_shadow", True)
    await goals_mod.resolve_goal(_ResolvePool(), 42, "achieved", owner_agent="agent_m")
    assert seam == [(42, "achieved", "direct", "agent_m")]


@pytest.mark.asyncio
async def test_seam_on_rollup(seam, monkeypatch):
    monkeypatch.setattr(sym_config.settings, "goal_contracts_shadow", True)
    await goals_mod.resolve_goal(_ResolvePool(), 7, "failed", _via_rollup=True)
    assert seam == [(7, "failed", "rollup", None)]


@pytest.mark.asyncio
async def test_seam_no_op_not_recorded(seam, monkeypatch):
    monkeypatch.setattr(sym_config.settings, "goal_contracts_shadow", True)
    await goals_mod.resolve_goal(_ResolvePool(transitioned=False), 9, "achieved")
    assert seam == []


# ── (5) fire-and-forget ───────────────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_scheduler_detached(monkeypatch):
    seen = []

    async def fake_record(pool, goal_id, resolved_status, *, closure_path, owner_scope=None):
        seen.append(goal_id)

    monkeypatch.setattr(gct, "record_contract_shadow", fake_record)
    gct._inflight.clear()
    gct.schedule_contract_shadow("pool", 1, "achieved", closure_path="direct")
    assert seen == []
    await __import__("asyncio").gather(*gct._inflight)
    assert seen == [1]


# ── (6) DB recorder (real pgvector) ───────────────────────────────────────────────────────────────────

asyncpg = pytest.importorskip("asyncpg")
pytest_asyncio = pytest.importorskip("pytest_asyncio")
_DSN = os.environ.get("NMEM_SYM_TEST_DSN")
_T0 = datetime(2026, 10, 3, 12, 0, 0, tzinfo=timezone.utc)
_OWN = "b5contracttest"


async def _clean(c):
    await c.execute("DELETE FROM goal_contract_shadow WHERE owner_scope = $1", _OWN)
    await c.execute("DELETE FROM outcome_evidence WHERE owner_scope = $1", _OWN)
    await c.execute("DELETE FROM symbol_goals WHERE owner_agent = $1", _OWN)


@pytest_asyncio.fixture
async def pool():
    from nmem_sym.goals import GOALS_TABLE_SQL
    p = await asyncpg.create_pool(_DSN, min_size=1, max_size=4)
    gct._schema_ready.discard(id(p))
    async with p.acquire() as c:
        await c.execute("CREATE EXTENSION IF NOT EXISTS vector")   # GOALS_TABLE_SQL has a vector column
        await c.execute(GOALS_TABLE_SQL)
    await gct.ensure_schema(p)
    async with p.acquire() as c:
        await _clean(c)
    try:
        yield p
    finally:
        async with p.acquire() as c:
            await _clean(c)
        gct._schema_ready.discard(id(p))
        await p.close()


async def _goal(pool, objective, parent_id=None):
    async with pool.acquire() as c:
        return await c.fetchval(
            "INSERT INTO symbol_goals (parent_id, status, owner_agent, objective) "
            "VALUES ($1,'active',$2,$3) RETURNING id", parent_id, _OWN, objective)


async def _run(pool, goal_id, outcome_class, *, eid):
    async with pool.acquire() as c:
        await c.execute(
            "INSERT INTO outcome_evidence (event_id, owner_scope, subject_kind, outcome_class, "
            "goal_id, created_at, envelope) VALUES ($1,$2,'run',$3,$4,$5,'{}'::jsonb)",
            eid, _OWN, outcome_class, goal_id, _T0)


async def _row(pool, goal_id):
    async with pool.acquire() as c:
        return await c.fetchrow(
            "SELECT * FROM goal_contract_shadow WHERE goal_id=$1 ORDER BY id DESC LIMIT 1", goal_id)


@pytest.mark.skipif(not _DSN, reason="set NMEM_SYM_TEST_DSN to a throwaway Postgres")
@pytest.mark.asyncio
class TestDbRecorder:
    async def test_lookup_empty_is_unsatisfied(self, pool):
        g = await _goal(pool, "Identify the repository URL")
        await _run(pool, g, "empty_result", eid="l-1")
        out = await gct.record_contract_shadow(pool, g, "achieved", closure_path="direct", owner_scope=_OWN)
        assert out["task_type"] == gct.LOOKUP and out["assessment"] == gct.UNSATISFIED
        row = await _row(pool, g)
        assert row["contract_status"] == gct.CONTRACTED and row["is_leaf"] is True
        assert row["coarse_verdict"] == "insufficient_for_achieved"      # paired Phase-1b verdict
        assert row["classifier_version"] == gct.CLASSIFIER_VERSION

    async def test_negative_search_empty_is_satisfied(self, pool):
        g = await _goal(pool, "Confirm there are no .py scripts containing the token")
        await _run(pool, g, "empty_result", eid="n-1")
        out = await gct.record_contract_shadow(pool, g, "achieved", closure_path="direct", owner_scope=_OWN)
        assert out["task_type"] == gct.NEGATIVE_SEARCH and out["assessment"] == gct.SATISFIED

    async def test_inquiry_is_deferred_coverage_only(self, pool):
        g = await _goal(pool, "Synthesize a formal benchmarks document")
        await _run(pool, g, "success_with_deliverable", eid="i-1")
        out = await gct.record_contract_shadow(pool, g, "achieved", closure_path="direct", owner_scope=_OWN)
        assert out["task_type"] == gct.INQUIRY and out["assessment"] == gct.DEFERRED

    async def test_parent_is_deferred(self, pool):
        parent = await _goal(pool, "Locate the whole config tree")
        await _goal(pool, "child leaf", parent_id=parent)
        out = await gct.record_contract_shadow(pool, parent, "achieved", closure_path="rollup", owner_scope=_OWN)
        assert out["assessment"] == gct.DEFERRED
        assert (await _row(pool, parent))["is_leaf"] is False

    async def test_cross_tab_stats(self, pool):
        g1 = await _goal(pool, "Locate findings-tracker.md")
        await _run(pool, g1, "empty_result", eid="x-1")
        await gct.record_contract_shadow(pool, g1, "achieved", closure_path="direct", owner_scope=_OWN)
        g2 = await _goal(pool, "Retrieve the repo list")
        await _run(pool, g2, "success_with_deliverable", eid="x-2")
        await gct.record_contract_shadow(pool, g2, "achieved", closure_path="direct", owner_scope=_OWN)
        stats = await gct.contract_stats(pool, owner_scope=_OWN)
        rows = {(r["task_type"], r["resolved_status"], r["assessment"]): r["n"] for r in stats}
        assert rows[(gct.LOOKUP, "achieved", gct.UNSATISFIED)] == 1
        assert rows[(gct.LOOKUP, "achieved", gct.SATISFIED)] == 1
