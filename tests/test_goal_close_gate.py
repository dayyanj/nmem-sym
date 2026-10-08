"""Bucket 5 — Phase 3 Stage A: evidence-gated closure, SHADOW-ENFORCE (measure-only).

Layers: (1) pure evaluate_close_gate — the narrow conservative decision (redirect ONLY a contracted
lookup leaf achieved-close whose latest terminal run shows an absent deliverable; allow/unknown in every
unsure case); (2) never-raises; (3) the resolve_goal seam (flag-gated, byte-identical off); (4)
fire-and-forget; (5) DB recorder (latest-run selection, owner match, as-of bound, coverage) + the
would-block cross-tab. (1)/(2)/(3)/(4) run anywhere; (5) needs NMEM_SYM_TEST_DSN + nmem core."""
from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

import pytest

from nmem_sym import config as sym_config
from nmem_sym import goal_close_gate as gcg
from nmem_sym import goal_contract_shadow as gct
from nmem_sym import goals as goals_mod


# ── (1) pure decision ───────────────────────────────────────────────────────────────────────────────

def _d(resolved_status="achieved", task_type=gct.LOOKUP, contract_status=gct.CONTRACTED,
       is_leaf=True, latest_run_class=None):
    return gcg.evaluate_close_gate(resolved_status, task_type, contract_status, is_leaf, latest_run_class)


def test_redirect_only_on_empty_result():
    # THE block: a contracted lookup leaf marked achieved whose latest run AUTHORITATIVELY found nothing
    # (empty_result — a complete-coverage zero-result search). This is now the ONLY block trigger.
    dec = _d(latest_run_class="empty_result")
    assert dec.action == gcg.REDIRECT and dec.would_block is True
    assert dec.evidence_cause == gcg.C_ABSENT


def test_success_no_deliverable_no_longer_blocks():
    # Stage-A over-block fix: success_no_deliverable is the producer's ambiguous catch-all (real
    # announcement / unmeasured exploration / misrecorded negative) and must NOT block — it allows.
    dec = _d(latest_run_class="success_no_deliverable")
    assert dec.action == gcg.ALLOW and dec.would_block is False
    assert dec.evidence_cause == gcg.C_INCONCLUSIVE


def test_deliverable_allows():
    dec = _d(latest_run_class="success_with_deliverable")
    assert dec.action == gcg.ALLOW and dec.would_block is False and dec.evidence_cause == gcg.C_SATISFIED


def test_missing_evidence_allows_unknown():
    # no bound terminal run → unknown → allow (we never block on absence of our own measurement).
    dec = _d(latest_run_class=None)
    assert dec.action == gcg.ALLOW and dec.evidence_cause == gcg.C_MISSING


def test_inconclusive_run_allows_unknown():
    for cls in ("error", "budget_exhausted", "constraint_blocked", "interrupted", "indeterminate"):
        dec = _d(latest_run_class=cls)
        assert dec.action == gcg.ALLOW and dec.evidence_cause == gcg.C_INCONCLUSIVE


def test_non_lookup_types_never_gated():
    # artifact / negative_search / inquiry — even with an absent-deliverable latest run — stay ALLOW.
    for tt in (gct.ARTIFACT, gct.NEGATIVE_SEARCH, gct.INQUIRY, gct.UNKNOWN_TYPE):
        dec = _d(task_type=tt, latest_run_class="empty_result")
        assert dec.action == gcg.ALLOW and dec.evidence_cause == gcg.C_TYPE_NOT_GATED


def test_non_contracted_never_gated():
    for cs in (gct.UNCONTRACTED, gct.NEEDS_SPEC):
        dec = _d(contract_status=cs, latest_run_class="empty_result")
        assert dec.action == gcg.ALLOW and dec.evidence_cause == gcg.C_NOT_CONTRACTED


def test_non_leaf_never_gated():
    # a parent close is never gated in this slice (allow≠satisfied is not asserted here — it's neutral).
    dec = _d(is_leaf=False, latest_run_class="empty_result")
    assert dec.action == gcg.ALLOW and dec.evidence_cause == gcg.C_NON_LEAF


def test_non_achieved_never_gated():
    for st in ("failed", "abandoned", "active"):
        dec = _d(resolved_status=st, latest_run_class="empty_result")
        assert dec.action == gcg.ALLOW and dec.evidence_cause == gcg.C_NOT_ACHIEVED


def test_precedence_non_achieved_before_everything():
    # a failed close of a contracted lookup leaf with an absent run is still not-achieved (not a block).
    assert _d(resolved_status="failed", latest_run_class="empty_result").evidence_cause == gcg.C_NOT_ACHIEVED


def test_conflict_is_unknown_allow():
    # deliverable + absent at the same latest timestamp → conflict → allow (Codex #7).
    dec = gcg.evaluate_close_gate("achieved", gct.LOOKUP, gct.CONTRACTED, True, None, conflict=True)
    assert dec.action == gcg.ALLOW and dec.evidence_cause == gcg.C_CONFLICT


def test_is_leaf_must_be_exactly_true():
    # a truthy non-bool (e.g. the string "false") must NOT be treated as a leaf (Codex #11).
    assert _d(is_leaf="false", latest_run_class="empty_result").evidence_cause == gcg.C_NON_LEAF
    assert _d(is_leaf=1, latest_run_class="empty_result").evidence_cause == gcg.C_NON_LEAF


def test_pure_never_raises_on_pathological_values():
    # a huge int would raise ValueError if formatted into a reason string (Codex #11) — must not.
    big = 10 ** 5000
    for st in (big, "achieved"):
        for tt in (big, gct.LOOKUP):
            for cs in (big, gct.CONTRACTED):
                for rc in (big, "empty_result", None):
                    dec = gcg.evaluate_close_gate(st, tt, cs, True, rc)  # type: ignore[arg-type]
                    assert dec.action in (gcg.ALLOW, gcg.REDIRECT)


def test_resolve_latest_helper():
    assert gcg._resolve_latest({"success_with_deliverable", "empty_result"}) == (None, True)   # conflict
    assert gcg._resolve_latest({"success_with_deliverable"}) == ("success_with_deliverable", False)
    assert gcg._resolve_latest({"empty_result"}) == ("empty_result", False)
    assert gcg._resolve_latest({"success_no_deliverable"}) == ("success_no_deliverable", False)
    assert gcg._resolve_latest({"empty_result", "success_no_deliverable"}) == ("empty_result", False)  # both absent agree
    assert gcg._resolve_latest({"error", "interrupted"}) == ("error", False)   # deterministic inconclusive
    assert gcg._resolve_latest(set()) == (None, False)
    # Codex #2: absence must NOT win when it ties with a non-absent class → return the inconclusive one.
    assert gcg._resolve_latest({"empty_result", "error"}) == ("error", False)
    assert gcg._resolve_latest({"success_with_deliverable", "error"}) == ("success_with_deliverable", False)


def test_absent_tied_with_inconclusive_does_not_block():
    # {empty_result, error} at the latest timestamp → ambiguous → allow (not a block).
    cls, conflict = gcg._resolve_latest({"empty_result", "error"})
    dec = gcg.evaluate_close_gate("achieved", gct.LOOKUP, gct.CONTRACTED, True, cls, conflict=conflict)
    assert dec.action == gcg.ALLOW and dec.evidence_cause == gcg.C_INCONCLUSIVE


# ── (2) never raises ──────────────────────────────────────────────────────────────────────────────────

def test_evaluate_never_raises_on_odd_input():
    for st in ("achieved", None, 123, ""):
        for tt in (gct.LOOKUP, None, 5):
            for cs in (gct.CONTRACTED, None):
                for leaf in (True, False, None):
                    for rc in (None, "empty_result", 7, "success_with_deliverable"):
                        dec = gcg.evaluate_close_gate(st, tt, cs, leaf, rc)  # type: ignore[arg-type]
                        assert dec.action in (gcg.ALLOW, gcg.REDIRECT)


# ── (3) the resolve_goal seam (mock pool; byte-identical off) ──────────────────────────────────────────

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
    monkeypatch.setattr(gcg, "schedule_close_gate_shadow", fake_schedule)
    monkeypatch.setattr(sym_config.settings, "giveup_v2_enabled", False)
    monkeypatch.setattr(sym_config.settings, "utility_plasticity_enabled", False)
    monkeypatch.setattr(sym_config.settings, "goal_completion_shadow", False)   # isolate Phase 3
    monkeypatch.setattr(sym_config.settings, "goal_contracts_shadow", False)    # isolate Phase 3
    return scheduled


@pytest.mark.asyncio
async def test_seam_off_is_byte_identical(seam, monkeypatch):
    monkeypatch.setattr(sym_config.settings, "goal_close_gate_shadow", False)
    await goals_mod.resolve_goal(_ResolvePool(), 42, "achieved")
    assert seam == []


@pytest.mark.asyncio
async def test_seam_on_direct(seam, monkeypatch):
    monkeypatch.setattr(sym_config.settings, "goal_close_gate_shadow", True)
    await goals_mod.resolve_goal(_ResolvePool(), 42, "achieved", owner_agent="agent_m")
    assert seam == [(42, "achieved", "direct", "agent_m")]


@pytest.mark.asyncio
async def test_seam_on_rollup(seam, monkeypatch):
    monkeypatch.setattr(sym_config.settings, "goal_close_gate_shadow", True)
    await goals_mod.resolve_goal(_ResolvePool(), 7, "achieved", _via_rollup=True)
    assert seam == [(7, "achieved", "rollup", None)]


@pytest.mark.asyncio
async def test_seam_no_op_not_recorded(seam, monkeypatch):
    monkeypatch.setattr(sym_config.settings, "goal_close_gate_shadow", True)
    await goals_mod.resolve_goal(_ResolvePool(transitioned=False), 9, "achieved")
    assert seam == []


# ── (3b) Stage C ENFORCE seam (mock decide/record; verifies status substitution + supersession) ─────────

class _CapturePool(_ResolvePool):
    """Captures the status actually WRITTEN by the resolve_goal UPDATE (a[1] of the RETURNING UPDATE)."""
    def __init__(self, transitioned=True):
        super().__init__(transitioned)
        self.written_status = None

    async def fetchrow(self, sql, *a):
        if "RETURNING id, source_ref" in sql:
            self.written_status = a[1]
            return {"id": a[0], "source_ref": None} if self.transitioned else None
        if "parent_owner" in sql:
            return {"parent_id": None, "parent_owner": None}
        return None


def _arm_enforce(monkeypatch, *, decision, fields=("f",)):
    """Arm Stage-C enforce with a canned decide_close_gate result; capture record_enforced_row calls."""
    recorded: list = []

    async def fake_decide(pool, goal_id, resolved_status, *, closure_path, owner_scope=None, now=None):
        return None if decision is None else (decision, list(fields))

    async def fake_record(pool, f):
        recorded.append(f)

    monkeypatch.setattr(gcg, "decide_close_gate", fake_decide)
    monkeypatch.setattr(gcg, "record_enforced_row", fake_record)
    monkeypatch.setattr(sym_config.settings, "goal_close_gate_enforce", True)
    return recorded


@pytest.mark.asyncio
async def test_enforce_off_never_decides(seam, monkeypatch):
    monkeypatch.setattr(sym_config.settings, "goal_close_gate_enforce", False)
    monkeypatch.setattr(sym_config.settings, "goal_close_gate_shadow", False)
    called: list = []

    async def boom(*a, **k):
        called.append(1)
        return None

    monkeypatch.setattr(gcg, "decide_close_gate", boom)
    p = _CapturePool()
    await goals_mod.resolve_goal(p, 42, "achieved", owner_agent="agent_m")
    assert called == [] and p.written_status == "achieved"


@pytest.mark.asyncio
async def test_enforce_redirect_writes_abandoned_and_supersedes(seam, monkeypatch):
    rec = _arm_enforce(monkeypatch, decision=gcg.CloseDecision(gcg.REDIRECT, True, "r", gcg.C_ABSENT))
    monkeypatch.setattr(sym_config.settings, "goal_close_gate_shadow", True)  # proves enforce SUPERSEDES it
    p = _CapturePool()
    await goals_mod.resolve_goal(p, 42, "achieved", owner_agent="agent_m")
    assert p.written_status == "abandoned"   # achieved substituted
    assert rec == [["f"]]                      # one audited enforced row recorded
    assert seam == []                          # the Stage-A observer is suppressed (no double row)


@pytest.mark.asyncio
async def test_enforce_allow_keeps_achieved_still_records(seam, monkeypatch):
    rec = _arm_enforce(monkeypatch, decision=gcg.CloseDecision(gcg.ALLOW, False, "a", gcg.C_INCONCLUSIVE))
    monkeypatch.setattr(sym_config.settings, "goal_close_gate_shadow", True)
    p = _CapturePool()
    await goals_mod.resolve_goal(p, 42, "achieved", owner_agent="agent_m")
    assert p.written_status == "achieved"    # allow → unchanged
    assert rec == [["f"]]                      # still records (continuous measurement under enforce)
    assert seam == []                          # observer superseded


@pytest.mark.asyncio
async def test_enforce_decide_none_fails_open_to_shadow(seam, monkeypatch):
    _arm_enforce(monkeypatch, decision=None)   # decide → None (read failed / timeout / no goal)
    monkeypatch.setattr(sym_config.settings, "goal_close_gate_shadow", True)
    p = _CapturePool()
    await goals_mod.resolve_goal(p, 42, "achieved", owner_agent="agent_m")
    assert p.written_status == "achieved"    # FAIL-OPEN: close unchanged
    assert seam == [(42, "achieved", "direct", "agent_m")]   # falls back to the Stage-A observer


@pytest.mark.asyncio
async def test_enforce_no_match_does_not_record(seam, monkeypatch):
    rec = _arm_enforce(monkeypatch, decision=gcg.CloseDecision(gcg.REDIRECT, True, "r", gcg.C_ABSENT))
    p = _CapturePool(transitioned=False)       # UPDATE no-matches (already terminal / not ours)
    await goals_mod.resolve_goal(p, 9, "achieved", owner_agent="agent_m")
    assert rec == []                           # the close didn't happen → no enforced row


# ── (4) fire-and-forget ───────────────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_scheduler_detached(monkeypatch):
    seen = []

    async def fake_record(pool, goal_id, resolved_status, *, closure_path, owner_scope=None, now=None):
        seen.append(goal_id)

    monkeypatch.setattr(gcg, "record_close_gate_shadow", fake_record)
    gcg._inflight.clear()
    gcg.schedule_close_gate_shadow("pool", 1, "achieved", closure_path="direct")
    assert seen == []
    await __import__("asyncio").gather(*gcg._inflight)
    assert seen == [1]


def test_scheduler_no_running_loop_is_noop():
    # called from sync context (no loop) → silently does nothing, never raises (counted as no_loop).
    gcg._inflight.clear()
    before = gcg.counters()["no_loop"]
    gcg.schedule_close_gate_shadow("pool", 1, "achieved", closure_path="direct")
    assert gcg._inflight == set() and gcg.counters()["no_loop"] == before + 1


@pytest.mark.asyncio
async def test_cancelled_task_is_counted(monkeypatch):
    import asyncio as _a

    async def slow_record(*a, **k):
        await _a.sleep(10)

    monkeypatch.setattr(gcg, "record_close_gate_shadow", slow_record)
    gcg._inflight.clear()
    before = gcg.counters()["cancelled"]
    gcg.schedule_close_gate_shadow("pool", 1, "achieved", closure_path="direct")
    (task,) = tuple(gcg._inflight)
    task.cancel()
    try:
        await task
    except _a.CancelledError:
        pass
    assert gcg.counters()["cancelled"] == before + 1   # booked exactly once by _on_done


# ── (5) DB recorder (real pgvector) ───────────────────────────────────────────────────────────────────

asyncpg = pytest.importorskip("asyncpg")
pytest_asyncio = pytest.importorskip("pytest_asyncio")
_DSN = os.environ.get("NMEM_SYM_TEST_DSN")
_T0 = datetime(2026, 10, 3, 12, 0, 0, tzinfo=timezone.utc)
_OWN = "b5closegatetest"
_OTHER = "b5closegate_other"


async def _clean(c):
    await c.execute("DELETE FROM goal_close_gate_shadow WHERE owner_scope = ANY($1::text[])", [_OWN, _OTHER])
    await c.execute("DELETE FROM outcome_evidence WHERE owner_scope = ANY($1::text[])", [_OWN, _OTHER])
    await c.execute("DELETE FROM symbol_goals WHERE owner_agent = ANY($1::text[])", [_OWN, _OTHER])


@pytest_asyncio.fixture
async def pool():
    from nmem_sym.goals import GOALS_TABLE_SQL
    p = await asyncpg.create_pool(_DSN, min_size=1, max_size=4)
    gcg._schema_ready.discard(id(p))
    async with p.acquire() as c:
        await c.execute("CREATE EXTENSION IF NOT EXISTS vector")
        await c.execute(GOALS_TABLE_SQL)
    await gcg.ensure_schema(p)
    async with p.acquire() as c:
        await _clean(c)
    try:
        yield p
    finally:
        async with p.acquire() as c:
            await _clean(c)
        gcg._schema_ready.discard(id(p))
        await p.close()


async def _goal(pool, objective, parent_id=None, owner=_OWN):
    async with pool.acquire() as c:
        return await c.fetchval(
            "INSERT INTO symbol_goals (parent_id, status, owner_agent, objective) "
            "VALUES ($1,'active',$2,$3) RETURNING id", parent_id, owner, objective)


async def _run(pool, goal_id, outcome_class, *, eid, at=_T0, owner=_OWN):
    async with pool.acquire() as c:
        await c.execute(
            "INSERT INTO outcome_evidence (event_id, owner_scope, subject_kind, outcome_class, "
            "goal_id, created_at, envelope) VALUES ($1,$2,'run',$3,$4,$5,'{}'::jsonb)",
            eid, owner, outcome_class, goal_id, at)


async def _call(pool, goal_id, outcome_class, *, eid, at=_T0, owner=_OWN):
    async with pool.acquire() as c:
        await c.execute(
            "INSERT INTO outcome_evidence (event_id, owner_scope, subject_kind, outcome_class, "
            "goal_id, created_at, envelope) VALUES ($1,$2,'call',$3,$4,$5,'{}'::jsonb)",
            eid, owner, outcome_class, goal_id, at)


async def _row(pool, goal_id):
    async with pool.acquire() as c:
        return await c.fetchrow(
            "SELECT * FROM goal_close_gate_shadow WHERE goal_id=$1 ORDER BY id DESC LIMIT 1", goal_id)


_ASOF = _T0 + timedelta(hours=1)   # evidence as-of bound used by the recorder in tests


@pytest.mark.skipif(not _DSN, reason="set NMEM_SYM_TEST_DSN to a throwaway Postgres")
@pytest.mark.asyncio
class TestDbRecorder:
    async def test_lookup_empty_would_block(self, pool):
        g = await _goal(pool, "Identify the repository URL")
        await _run(pool, g, "empty_result", eid="cg-1")
        out = await gcg.record_close_gate_shadow(pool, g, "achieved", closure_path="direct",
                                                 owner_scope=_OWN, now=_ASOF)
        assert out["decision"] == gcg.REDIRECT and out["would_block"] is True
        row = await _row(pool, g)
        assert row["task_type"] == gct.LOOKUP and row["contract_status"] == gct.CONTRACTED
        assert row["is_leaf"] is True and row["evidence_cause"] == gcg.C_ABSENT
        assert row["latest_run_class"] == "empty_result" and row["n_run_rows"] == 1
        assert row["classifier_version"] == gct.CLASSIFIER_VERSION

    async def test_lookup_deliverable_allows(self, pool):
        g = await _goal(pool, "Retrieve the repo list")
        await _run(pool, g, "success_with_deliverable", eid="cg-2")
        out = await gcg.record_close_gate_shadow(pool, g, "achieved", closure_path="direct",
                                                 owner_scope=_OWN, now=_ASOF)
        assert out["would_block"] is False and out["evidence_cause"] == gcg.C_SATISFIED

    async def test_lookup_no_evidence_allows_missing(self, pool):
        g = await _goal(pool, "Locate findings-tracker.md")
        out = await gcg.record_close_gate_shadow(pool, g, "achieved", closure_path="direct",
                                                 owner_scope=_OWN, now=_ASOF)
        assert out["would_block"] is False and out["evidence_cause"] == gcg.C_MISSING
        assert (await _row(pool, g))["n_run_rows"] == 0

    async def test_call_level_empty_with_no_run_does_not_block(self, pool):
        # a DANGLING call empty_result with NO run summary has no run to anchor to → unknown/missing.
        # (prereq-2: a call empty counts only when it belongs to a run, i.e. shares the run's timestamp.)
        g = await _goal(pool, "Identify the config path")
        await _call(pool, g, "empty_result", eid="cg-call-1")
        out = await gcg.record_close_gate_shadow(pool, g, "achieved", closure_path="direct",
                                                 owner_scope=_OWN, now=_ASOF)
        assert out["would_block"] is False and out["evidence_cause"] == gcg.C_MISSING

    async def test_prereq2_run_swd_with_call_empty_blocks(self, pool):
        # prereq-2 (A): the run SUMMARY is the ambiguous success_no_deliverable, but a CALL in that run
        # (same timestamp) authoritatively found nothing (empty_result) → the gate consumes the call-level
        # signal and blocks. This is the case the old run-only query could never see.
        g = await _goal(pool, "Identify the repository URL")
        await _run(pool, g, "success_no_deliverable", eid="cg-run-swd")
        await _call(pool, g, "empty_result", eid="cg-call-empty")      # same _T0 timestamp as the run
        await _call(pool, g, "success_no_deliverable", eid="cg-call-swd")
        out = await gcg.record_close_gate_shadow(pool, g, "achieved", closure_path="direct",
                                                 owner_scope=_OWN, now=_ASOF)
        assert out["would_block"] is True and out["evidence_cause"] == gcg.C_ABSENT
        assert out["latest_run_class"] == "empty_result"

    async def test_prereq2_run_swd_only_now_allows(self, pool):
        # prereq-2 (B): THE over-block fix — a run whose summary AND all calls are success_no_deliverable
        # (no authoritative empty) no longer blocks. Previously swd blocked; now it allows (inconclusive).
        g = await _goal(pool, "Identify the owner of the repo")
        await _run(pool, g, "success_no_deliverable", eid="cg-run-swd2")
        await _call(pool, g, "success_no_deliverable", eid="cg-call-swd2")
        out = await gcg.record_close_gate_shadow(pool, g, "achieved", closure_path="direct",
                                                 owner_scope=_OWN, now=_ASOF)
        assert out["would_block"] is False and out["evidence_cause"] == gcg.C_INCONCLUSIVE

    async def test_prereq2_call_empty_muddied_by_error_allows(self, pool):
        # a call empty_result AND a call error in the same run = doubt (the search may be incomplete) →
        # allow, never block (Codex #2 conservatism preserved through the call-level consumption).
        g = await _goal(pool, "Determine the deploy target")
        await _run(pool, g, "success_no_deliverable", eid="cg-run-mix")
        await _call(pool, g, "empty_result", eid="cg-call-empty2")
        await _call(pool, g, "error", eid="cg-call-err")
        out = await gcg.record_close_gate_shadow(pool, g, "achieved", closure_path="direct",
                                                 owner_scope=_OWN, now=_ASOF)
        assert out["would_block"] is False and out["evidence_cause"] == gcg.C_INCONCLUSIVE

    async def test_latest_terminal_run_wins(self, pool):
        # an older empty followed by a newer deliverable → latest is deliverable → allow.
        g = await _goal(pool, "Identify the owner of the repo")
        await _run(pool, g, "empty_result", eid="cg-old", at=_T0 - timedelta(hours=2))
        await _run(pool, g, "success_with_deliverable", eid="cg-new", at=_T0 - timedelta(minutes=10))
        out = await gcg.record_close_gate_shadow(pool, g, "achieved", closure_path="direct",
                                                 owner_scope=_OWN, now=_ASOF)
        assert out["latest_run_class"] == "success_with_deliverable" and out["would_block"] is False

    async def test_asof_bound_excludes_post_close_evidence(self, pool):
        # a deliverable before the as-of bound + an empty AFTER it → only the deliverable is visible.
        g = await _goal(pool, "Determine the service port")
        await _run(pool, g, "success_with_deliverable", eid="cg-before", at=_ASOF - timedelta(minutes=5))
        await _run(pool, g, "empty_result", eid="cg-after", at=_ASOF + timedelta(minutes=5))
        out = await gcg.record_close_gate_shadow(pool, g, "achieved", closure_path="direct",
                                                 owner_scope=_OWN, now=_ASOF)
        assert out["latest_run_class"] == "success_with_deliverable" and out["would_block"] is False
        assert (await _row(pool, g))["n_run_rows"] == 1

    async def test_owner_mismatch_evidence_ignored(self, pool):
        # a run for this goal_id under a DIFFERENT owner must not count (Codex #2 — bound to the work).
        g = await _goal(pool, "Identify the deployment host")
        await _run(pool, g, "empty_result", eid="cg-other", owner=_OTHER)
        out = await gcg.record_close_gate_shadow(pool, g, "achieved", closure_path="direct",
                                                 owner_scope=_OWN, now=_ASOF)
        assert out["would_block"] is False and out["evidence_cause"] == gcg.C_MISSING

    async def test_negative_search_empty_is_not_gated(self, pool):
        g = await _goal(pool, "Confirm there are no secrets committed to the repo")
        await _run(pool, g, "empty_result", eid="cg-neg")
        out = await gcg.record_close_gate_shadow(pool, g, "achieved", closure_path="direct",
                                                 owner_scope=_OWN, now=_ASOF)
        assert out["would_block"] is False and out["evidence_cause"] == gcg.C_TYPE_NOT_GATED

    async def test_parent_not_gated(self, pool):
        parent = await _goal(pool, "Locate the whole config tree")
        await _goal(pool, "child leaf", parent_id=parent)
        await _run(pool, parent, "empty_result", eid="cg-par")
        out = await gcg.record_close_gate_shadow(pool, parent, "achieved", closure_path="rollup",
                                                 owner_scope=_OWN, now=_ASOF)
        assert out["would_block"] is False and out["evidence_cause"] == gcg.C_NON_LEAF
        assert (await _row(pool, parent))["is_leaf"] is False

    async def test_conflicting_latest_timestamp_is_unknown(self, pool):
        # a deliverable and an empty run at the SAME timestamp → conflict → allow, not a flaky block.
        g = await _goal(pool, "Identify the config file")
        await _run(pool, g, "success_with_deliverable", eid="cf-1", at=_T0)
        await _run(pool, g, "empty_result", eid="cf-2", at=_T0)
        out = await gcg.record_close_gate_shadow(pool, g, "achieved", closure_path="direct",
                                                 owner_scope=_OWN, now=_ASOF)
        assert out["would_block"] is False and out["evidence_cause"] == gcg.C_CONFLICT
        assert (await _row(pool, g))["n_run_rows"] == 2

    async def test_unowned_goal_evidence_not_consulted(self, pool):
        # a goal with no owner + no owner_scope → cannot isolate evidence → missing/allow (Codex #6).
        g = await _goal(pool, "Identify the repo URL", owner=None)
        await _run(pool, g, "empty_result", eid="un-1", owner=_OWN)
        out = await gcg.record_close_gate_shadow(pool, g, "achieved", closure_path="direct",
                                                 owner_scope=None, now=_ASOF)
        assert out["would_block"] is False and out["evidence_cause"] == gcg.C_MISSING

    async def test_records_latest_run_at_and_effective_owner(self, pool):
        # unscoped close of an OWNED goal → evidence matched by the goal's owner + stored under it
        # (Codex #10), and latest_run_at persisted for the staleness audit (Codex #5).
        g = await _goal(pool, "Identify the deploy host", owner=_OWN)
        await _run(pool, g, "empty_result", eid="eo-1", at=_T0)
        await gcg.record_close_gate_shadow(pool, g, "achieved", closure_path="direct",
                                           owner_scope=None, now=_ASOF)
        row = await _row(pool, g)
        assert row["owner_scope"] == _OWN              # effective owner, not the None param
        assert row["latest_run_at"] == _T0 and row["would_block"] is True

    async def test_would_block_cross_tab(self, pool):
        g1 = await _goal(pool, "Identify the repo URL")
        await _run(pool, g1, "empty_result", eid="xt-1")
        await gcg.record_close_gate_shadow(pool, g1, "achieved", closure_path="direct",
                                            owner_scope=_OWN, now=_ASOF)
        g2 = await _goal(pool, "Retrieve the repo list")
        await _run(pool, g2, "success_with_deliverable", eid="xt-2")
        await gcg.record_close_gate_shadow(pool, g2, "achieved", closure_path="direct",
                                           owner_scope=_OWN, now=_ASOF)
        stats = await gcg.gate_stats(pool, owner_scope=_OWN)
        rows = {(r["task_type"], r["decision"], r["evidence_cause"]): r["n"] for r in stats}
        assert rows[(gct.LOOKUP, gcg.REDIRECT, gcg.C_ABSENT)] == 1
        assert rows[(gct.LOOKUP, gcg.ALLOW, gcg.C_SATISFIED)] == 1

    # ── Stage C ENFORCE — end-to-end through resolve_goal (real pool) ───────────────────────────────────
    def _arm_e2e(self, monkeypatch):
        for f in ("utility_plasticity_enabled", "giveup_v2_enabled", "goal_completion_shadow",
                  "goal_contracts_shadow", "goal_close_gate_shadow"):
            monkeypatch.setattr(sym_config.settings, f, False)
        monkeypatch.setattr(sym_config.settings, "goal_close_gate_enforce", True)

        async def _noviz(*a, **k):
            return None

        monkeypatch.setattr(goals_mod, "viz_emit", _noviz)

    async def test_enforce_e2e_empty_lookup_redirects_to_abandoned(self, pool, monkeypatch):
        self._arm_e2e(monkeypatch)
        g = await _goal(pool, "Identify the repository URL")
        await _run(pool, g, "empty_result", eid="enf-e2e-1")
        await goals_mod.resolve_goal(pool, g, "achieved", owner_agent=_OWN)
        async with pool.acquire() as c:
            st = await c.fetchval("SELECT status FROM symbol_goals WHERE id=$1", g)
        assert st == "abandoned"                      # achieved was redirected
        row = await _row(pool, g)
        assert row["enforced"] is True and row["would_block"] is True
        assert row["resolved_status"] == "achieved" and row["decision"] == gcg.REDIRECT
        assert row["evidence_cause"] == gcg.C_ABSENT

    async def test_enforce_e2e_swd_lookup_allows_achieved(self, pool, monkeypatch):
        self._arm_e2e(monkeypatch)
        g = await _goal(pool, "Identify the owner of the repo")
        await _run(pool, g, "success_no_deliverable", eid="enf-e2e-2")
        await goals_mod.resolve_goal(pool, g, "achieved", owner_agent=_OWN)
        async with pool.acquire() as c:
            st = await c.fetchval("SELECT status FROM symbol_goals WHERE id=$1", g)
        assert st == "achieved"                       # swd stays inconclusive → allow → achieved stands
        row = await _row(pool, g)
        assert row["enforced"] is True and row["would_block"] is False

    async def test_enforce_e2e_non_lookup_untouched(self, pool, monkeypatch):
        self._arm_e2e(monkeypatch)
        g = await _goal(pool, "Build a dashboard for the metrics")   # artifact, not a lookup
        await _run(pool, g, "empty_result", eid="enf-e2e-3")
        await goals_mod.resolve_goal(pool, g, "achieved", owner_agent=_OWN)
        async with pool.acquire() as c:
            st = await c.fetchval("SELECT status FROM symbol_goals WHERE id=$1", g)
        assert st == "achieved"                       # not gated → never redirected
        row = await _row(pool, g)
        assert row["enforced"] is True and row["would_block"] is False
