"""
A5 — revive drives -> goals.

`create_goal_from_intent` existed but was dead code; `bridge.inject_goal()` was
referenced in goals.py but never implemented. A5 wires them up: a fired drive intent
that carries a specific (targeted) concern becomes a durable, decomposable goal
(source_type='drive_intent'), deduped per concern, gated by DRIVES_CREATE_GOALS
(off → no goals created from intents). Diffuse (untargeted) pressure keeps
discharging into internal ops.
"""
import pytest
from unittest.mock import AsyncMock, MagicMock

import nmem_sym.goals as goals
from nmem_sym import config as sym_config
from nmem_sym.bridge import SymbolBridge
from nmem_sym.drives import Intent

from tests.test_bridge import make_mock_graph


def _targeted_intent():
    return Intent(
        drive_name="coherence", action="dreamstate", pressure=1.5,
        context={"reason": "resolve contradiction",
                 "target": {"key": "coherence:hypothesis:1", "description": "h1"}},
    )


# ── create_goal_from_intent (revived) ────────────────────────────

@pytest.mark.asyncio
async def test_create_goal_from_intent_sets_drive_source_and_target_key(monkeypatch):
    cg = AsyncMock(return_value=42)
    monkeypatch.setattr(goals, "create_goal", cg)
    gid = await goals.create_goal_from_intent(
        MagicMock(), MagicMock(), _targeted_intent())
    assert gid == 42
    kwargs = cg.await_args.kwargs
    assert kwargs["source_type"] == "drive_intent"
    assert kwargs["priority"] == 1.5
    assert kwargs["source_ref"]["drive"] == "coherence"
    assert kwargs["source_ref"]["target_key"] == "coherence:hypothesis:1"
    assert "resolve contradiction" in kwargs["objective"]


@pytest.mark.asyncio
async def test_create_goal_from_intent_without_target_has_no_target_key(monkeypatch):
    cg = AsyncMock(return_value=1)
    monkeypatch.setattr(goals, "create_goal", cg)
    intent = Intent(drive_name="novelty", action="explore", pressure=0.9, context={})
    await goals.create_goal_from_intent(MagicMock(), MagicMock(), intent)
    assert "target_key" not in cg.await_args.kwargs["source_ref"]


# ── bridge._maybe_create_goal_from_intent (gated + deduped) ──────

@pytest.mark.asyncio
async def test_no_goal_when_flag_off(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "drives_create_goals", False)
    cgfi = AsyncMock()
    monkeypatch.setattr(goals, "create_goal_from_intent", cgfi)
    b = SymbolBridge(make_mock_graph())
    await b._maybe_create_goal_from_intent(_targeted_intent())
    cgfi.assert_not_awaited()


@pytest.mark.asyncio
async def test_no_goal_without_target(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "drives_create_goals", True)
    monkeypatch.setattr(sym_config.settings, "goals_enabled", True)
    cgfi = AsyncMock()
    monkeypatch.setattr(goals, "create_goal_from_intent", cgfi)
    b = SymbolBridge(make_mock_graph())
    intent = Intent(drive_name="novelty", action="explore", pressure=1.0, context={})
    await b._maybe_create_goal_from_intent(intent)
    cgfi.assert_not_awaited()   # diffuse pressure doesn't spawn goals


@pytest.mark.asyncio
async def test_creates_goal_when_targeted_and_no_duplicate(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "drives_create_goals", True)
    monkeypatch.setattr(sym_config.settings, "goals_enabled", True)
    cgfi = AsyncMock()
    monkeypatch.setattr(goals, "create_goal_from_intent", cgfi)
    b = SymbolBridge(make_mock_graph())
    b._graph.pool.fetchval = AsyncMock(return_value=None)   # no existing goal
    await b._maybe_create_goal_from_intent(_targeted_intent())
    cgfi.assert_awaited_once()


@pytest.mark.asyncio
async def test_dedup_skips_when_goal_exists(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "drives_create_goals", True)
    monkeypatch.setattr(sym_config.settings, "goals_enabled", True)
    cgfi = AsyncMock()
    monkeypatch.setattr(goals, "create_goal_from_intent", cgfi)
    b = SymbolBridge(make_mock_graph())
    b._graph.pool.fetchval = AsyncMock(return_value=1)      # existing goal for concern
    await b._maybe_create_goal_from_intent(_targeted_intent())
    cgfi.assert_not_awaited()


@pytest.mark.asyncio
async def test_no_goal_when_goals_subsystem_disabled(monkeypatch):
    """Requires the goals subsystem — with GOALS_ENABLED off, no drive goal is
    created (it would be an orphan row nothing pursues, and the table may be
    absent). (Codex A5 review, P2.)"""
    monkeypatch.setattr(sym_config.settings, "drives_create_goals", True)
    monkeypatch.setattr(sym_config.settings, "goals_enabled", False)
    cgfi = AsyncMock()
    monkeypatch.setattr(goals, "create_goal_from_intent", cgfi)
    b = SymbolBridge(make_mock_graph())
    await b._maybe_create_goal_from_intent(_targeted_intent())
    cgfi.assert_not_awaited()


@pytest.mark.asyncio
async def test_handle_intent_invokes_goal_creation(monkeypatch):
    """The arbiter path (_handle_drive_intent) runs the goal-creation step."""
    b = SymbolBridge(make_mock_graph())
    seen = []

    async def fake_maybe(intent):
        seen.append(intent)

    monkeypatch.setattr(b, "_maybe_create_goal_from_intent", fake_maybe)
    # An unknown action hits the else branch (no dispatch) but still runs the
    # goal-creation step, which is invoked before action dispatch.
    intent = Intent(drive_name="coherence", action="__noop__", pressure=1.0, context={})
    await b._handle_drive_intent(intent)
    assert len(seen) == 1


# ── bridge.inject_goal (the missing public method) ───────────────

@pytest.mark.asyncio
async def test_inject_goal_none_without_graph():
    b = SymbolBridge(make_mock_graph())
    b._graph = None
    assert await b.inject_goal("do the thing") is None


@pytest.mark.asyncio
async def test_inject_goal_delegates_to_create_goal(monkeypatch):
    cg = AsyncMock(return_value=99)
    monkeypatch.setattr(goals, "create_goal", cg)
    b = SymbolBridge(make_mock_graph())
    gid = await b.inject_goal("investigate outage", priority=0.8)
    assert gid == 99
    assert cg.await_args.kwargs["objective"] == "investigate outage"
    assert cg.await_args.kwargs["priority"] == 0.8


# ── R1: recall goal-creation gated by the recall contract (design §10) ──

def _recall_intent():
    return Intent(
        drive_name="recall", action="recall", pressure=1.0,
        context={"reason": "surface memory about deploys",
                 "target": {"key": "recall:recall_query:q=deploys", "description": "deploys"}},
    )


@pytest.mark.asyncio
async def test_recall_goal_created_when_contract_on(monkeypatch):
    """R1 OVERTURNED: the recall contract flag NO LONGER gates goal creation — recall goals are
    productive (~80% verified yield), so they are created normally even with the contract on; the
    flag now governs the R4 backoff pump-gate (seed_recall), not goal suppression."""
    monkeypatch.setattr(sym_config.settings, "drives_create_goals", True)
    monkeypatch.setattr(sym_config.settings, "goals_enabled", True)
    monkeypatch.setattr(sym_config.settings, "drives_contract_recall", True)
    cgfi = AsyncMock()
    monkeypatch.setattr(goals, "create_goal_from_intent", cgfi)
    b = SymbolBridge(make_mock_graph())
    b._graph.pool.fetchval = AsyncMock(return_value=None)   # no existing goal → create
    await b._maybe_create_goal_from_intent(_recall_intent())
    cgfi.assert_awaited_once()


@pytest.mark.asyncio
async def test_recall_goal_created_when_contract_off(monkeypatch):
    """OFF = byte-identical: recall still spawns a goal (today's behaviour)."""
    monkeypatch.setattr(sym_config.settings, "drives_create_goals", True)
    monkeypatch.setattr(sym_config.settings, "goals_enabled", True)
    monkeypatch.setattr(sym_config.settings, "drives_contract_recall", False)
    cgfi = AsyncMock()
    monkeypatch.setattr(goals, "create_goal_from_intent", cgfi)
    b = SymbolBridge(make_mock_graph())
    b._graph.pool.fetchval = AsyncMock(return_value=None)   # no existing goal
    await b._maybe_create_goal_from_intent(_recall_intent())
    cgfi.assert_awaited_once()


@pytest.mark.asyncio
async def test_non_recall_goal_still_created_when_contract_on(monkeypatch):
    """The gate is recall-specific: a novelty/explore intent still spawns a goal even
    with the recall contract on."""
    monkeypatch.setattr(sym_config.settings, "drives_create_goals", True)
    monkeypatch.setattr(sym_config.settings, "goals_enabled", True)
    monkeypatch.setattr(sym_config.settings, "drives_contract_recall", True)
    cgfi = AsyncMock()
    monkeypatch.setattr(goals, "create_goal_from_intent", cgfi)
    b = SymbolBridge(make_mock_graph())
    b._graph.pool.fetchval = AsyncMock(return_value=None)
    await b._maybe_create_goal_from_intent(_targeted_intent())   # coherence/dreamstate
    cgfi.assert_awaited_once()


# ── §10/R4 recall backoff wiring (pump-gate + _do_recall ledger routing) ──────

from nmem_sym import drive_backoff as _bo  # noqa: E402


def _recall_bridge(monkeypatch):
    """A bridge with a mock recall drive + concerns, for seed_recall / _do_recall wiring tests."""
    monkeypatch.setattr(sym_config.settings, "drives_contract_recall", True)
    b = SymbolBridge(make_mock_graph())
    drive = MagicMock()
    drive.params = MagicMock(threshold=0.7, max_pressure=3.0)
    b._drives = MagicMock()
    b._drives.concerns = MagicMock()
    b._drives.drives = {"recall": drive}
    return b


@pytest.mark.asyncio
async def test_seed_recall_pump_gate_suppresses_backed_off(monkeypatch):
    b = _recall_bridge(monkeypatch)
    b._recall_backoff_suspended = {b._recall_fingerprint("find the widget"): 9e12}
    assert b.seed_recall("find the widget") is False       # suppressed
    b._drives.concerns.mirror.assert_not_called()          # pump gated — no re-seed


@pytest.mark.asyncio
async def test_seed_recall_seeds_when_not_backed_off(monkeypatch):
    b = _recall_bridge(monkeypatch)
    b._recall_backoff_suspended = {}
    assert b.seed_recall("a different query") is True
    b._drives.concerns.mirror.assert_called_once()


@pytest.mark.asyncio
async def test_do_recall_no_match_records_and_suspends(monkeypatch):
    b = SymbolBridge(make_mock_graph())
    monkeypatch.setattr(sym_config.settings, "drives_contract_recall", True)
    b._memory = MagicMock()
    b._memory.request_surface_receipt = AsyncMock(return_value=MagicMock(outcome="no_match", corpus_revision=None))
    rec = AsyncMock(return_value={"next_retry_at": 9e12})
    monkeypatch.setattr(_bo, "record_no_match", rec)
    out = await b._do_recall({"description": "empty query"})
    assert out is False
    rec.assert_awaited_once()
    assert b._recall_fingerprint("empty query") in b._recall_backoff_suspended   # pump gated now


@pytest.mark.asyncio
async def test_do_recall_surfaced_clears_backoff(monkeypatch):
    b = SymbolBridge(make_mock_graph())
    monkeypatch.setattr(sym_config.settings, "drives_contract_recall", True)
    fp = b._recall_fingerprint("hit query")
    b._recall_backoff_suspended = {fp: 9e12}
    b._memory = MagicMock()
    b._memory.request_surface_receipt = AsyncMock(return_value=MagicMock(
        outcome="surfaced", result_count=3, corpus_revision=None))   # genuine memory hit
    clr = AsyncMock()
    monkeypatch.setattr(_bo, "clear", clr)
    out = await b._do_recall({"description": "hit query"})
    assert out is True
    clr.assert_awaited_once()
    assert fp not in b._recall_backoff_suspended                                   # reopened


@pytest.mark.asyncio
async def test_do_recall_hollow_surface_treated_as_no_match(monkeypatch):
    """Measured-on-agent_m fix: a 'surfaced' receipt with 0 MEMORY results (only incidental skill
    matches) is futility FOR RECALL → treated as no_match so the hollow query backs off + gates the
    pump, instead of reading as success and re-seeding every pursuit."""
    b = SymbolBridge(make_mock_graph())
    monkeypatch.setattr(sym_config.settings, "drives_contract_recall", True)
    b._memory = MagicMock()
    b._memory.request_surface_receipt = AsyncMock(return_value=MagicMock(
        outcome="surfaced", result_count=0, skill_count=3, corpus_revision=None))
    rec = AsyncMock(return_value={"next_retry_at": 9e12})
    clr = AsyncMock()
    monkeypatch.setattr(_bo, "record_no_match", rec)
    monkeypatch.setattr(_bo, "clear", clr)
    out = await b._do_recall({"description": "hollow query"})
    assert out is False                                       # NOT a success
    rec.assert_awaited_once()                                 # recorded as no_match (backs off)
    clr.assert_not_awaited()                                  # did NOT clear as a surface
    assert b._recall_fingerprint("hollow query") in b._recall_backoff_suspended


@pytest.mark.asyncio
async def test_do_recall_unavailable_is_nonattempt_no_futility(monkeypatch):
    b = SymbolBridge(make_mock_graph())
    monkeypatch.setattr(sym_config.settings, "drives_contract_recall", True)
    b._memory = MagicMock()
    b._memory.request_surface_receipt = AsyncMock(return_value=MagicMock(outcome="unavailable", corpus_revision=None))
    rec = AsyncMock(); na = AsyncMock()
    monkeypatch.setattr(_bo, "record_no_match", rec)
    monkeypatch.setattr(_bo, "record_non_attempt", na)
    out = await b._do_recall({"description": "q"})
    assert out is False
    rec.assert_not_awaited()                               # I5: non-attempt never accrues futility
    na.assert_awaited_once()
    assert b._recall_backoff_suspended == {}               # not suspended


@pytest.mark.asyncio
async def test_refresh_suspends_backed_off_concern_from_firing(monkeypatch):
    """2b firing-eligibility (codex): the out-of-band refresh STAMPS suspended_until on a backed-off
    recall concern (excluded from aggregate/top, never decay-evicted) but PRESERVES its pressure (not
    zeroed → not evicted), and clears suspension on concerns no longer backed off."""
    from nmem_sym.concerns import Concern
    b = _recall_bridge(monkeypatch)
    backed = Concern(drive="recall", target_kind="recall_query",
                     target_ref={"query": "dead"}, description="dead query", resolve_on_action=True)
    backed.pressure = 0.72
    live = Concern(drive="recall", target_kind="recall_query",
                   target_ref={"query": "live"}, description="live query", resolve_on_action=True)
    live.pressure = 0.72
    live.suspended_until = 123.0           # previously suspended, now reopened → must be cleared
    b._drives.concerns.all = MagicMock(return_value=[backed, live])
    monkeypatch.setattr(_bo, "load_suspensions",
                        AsyncMock(return_value={b._recall_fingerprint("dead query"): 9e12}))
    await b._refresh_recall_backoff()
    assert backed.suspended_until == 9e12  # suspended from firing (preserved, not resolved)
    assert backed.pressure == 0.72         # pressure PRESERVED — not zeroed (codex: avoid eviction)
    assert live.suspended_until == 0.0     # reopened → firing-eligible again


# ── §6.4 competence contract: the capability standing-pressure projection ─────

def _competence_bridge(monkeypatch):
    from nmem_sym.drives import DriveAccumulator
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
    monkeypatch.setattr(sym_config.settings, "self_model_limitation_threshold", 0.3)
    monkeypatch.setattr(sym_config.settings, "competence_min_samples", 3)
    # §6.4 inc.3: the projection now consults the backoff ledger — default to no suspensions / a no-op
    # clear so the projection-shape tests stay focused (the backoff tests below override these).
    monkeypatch.setattr(_bo, "load_suspensions", AsyncMock(return_value={}))
    monkeypatch.setattr(_bo, "active_targets", AsyncMock(return_value=set()))
    monkeypatch.setattr(_bo, "clear", AsyncMock())
    b = SymbolBridge(make_mock_graph())
    b._drives = DriveAccumulator()
    return b


def _cap_concern(b, cap):
    from nmem_sym.concerns import concern_key
    return b._drives.concerns.get(concern_key("competence", "capability", {"capability": cap}))


@pytest.mark.asyncio
async def test_competence_projection_mints_weak_and_discharges_on_recovery(monkeypatch):
    b = _competence_bridge(monkeypatch)
    # weak capability (success < 0.3) → mint a standing is_contract competence concern
    b._graph.pool.fetch = AsyncMock(return_value=[{"capability": "decompose", "mean_task_success": 0.1}])
    await b._refresh_competence_projection()
    c = _cap_concern(b, "decompose")
    assert c is not None and c.is_contract and c.pressure > 0
    # codex P1: must NOT be resolve_on_action — only verified recovery (the projection) discharges it,
    # not an action's success (else a legacy extract/remedy 'success' false-clears it → re-mint churn).
    assert c.resolve_on_action is False
    # recovered ABOVE threshold (verified source change, I1) → authorized discharge
    b._graph.pool.fetch = AsyncMock(return_value=[{"capability": "decompose", "mean_task_success": 0.9}])
    await b._refresh_competence_projection()
    assert _cap_concern(b, "decompose") is None


@pytest.mark.asyncio
async def test_competence_projection_no_false_discharge_when_unmeasured(monkeypatch):
    b = _competence_bridge(monkeypatch)
    b._graph.pool.fetch = AsyncMock(return_value=[{"capability": "decompose", "mean_task_success": 0.1}])
    await b._refresh_competence_projection()
    assert _cap_concern(b, "decompose") is not None
    # capability stops being measured (gone / low sample) → NOT a verified recovery → preserved (I1)
    b._graph.pool.fetch = AsyncMock(return_value=[])
    await b._refresh_competence_projection()
    assert _cap_concern(b, "decompose") is not None


@pytest.mark.asyncio
async def test_competence_projection_ignores_healthy_capability(monkeypatch):
    b = _competence_bridge(monkeypatch)
    # agent_m's real case: pursue_knowledge @0.68 (> 0.3) → no competence concern (dormant)
    b._graph.pool.fetch = AsyncMock(return_value=[{"capability": "pursue_knowledge", "mean_task_success": 0.68}])
    await b._refresh_competence_projection()
    assert _cap_concern(b, "pursue_knowledge") is None


@pytest.mark.asyncio
async def test_competence_projection_dormant_on_missing_source_table(monkeypatch):
    """codex astra: self_capability_stats is created lazily, so on a fresh DB the projection's SELECT
    can hit undefined_table (42P01). That must be DORMANT (no mint, no raise, no error-counter churn),
    not a per-tick traceback — now that the contract is default-on."""
    class _UndefinedTable(Exception):
        sqlstate = "42P01"
    b = _competence_bridge(monkeypatch)
    b._graph.pool.fetch = AsyncMock(side_effect=_UndefinedTable("relation does not exist"))
    await b._refresh_competence_projection()               # must not raise
    assert _cap_concern(b, "decompose") is None            # nothing minted → dormant


@pytest.mark.asyncio
async def test_competence_projection_reraises_real_db_error(monkeypatch):
    """A NON-undefined-table DB error (e.g. connection failure) must still propagate (to _safe) — the
    missing-table swallow is scoped to 42P01 only, never a blanket except."""
    class _ConnBoom(Exception):
        sqlstate = "08006"                                 # connection_failure, not undefined_table
    b = _competence_bridge(monkeypatch)
    b._graph.pool.fetch = AsyncMock(side_effect=_ConnBoom("conn lost"))
    with pytest.raises(_ConnBoom):
        await b._refresh_competence_projection()


# ── §6.4 competence contract inc.2: action delegation to remedy ──────────────

def test_competence_contract_routes_to_improve_capability():
    """A CONTRACT competence/capability concern routes to improve_capability (remedy); a non-contract
    one keeps the legacy EXTRACT route (byte-identical off)."""
    from nmem_sym.relief import select_relief_action
    from nmem_sym.concerns import Concern
    c = Concern(drive="competence", target_kind="capability",
                target_ref={"capability": "decompose"}, description="weak")
    c.is_contract = True
    assert select_relief_action("competence", c).action == "improve_capability"
    c.is_contract = False
    assert select_relief_action("competence", c).action == "extract"


@pytest.mark.asyncio
async def test_do_improve_capability_delegates_to_remedy(monkeypatch):
    from nmem_sym.drives import Intent
    import nmem_sym.remedy as remedy
    monkeypatch.setattr(sym_config.settings, "competence_benefit_scale", 2.0)
    b = SymbolBridge(make_mock_graph())
    seen = {}

    async def fake_remedy(pool, embedder, *, backends, model, agent_id, capability,
                          reason="competence", benefit_floor=0.0, timeout_s=8.0):
        seen.update(capability=capability, reason=reason, benefit_floor=benefit_floor)
        return "workaround:" + capability
    monkeypatch.setattr(remedy, "apply_capability_remedy", fake_remedy)
    monkeypatch.setattr(_bo, "record_no_match", AsyncMock(return_value={}))  # inc.3: isolate the delegation
    intent = Intent(drive_name="competence", action="improve_capability", pressure=0.9,
                    context={"target": {"ref": {"capability": "decompose"}}})
    assert await b._do_improve_capability(intent) is True
    assert seen["capability"] == "decompose" and seen["reason"] == "competence"
    assert abs(seen["benefit_floor"] - 1.8) < 1e-6          # pressure 0.9 * scale 2.0


@pytest.mark.asyncio
async def test_improve_capability_intent_skips_redundant_goal(monkeypatch):
    from nmem_sym.drives import Intent
    import nmem_sym.goals as goals
    monkeypatch.setattr(sym_config.settings, "drives_create_goals", True)
    monkeypatch.setattr(sym_config.settings, "goals_enabled", True)
    cgfi = AsyncMock()
    monkeypatch.setattr(goals, "create_goal_from_intent", cgfi)
    b = SymbolBridge(make_mock_graph())
    intent = Intent(drive_name="competence", action="improve_capability", pressure=0.9,
                    context={"target": {"key": "competence:capability:x", "ref": {"capability": "x"}}})
    await b._maybe_create_goal_from_intent(intent)
    cgfi.assert_not_awaited()                               # remedy emits its own goals; no sandbox dup


# ── §6.4 competence contract inc.3: remedy-attempt backoff (R4 analogue) ──────

@pytest.mark.asyncio
async def test_improve_capability_records_backoff_attempt(monkeypatch):
    """The firing IS the attempt: a real remedy response accrues exponential futility (record_no_match)
    and stamps the in-memory suspension so the concern stops re-firing until next_retry_at."""
    from nmem_sym.drives import Intent
    import nmem_sym.remedy as remedy
    b = SymbolBridge(make_mock_graph())
    monkeypatch.setattr(remedy, "apply_capability_remedy", AsyncMock(return_value="workaround:other"))
    rec = AsyncMock(return_value={"next_retry_at": 9e12}); na = AsyncMock()
    monkeypatch.setattr(_bo, "record_no_match", rec)
    monkeypatch.setattr(_bo, "record_non_attempt", na)
    intent = Intent(drive_name="competence", action="improve_capability", pressure=0.9,
                    context={"target": {"ref": {"capability": "decompose"}}})
    await b._do_improve_capability(intent)
    rec.assert_awaited_once()
    na.assert_not_awaited()
    assert b._competence_backoff_suspended["decompose"] == 9e12


@pytest.mark.asyncio
async def test_improve_capability_non_attempt_no_futility(monkeypatch):
    """I5: 'pending' (a remedy already in flight) never accrues futility — only an admission delay on
    an existing row (record_non_attempt), and it does NOT suspend from nothing."""
    from nmem_sym.drives import Intent
    import nmem_sym.remedy as remedy
    b = SymbolBridge(make_mock_graph())
    monkeypatch.setattr(remedy, "apply_capability_remedy", AsyncMock(return_value="pending"))
    rec = AsyncMock(); na = AsyncMock()
    monkeypatch.setattr(_bo, "record_no_match", rec)
    monkeypatch.setattr(_bo, "record_non_attempt", na)
    intent = Intent(drive_name="competence", action="improve_capability", pressure=0.9,
                    context={"target": {"ref": {"capability": "decompose"}}})
    await b._do_improve_capability(intent)
    rec.assert_not_awaited()                               # no futility for a non-attempt (I5)
    na.assert_awaited_once()
    assert b._competence_backoff_suspended == {}


@pytest.mark.asyncio
async def test_competence_projection_suspends_and_reopens(monkeypatch):
    """A backed-off capability's concern is STAMPED suspended_until (excluded from firing, preserved —
    not resolved); when the ledger no longer suspends it, the stamp clears → firing-eligible again."""
    b = _competence_bridge(monkeypatch)
    b._graph.pool.fetch = AsyncMock(return_value=[{"capability": "decompose", "mean_task_success": 0.1}])
    await b._refresh_competence_projection()
    assert _cap_concern(b, "decompose") is not None
    # ledger now suspends this capability → projection stamps suspended_until (preserved, not resolved)
    monkeypatch.setattr(_bo, "load_suspensions", AsyncMock(return_value={"decompose": 9e12}))
    await b._refresh_competence_projection()
    assert _cap_concern(b, "decompose").suspended_until == 9e12
    # backoff expired (no longer suspended) → stamp cleared → firing-eligible again
    monkeypatch.setattr(_bo, "load_suspensions", AsyncMock(return_value={}))
    await b._refresh_competence_projection()
    assert _cap_concern(b, "decompose").suspended_until == 0.0


@pytest.mark.asyncio
async def test_competence_recovery_clears_backoff_row(monkeypatch):
    """A verified recovery discharges the concern AND clears its ledger row (a real recovery
    transition — so a future re-weakening starts backoff fresh, not mid-exponent)."""
    b = _competence_bridge(monkeypatch)
    b._graph.pool.fetch = AsyncMock(return_value=[{"capability": "decompose", "mean_task_success": 0.1}])
    await b._refresh_competence_projection()
    clr = AsyncMock(); monkeypatch.setattr(_bo, "clear", clr)
    # the recovered capability still has a ledger row → source-driven clear fires (even if no concern)
    monkeypatch.setattr(_bo, "active_targets", AsyncMock(return_value={"decompose"}))
    b._graph.pool.fetch = AsyncMock(return_value=[{"capability": "decompose", "mean_task_success": 0.9}])
    await b._refresh_competence_projection()
    assert _cap_concern(b, "decompose") is None            # discharged (I1 verified recovery)
    clr.assert_awaited_once()                              # ledger row cleared


@pytest.mark.asyncio
async def test_competence_backoff_cleared_on_recovery_without_concern(monkeypatch):
    """codex astra P2: after a restart, a capability that already measures healthy has NO weak concern
    re-minted, yet its stale backoff row must still be cleared (driven by the source measurements) so a
    later re-weakening starts the exponent fresh."""
    b = _competence_bridge(monkeypatch)
    clr = AsyncMock(); monkeypatch.setattr(_bo, "clear", clr)
    monkeypatch.setattr(_bo, "active_targets", AsyncMock(return_value={"decompose"}))
    # healthy measurement, no prior concern in memory (fresh process)
    b._graph.pool.fetch = AsyncMock(return_value=[{"capability": "decompose", "mean_task_success": 0.9}])
    await b._refresh_competence_projection()
    assert _cap_concern(b, "decompose") is None            # no weak concern minted
    clr.assert_awaited_once()                              # but the stale ledger row IS cleared


@pytest.mark.asyncio
async def test_do_recall_flag_off_uses_legacy_bool(monkeypatch):
    b = SymbolBridge(make_mock_graph())
    monkeypatch.setattr(sym_config.settings, "drives_contract_recall", False)
    b._memory = MagicMock()
    b._memory.request_surface = AsyncMock(return_value=True)
    b._memory.request_surface_receipt = AsyncMock(side_effect=AssertionError("receipt path used with flag OFF"))
    out = await b._do_recall({"description": "q"})
    assert out is True
    b._memory.request_surface.assert_awaited_once()        # byte-identical legacy path


# ── T123 lever B (a) — producer suppression of a GIVEN-UP topic ───────────────────

def _recall_topic_intent():
    return Intent(
        drive_name="recall", action="recall", pressure=1.4,
        context={"reason": "find AGENT_A config",
                 "target": {"key": "recall:recall_query:signal=1", "kind": "recall_query",
                            "activation": "locate the AGENT_A configuration file"}},
    )


def _prime_producer(monkeypatch, *, giveup_enabled):
    monkeypatch.setattr(sym_config.settings, "drives_create_goals", True)
    monkeypatch.setattr(sym_config.settings, "goals_enabled", True)
    monkeypatch.setattr(sym_config.settings, "capability_giveup_enabled", giveup_enabled)
    # take the reinforce/enrich branches out of the way so the test isolates the suppression gate
    monkeypatch.setattr(sym_config.settings, "goal_reinforce_similarity", 1.0)
    monkeypatch.setattr(sym_config.settings, "drives_goal_llm_enrich", False)


@pytest.mark.asyncio
async def test_giveup_suppresses_given_up_topic(monkeypatch):
    _prime_producer(monkeypatch, giveup_enabled=True)
    from nmem_sym import giveup as gv
    seen = {}

    async def _yes(pool, *, owner, topic_emb, threshold):
        seen["threshold"] = threshold
        return (True, "auth:github")

    monkeypatch.setattr(gv, "is_topic_given_up", _yes)
    cgfi = AsyncMock()
    monkeypatch.setattr(goals, "create_goal_from_intent", cgfi)
    b = SymbolBridge(make_mock_graph())
    b._graph.pool.fetchval = AsyncMock(return_value=None)   # no existing dup → would otherwise create
    await b._maybe_create_goal_from_intent(_recall_topic_intent())
    cgfi.assert_not_awaited()                                # SUPPRESSED at the producer
    assert seen["threshold"] == 0.9


@pytest.mark.asyncio
async def test_giveup_allows_non_given_up_topic(monkeypatch):
    _prime_producer(monkeypatch, giveup_enabled=True)
    from nmem_sym import giveup as gv

    async def _no(pool, *, owner, topic_emb, threshold):
        return (False, None)

    monkeypatch.setattr(gv, "is_topic_given_up", _no)
    cgfi = AsyncMock()
    monkeypatch.setattr(goals, "create_goal_from_intent", cgfi)
    b = SymbolBridge(make_mock_graph())
    b._graph.pool.fetchval = AsyncMock(return_value=None)
    await b._maybe_create_goal_from_intent(_recall_topic_intent())
    cgfi.assert_awaited_once()                               # not given up → normal creation


@pytest.mark.asyncio
async def test_giveup_disabled_never_consults_store(monkeypatch):
    _prime_producer(monkeypatch, giveup_enabled=False)
    from nmem_sym import giveup as gv
    consulted = {"n": 0}

    async def _spy(pool, *, owner, topic_emb, threshold):
        consulted["n"] += 1
        return (True, "auth:github")

    monkeypatch.setattr(gv, "is_topic_given_up", _spy)
    cgfi = AsyncMock()
    monkeypatch.setattr(goals, "create_goal_from_intent", cgfi)
    b = SymbolBridge(make_mock_graph())
    b._graph.pool.fetchval = AsyncMock(return_value=None)
    await b._maybe_create_goal_from_intent(_recall_topic_intent())
    assert consulted["n"] == 0                               # gate inert when flag off
    cgfi.assert_awaited_once()


# ── quest commitment kernel K0a — SHADOW observatory wiring on the drive-intent producer ──────────
# The observatory's own recording is unit-tested in test_quest_observatory.py; these pin that the
# PRODUCER calls it at the right proposal/decision points with the right outcome, and that OFF mints
# no proposal_id (so every schedule_* no-ops → byte-identical).

@pytest.mark.asyncio
async def test_observatory_captures_mint(monkeypatch):
    from nmem_sym import quest_observatory as qobs
    monkeypatch.setattr(sym_config.settings, "drives_create_goals", True)
    monkeypatch.setattr(sym_config.settings, "goals_enabled", True)
    monkeypatch.setattr(sym_config.settings, "quest_kernel_shadow", True)
    cand = MagicMock()
    monkeypatch.setattr(qobs, "schedule_candidate", cand)
    cgfi = AsyncMock(return_value=42)
    monkeypatch.setattr(goals, "create_goal_from_intent", cgfi)
    b = SymbolBridge(make_mock_graph())
    b._graph.pool.fetchval = AsyncMock(return_value=None)   # no existing → falls through to mint
    await b._maybe_create_goal_from_intent(_targeted_intent())

    cand.assert_called_once()
    pid = cand.call_args.args[1]
    assert pid is not None                                  # a proposal_id was minted (flag on)
    assert cand.call_args.kwargs["producer"] == "drive_intent"
    # the mint DECISION is owned by create_goal — the bridge threads the pid so it's recorded there
    cgfi.assert_awaited_once()
    assert cgfi.await_args.kwargs["proposal_id"] == pid


@pytest.mark.asyncio
async def test_observatory_captures_dedup(monkeypatch):
    from nmem_sym import quest_observatory as qobs
    monkeypatch.setattr(sym_config.settings, "drives_create_goals", True)
    monkeypatch.setattr(sym_config.settings, "goals_enabled", True)
    monkeypatch.setattr(sym_config.settings, "quest_kernel_shadow", True)
    cand, dec = MagicMock(), MagicMock()
    monkeypatch.setattr(qobs, "schedule_candidate", cand)
    monkeypatch.setattr(qobs, "schedule_decision", dec)
    cgfi = AsyncMock()
    monkeypatch.setattr(goals, "create_goal_from_intent", cgfi)
    b = SymbolBridge(make_mock_graph())
    b._graph.pool.fetchval = AsyncMock(return_value=7)      # existing → exact-key dedup
    await b._maybe_create_goal_from_intent(_targeted_intent())

    cand.assert_called_once()
    dec.assert_called_once()
    assert dec.call_args.kwargs["legacy_outcome"] == "deduped"
    assert dec.call_args.kwargs["legacy_detail"]["deduped_to"] == 7
    cgfi.assert_not_awaited()                                # deduped → no mint


@pytest.mark.asyncio
async def test_observatory_off_mints_no_proposal_id(monkeypatch):
    # Flag OFF: the producer still calls schedule_* (they self-guard), but with proposal_id=None,
    # so every observation no-ops → byte-identical. Assert the id threaded through is None.
    from nmem_sym import quest_observatory as qobs
    monkeypatch.setattr(sym_config.settings, "drives_create_goals", True)
    monkeypatch.setattr(sym_config.settings, "goals_enabled", True)
    monkeypatch.setattr(sym_config.settings, "quest_kernel_shadow", False)
    cand = MagicMock()
    monkeypatch.setattr(qobs, "schedule_candidate", cand)
    cgfi = AsyncMock(return_value=42)
    monkeypatch.setattr(goals, "create_goal_from_intent", cgfi)
    b = SymbolBridge(make_mock_graph())
    b._graph.pool.fetchval = AsyncMock(return_value=None)
    await b._maybe_create_goal_from_intent(_targeted_intent())

    cand.assert_not_called()                                # off → observer arg-construction never runs
    assert cgfi.await_args.kwargs["proposal_id"] is None    # threaded None → create_goal no-ops


@pytest.mark.asyncio
async def test_observatory_off_pressure_none_does_not_raise(monkeypatch):
    # P1 regression: observer arg-construction must not run when off (a None-pressure intent must not
    # raise in the capture path that the legacy exact-key dedup never touched).
    monkeypatch.setattr(sym_config.settings, "drives_create_goals", True)
    monkeypatch.setattr(sym_config.settings, "goals_enabled", True)
    monkeypatch.setattr(sym_config.settings, "quest_kernel_shadow", False)
    cgfi = AsyncMock(return_value=42)
    monkeypatch.setattr(goals, "create_goal_from_intent", cgfi)
    b = SymbolBridge(make_mock_graph())
    b._graph.pool.fetchval = AsyncMock(return_value=None)
    intent = Intent(drive_name="coherence", action="dreamstate", pressure=None,
                    context={"reason": "r", "target": {"key": "k", "description": "d"}})
    await b._maybe_create_goal_from_intent(intent)   # must not raise
    cgfi.assert_awaited_once()
