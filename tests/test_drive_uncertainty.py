"""Phase-1 Uncertainty — the standardized full loop (intake → action → discharge).

`_design/drives-feed-discharge-map.md` §5 uncertainty verdict + §9.2 per-drive template. This
module is the drive's own test surface (the shared registry/guard tests live elsewhere):

  • INTAKE   — the temporal speculation-backlog sweep converts the standing low-confidence
               hypothesis reservoir into TARGETED `speculation` concerns (so diffuse verify becomes
               targeted); the concern mints from the live `temporal.speculation_backlog` feed. The
               overdue-prediction concern still mints.
  • DISCHARGE— a targeted verify discharges ONLY on a committed grounding verdict (a prediction
               resolved / a speculative hypothesis grounded|disputed), never on the LLM abductive
               FEED (Law 6) — enforced both by the honest handler strength AND the registered
               GROUNDING_VERDICT_PREDICATE.
  • HONEST-0 — a verify that grounds nothing (prediction still pending / no evidence to transition a
               hypothesis / diffuse) reports 0.0; a diffuse verify never escalates to dreamstate.
  • BACKOFF  — a no-verdict verify accrues drive_backoff futility + suspends the target's firing
               (Law 5), gated by drives_contract_uncertainty.
  • SETPOINT — uncertainty carries an absolute arbitration setpoint (§7.3a).
"""
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from nmem_sym import config as sym_config
from nmem_sym import drive_registry as reg
from nmem_sym import drive_backoff
from nmem_sym.concerns import concern_key
from nmem_sym.drives import DriveAccumulator
from nmem_sym.bridge import SymbolBridge
from nmem_sym.hypothesis import HypothesisGroundingStats
from nmem_sym.prediction import GroundingStats
from nmem_sym.temporal import TemporalAwareness

from tests.test_bridge import make_mock_graph


# ── Fixtures / helpers ────────────────────────────────────────────────────────

@pytest.fixture
def concerns_acc(monkeypatch):
    """A DriveAccumulator with the concern store live (concerns_enabled is read at __init__)."""
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
    return DriveAccumulator()


def _uncertainty_bridge(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    bridge = SymbolBridge(make_mock_graph())
    bridge._drives = DriveAccumulator()
    return bridge


def _mint(bridge, target_kind, ref, *, amount=0.15):
    return bridge._drives.concerns.reinforce(
        "uncertainty", target_kind, ref, amount, f"{target_kind} {ref}", 3.0)


# ── SETPOINT (§7.3a, absolute) ────────────────────────────────────────────────

def test_uncertainty_has_absolute_setpoint(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "uncertainty_setpoint", 1.5)
    assert reg.setpoint_for("uncertainty") == pytest.approx(1.5)


def test_uncertainty_setpoint_is_live_from_config(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "uncertainty_setpoint", 2.2)
    assert reg.setpoint_for("uncertainty") == pytest.approx(2.2)


def test_arbitration_caps_uncertainty_at_setpoint(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "uncertainty_setpoint", 1.5)
    acc = DriveAccumulator()
    drive = acc.drives["uncertainty"]                 # threshold 0.9, max 3.0
    assert acc._arbitration_cap("uncertainty", drive) == pytest.approx(1.5)
    # A degenerate setpoint (>= max_pressure) falls back to no cap.
    monkeypatch.setattr(sym_config.settings, "uncertainty_setpoint", 3.0)
    assert acc._arbitration_cap("uncertainty", drive) == pytest.approx(drive.params.max_pressure)


# ── INTAKE — the reservoir becomes TARGETED concerns ──────────────────────────

def test_speculation_backlog_event_mints_targeted_concern(concerns_acc):
    """The live `temporal.speculation_backlog` feed mints an object-bound uncertainty concern keyed
    on the hypothesis (diffuse verify → targeted verify)."""
    concerns_acc.on_event({"type": "temporal.speculation_backlog",
                           "data": {"hypothesis_id": 7, "description": "why does X hold?"}})
    c = concerns_acc.concerns.get(concern_key("uncertainty", "speculation", {"hypothesis_id": 7}))
    assert c is not None
    assert c.drive == "uncertainty" and c.target_kind == "speculation"
    assert c.pressure > 0.0


def test_speculation_feed_is_concern_only_no_diffuse_double_count(concerns_acc):
    """The reservoir must not ALSO add un-dischargeable diffuse pressure — the feed is concern-only,
    so the diffuse uncertainty scalar stays flat while the concern carries the pressure."""
    before = concerns_acc.drives["uncertainty"].pressure
    concerns_acc.on_event({"type": "temporal.speculation_backlog",
                           "data": {"hypothesis_id": 9, "description": "h"}})
    assert concerns_acc.drives["uncertainty"].pressure == pytest.approx(before)


def test_prediction_overdue_still_mints_targeted_concern(concerns_acc):
    concerns_acc.on_event({"type": "temporal.prediction_overdue",
                           "data": {"prediction_id": 3}})
    assert concerns_acc.concerns.get(
        concern_key("uncertainty", "prediction", {"prediction_id": 3})) is not None


@pytest.mark.asyncio
async def test_temporal_sweep_emits_speculation_targets_when_enabled(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "uncertainty_speculation_backlog", True)
    monkeypatch.setattr(sym_config.settings, "uncertainty_speculation_max_concerns", 5)
    ta = TemporalAwareness()
    captured: list[dict] = []
    drives = MagicMock()
    drives.on_event = lambda e: captured.append(e)
    pool = AsyncMock()
    pool.fetch = AsyncMock(return_value=[
        {"id": 1, "description": "h1", "confidence": 0.1},
        {"id": 2, "description": "h2", "confidence": 0.3},
    ])
    await ta._check_speculation_backlog(pool, drives)
    assert [e["type"] for e in captured] == ["temporal.speculation_backlog"] * 2
    assert {e["data"]["hypothesis_id"] for e in captured} == {1, 2}


@pytest.mark.asyncio
async def test_temporal_sweep_inert_when_disabled(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "uncertainty_speculation_backlog", False)
    ta = TemporalAwareness()
    captured: list[dict] = []
    drives = MagicMock()
    drives.on_event = lambda e: captured.append(e)
    pool = AsyncMock()
    pool.fetch = AsyncMock(return_value=[{"id": 1, "description": "h", "confidence": 0.1}])
    await ta._check_speculation_backlog(pool, drives)
    assert captured == []
    pool.fetch.assert_not_awaited()


# ── DISCHARGE — genuine, gated on the grounding verdict ───────────────────────

@pytest.mark.asyncio
async def test_prediction_verify_discharges_on_resolution(monkeypatch):
    """A prediction that reaches a terminal verdict → full discharge + the bound concern resolves."""
    monkeypatch.setattr(sym_config.settings, "prediction_deadline_resolution", True)
    bridge = _uncertainty_bridge(monkeypatch)
    bridge._prediction_plugin = MagicMock()
    bridge._prediction_plugin.ground_predictions = AsyncMock(
        return_value=GroundingStats(checked=1, confirmed=1))
    bridge._graph.pool.fetchval = AsyncMock(return_value=False)   # status != 'pending' → resolved
    _mint(bridge, "prediction", {"prediction_id": 5})
    result = await bridge._do_verification({"kind": "prediction", "ref": {"prediction_id": 5}})
    assert result == 1.0
    assert bridge._drives.concerns.get(
        concern_key("uncertainty", "prediction", {"prediction_id": 5})) is None


@pytest.mark.asyncio
async def test_prediction_verify_honest_zero_when_still_pending(monkeypatch):
    """Grounding ran but the prediction is STILL pending — no source-state transition → honest 0.0
    (the pre-Phase-1 None→1.0 false discharge is fixed) and the concern persists."""
    bridge = _uncertainty_bridge(monkeypatch)
    bridge._prediction_plugin = MagicMock()
    bridge._prediction_plugin.ground_predictions = AsyncMock(return_value=GroundingStats(checked=1))
    bridge._graph.pool.fetchval = AsyncMock(return_value=True)    # still 'pending'
    _mint(bridge, "prediction", {"prediction_id": 5})
    result = await bridge._do_verification({"kind": "prediction", "ref": {"prediction_id": 5}})
    assert result == 0.0
    assert bridge._drives.concerns.get(
        concern_key("uncertainty", "prediction", {"prediction_id": 5})) is not None


@pytest.mark.asyncio
async def test_prediction_verify_honest_zero_without_plugin(monkeypatch):
    """No prediction plugin wired → nothing grounded → honest 0.0 (never a phantom full discharge)."""
    bridge = _uncertainty_bridge(monkeypatch)
    bridge._prediction_plugin = None
    result = await bridge._do_verification({"kind": "prediction", "ref": {"prediction_id": 5}})
    assert result == 0.0


@pytest.mark.asyncio
async def test_speculation_verify_discharges_on_grounding_verdict(monkeypatch):
    """A speculative hypothesis that the deterministic watcher transitions (grounded/disputed) →
    full discharge + the bound concern resolves. No LLM feed on the discharge path."""
    bridge = _uncertainty_bridge(monkeypatch)
    trig = AsyncMock()
    bridge._trigger_abductive_for_disputed = trig
    monkeypatch.setattr("nmem_sym.hypothesis.auto_ground_hypotheses",
                        AsyncMock(return_value=HypothesisGroundingStats(checked=1, confirmed=1)))
    _mint(bridge, "speculation", {"hypothesis_id": 42})
    result = await bridge._do_verification({"kind": "speculation", "ref": {"hypothesis_id": 42}})
    assert result == 1.0
    trig.assert_not_awaited()                                    # speculation uses NO abductive feed
    assert bridge._drives.concerns.get(
        concern_key("uncertainty", "speculation", {"hypothesis_id": 42})) is None


@pytest.mark.asyncio
async def test_speculation_verify_honest_zero_without_verdict(monkeypatch):
    """Grounding ran but committed no transition (still speculative, no new evidence) → honest 0.0,
    concern persists (pressure survives, re-fires later — evidence may arrive)."""
    bridge = _uncertainty_bridge(monkeypatch)
    monkeypatch.setattr("nmem_sym.hypothesis.auto_ground_hypotheses",
                        AsyncMock(return_value=HypothesisGroundingStats(checked=1, skipped_no_evidence=1)))
    _mint(bridge, "speculation", {"hypothesis_id": 42})
    result = await bridge._do_verification({"kind": "speculation", "ref": {"hypothesis_id": 42}})
    assert result == 0.0
    assert bridge._drives.concerns.get(
        concern_key("uncertainty", "speculation", {"hypothesis_id": 42})) is not None


@pytest.mark.asyncio
async def test_diffuse_verify_honest_zero_no_dreamstate(monkeypatch):
    """A diffuse verify (no target) with low-confidence hypotheses present, engine on, reports 0.0
    and does NOT escalate to the generative dreamstate (Law 6)."""
    monkeypatch.setattr(sym_config.settings, "drives_relief_engine", True)
    bridge = _uncertainty_bridge(monkeypatch)
    bridge._graph.pool.fetchval = AsyncMock(return_value=5)
    dreamstate_spy = AsyncMock()
    bridge._do_dreamstate = dreamstate_spy
    result = await bridge._do_verification(None)
    assert result == 0.0
    dreamstate_spy.assert_not_awaited()


@pytest.mark.asyncio
async def test_diffuse_infogain_verify_tests_the_selected_claim(monkeypatch):
    """T062: a diffuse info-gain verify must not just FEED explanations for the chosen
    discriminating hypothesis — it must TEST it. When grounding commits a verdict the diffuse
    verify discharges (1.0); the abductive feed still runs first (feed + test)."""
    monkeypatch.setattr(sym_config.settings, "hypothesis_posterior_enabled", True)
    monkeypatch.setattr("nmem_sym.hypothesis.select_discriminating_experiment",
                        AsyncMock(return_value=42))
    ground = AsyncMock(return_value=HypothesisGroundingStats(checked=1, confirmed=1))
    monkeypatch.setattr("nmem_sym.hypothesis.auto_ground_hypotheses", ground)
    bridge = _uncertainty_bridge(monkeypatch)
    trig = AsyncMock()
    bridge._trigger_abductive_for_disputed = trig

    result = await bridge._do_verification(None)

    assert result == 1.0                                          # real verdict → honest discharge
    trig.assert_awaited_once()                                    # FEED still runs
    assert trig.await_args.args[0] == {"hypothesis_id": 42}
    ground.assert_awaited_once()                                  # and the selected claim is TESTED
    assert ground.await_args.kwargs["hypothesis_ids"] == [42]


@pytest.mark.asyncio
async def test_diffuse_infogain_verify_honest_zero_without_verdict(monkeypatch):
    """T062: the selected claim is tested but grounding commits no transition → honest 0.0
    (diffuse pressure persists), and the claim was actually grounded (not merely fed)."""
    monkeypatch.setattr(sym_config.settings, "hypothesis_posterior_enabled", True)
    monkeypatch.setattr("nmem_sym.hypothesis.select_discriminating_experiment",
                        AsyncMock(return_value=7))
    ground = AsyncMock(return_value=HypothesisGroundingStats(checked=1, skipped_no_evidence=1))
    monkeypatch.setattr("nmem_sym.hypothesis.auto_ground_hypotheses", ground)
    bridge = _uncertainty_bridge(monkeypatch)
    bridge._trigger_abductive_for_disputed = AsyncMock()

    result = await bridge._do_verification(None)

    assert result == 0.0
    ground.assert_awaited_once()
    assert ground.await_args.kwargs["hypothesis_ids"] == [7]


# ── BACKOFF (Law 5) — no-verdict accrues futility + suspends the target ───────

@pytest.mark.asyncio
async def test_no_verdict_verify_accrues_backoff_and_suspends(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "drives_contract_uncertainty", True)
    retry = datetime(2999, 1, 1, tzinfo=timezone.utc)
    rec = AsyncMock(return_value={"next_retry_at": retry})
    monkeypatch.setattr(drive_backoff, "record_no_match", rec)
    bridge = _uncertainty_bridge(monkeypatch)
    bridge._prediction_plugin = MagicMock()
    bridge._prediction_plugin.ground_predictions = AsyncMock(return_value=GroundingStats(checked=1))
    bridge._graph.pool.fetchval = AsyncMock(return_value=True)    # still pending → no verdict
    c = _mint(bridge, "prediction", {"prediction_id": 5})
    result = await bridge._do_verification({"kind": "prediction", "ref": {"prediction_id": 5}})
    assert result == 0.0
    rec.assert_awaited_once()
    assert rec.await_args.kwargs["target_kind"] == "prediction"
    assert rec.await_args.kwargs["target_fingerprint"] == "5"
    assert c.suspended_until == pytest.approx(retry.timestamp())  # excluded from firing until retry
    assert c.is_suspended(retry.timestamp() - 1)


@pytest.mark.asyncio
async def test_verdict_clears_backoff(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "drives_contract_uncertainty", True)
    clear = AsyncMock()
    monkeypatch.setattr(drive_backoff, "clear", clear)
    bridge = _uncertainty_bridge(monkeypatch)
    bridge._prediction_plugin = MagicMock()
    bridge._prediction_plugin.ground_predictions = AsyncMock(
        return_value=GroundingStats(checked=1, confirmed=1))
    bridge._graph.pool.fetchval = AsyncMock(return_value=False)   # resolved → verdict
    _mint(bridge, "prediction", {"prediction_id": 5})
    result = await bridge._do_verification({"kind": "prediction", "ref": {"prediction_id": 5}})
    assert result == 1.0
    clear.assert_awaited_once()


@pytest.mark.asyncio
async def test_backoff_inert_when_contract_flag_off(monkeypatch):
    """Default (flag off): honest-0 still holds but NO ledger write / suspension (byte-identical)."""
    monkeypatch.setattr(sym_config.settings, "drives_contract_uncertainty", False)
    rec = AsyncMock()
    monkeypatch.setattr(drive_backoff, "record_no_match", rec)
    bridge = _uncertainty_bridge(monkeypatch)
    bridge._prediction_plugin = MagicMock()
    bridge._prediction_plugin.ground_predictions = AsyncMock(return_value=GroundingStats(checked=1))
    bridge._graph.pool.fetchval = AsyncMock(return_value=True)
    c = _mint(bridge, "prediction", {"prediction_id": 5})
    result = await bridge._do_verification({"kind": "prediction", "ref": {"prediction_id": 5}})
    assert result == 0.0
    rec.assert_not_awaited()
    assert c.suspended_until == 0.0


# ── PREDICATE — the registered grounding-verdict authority (Law 1/6) ──────────

def test_grounding_verdict_predicate_is_binary():
    p = reg.GROUNDING_VERDICT_PREDICATE
    assert p.evaluate(reported=1.0) == 1.0
    assert p.evaluate(reported=0.6) == 0.0      # no partial phantom — only a committed verdict
    assert p.evaluate(reported=0.0) == 0.0
    assert p.evaluate(reported=float("nan")) == 0.0   # non-finite never a false full discharge


def test_authorize_discharge_routes_uncertainty_through_predicate():
    # A committed verdict (reported 1.0) authorizes full discharge …
    assert reg.authorize_discharge("uncertainty", "prediction", 1.0) == 1.0
    assert reg.authorize_discharge("uncertainty", "speculation", 1.0) == 1.0
    # … while a non-verdict signal is floored to 0.0 for BOTH verify target kinds.
    assert reg.authorize_discharge("uncertainty", "prediction", 0.5) == 0.0
    assert reg.authorize_discharge("uncertainty", "speculation", 0.5) == 0.0
    # A diffuse firing (target_kind None) is returned verbatim (no predicate).
    assert reg.authorize_discharge("uncertainty", None, 0.5) == 0.5


def test_uncertainty_predicates_registered_for_both_verify_kinds():
    spec = reg.DRIVE_REGISTRY["uncertainty"]
    assert set(spec.outcome_predicates) == {"prediction", "speculation"}
    assert spec.has_outcome_predicate and spec.llm_feed_action   # LLM feeds, predicate discharges


# ── D4: GIVE UP — the terminal `unfalsified` verdict (design §17) ────────────
# Backoff answers "how soon may I retry?"; nothing answered "should I stop?". An UNFALSIFIABLE
# hypothesis can never produce a grounding verdict, so its concern can never discharge and its
# pressure never releases — infinite by construction. Measured on michelle: six such speculations
# pinned uncertainty at max pressure and minted one dead goal 225 times.

def _giveup_bridge(monkeypatch, attempts_recorded, limit=3):
    monkeypatch.setattr(sym_config.settings, "drives_contract_uncertainty", True)
    monkeypatch.setattr(sym_config.settings, "uncertainty_giveup_attempts", limit)
    monkeypatch.setattr(drive_backoff, "record_no_match",
                        AsyncMock(return_value={"next_retry_at": None,
                                                "no_result_count": attempts_recorded}))
    b = _uncertainty_bridge(monkeypatch)
    b._prediction_plugin = None
    return b


async def _verify_speculation(bridge, monkeypatch, hyp_id=7):
    """Grounding RAN and committed nothing — the no-verdict case that accrues futility."""
    monkeypatch.setattr("nmem_sym.hypothesis.auto_ground_hypotheses",
                        AsyncMock(return_value=HypothesisGroundingStats(
                            checked=1, skipped_no_evidence=1)))
    return await bridge._do_verification(
        {"kind": "speculation", "ref": {"hypothesis_id": hyp_id}})


@pytest.mark.asyncio
async def test_gives_up_after_the_configured_attempts(monkeypatch):
    b = _giveup_bridge(monkeypatch, attempts_recorded=3, limit=3)
    b._graph.pool.execute = AsyncMock(return_value="UPDATE 1")
    verdict = AsyncMock(return_value=True)
    monkeypatch.setattr("nmem_sym.hypothesis.record_verdict", verdict)
    clear = AsyncMock()
    monkeypatch.setattr(drive_backoff, "clear", clear)
    c = _mint(b, "speculation", {"hypothesis_id": 7})

    await _verify_speculation(b, monkeypatch)

    sql = b._graph.pool.execute.await_args.args[0]
    assert "status = 'unfalsified'" in sql, (
        "the terminal status must BE the verdict word: record_verdicts_bulk ledgers only "
        "`AND h.status = $2`, so any other status silently writes no ledger row")
    assert "status = 'speculative'" in sql, (
        "the archive must be guarded on the current status, or a concurrent grounding is clobbered")
    verdict.assert_awaited_once()
    assert verdict.await_args.args[2] == "unfalsified"
    assert b._drives.concerns.get(c.key) is None, "the concern must be released — that is the point"
    clear.assert_awaited_once()


@pytest.mark.asyncio
async def test_below_the_limit_is_ordinary_backoff(monkeypatch):
    b = _giveup_bridge(monkeypatch, attempts_recorded=2, limit=3)
    b._graph.pool.execute = AsyncMock(return_value="UPDATE 1")
    c = _mint(b, "speculation", {"hypothesis_id": 7})
    await _verify_speculation(b, monkeypatch)
    assert b._drives.concerns.get(c.key) is not None, "gave up early"


@pytest.mark.asyncio
async def test_zero_never_gives_up(monkeypatch):
    """0 (explicit opt-out) must reproduce the pre-T063 behaviour exactly: retry forever."""
    b = _giveup_bridge(monkeypatch, attempts_recorded=999, limit=0)
    b._graph.pool.execute = AsyncMock(return_value="UPDATE 1")
    c = _mint(b, "speculation", {"hypothesis_id": 7})
    await _verify_speculation(b, monkeypatch)
    assert b._drives.concerns.get(c.key) is not None


def test_default_giveup_is_ten(monkeypatch):
    """T063: the shipped default turns the terminal state ON at the conservative end of the
    audit's ~5-10 range. Locking it so a future edit can't silently regress to 0 (never)."""
    for var in ("NMEM_SYM_UNCERTAINTY_GIVEUP_ATTEMPTS",):
        monkeypatch.delenv(var, raising=False)
    import importlib
    importlib.reload(sym_config)
    assert sym_config.settings.uncertainty_giveup_attempts == 10


@pytest.mark.asyncio
async def test_a_hypothesis_that_already_resolved_is_left_alone(monkeypatch):
    """The guarded UPDATE matches nothing when a concurrent pass grounded or disputed the row.
    We must then NOT ledger `unfalsified` for something that reached a real verdict."""
    b = _giveup_bridge(monkeypatch, attempts_recorded=5, limit=3)
    b._graph.pool.execute = AsyncMock(return_value="UPDATE 0")   # already left 'speculative'
    verdict = AsyncMock(return_value=True)
    monkeypatch.setattr("nmem_sym.hypothesis.record_verdict", verdict)
    c = _mint(b, "speculation", {"hypothesis_id": 7})
    await _verify_speculation(b, monkeypatch)
    verdict.assert_not_awaited()
    assert b._drives.concerns.get(c.key) is not None, (
        "a real verdict's own path owns this concern, not the give-up")


@pytest.mark.asyncio
async def test_predictions_are_not_given_up_on(monkeypatch):
    """Scoped to `speculation`. A prediction has a deadline and its own resolution path; an overdue
    prediction is not an unfalsifiable claim."""
    b = _giveup_bridge(monkeypatch, attempts_recorded=99, limit=3)
    b._prediction_plugin = MagicMock()
    b._prediction_plugin.ground_predictions = AsyncMock(return_value=GroundingStats(checked=1))
    b._graph.pool.fetchval = AsyncMock(return_value=True)        # still pending
    b._graph.pool.execute = AsyncMock(return_value="UPDATE 1")
    c = _mint(b, "prediction", {"prediction_id": 5})
    await b._do_verification({"kind": "prediction", "ref": {"prediction_id": 5}})
    assert b._drives.concerns.get(c.key) is not None
