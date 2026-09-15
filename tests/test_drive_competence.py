"""Phase-1 Competence drive — the full loop (intake → action → discharge), per
`_design/drives-feed-discharge-map.md` §5 + §9.2 and the six Laws (§6).

The competence loop is the flagship Law-6 split: its relief actions (`extract`, `improve_capability`)
BOTH reach a generation/remedy seam, so they may only FEED — a capability concern discharges ONLY
when the §6.4 bridge projection VERIFIES that `self_capability_stats.mean_task_success` recovered
above threshold (a source-state transition, I1), never on an action's reported strength. This module
covers, for competence specifically:

  * intake-mints        — the §6.4 projection mints a standing, target-bound `capability` concern per
                          weak capability (the verified, envelope-free intake that replaced the dead
                          `self_model.limitation_discovered` event-concern).
  * genuine-discharge   — a capability whose measured success recovers above threshold is discharged
                          by an AUTHORIZED resolve (and its backoff ledger row cleared).
  * honest-0-on-no-op   — `extract` (feed) and `improve_capability` (deferred-outward remedy) both
                          report 0.0 outcome_strength under honest discharge (Law 6 / Law 3).
  * backoff             — a persistently-weak capability's concern is SUSPENDED (not resolved) by the
                          drive_backoff ledger so it stops re-firing the remedy every cooldown (Law 5).
  * predicate-authorizes— the registered `(competence, capability)` OutcomePredicate re-gates ANY
                          action-reported strength to 0.0 (the pure Law-6 belt over the seam).

The two CI guards (`test_guard_llm_discharge.py`, `test_guard_open_loop.py`) carry the cross-drive
invariants; this module is the per-drive behavioural proof.
"""
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import pytest

from nmem_sym import config as sym_config
from nmem_sym import drive_registry as reg
from nmem_sym import drive_backoff
from nmem_sym import remedy
from nmem_sym.drives import Intent
from nmem_sym.bridge import SymbolBridge

from tests.test_bridge import make_mock_graph, MockMemory


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def honest_bridge(monkeypatch):
    """A bridge with honest discharge on (no drives/concerns needed — direct handler exercise)."""
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    return SymbolBridge(make_mock_graph())


@pytest.fixture
def contract_bridge(monkeypatch):
    """A fully-wired bridge with the §6.4 competence contract active: drives + concerns + the
    projection flag. Backoff ledger DB calls are stubbed per-test so the projection logic is
    exercised in isolation from asyncpg."""
    monkeypatch.setattr(sym_config.settings, "drives_enabled", True)
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    monkeypatch.setattr(sym_config.settings, "drives_contract_competence", True)
    graph = make_mock_graph()
    bridge = SymbolBridge(graph)
    bridge.connect(MockMemory())
    assert bridge._drives is not None and bridge._drives.concerns is not None
    # Isolate the projection from the ledger DB: no standing suspensions unless a test sets them.
    monkeypatch.setattr(drive_backoff, "load_suspensions", AsyncMock(return_value={}))
    monkeypatch.setattr(drive_backoff, "active_targets", AsyncMock(return_value=set()))
    monkeypatch.setattr(drive_backoff, "clear", AsyncMock(return_value=None))
    return bridge


def _capability_concern(bridge):
    """The single competence/capability contract concern, or None."""
    for c in bridge._drives.concerns.all():
        if c.drive == "competence" and c.target_kind == "capability":
            return c
    return None


def _set_measured(graph, rows):
    """Point the capability-stats query at `rows` (list of {capability, mean_task_success})."""
    graph.pool.fetch = AsyncMock(return_value=rows)


# ── 1. Intake: the §6.4 projection mints a verified, target-bound capability concern ──

@pytest.mark.asyncio
async def test_projection_mints_weak_capability_concern(contract_bridge):
    """A capability measured below the limitation threshold (with enough samples) mints a STANDING,
    is_contract `capability` concern whose pressure mirrors how weak it is — the envelope-free
    intake that replaced the dead `self_model.limitation_discovered` event-concern."""
    _set_measured(contract_bridge._graph, [{"capability": "sql_joins", "mean_task_success": 0.2}])
    await contract_bridge._refresh_competence_projection()

    c = _capability_concern(contract_bridge)
    assert c is not None, "a weak capability must mint a standing competence concern"
    assert c.target_ref == {"capability": "sql_joins"}
    assert c.is_contract is True                      # R5 isolation from legacy relief
    assert c.resolve_on_action is False               # discharge ONLY on verified recovery, not action
    assert c.pressure == pytest.approx(0.8)           # 1.0 - mean_task_success (weaker → more pressure)


@pytest.mark.asyncio
async def test_projection_ignores_healthy_and_low_sample_capabilities(contract_bridge, monkeypatch):
    """A capability at/above threshold does not mint; a below-threshold one with too few samples is
    filtered by the SQL (min_samples) — modelled here by it simply not being returned."""
    monkeypatch.setattr(sym_config.settings, "self_model_limitation_threshold", 0.3)
    _set_measured(contract_bridge._graph, [{"capability": "healthy", "mean_task_success": 0.9}])
    await contract_bridge._refresh_competence_projection()
    assert _capability_concern(contract_bridge) is None


# ── 2. Discharge: verified recovery resolves the concern + clears the ledger ──────────

@pytest.mark.asyncio
async def test_recovered_capability_is_discharged_by_authorized_resolve(contract_bridge):
    """A capability that recovers above threshold discharges its standing concern via an AUTHORIZED
    resolve (a VERIFIED source transition, I1) — and its backoff ledger row is cleared."""
    # Round 1: weak → mint.
    _set_measured(contract_bridge._graph, [{"capability": "sql_joins", "mean_task_success": 0.2}])
    await contract_bridge._refresh_competence_projection()
    assert _capability_concern(contract_bridge) is not None

    # Round 2: recovered → resolve + clear the ledger row for it.
    drive_backoff.active_targets = AsyncMock(return_value={"sql_joins"})
    cleared = AsyncMock(return_value=None)
    drive_backoff.clear = cleared
    _set_measured(contract_bridge._graph, [{"capability": "sql_joins", "mean_task_success": 0.85}])
    await contract_bridge._refresh_competence_projection()

    assert _capability_concern(contract_bridge) is None, "recovery must discharge the concern"
    cleared.assert_awaited()                          # the recovery transition clears backoff


@pytest.mark.asyncio
async def test_capability_that_merely_stops_being_measured_is_not_discharged(contract_bridge):
    """A capability that DISAPPEARS from the measurements (no sample this cycle) is NOT credited as
    'improved' — the concern persists (no false discharge from absence of evidence, Law 5)."""
    _set_measured(contract_bridge._graph, [{"capability": "sql_joins", "mean_task_success": 0.2}])
    await contract_bridge._refresh_competence_projection()
    assert _capability_concern(contract_bridge) is not None

    _set_measured(contract_bridge._graph, [])         # no measurement this cycle
    await contract_bridge._refresh_competence_projection()
    assert _capability_concern(contract_bridge) is not None, "absence of evidence is not recovery"


# ── 3. Honest 0 on no-op: extract + improve_capability are FEEDS, never discharges (Law 6) ──

@pytest.mark.asyncio
async def test_extract_is_a_feed_reporting_zero(honest_bridge):
    """`extract` runs the vLLM triple extractor (the feed) yet reports 0.0 — competence is not
    discharged by generation. Mirrors the LLM-discharge guard, scoped to this drive."""
    result = await honest_bridge._handle_drive_intent(
        Intent(drive_name="competence", action="extract", pressure=1.0))
    honest_bridge._graph.extract.assert_awaited()
    assert result == 0.0


@pytest.mark.asyncio
async def test_extract_legacy_discharge_when_flag_off(monkeypatch):
    """With honest discharge OFF, the return value is ignored by the accumulator, so extract keeps
    the legacy None ('fully handled') — byte-identical to the pre-split contract."""
    # v1.0.0 defaults turn the affective chain on; bridge-init coerces relief_engine + honest_discharge
    # back on from drives_affective_integrity, so disable the coercer to isolate the legacy None-discharge.
    monkeypatch.setattr(sym_config.settings, "drives_affective_integrity", False)
    monkeypatch.setattr(sym_config.settings, "drives_relief_engine", False)
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", False)
    bridge = SymbolBridge(make_mock_graph())
    result = await bridge._handle_drive_intent(
        Intent(drive_name="competence", action="extract", pressure=1.0))
    bridge._graph.extract.assert_awaited()
    assert result is None


@pytest.mark.asyncio
async def test_improve_capability_is_deferred_outward_reporting_zero(honest_bridge, monkeypatch):
    """`improve_capability` delegates to the remedy arm (workaround→acquisition) but reports 0.0:
    the remedy's sub-goals improve the capability LATER, verified by the projection — never on this
    dispatch (Law 6, deferred-outward)."""
    remedy_call = AsyncMock(return_value="workaround")
    monkeypatch.setattr(remedy, "apply_capability_remedy", remedy_call)
    monkeypatch.setattr(honest_bridge, "_record_competence_attempt", AsyncMock(return_value=None))
    intent = Intent(drive_name="competence", action="improve_capability", pressure=1.5,
                    context={"target": {"ref": {"capability": "sql_joins"}}})
    result = await honest_bridge._handle_drive_intent(intent)
    remedy_call.assert_awaited()                      # the remedy WAS invoked (the feed/action) …
    assert result == 0.0                              # … yet nothing is discharged here


# ── 4. Backoff: a non-recovering capability is SUSPENDED, not resolved (Law 5) ────────

@pytest.mark.asyncio
async def test_backed_off_capability_concern_is_suspended_not_resolved(contract_bridge, monkeypatch):
    """A capability still weak but under an active backoff has its concern SUSPENDED (preserved,
    excluded from firing) — it stops re-firing the remedy each cooldown without being falsely
    discharged (the recall-drive R4 pattern applied to competence)."""
    retry_at = datetime.now(timezone.utc) + timedelta(hours=1)
    monkeypatch.setattr(drive_backoff, "load_suspensions", AsyncMock(return_value={"sql_joins": retry_at}))
    _set_measured(contract_bridge._graph, [{"capability": "sql_joins", "mean_task_success": 0.2}])
    await contract_bridge._refresh_competence_projection()

    c = _capability_concern(contract_bridge)
    assert c is not None, "still-weak → concern preserved (not discharged)"
    assert c.suspended_until == pytest.approx(retry_at.timestamp())
    assert c.is_suspended(datetime.now(timezone.utc).timestamp())   # excluded from firing


# ── 5. Predicate authorizes: the seam re-gates any capability strength to 0.0 (Law 6) ─

def test_capability_predicate_clamps_any_reported_strength_to_zero():
    pred = reg.outcome_predicate_for("competence", "capability")
    assert pred is not None, "competence must register a capability outcome predicate"
    assert pred.evaluate(reported=1.0) == 0.0
    assert pred.evaluate(reported=0.5) == 0.0
    assert pred.evaluate(reported=0.0) == 0.0


def test_authorize_discharge_zeros_capability_but_passes_through_others():
    # A capability discharge routed through the seam is clamped to 0.0 (feed, never earned) …
    assert reg.authorize_discharge("competence", "capability", 1.0) == 0.0
    # … while a diffuse firing (no target_kind) or an unmapped kind is verbatim (byte-identical).
    assert reg.authorize_discharge("competence", None, 1.0) == 1.0
    assert reg.authorize_discharge("competence", "not_a_capability", 0.7) == pytest.approx(0.7)


def test_competence_spec_declares_the_full_loop():
    """The spec is the single source of truth for the loop's shape (§9.2)."""
    spec = reg.DRIVE_REGISTRY["competence"]
    assert spec.llm_feed_action is True and spec.has_outcome_predicate is True   # Law-6 split
    assert "capability" in spec.outcome_predicates
    assert spec.setpoint is not None                                             # §7.3a cap
    assert reg.setpoint_for("competence") == pytest.approx(sym_config.settings.competence_setpoint)
    assert spec.backoff is not None and spec.backoff.action == "improve_capability"   # Law 5
    # The dead event-concern declarations are gone; the two events remain diffuse-only feeds.
    feeds = {f.event: f for f in spec.feeds}
    for ev in ("self_model.limitation_discovered", "self_model.capability_degraded"):
        assert feeds[ev].concern is None and feeds[ev].delta is not None
