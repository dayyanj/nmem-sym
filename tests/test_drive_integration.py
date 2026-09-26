"""Phase-1 Integration drive — full-loop tests.

`_design/drives-feed-discharge-map.md` §5 marked `integration` "🔴 open at both ends": no in-repo
intake (external sensor only) and a 0.0 discharge stub. This session WIRES the intake in-repo
(`integration.SensoryGroundingReconciler` reads the sensory DB and emits grounding-transition
events — genuine cross-system orphan detection, not manufactured pressure) and formalises the
discharge as host-actuated + CAPPED (§7.3a / Law 3) with pure grounding predicates (Law 1/2).

Covers the §9.2 template: intake-mints, genuine-discharge, honest-0-on-no-op, the cap (backoff's
host-actuated analogue), and predicate-authorizes.
"""
from types import SimpleNamespace

import pytest

from nmem_sym import config as sym_config
from nmem_sym import drive_registry as reg
from nmem_sym.drive_registry import GROUNDING_TARGET_PREDICATE
from nmem_sym.drives import DriveAccumulator, Intent
from nmem_sym.integration import (
    SensoryGroundingReconciler, _effective_confidence,
    PROMOTE_CONFIDENCE, CONFIRM_CONFIDENCE, REVOKE_CONFIDENCE,
)
from nmem_sym.bridge import SymbolBridge

from tests.test_bridge import make_mock_graph


# ── Fake sensory DB pool (the reconciler's only I/O) ──────────────────────────

class _FakeConn:
    def __init__(self, rows):
        self._rows = rows

    async def fetch(self, _query, _limit):
        return self._rows


class _FakeAcquire:
    def __init__(self, conn):
        self._conn = conn

    async def __aenter__(self):
        return self._conn

    async def __aexit__(self, *_a):
        return False


class _FakePool:
    def __init__(self, rows):
        self.rows = rows

    def acquire(self):
        return _FakeAcquire(_FakeConn(self.rows))


def _reconciler(rows):
    pool = _FakePool(rows)

    async def _getter():
        return pool

    return SensoryGroundingReconciler(pool_getter=_getter), pool


def _cluster(cid, conf, *, grounded=True, symbol=7, label="apple"):
    return {
        "id": cid,
        "grounded_symbol_id": symbol if grounded else None,
        "cluster_type": "grounded" if grounded else "forming",
        "grounding_confidence": conf,
        "grounded_label": label,
    }


@pytest.fixture
def concerns_on(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
    monkeypatch.setattr(sym_config.settings, "sensory_context_enabled", True)


# ── _effective_confidence: only a grounded, symbol-attached cluster counts ────

def test_effective_confidence_zeroes_ungrounded():
    assert _effective_confidence(_cluster(1, 0.9)) == pytest.approx(0.9)
    assert _effective_confidence(_cluster(1, 0.9, grounded=False)) == 0.0     # cluster_type != grounded
    assert _effective_confidence(_cluster(1, 0.9, symbol=None)) == 0.0        # no attached symbol
    assert _effective_confidence({"id": 1}) == 0.0                            # missing fields → 0.0


# ── Opt-out: no sensory DB / flag off ⇒ silent no-op (byte-identical) ─────────

@pytest.mark.asyncio
async def test_reconcile_noop_when_flag_off(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "sensory_context_enabled", False)
    recon, _ = _reconciler([_cluster(1, 0.9)])
    events = []
    assert await recon.reconcile(events.append) == 0
    assert events == []


# ── INTAKE-MINTS: a newly-grounded orphan mints a sensory_cluster concern ─────

@pytest.mark.asyncio
async def test_promoted_orphan_mints_sensory_cluster_concern(concerns_on):
    acc = DriveAccumulator()
    recon, _ = _reconciler([_cluster(42, (PROMOTE_CONFIDENCE + CONFIRM_CONFIDENCE) / 2)])
    n = await recon.reconcile(acc.on_event)
    assert n == 1
    concern = acc.concerns.top("integration")
    assert concern is not None
    assert concern.target_kind == "sensory_cluster"
    assert concern.target_ref["cluster_id"] == 42


@pytest.mark.asyncio
async def test_revoked_grounding_mints_link_concern(concerns_on):
    acc = DriveAccumulator()
    recon, pool = _reconciler([_cluster(9, 0.95)])          # solidly grounded
    await recon.reconcile(acc.on_event)                      # → confirmed (resolve no-op, no concern)
    assert acc.concerns.top("integration") is None
    pool.rows = [_cluster(9, REVOKE_CONFIDENCE - 0.1)]       # grounding lost
    n = await recon.reconcile(acc.on_event)
    assert n == 1
    concern = acc.concerns.top("integration")
    assert concern is not None and concern.target_kind == "link"
    assert concern.target_ref["cluster_id"] == 9


# ── Transitions emit once; steady state and dead-band are silent ──────────────

@pytest.mark.asyncio
async def test_transition_state_machine_emits_once(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "sensory_context_enabled", True)
    recon, pool = _reconciler([_cluster(1, PROMOTE_CONFIDENCE + 0.05)])
    events = []
    # absent → promoted
    await recon.reconcile(events.append)
    assert [e["type"] for e in events] == ["sensory.promoted"]
    # steady (same band) → silent
    await recon.reconcile(events.append)
    assert len(events) == 1
    # promoted → confirmed
    pool.rows = [_cluster(1, CONFIRM_CONFIDENCE + 0.01)]
    await recon.reconcile(events.append)
    assert events[-1]["type"] == "sensory.grounded"
    # confirmed → revoked
    pool.rows = [_cluster(1, REVOKE_CONFIDENCE - 0.05)]
    await recon.reconcile(events.append)
    assert events[-1]["type"] == "bridge.grounding_revoked"
    # revoked → re-confirmed
    pool.rows = [_cluster(1, CONFIRM_CONFIDENCE + 0.01)]
    await recon.reconcile(events.append)
    assert events[-1]["type"] == "bridge.grounding_confirmed"


@pytest.mark.asyncio
async def test_gradual_decay_through_promoted_band_still_revokes(monkeypatch):
    """T089: a confirmed grounding that decays SLOWLY — confirmed → promoted-band → below REVOKE —
    must still fire grounding_revoked. Pre-fix, dropping into the promoted band downgraded the phase
    to 'promoted', erasing the 'confirmed' memory, so the later sub-REVOKE drop (which only fires on
    prev=='confirmed') stayed silent and a slowly-decaying belief was never noticed as lost."""
    monkeypatch.setattr(sym_config.settings, "sensory_context_enabled", True)
    recon, pool = _reconciler([_cluster(1, CONFIRM_CONFIDENCE + 0.01)])
    events = []
    await recon.reconcile(events.append)
    assert events[-1]["type"] == "sensory.grounded"                # confirmed
    # decay INTO the promoted band (still above REVOKE) — stay quiet, but remember it was confirmed
    pool.rows = [_cluster(1, PROMOTE_CONFIDENCE + 0.05)]
    n = await recon.reconcile(events.append)
    assert n == 0 and events[-1]["type"] == "sensory.grounded"     # no new event
    # decay BELOW REVOKE — the loss must now be perceived
    pool.rows = [_cluster(1, REVOKE_CONFIDENCE - 0.05)]
    await recon.reconcile(events.append)
    assert events[-1]["type"] == "bridge.grounding_revoked"        # T089: fires despite the gradual path


@pytest.mark.asyncio
async def test_never_grounded_low_confidence_is_not_an_orphan(monkeypatch):
    """A low-confidence, never-solid cluster must NOT manufacture pressure (§7.2 gap #4)."""
    monkeypatch.setattr(sym_config.settings, "sensory_context_enabled", True)
    recon, _ = _reconciler([_cluster(3, REVOKE_CONFIDENCE - 0.2)])
    events = []
    assert await recon.reconcile(events.append) == 0
    assert events == []


# ── GENUINE-DISCHARGE: the resolving event clears the minted concern ──────────

@pytest.mark.asyncio
async def test_grounding_confirmed_resolves_the_link_concern(concerns_on):
    acc = DriveAccumulator()
    recon, pool = _reconciler([_cluster(5, 0.95)])
    await recon.reconcile(acc.on_event)                      # confirmed
    pool.rows = [_cluster(5, REVOKE_CONFIDENCE - 0.1)]
    await recon.reconcile(acc.on_event)                      # revoked → mints link concern
    assert acc.concerns.top("integration") is not None
    pool.rows = [_cluster(5, 0.95)]
    await recon.reconcile(acc.on_event)                      # re-confirmed → grounding_confirmed resolves
    assert acc.concerns.top("integration") is None           # link concern discharged (source reduced)


@pytest.mark.asyncio
async def test_host_discharge_reduces_integration_pressure(monkeypatch):
    """The host-actuated seam: a host reporting real grounding work via discharge() relieves the
    drive — integration is a genuinely host-actuated loop, not a dead accumulator."""
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", False)
    acc = DriveAccumulator()
    acc.drives["integration"].pressure = 0.8
    assert await acc.discharge("integration", outcome_strength=1.0) is True
    assert acc.drives["integration"].pressure < 0.8


# ── HONEST-0-ON-NO-OP: the in-repo ground_sensory stub discharges nothing ─────

@pytest.mark.asyncio
async def test_ground_sensory_stub_is_honest_zero(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    bridge = SymbolBridge(make_mock_graph())
    result = await bridge._handle_drive_intent(
        Intent(drive_name="integration", action="ground_sensory", pressure=1.0))
    assert result == 0.0     # no in-repo actuator → pressure survives (open loop honestly persists)


# ── CAP (Law 3): external pressure can't let integration dominate arbitration ─

def test_integration_arbitration_total_capped_at_setpoint(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "integration_setpoint", 0.85)
    acc = DriveAccumulator()
    drive = acc.drives["integration"]
    drive.pressure = drive.params.max_pressure                # push to the ceiling (3.0)
    total = acc._total_pressure("integration", drive)
    assert total == pytest.approx(0.85)
    assert total < drive.params.max_pressure
    assert total > drive.params.threshold                     # still able to SIGNAL (fire)


def test_integration_setpoint_disable_restores_uncapped(monkeypatch):
    """Setting integration_setpoint >= max_pressure restores the legacy uncapped drive (the sanity
    gate `threshold < sp < max` no longer bites) — the documented escape hatch."""
    monkeypatch.setattr(sym_config.settings, "integration_setpoint", 3.0)
    monkeypatch.setattr(sym_config.settings, "drives_maturity_schedule", False)  # test the base gate
    acc = DriveAccumulator()
    drive = acc.drives["integration"]
    assert acc._arbitration_cap("integration", drive) == drive.params.max_pressure


# ── PREDICATE-AUTHORIZES (Law 1/2): a groundable target gates the discharge ───

@pytest.mark.parametrize("reported", [0.0, 0.4, 1.0])
def test_grounding_predicate_passes_through_for_a_real_target(reported):
    concern = SimpleNamespace(target_ref={"cluster_id": 11})
    assert GROUNDING_TARGET_PREDICATE.evaluate(reported=reported, concern=concern) == \
        pytest.approx(reported)


def test_grounding_predicate_refuses_targetless_discharge():
    assert GROUNDING_TARGET_PREDICATE.evaluate(reported=1.0, concern=None) == 0.0
    assert GROUNDING_TARGET_PREDICATE.evaluate(
        reported=1.0, concern=SimpleNamespace(target_ref={})) == 0.0
    assert GROUNDING_TARGET_PREDICATE.evaluate(
        reported=1.0, concern=SimpleNamespace(target_ref={"cluster_id": None})) == 0.0


def test_authorize_discharge_routes_integration_through_the_predicate():
    concern = SimpleNamespace(target_ref={"cluster_id": 2}, target_kind="link")
    # a real groundable target → reported passes through
    assert reg.authorize_discharge("integration", "link", 1.0, concern=concern) == pytest.approx(1.0)
    # target-less → 0.0 (no phantom discharge of an open-loop pressure)
    bad = SimpleNamespace(target_ref={}, target_kind="link")
    assert reg.authorize_discharge("integration", "link", 1.0, concern=bad) == 0.0
    # diffuse firing (target_kind None) → verbatim, predicate not consulted
    assert reg.authorize_discharge("integration", None, 1.0) == pytest.approx(1.0)


def test_integration_has_both_grounding_predicates_registered():
    spec = reg.DRIVE_REGISTRY["integration"]
    assert spec.has_outcome_predicate is True
    assert set(spec.outcome_predicates) == {"link", "sensory_cluster"}
    assert spec.host_actuated is True                          # discharge stays host-actuated
