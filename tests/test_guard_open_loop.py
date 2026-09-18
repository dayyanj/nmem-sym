"""Phase-0 CI guard — Law 3: an open loop (pressure with a 0.0-stub-only discharge and no wired
host actuator) is a defect, not a feature.

`_design/drives-feed-discharge-map.md` §6 Law 3 + §5: `integration`/`communication` route to
`ground_sensory`/`communicate`, pure 0.0 stubs — legitimate ONLY because a host is meant to
discharge them via `discharge()`. Phase-0's *achievable* invariants (green):

  1. The pure-0.0-stub actions are EXACTLY the registry's declared `host_actuated` actions, and
     every drive routing to one is flagged `host_actuated` (open loops are explicitly marked).
  2. Those stubs do no in-repo work (0.0 discharge) BUT a host CAN discharge them (`discharge()`
     relieves) — i.e. they are genuinely host-actuated, not permanently dead.

The stronger Law-3 invariant — an unwired host-actuated drive must be **capped** so it cannot
dominate arbitration on pressure it can't relieve — is NOT byte-identically enforceable in Phase 0
(today those drives have no cap; adding one changes behaviour). It is asserted per-drive as
`xfail(strict, raises=AssertionError)`, tracked to the Host-actuated Phase-1 session.
"""
import pytest

from nmem_sym import config as sym_config
from nmem_sym import drive_registry as reg
from nmem_sym.drives import Intent, DriveAccumulator
from nmem_sym.bridge import SymbolBridge

from tests.test_bridge import make_mock_graph


STUB_ACTIONS = {"ground_sensory", "communicate", "socialize"}
HOST_ACTUATED_DRIVES = [n for n, s in reg.DRIVE_REGISTRY.items() if s.host_actuated]


# ── 1. The open loops are exactly the declared host-actuated stubs (green) ────

def test_host_actuated_actions_are_exactly_the_known_stubs():
    assert reg.build_host_actuated_actions() == STUB_ACTIONS


def test_stub_routing_and_flag_agree_both_directions():
    for name, spec in reg.DRIVE_REGISTRY.items():
        if spec.relief_action in STUB_ACTIONS:
            assert spec.host_actuated, f"{name} routes to a stub but isn't flagged host_actuated"
        else:
            assert not spec.host_actuated, f"{name} is flagged host_actuated but isn't a stub"


# ── 2. Stubs do no in-repo work, but a host CAN discharge them (actuator available) ─

@pytest.mark.asyncio
@pytest.mark.parametrize("action,drive", [
    ("ground_sensory", "integration"),
    ("communicate", "communication"),
    ("socialize", "social"),
])
async def test_stub_actions_are_genuinely_zero_discharge(monkeypatch, action, drive):
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    bridge = SymbolBridge(make_mock_graph())
    result = await bridge._handle_drive_intent(Intent(drive_name=drive, action=action, pressure=1.0))
    assert result == 0.0


@pytest.mark.asyncio
async def test_host_can_discharge_the_open_loop(monkeypatch):
    """The counterpart to the 0.0 stub: a host reporting real work via discharge() DOES relieve —
    so `integration` is a genuinely host-actuated open loop, not a dead accumulator."""
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", False)
    acc = DriveAccumulator()
    acc.drives["integration"].pressure = 1.0
    assert await acc.discharge("integration", outcome_strength=1.0) is True
    assert acc.drives["integration"].pressure < 1.0


# ── 3. The stronger invariant (unwired host-actuated ⇒ capped) — Phase-1 ──

@pytest.mark.parametrize("name", HOST_ACTUATED_DRIVES)
def test_host_actuated_drive_effective_pressure_is_capped(request, name):
    """Exercise REAL arbitration (codex): push the drive's diffuse pressure to its max and assert
    the effective (`_total_pressure`) value is capped below max — so it can't dominate on pressure
    it can't relieve (Law 3).

    A host-actuated drive that has NOT yet been given a setpoint (`setpoint_for` → None) is the
    Phase-0 open-loop hazard: uncapped, it could dominate. That is a tracked Phase-1 gap, asserted
    as `xfail(strict)` per still-uncapped drive. Once its Phase-1 session lands the cap
    (`setpoint_for` → a value), the marker no longer applies and the assertion must hold GREEN —
    proving the cap really bounds arbitration. So the xfail is gated on "still uncapped", letting the
    per-drive sessions flip in independently (communication + integration both capped as of
    Phase 1) without editing each other's cases."""
    if reg.setpoint_for(name) is None:      # still uncapped → the tracked Phase-1 gap
        request.node.add_marker(pytest.mark.xfail(strict=True, raises=AssertionError,
            reason=f"Host-actuated Phase-1: {name} is not yet capped (setpoint=None); a cap would "
                   "change Phase-0 behaviour. Removed when its Phase-1 session lands the cap."))
    acc = DriveAccumulator()
    drive = acc.drives.get(name)
    if drive is None:                      # optional drive not constructed — build a bare one
        from nmem_sym.drives import Drive, DriveParams
        drive = Drive(name, params=DriveParams(**reg.DRIVE_REGISTRY[name].params_kwargs))
    maxp = drive.params.max_pressure
    drive.pressure = maxp
    assert acc._total_pressure(name, drive) < maxp
