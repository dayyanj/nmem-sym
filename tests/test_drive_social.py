"""Social drive — the companion lane's relational drive (Companion C1).

The `social` drive is the opt-in companion lane's analog of `communication`: constructed ONLY when
`companion_mode` is on, HOST-ACTUATED (its `socialize` handler is a viz-only stub reporting 0.0), and
SETPOINT-CAPPED (Law 3) so a loneliness spiral can SIGNAL but never DOMINATE the business drives.
This module proves the C1 drive mechanics + byte-identical-off; outreach + reciprocation-discharge
are C2.

  • CONSTRUCTION — gated on companion_mode; absent by default (byte-identical business agent).
  • DISCHARGE (honest-0 stub) — firing `socialize` relieves NOTHING (the non-instrumentality
    invariant: a healthy companion doesn't soothe its own drive by reaching out). The ONLY genuine
    relief is the host reporting a reciprocated response via discharge() — that lands in C2.
  • SETPOINT (Law 3) — capped just above threshold so a saturated social drive is always
    overtakeable by an intrinsic drive with real pressure.
  • CADENCE CLOCK — C1's only pressure source is the diffuse passive drift (PASSIVE_PRESSURES),
    applied ONLY when the drive is constructed → no pressure when companion_mode is off.
"""
import pytest

from nmem_sym import config as sym_config
from nmem_sym import drive_registry as reg
from nmem_sym import viz_events
from nmem_sym.drives import (
    DriveAccumulator, Intent, DRIVE_ACTIONS, HOST_ACTUATED_ACTIONS, PASSIVE_PRESSURES,
)
from nmem_sym.relief import DRIVE_DEFAULT_RELIEF
from nmem_sym.bridge import SymbolBridge

from tests.test_bridge import make_mock_graph


@pytest.fixture
def companion(monkeypatch):
    """Construct the optional social drive (off by default)."""
    monkeypatch.setattr(sym_config.settings, "companion_mode", True)


# ── Construction + routing ───────────────────────────────────────────────────

def test_social_drive_absent_by_default(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "companion_mode", False)
    assert "social" not in DriveAccumulator().drives


def test_social_drive_present_when_companion_mode(companion):
    acc = DriveAccumulator()
    assert "social" in acc.drives
    assert acc.drives["social"].params.threshold == pytest.approx(0.8)
    assert acc.drives["social"].params.cooldown == 120


def test_social_routes_to_the_host_actuated_stub():
    assert DRIVE_ACTIONS.get("social") == "socialize"
    assert DRIVE_DEFAULT_RELIEF.get("social") == "socialize"
    assert "socialize" in HOST_ACTUATED_ACTIONS
    assert reg.DRIVE_REGISTRY["social"].host_actuated is True


# ── CADENCE CLOCK: diffuse drift, applied ONLY when constructed ───────────────

def test_cadence_clock_passive_rate_declared():
    # net-positive (> decay_rate 0.002) so the passive-only cadence clock genuinely accrues.
    assert PASSIVE_PRESSURES.get("social") == pytest.approx(0.004)
    assert PASSIVE_PRESSURES["social"] > reg.DRIVE_REGISTRY["social"].params_kwargs["decay_rate"]


@pytest.mark.asyncio
async def test_cadence_clock_accrues_when_on_and_is_capped(companion):
    """C1's cadence clock: the diffuse passive drift raises social pressure over time — and the
    setpoint bounds what arbitration ever sees (a loneliness spiral can't dominate)."""
    acc = DriveAccumulator()
    drive = acc.drives["social"]
    before = drive.pressure
    await acc.tick(dt=5.0)
    assert drive.pressure > before                         # cadence clock accrued
    drive.pressure = drive.params.max_pressure
    assert acc._total_pressure("social", drive) == pytest.approx(sym_config.settings.social_setpoint)


def test_cadence_clock_inert_when_off(monkeypatch):
    """Byte-identical off: with the drive not constructed the passive rate is never applied (the
    tick loop only touches constructed drives), so companion_mode off adds no pressure anywhere."""
    monkeypatch.setattr(sym_config.settings, "companion_mode", False)
    acc = DriveAccumulator()
    assert "social" not in acc.drives                      # → PASSIVE_PRESSURES['social'] unused


# ── DISCHARGE: the stub is honest-0 (reaching out is not relief) ──────────────

@pytest.mark.asyncio
async def test_socialize_stub_discharges_zero(monkeypatch):
    """The built-in handler only emits viz; under honest discharge it reports 0.0 — firing the
    social drive (reaching out) must NOT relieve the drive (non-instrumentality invariant)."""
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    bridge = SymbolBridge(make_mock_graph())
    result = await bridge._handle_drive_intent(
        Intent(drive_name="social", action="socialize", pressure=1.0))
    assert result == 0.0


@pytest.mark.asyncio
async def test_do_social_emits_viz_and_produces_no_outreach(monkeypatch):
    """C1 has no built-in outreach: _do_social emits a viz event and produces nothing (contrast
    _do_communicate's _maybe_mint_ask). The `relate` producer + composer are C2."""
    events = []

    async def fake_viz(name, payload):
        events.append((name, payload))

    monkeypatch.setattr(viz_events, "viz_emit", fake_viz)
    # bridge imports viz_emit into its own namespace — patch there too.
    from nmem_sym import bridge as bridge_mod
    monkeypatch.setattr(bridge_mod, "viz_emit", fake_viz)

    bridge = SymbolBridge(make_mock_graph())
    await bridge._do_social(Intent(drive_name="social", action="socialize", pressure=1.2))
    assert ("bridge.social", {"pressure": 1.2, "drive": "social"}) in events


@pytest.mark.asyncio
async def test_host_zero_outcome_does_not_relieve(companion):
    """An ignored outreach (score 0) relieves nothing — relief binds to reciprocation, not sending."""
    acc = DriveAccumulator()
    drive = acc.drives["social"]
    drive.pressure = 1.0
    await acc.discharge("social", outcome_strength=0.0)
    assert drive.pressure == pytest.approx(1.0, abs=1e-3)


@pytest.mark.asyncio
async def test_host_reciprocation_relieves_social(companion):
    """A reciprocated response (the host reporting real relational outcome via discharge) is the
    ONLY genuine relief — proportional to the reported strength."""
    acc = DriveAccumulator()
    drive = acc.drives["social"]
    drive.pressure = 1.0
    ok = await acc.discharge("social", outcome_strength=0.8)
    assert ok is True
    assert drive.pressure < 1.0


# ── SETPOINT (Law 3): cap just above threshold — signal, never dominate ───────

def test_social_setpoint_caps_at_the_configured_value(companion):
    acc = DriveAccumulator()
    drive = acc.drives["social"]
    assert reg.setpoint_for("social") == pytest.approx(sym_config.settings.social_setpoint)
    assert acc._arbitration_cap("social", drive) == pytest.approx(sym_config.settings.social_setpoint)


def test_setpoint_is_live_from_config(companion, monkeypatch):
    acc = DriveAccumulator()
    drive = acc.drives["social"]
    monkeypatch.setattr(sym_config.settings, "social_setpoint", 1.1)
    assert acc._arbitration_cap("social", drive) == pytest.approx(1.1)
    # ≥ max_pressure is the documented uncapped escape hatch (sanity gate falls back to max).
    monkeypatch.setattr(sym_config.settings, "social_setpoint", 3.0)
    assert acc._arbitration_cap("social", drive) == pytest.approx(drive.params.max_pressure)


def test_cap_lets_a_real_drive_overtake_social(companion):
    """A saturated social drive must NOT starve an intrinsic drive with real pressure above its
    setpoint — the winner-take-all arbiter picks the intrinsic one (the §7.2 anti-domination guard)."""
    acc = DriveAccumulator()
    acc.drives["social"].pressure = acc.drives["social"].params.max_pressure
    acc.drives["uncertainty"].pressure = sym_config.settings.social_setpoint + 0.3
    assert acc.dominant_drive()[0] == "uncertainty"


def test_cap_still_lets_it_signal_above_threshold(companion):
    acc = DriveAccumulator()
    drive = acc.drives["social"]
    assert sym_config.settings.social_setpoint > drive.params.threshold
    drive.pressure = drive.params.max_pressure
    assert acc._fire_pressure("social", drive) >= drive.params.threshold


# ── LAW-6 / LAW-5 metadata: host path re-earns discharge; declarative backoff ─

def test_social_declares_no_llm_discharge_and_no_predicate():
    """`socialize` never reaches the vLLM seam and relief is re-earned by the HOST (reciprocation),
    so the spec declares neither an LLM feed nor an OutcomePredicate."""
    spec = reg.DRIVE_REGISTRY["social"]
    assert spec.llm_feed_action is False
    assert spec.has_outcome_predicate is False
    assert spec.outcome_predicates == {}


def test_social_declares_no_ledger_backoff_policy():
    """social does NOT declare a BackoffPolicy: its §4c graceful backoff (C3b) is a TIME-based cadence
    multiplier keyed off the per-person unreciprocated-streak timestamp (relational_budget), not a
    contract over the shared drive_backoff ledger — a send-counted ledger backoff is defeated by the
    per-thread relate dedup. The contract flag still defaults OFF."""
    spec = reg.DRIVE_REGISTRY["social"]
    assert spec.backoff is None
    assert sym_config.settings.drives_contract_social is False


def test_social_diffuse_authorize_returns_reported_verbatim():
    """social fires diffuse (target_kind=None → no seam predicate), so authorize_discharge returns
    the host-reported strength unchanged — the host IS the deterministic re-gate (Law-6 carve-out)."""
    assert reg.authorize_discharge("social", None, 0.6) == pytest.approx(0.6)
    assert reg.outcome_predicate_for("social", "anything") is None
