"""
A1 — honest, outcome-gated discharge.

Before A1, a drive relieved its pressure whenever an intent handler returned
without raising, so a bridge stub that only logs (ground_sensory) or only emits
a viz event (communicate) discharged the drive with zero real work. A1 lets a
handler report an outcome_strength in [0, 1]; relief now scales by it, and the
bridge's outward stubs report 0.0 (when NMEM_SYM_DRIVES_HONEST_DISCHARGE=1) so
the need survives until a real host handler satisfies it.

Invariant: with no handler returning a value and the flag off, behaviour is
byte-identical to the pre-A1 contract (None → full relief).
"""
import pytest
from unittest.mock import AsyncMock

from nmem_sym import config as sym_config
from nmem_sym.drives import (
    Drive, DriveParams, DriveAccumulator, Intent, _coerce_outcome_strength,
)
from nmem_sym.bridge import SymbolBridge

from tests.test_bridge import make_mock_graph


# ── _coerce_outcome_strength: clamp valid, reject invalid ────────

def test_coerce_outcome_strength_clamps_and_rejects():
    assert _coerce_outcome_strength(0.5) == pytest.approx(0.5)
    assert _coerce_outcome_strength(0) == 0.0
    assert _coerce_outcome_strength(1) == 1.0
    assert _coerce_outcome_strength(5.0) == 1.0          # clamp high
    assert _coerce_outcome_strength(-2.0) == 0.0         # clamp low
    assert _coerce_outcome_strength(True) == 1.0         # bool → 1.0 (success)
    assert _coerce_outcome_strength(False) == 0.0        # bool → 0.0 (no outcome)
    # invalid → None (caller treats as 0.0, never silent full discharge)
    assert _coerce_outcome_strength("nope") is None
    assert _coerce_outcome_strength({"a": 1}) is None
    assert _coerce_outcome_strength(float("nan")) is None
    assert _coerce_outcome_strength(float("inf")) is None
    assert _coerce_outcome_strength(float("-inf")) is None


# ── Drive.relieve: outcome_strength scales the drop ──────────────

def test_relieve_outcome_strength_scales_drop():
    d = Drive("coherence", pressure=1.0, params=DriveParams(satisfaction=0.6))
    d.relieve(outcome_strength=0.5)
    assert d.pressure == pytest.approx(0.7)          # dropped 0.6 * 0.5 = 0.3


def test_relieve_outcome_strength_zero_is_noop():
    d = Drive("coherence", pressure=1.0, params=DriveParams(satisfaction=0.6))
    d.relieve(outcome_strength=0.0)
    assert d.pressure == pytest.approx(1.0)          # nothing achieved → no relief


def test_relieve_outcome_strength_default_is_full():
    d = Drive("coherence", pressure=1.0, params=DriveParams(satisfaction=0.6))
    d.relieve()                                       # default 1.0 → pre-A1 behaviour
    assert d.pressure == pytest.approx(0.4)


def test_relieve_outcome_strength_clamped():
    d = Drive("coherence", pressure=1.0, params=DriveParams(satisfaction=0.6))
    d.relieve(outcome_strength=5.0)                   # clamped to 1.0
    assert d.pressure == pytest.approx(0.4)
    d.pressure = 1.0
    d.relieve(outcome_strength=-2.0)                  # clamped to 0.0
    assert d.pressure == pytest.approx(1.0)


def test_relieve_amount_and_outcome_strength_combine():
    d = Drive("coherence", pressure=1.0, params=DriveParams(satisfaction=0.6))
    d.relieve(amount=0.4, outcome_strength=0.5)       # 0.4 * 0.5 = 0.2
    assert d.pressure == pytest.approx(0.8)


# ── Accumulator diffuse path: relief scales by handler return ────

def _prime(acc: DriveAccumulator, drive: str, pressure: float):
    acc.drives[drive].pressure = pressure


@pytest.mark.asyncio
async def test_partial_outcome_strength_gives_partial_relief(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", False)
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    acc = DriveAccumulator()                          # coherence satisfaction 0.5
    _prime(acc, "coherence", 2.0)

    async def partial(_intent):
        return 0.5

    acc.on_intent(partial)
    intents = await acc.tick(dt=0.0)
    assert len(intents) == 1
    assert acc.drives["coherence"].pressure == pytest.approx(1.75)  # 2.0 - 0.5*0.5


@pytest.mark.asyncio
async def test_zero_outcome_strength_fires_but_does_not_relieve(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", False)
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    acc = DriveAccumulator()
    _prime(acc, "coherence", 2.0)

    async def nothing(_intent):
        return 0.0

    acc.on_intent(nothing)
    intents = await acc.tick(dt=0.0)
    assert len(intents) == 1                          # it still fired
    assert acc.drives["coherence"].times_triggered == 1
    assert acc.drives["coherence"].pressure == pytest.approx(2.0)   # ...but no relief


@pytest.mark.asyncio
async def test_none_return_relieves_fully_backward_compat(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", False)
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", False)  # legacy path (now non-default)
    acc = DriveAccumulator()
    _prime(acc, "coherence", 2.0)

    async def ok(_intent):
        return None

    acc.on_intent(ok)
    await acc.tick(dt=0.0)
    assert acc.drives["coherence"].pressure == pytest.approx(1.5)   # full satisfaction 0.5


@pytest.mark.asyncio
async def test_flag_off_ignores_return_value_full_relief(monkeypatch):
    """Regression: with the flag OFF a handler that returns a non-None status
    (e.g. False/0/0.0) must still fully discharge — the return value is ignored,
    byte-identical to the pre-A1 contract. (Codex A1 review, P2.)"""
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", False)
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", False)
    acc = DriveAccumulator()
    _prime(acc, "coherence", 2.0)

    async def returns_zero_status(_intent):
        return 0.0            # a pre-A1 handler could return any status value

    acc.on_intent(returns_zero_status)
    await acc.tick(dt=0.0)
    assert acc.drives["coherence"].pressure == pytest.approx(1.5)   # full relief


@pytest.mark.asyncio
async def test_max_outcome_strength_across_handlers(monkeypatch):
    """If any handler genuinely satisfied the need, the drive is relieved."""
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", False)
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    acc = DriveAccumulator()
    _prime(acc, "coherence", 2.0)

    async def stub(_intent):
        return 0.0            # e.g. the bridge stub

    async def host(_intent):
        return 1.0            # a host handler that did the real work (explicit; None now = abstain)

    acc.on_intent(stub)
    acc.on_intent(host)
    await acc.tick(dt=0.0)
    assert acc.drives["coherence"].pressure == pytest.approx(1.5)   # relieved by max=1.0


@pytest.mark.asyncio
async def test_raising_handler_ignored_partial_from_other(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", False)
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    acc = DriveAccumulator()
    _prime(acc, "coherence", 2.0)

    async def boom(_intent):
        raise RuntimeError("failed")

    async def partial(_intent):
        return 0.7

    acc.on_intent(boom)
    acc.on_intent(partial)
    await acc.tick(dt=0.0)
    assert acc.drives["coherence"].pressure == pytest.approx(1.65)  # 2.0 - 0.5*0.7


@pytest.mark.asyncio
async def test_non_numeric_return_under_honest_does_not_relieve(monkeypatch):
    """Regression: under honest discharge a handler that RAN but returned an
    uninterpretable (non-numeric) value must be treated as 0.0 outcome, never a
    silent full discharge via the max([]) → 1.0 fallback. (Codex A1 re-review, P2.)"""
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", False)
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    acc = DriveAccumulator()
    _prime(acc, "coherence", 2.0)

    async def garbage(_intent):
        return {"not": "a number"}

    acc.on_intent(garbage)
    intents = await acc.tick(dt=0.0)
    assert len(intents) == 1
    assert acc.drives["coherence"].times_triggered == 1     # it fired
    assert acc.drives["coherence"].pressure == pytest.approx(2.0)   # ...but no relief


@pytest.mark.asyncio
async def test_nan_return_under_honest_does_not_relieve(monkeypatch):
    """Regression: NaN slips through max(0, min(1, x)) as 1.0 in CPython; honest
    discharge must reject non-finite strengths, not fully discharge. (Codex A1 re-review, P2.)"""
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", False)
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    acc = DriveAccumulator()
    _prime(acc, "coherence", 2.0)

    async def nan_handler(_intent):
        return float("nan")

    acc.on_intent(nan_handler)
    await acc.tick(dt=0.0)
    assert acc.drives["coherence"].pressure == pytest.approx(2.0)   # NaN → 0.0 → no relief


# ── Accumulator concern path: outcome gating on targeted concerns ─

@pytest.mark.asyncio
async def test_zero_outcome_keeps_concern_but_counts_attempt(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    acc = DriveAccumulator()
    assert acc.concerns is not None
    drive = acc.drives["coherence"]
    acc.concerns.reinforce("coherence", "hypothesis", {"hypothesis_id": 1},
                           2.0, "h1 contradiction", drive.params.max_pressure)

    async def nothing(_intent):
        return 0.0

    acc.on_intent(nothing)
    intents = await acc.tick(dt=0.0)
    assert len(intents) == 1
    top = acc.concerns.top("coherence")
    assert top is not None                            # NOT resolved
    assert top.times_acted == 1                       # attempt counted
    assert top.pressure == pytest.approx(2.0)         # NOT relieved


@pytest.mark.asyncio
async def test_none_return_relieves_concern_like_before(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", False)  # legacy path (now non-default)
    acc = DriveAccumulator()
    drive = acc.drives["coherence"]
    acc.concerns.reinforce("coherence", "hypothesis", {"hypothesis_id": 1},
                           2.0, "h1 contradiction", drive.params.max_pressure)

    async def ok(_intent):
        return None

    acc.on_intent(ok)
    await acc.tick(dt=0.0)
    top = acc.concerns.top("coherence")
    assert top is not None
    assert top.times_acted == 1
    assert top.pressure == pytest.approx(1.5)         # relieved by satisfaction 0.5


@pytest.mark.asyncio
async def test_mirrored_concern_partial_outcome_not_fully_resolved(monkeypatch):
    """A mirrored (resolve_on_action) concern must NOT be fully cleared by a weak
    partial action under honest discharge — it relieves proportionally instead.
    (Codex A2 review, P2.)"""
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    acc = DriveAccumulator()
    drive = acc.drives["coherence"]
    acc.concerns.mirror("coherence", "curiosity", {"id": 1}, 2.0, "c1",
                        drive.params.max_pressure)

    async def partial(_intent):
        return 0.2

    acc.on_intent(partial)
    await acc.tick(dt=0.0)
    top = acc.concerns.top("coherence")
    assert top is not None                            # NOT fully resolved
    assert top.times_acted == 1
    assert top.pressure < 2.0                         # relieved proportionally


@pytest.mark.asyncio
async def test_mirrored_concern_full_outcome_resolves(monkeypatch):
    """A fully-handled mirrored concern still resolves outright (pre-A1 contract)."""
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    acc = DriveAccumulator()
    drive = acc.drives["coherence"]
    acc.concerns.mirror("coherence", "curiosity", {"id": 1}, 2.0, "c1",
                        drive.params.max_pressure)

    async def full(_intent):
        return 1.0           # fully handled (explicit; under honest discharge None now = abstain)

    acc.on_intent(full)
    await acc.tick(dt=0.0)
    assert acc.concerns.top("coherence") is None      # fully resolved


# ── Bridge outward stubs report 0.0 only when honest discharge on ─

@pytest.mark.asyncio
async def test_bridge_outward_stub_zero_strength_when_honest(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    bridge = SymbolBridge(make_mock_graph())
    for action in ("ground_sensory", "communicate"):
        intent = Intent(drive_name="integration", action=action, pressure=1.0)
        result = await bridge._handle_drive_intent(intent)
        assert result == 0.0, f"{action} should report 0.0 outcome under honest discharge"


@pytest.mark.asyncio
async def test_bridge_outward_stub_none_when_flag_off(monkeypatch):
    # v1.0.0 defaults turn the affective chain on; bridge-init coerces relief_engine + honest_discharge
    # back on from drives_affective_integrity (bridge.py:261), so disable the coercer to isolate the
    # legacy engine-OFF outward stub (None).
    monkeypatch.setattr(sym_config.settings, "drives_affective_integrity", False)
    monkeypatch.setattr(sym_config.settings, "drives_relief_engine", False)
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", False)
    bridge = SymbolBridge(make_mock_graph())
    for action in ("ground_sensory", "communicate"):
        intent = Intent(drive_name="integration", action=action, pressure=1.0)
        result = await bridge._handle_drive_intent(intent)
        assert result is None, f"{action} must be byte-identical (None) with flag off"


# ── host-facing discharge: drive → REAL host work → honest discharge ─────────
# The counterpart to the bridge outward stubs above: with the stub retaining pressure,
# the ONLY real relief comes from a host reporting the work it actually did (e.g. agent_b
# runs a real web_research for the integration/ground_sensory drive → discharge).

@pytest.mark.asyncio
async def test_discharge_diffuse_relieves_proportionally(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", False)
    acc = DriveAccumulator()
    d = acc.drives["integration"]                      # → ground_sensory
    d.pressure = 1.0
    sat = d.params.satisfaction
    assert await acc.discharge("integration", outcome_strength=1.0) is True
    assert d.pressure == pytest.approx(max(0.0, 1.0 - sat), abs=1e-6)


@pytest.mark.asyncio
async def test_discharge_scales_and_zero_is_noop(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", False)
    acc = DriveAccumulator()
    d = acc.drives["integration"]
    sat = d.params.satisfaction
    d.pressure = 1.0
    await acc.discharge("integration", outcome_strength=0.5)   # half credit
    assert d.pressure == pytest.approx(1.0 - sat * 0.5, abs=1e-6)
    d.pressure = 1.0
    await acc.discharge("integration", outcome_strength=0.0)   # fired-at, not met → no relief
    assert d.pressure == pytest.approx(1.0, abs=1e-6)


@pytest.mark.asyncio
async def test_discharge_unknown_drive_false(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", False)
    acc = DriveAccumulator()
    assert await acc.discharge("does_not_exist", outcome_strength=1.0) is False


@pytest.mark.asyncio
async def test_discharge_relieves_concern_backed_drive(monkeypatch):
    """Codex P2: a drive that fired from CONCERN pressure must have its concern relieved
    by host discharge — else the concern aggregate stays in _total_pressure and the
    targeted intent just re-fires after cooldown. Mirrors the intent-handler path."""
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
    acc = DriveAccumulator()
    drive = acc.drives["integration"]
    acc.concerns.reinforce("integration", "cluster", {"id": 1},
                           2.0, "ungrounded cluster", drive.params.max_pressure)
    before = acc.concerns.top("integration").pressure
    assert await acc.discharge("integration", outcome_strength=1.0) is True
    top = acc.concerns.top("integration")
    assert top is not None and top.pressure < before   # the CONCERN was relieved, not just diffuse
    assert top.times_acted == 1


@pytest.mark.asyncio
async def test_discharge_zero_outcome_keeps_concern(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
    acc = DriveAccumulator()
    drive = acc.drives["integration"]
    acc.concerns.reinforce("integration", "cluster", {"id": 1},
                           2.0, "ungrounded cluster", drive.params.max_pressure)
    await acc.discharge("integration", outcome_strength=0.0)   # nothing achieved
    top = acc.concerns.top("integration")
    assert top is not None and top.pressure == pytest.approx(2.0)   # NOT relieved
    assert top.times_acted == 1                                     # ...but attempt counted


@pytest.mark.asyncio
async def test_discharge_resolves_mirrored_concern_on_full_outcome(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
    acc = DriveAccumulator()
    drive = acc.drives["integration"]
    acc.concerns.mirror("integration", "curiosity", {"id": 1}, 2.0, "c1",
                        drive.params.max_pressure)
    assert await acc.discharge("integration", outcome_strength=1.0) is True
    assert acc.concerns.top("integration") is None     # fully resolved (resolve_on_action)


@pytest.mark.asyncio
async def test_bridge_discharge_drive_delegates_and_none_safe(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", False)
    bridge = SymbolBridge(make_mock_graph())
    bridge._drives = DriveAccumulator()
    bridge._drives.drives["integration"].pressure = 1.0
    assert await bridge.discharge_drive("integration", outcome_strength=1.0) is True
    assert bridge._drives.drives["integration"].pressure < 1.0
    bridge._drives = None
    assert await bridge.discharge_drive("integration") is False   # no drive system → False
