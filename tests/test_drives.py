"""
Tests for the drive accumulator — focused on the 0.8.0 Bug 1 fix:
pressure relief must follow a *successful* action, not fire time.

See .dev-notes/0.8.0-per-problem-concerns.md.
"""
import pytest

from nmem_sym import config as sym_config
from nmem_sym.drives import Drive, DriveParams, DriveAccumulator


# ── VALIDATION: does honest discharge actually hold pressure when no work was done? ──
# Hypothesis: an abstaining handler returning None (e.g. comms.on_intent for a non-communicate
# intent — always registered alongside _handle_drive_intent) is counted as "fully handled"
# (strengths.append(1.0)), so max() forces full relief even when the acting handler honestly
# returned 0.0. If true, honest discharge is defeated whenever any non-matching handler exists.

@pytest.mark.asyncio
async def test_control_honest_zero_discharge_holds_pressure_single_handler(monkeypatch):
    """CONTROL: with a SINGLE honest handler returning 0.0 (acted, achieved nothing), the drive
    must NOT be relieved. This is honest discharge working as intended."""
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    acc = DriveAccumulator()
    acc.drives["coherence"].pressure = 2.0

    async def did_no_work(_intent):
        return 0.0

    acc.on_intent(did_no_work)
    await acc.tick(dt=0.0)
    assert acc.drives["coherence"].pressure == pytest.approx(2.0)   # held — no work, no relief


@pytest.mark.asyncio
async def test_abstaining_none_handler_does_not_defeat_honest_discharge(monkeypatch):
    """FIXED (Loop -1): a SECOND handler that abstains (returns None, as comms does for a
    non-communicate intent) must NOT vote for relief. With the acting handler honestly returning
    0.0, the drive stays fully pressured — the abstaining None no longer forces full relief.
    (Pre-fix this fully relieved to 1.5, defeating honest discharge on any agent with >1 handler.)"""
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    acc = DriveAccumulator()
    acc.drives["coherence"].pressure = 2.0

    async def did_no_work(_intent):
        return 0.0

    async def abstains(_intent):
        return None            # non-matching handler (comms on a dreamstate intent) → abstain

    acc.on_intent(did_no_work)
    acc.on_intent(abstains)
    await acc.tick(dt=0.0)
    assert acc.drives["coherence"].pressure == pytest.approx(2.0)   # HELD — abstain doesn't relieve


@pytest.mark.asyncio
async def test_all_handlers_abstain_no_relief(monkeypatch):
    """Registered handlers that ALL abstain (none handled the action) → no relief (deferred)."""
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    acc = DriveAccumulator()
    acc.drives["coherence"].pressure = 2.0

    async def abstains(_intent):
        return None

    acc.on_intent(abstains)
    await acc.tick(dt=0.0)
    assert acc.drives["coherence"].pressure == pytest.approx(2.0)   # unhandled → held


# ── Drive unit: mark_fired / relieve split ──────────────────────

def test_mark_fired_starts_cooldown_without_dropping_pressure():
    d = Drive("coherence", pressure=1.0, params=DriveParams(satisfaction=0.6))
    d.mark_fired()
    assert d.pressure == 1.0            # untouched
    assert d.times_triggered == 1
    assert d.last_triggered > 0.0       # cooldown clock started


def test_relieve_drops_by_satisfaction_then_by_amount():
    d = Drive("coherence", pressure=1.0, params=DriveParams(satisfaction=0.6))
    d.relieve()
    assert d.pressure == pytest.approx(0.4)
    d.relieve(0.1)
    assert d.pressure == pytest.approx(0.3)
    d.relieve(10.0)                     # never goes negative
    assert d.pressure == 0.0


def test_satisfy_is_mark_fired_plus_relieve():
    d = Drive("coherence", pressure=1.0, params=DriveParams(satisfaction=0.6))
    d.satisfy()
    assert d.pressure == pytest.approx(0.4)
    assert d.times_triggered == 1


# ── tick(): relief is deferred until the action succeeds ────────

def _prime(acc: DriveAccumulator, drive: str, pressure: float):
    """Force one drive above threshold so it wins the arbiter."""
    acc.drives[drive].pressure = pressure


@pytest.mark.asyncio
async def test_failed_handler_does_not_relieve_pressure():
    """Bug 1: a handler that raises must NOT discharge the drive."""
    acc = DriveAccumulator()
    _prime(acc, "coherence", 2.0)

    async def boom(_intent):
        raise RuntimeError("action failed")

    acc.on_intent(boom)
    before = acc.drives["coherence"].pressure
    intents = await acc.tick(dt=0.0)

    assert len(intents) == 1                          # it still fired
    assert acc.drives["coherence"].times_triggered == 1  # cooldown started
    assert acc.drives["coherence"].pressure == before    # ...but NOT relieved


@pytest.mark.asyncio
async def test_successful_handler_relieves_pressure():
    acc = DriveAccumulator()
    _prime(acc, "coherence", 2.0)

    async def ok(_intent):
        return 1.0     # acted + fully handled (None now means ABSTAIN, not full relief)

    acc.on_intent(ok)
    intents = await acc.tick(dt=0.0)

    assert len(intents) == 1
    # coherence satisfaction defaults to 0.5 in DriveAccumulator
    assert acc.drives["coherence"].pressure == pytest.approx(1.5)


@pytest.mark.asyncio
async def test_no_handler_relieves_for_backward_compat():
    """With no handler the caller consumes the returned intents; we relieve
    to preserve pre-0.8.0 semantics."""
    acc = DriveAccumulator()
    _prime(acc, "coherence", 2.0)

    intents = await acc.tick(dt=0.0)
    assert len(intents) == 1
    assert acc.drives["coherence"].pressure == pytest.approx(1.5)
