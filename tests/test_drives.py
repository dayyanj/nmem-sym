"""
Tests for the drive accumulator — focused on the 0.8.0 Bug 1 fix:
pressure relief must follow a *successful* action, not fire time.

See .dev-notes/0.8.0-per-problem-concerns.md.
"""
import pytest

from nmem_sym.drives import Drive, DriveParams, DriveAccumulator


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
        return None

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
