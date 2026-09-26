"""Pressure-driven heartbeat (event-mode wake) — the lazy-decay core.

Pure, deterministic tests (the clock is injected as `now`): the lazy compute-on-read
`effective_pressure`/`settle` must equal the iterated fixed-tick decay in the unsaturated
range, and `next_deadline` must schedule the right wake. See
docs/design/pressure-driven-heartbeat.md (nmem repo).
"""
import asyncio
import time

import pytest

from nmem_sym.drives import Drive, DriveAccumulator, DriveParams


# ── effective_pressure / settle ─────────────────────────────────

def test_effective_pressure_unset_returns_pressure():
    d = Drive("x", pressure=1.5)                      # last_updated == 0 (never settled)
    assert d.effective_pressure(now=1000.0) == 1.5


def test_effective_pressure_folds_drift_without_mutating():
    d = Drive("x", pressure=1.0, params=DriveParams(decay_rate=0.01, max_pressure=3.0))
    d.passive_rate = 0.03
    d.last_updated = 100.0                            # net 0.02/s over 10s → +0.2
    assert d.effective_pressure(now=110.0) == pytest.approx(1.2)
    assert d.pressure == 1.0                          # non-mutating


def test_effective_pressure_clamps_zero_and_max():
    lo = Drive("x", pressure=0.1, params=DriveParams(decay_rate=0.05, max_pressure=3.0))
    lo.last_updated = 0.001
    assert lo.effective_pressure(now=100.0) == 0.0    # decays past 0 → clamp
    hi = Drive("y", pressure=2.9, params=DriveParams(decay_rate=0.0, max_pressure=3.0))
    hi.passive_rate = 1.0
    hi.last_updated = 0.001
    assert hi.effective_pressure(now=100.0) == 3.0    # drifts past max → clamp


def test_settle_mutates_and_stamps():
    d = Drive("x", pressure=1.0, params=DriveParams(decay_rate=0.01))
    d.passive_rate = 0.03
    d.last_updated = 50.0
    d.settle(now=60.0)                                # +0.02*10 = +0.2
    assert d.pressure == pytest.approx(1.2)
    assert d.last_updated == 60.0


# ── equivalence: lazy settle == iterated fixed-tick decay ───────

@pytest.mark.parametrize("passive,decay,p0", [
    (0.0, 0.01, 2.0),      # pure decay
    (0.03, 0.005, 1.0),    # net rising
    (0.005, 0.02, 1.5),    # net falling (stays > 0)
])
def test_lazy_settle_equals_iterated_fixed_tick(passive, decay, p0):
    """The whole point of the design: the event-mode closed form must reproduce the
    timer-mode summed decay to float tolerance (in the unsaturated range)."""
    dt, n = 0.1, 100
    params = DriveParams(decay_rate=decay, max_pressure=10.0)     # roomy → unsaturated

    timer = Drive("t", pressure=p0, params=params)                # iterated (timer path)
    for _ in range(n):
        if passive > 0:
            timer.accumulate(passive * dt)
        timer.decay(dt)

    lazy = Drive("l", pressure=p0, params=params)                 # one settle (event path)
    lazy.passive_rate = passive
    lazy.last_updated = 1000.0
    lazy.settle(now=1000.0 + dt * n)

    assert lazy.pressure == pytest.approx(timer.pressure, abs=1e-9)


# ── next_deadline ────────────────────────────────────────────────

def _quiesce(acc: DriveAccumulator) -> None:
    """Zero every drive so a single drive under test is the only contributor."""
    for d in acc.drives.values():
        d.pressure = 0.0
        d.passive_rate = 0.0
        d.params.decay_rate = 0.0
        d.last_triggered = 0.0


def test_next_deadline_rising_drive_returns_time_to_cross():
    acc = DriveAccumulator()
    _quiesce(acc)
    d = acc.drives["novelty"]                         # threshold 0.7
    d.pressure = 0.5
    d.passive_rate = 0.02                             # net +0.02/s → (0.7-0.5)/0.02 = 10s
    dl = acc.next_deadline(now=10_000.0, max_sleep=300.0)
    assert dl == pytest.approx(10.0, abs=1e-6)


def test_next_deadline_over_threshold_on_cooldown_returns_cooldown_left():
    acc = DriveAccumulator()
    _quiesce(acc)
    d = acc.drives["novelty"]
    d.pressure = 1.0                                  # over threshold 0.7
    d.params.cooldown = 45.0
    d.last_triggered = 1000.0                         # fired 5s before now → 40s left
    dl = acc.next_deadline(now=1005.0, max_sleep=300.0)
    assert dl == pytest.approx(40.0, abs=1e-6)


def test_next_deadline_capped_when_nothing_rising():
    acc = DriveAccumulator()
    _quiesce(acc)                                     # all flat below threshold
    assert acc.next_deadline(now=10_000.0, max_sleep=120.0) == pytest.approx(120.0)


# ── evaluate: settle + arbiter (fires when warranted) ───────────

def test_event_mode_settles_before_applying_event_delta():
    """Regression: a fresh event after a long idle must NOT be retro-decayed. In event
    mode, inject_pressure settles stale drift first, so decay that overshoots 0 can't eat
    the new delta. (Codex P2.)"""
    acc = DriveAccumulator()
    acc._wake_mode = "event"
    clock = {"t": 100.0}
    acc._clock = lambda: clock["t"]
    d = acc.drives["novelty"]
    d.pressure = 1.0
    d.passive_rate = 0.0
    d.params.decay_rate = 0.01                # 200s decay budget = 2.0, overshoots 1.0
    d.last_updated = 100.0
    acc._last_settle = 100.0
    clock["t"] = 300.0                        # 200s idle, then a fresh event
    acc.inject_pressure("novelty", 0.5, reason="fresh")
    # correct: settle(300) → clamp(1.0 − 2.0, 0) = 0, then +0.5 = 0.5
    # (the buggy add-then-settle would give clamp(1.5 − 2.0, 0) = 0 — event lost)
    assert d.pressure == pytest.approx(0.5, abs=1e-6)
    assert d.last_updated == 300.0


@pytest.mark.asyncio
async def test_evaluate_settles_then_fires():
    acc = DriveAccumulator()
    now = time.monotonic()
    d = acc.drives["novelty"]
    d.pressure = 1.0                                  # over threshold, fresh → off cooldown
    d.last_updated = now
    intents = await acc.evaluate(now)
    assert any(i.drive_name == "novelty" for i in intents)


# ── event-wake loop plumbing ────────────────────────────────────

def test_timer_mode_inject_does_not_lazy_settle():
    """In timer mode, inject_pressure is a plain add (drift comes from ticks) — no lazy
    settle, so drift is never double-applied. (Codex P2 — obligations fallback.)"""
    acc = DriveAccumulator()
    acc._wake_mode = "timer"
    d = acc.drives["novelty"]
    d.pressure = 1.0
    d.last_updated = 0.0
    acc.inject_pressure("novelty", 0.5)
    assert d.pressure == 1.5                          # plain add
    assert d.last_updated == 0.0                      # not stamped → no lazy drift applied


def test_request_wake_only_sets_event_in_event_mode():
    acc = DriveAccumulator()
    acc._wake_mode = "timer"
    acc._request_wake()
    assert not acc._pressure_event.is_set()          # timer mode: inert
    acc._wake_mode = "event"
    acc._request_wake()
    assert acc._pressure_event.is_set()


@pytest.mark.asyncio
async def test_wait_next_wakes_early_on_pressure_event():
    acc = DriveAccumulator()
    acc._wake_mode = "event"
    _quiesce(acc)                                    # nothing rising → deadline is the cap
    acc._pressure_event.set()                        # a pending wake
    await asyncio.wait_for(acc.wait_next(max_sleep=300.0), timeout=1.0)  # returns despite huge cap
    assert not acc._pressure_event.is_set()          # cleared after waiting


@pytest.mark.asyncio
async def test_wait_next_times_out_at_deadline():
    acc = DriveAccumulator()
    acc._wake_mode = "event"
    _quiesce(acc)
    await asyncio.wait_for(acc.wait_next(max_sleep=0.02), timeout=1.0)   # no event → timeout path


@pytest.mark.asyncio
async def test_run_event_mode_fires_on_injected_pressure():
    """End-to-end event loop: an injected pressure wakes the loop, which evaluates and
    fires — no fixed poll cadence involved."""
    acc = DriveAccumulator()
    acc._wake_mode = "event"
    fired = []

    async def handler(intent):
        fired.append(intent.drive_name)
        return 1.0

    acc.on_intent(handler)
    task = asyncio.create_task(acc.run())
    await asyncio.sleep(0.02)                         # let the loop reach its first wait
    acc.inject_pressure("novelty", 1.0)              # over threshold → sets the wake event
    for _ in range(50):
        if fired:
            break
        await asyncio.sleep(0.02)
    acc.stop()                                       # must wake wait_next itself (no manual set)
    await asyncio.wait_for(task, timeout=1.0)         # stop() unblocks the loop → exits promptly
    assert "novelty" in fired


# ── T102: bridge.wait_next passthrough (host drive loop → sym accumulator) ──

@pytest.mark.asyncio
async def test_bridge_wait_next_delegates_to_drives():
    """T102: SymbolBridge.wait_next forwards the host loop's max_sleep to the accumulator's wait_next
    (the accumulator is the authority; the bridge only crosses the host→sym boundary)."""
    from nmem_sym.bridge import SymbolBridge
    from tests.test_bridge import make_mock_graph
    b = SymbolBridge(make_mock_graph())
    seen = {}

    class _Drives:
        async def wait_next(self, max_sleep):
            seen["max_sleep"] = max_sleep

    b._drives = _Drives()
    await b.wait_next(max_sleep=42.0)
    assert seen["max_sleep"] == 42.0


@pytest.mark.asyncio
async def test_bridge_wait_next_falls_back_to_sleep_without_drives(monkeypatch):
    """If drives aren't up (or lack wait_next), the passthrough must plain-sleep max_sleep — never
    wedge the host loop."""
    from nmem_sym.bridge import SymbolBridge
    from tests.test_bridge import make_mock_graph
    b = SymbolBridge(make_mock_graph())
    b._drives = None
    slept = {}

    async def fake_sleep(s):
        slept["s"] = s

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    await b.wait_next(max_sleep=7.5)
    assert slept["s"] == 7.5
