"""Chronos (Phase 1) — the persistent temporal anchors behind the TEMPORAL SELF boot block.

Mock-pool unit tests: the clock math, the seed/reload/persist lifecycle, and the two invariants that
matter for a "biological clock" — age keeps growing across restarts (inception preserved) while awake
resets each process boot.
"""
import time

import pytest

from nmem_sym.chronos import Chronos


class _FakePool:
    """Enough asyncpg surface for Chronos: execute() no-ops; fetchrow() returns a preset state row
    (or None), and returns None for the inception-seed MIN(created_at) probes."""

    def __init__(self, state_row=None):
        self._state_row = state_row
        self.executed = []

    async def execute(self, sql, *args):
        self.executed.append((sql, args))

    async def fetchrow(self, sql, *args):
        if "MIN(created_at)" in sql:
            return None                      # no prior durable trace → seed falls back to now
        return self._state_row              # the persisted symbol_temporal_state row (or None)


def test_temporal_self_inputs_are_elapsed_spans():
    ch = Chronos("a")
    ch.identity_began_at, ch.activation_at, ch.last_consolidation_at = 100.0, 1000.0, 1200.0
    out = ch.temporal_self_inputs(now=1300.0)
    assert out == {"age_seconds": 1200.0, "awake_seconds": 300.0, "since_consolidation_seconds": 100.0}


def test_temporal_self_inputs_omits_unknown_anchors():
    ch = Chronos("a")                        # nothing loaded
    assert ch.temporal_self_inputs(now=500.0) == {}
    ch.activation_at = 400.0
    assert ch.temporal_self_inputs(now=500.0) == {"awake_seconds": 100.0}


def test_note_consolidation_sets_anchor():
    ch = Chronos("a")
    ch.note_consolidation(when=5000.0)
    assert ch.last_consolidation_at == 5000.0


def test_reflection_pressure_rises_and_discharges():
    ch = Chronos("a")
    ch.activation_at = 1000.0                       # no reflection yet → baseline = activation
    interval = 6 * 3600
    assert ch.reflection_pressure(1000.0, interval) == 0.0
    assert ch.reflection_pressure(1000.0 + 3 * 3600, interval) == pytest.approx(0.5)
    assert ch.reflection_due(1000.0 + 6 * 3600, interval) is True
    assert ch.reflection_due(1000.0 + 5 * 3600, interval) is False
    ch.note_reflection(when=1000.0 + 6 * 3600)      # discharge
    assert ch.reflection_pressure(1000.0 + 6 * 3600, interval) == 0.0


@pytest.mark.asyncio
async def test_fresh_agent_seeds_inception_and_activation():
    pool = _FakePool(state_row=None)         # brand-new agent, no persisted row
    ch = Chronos("new")
    before = time.time()
    await ch.ensure_loaded(pool)
    assert ch.identity_began_at is not None and ch.identity_began_at >= before - 1   # seeded ~now
    assert ch.activation_at is not None and ch.activation_at >= before - 1
    assert ch._loaded is True


@pytest.mark.asyncio
async def test_reload_preserves_inception_but_resets_awake():
    """The core biological-clock invariant across a restart: age keeps growing (inception from the DB
    is preserved), awake resets to this process's activation."""
    row = {"identity_began_at": 1000.0, "last_consolidation_at": 2000.0,
           "last_reflection_at": None, "oscillator_phases": {}, "circadian_offset": 0.0}
    pool = _FakePool(state_row=row)
    ch = Chronos("mature")
    now0 = time.time()
    await ch.ensure_loaded(pool)
    assert ch.identity_began_at == 1000.0                 # age anchor preserved (not reset)
    assert ch.last_consolidation_at == 2000.0
    assert ch.activation_at >= now0 - 1                   # awake anchor is THIS process's boot
    # age is huge (since 1970-era epoch 1000), awake is ~0 — the two clocks are independent
    out = ch.temporal_self_inputs()
    assert out["age_seconds"] > out["awake_seconds"]
    assert out["awake_seconds"] < 5


@pytest.mark.asyncio
async def test_ensure_loaded_is_idempotent():
    pool = _FakePool(state_row=None)
    ch = Chronos("x")
    await ch.ensure_loaded(pool)
    first_activation = ch.activation_at
    await ch.ensure_loaded(pool)             # second call is a no-op (already loaded)
    assert ch.activation_at == first_activation


def test_consolidation_pressure_rises_and_discharges():
    ch = Chronos("a")
    ch.activation_at = 1000.0          # no consolidation yet → baseline is activation
    interval = 18 * 3600
    assert ch.consolidation_pressure(1000.0, interval) == 0.0
    assert ch.consolidation_pressure(1000.0 + 9 * 3600, interval) == pytest.approx(0.5)
    assert ch.consolidation_pressure(1000.0 + 18 * 3600, interval) == 1.0
    assert ch.consolidation_pressure(1000.0 + 40 * 3600, interval) == 1.0     # clamped
    assert ch.consolidation_due(1000.0 + 18 * 3600, interval) is True
    assert ch.consolidation_due(1000.0 + 17 * 3600, interval) is False
    # a consolidation discharges the pressure (baseline moves to the dream time)
    ch.note_consolidation(when=1000.0 + 18 * 3600)
    assert ch.consolidation_pressure(1000.0 + 18 * 3600, interval) == 0.0


def test_consolidation_baseline_prefers_last_consolidation():
    ch = Chronos("a")
    ch.activation_at = 1000.0
    assert ch._consolidation_baseline() == 1000.0          # falls back to activation
    ch.last_consolidation_at = 5000.0
    assert ch._consolidation_baseline() == 5000.0          # real consolidation wins


def test_oscillators_surface_slow_rhythms_with_phase_words():
    ch = Chronos("a")
    osc = ch.oscillators(now=1_790_000_000.0)
    assert set(osc.keys()) == {"exploration", "reflection"}
    for v in osc.values():
        assert -1.0 <= v["value"] <= 1.0
        assert v["phase"] in {"peak", "rising", "waning", "low"}


def test_temporal_self_inputs_includes_phase2_when_interval_given():
    ch = Chronos("a")
    ch.identity_began_at, ch.activation_at = 100.0, 1000.0
    base = ch.temporal_self_inputs(now=1000.0 + 9 * 3600)          # no interval → phase-1 only
    assert "consolidation_pressure" not in base and "oscillators" not in base
    full = ch.temporal_self_inputs(now=1000.0 + 9 * 3600, consolidation_interval_s=18 * 3600)
    assert full["consolidation_pressure"] == pytest.approx(0.5)
    assert "exploration" in full["oscillators"]


def test_effective_consolidation_interval_bounded_by_reflection(monkeypatch):
    ch = Chronos("a")
    base = 64800.0
    # force reflection to its extremes by stubbing the oscillator value
    monkeypatch.setattr(ch, "oscillator_value", lambda name, now=None: 1.0)   # reflection-peak
    assert ch.effective_consolidation_interval(base, now=0) == pytest.approx(base * 0.7)  # shorter
    monkeypatch.setattr(ch, "oscillator_value", lambda name, now=None: -1.0)  # reflection-trough
    assert ch.effective_consolidation_interval(base, now=0) == pytest.approx(base * 1.3)  # longer
    monkeypatch.setattr(ch, "oscillator_value", lambda name, now=None: 0.0)
    assert ch.effective_consolidation_interval(base, now=0) == pytest.approx(base)          # neutral


def test_novelty_passive_factor_bounded_and_directional(monkeypatch):
    ch = Chronos("a")
    base = 0.002
    monkeypatch.setattr(ch, "oscillator_value", lambda name, now=None: 1.0)   # exploration-peak
    hi = ch.novelty_passive_factor(base, now=0, household_active=1.0)          # + active household
    lo_ch = Chronos("b")
    monkeypatch.setattr(lo_ch, "oscillator_value", lambda name, now=None: -1.0)  # exploration-trough
    lo = lo_ch.novelty_passive_factor(base, now=0, household_active=0.0)       # + quiet household
    assert hi > base and lo < base                     # more exploratory hot, conservative cold
    assert base * 0.5 <= lo and hi <= base * 1.6       # clamped both ends
    # no household data → household term drops out (no crash, still exploration-driven)
    assert ch.novelty_passive_factor(base, now=0, household_active=None) > base


@pytest.mark.asyncio
async def test_flush_debounces_and_forces():
    ch = Chronos("x")
    ch.identity_began_at, ch.activation_at = 1.0, 2.0
    pool = _FakePool(state_row=None)
    await ch.flush(pool, force=True)         # forced write
    n1 = len([e for e in pool.executed if "INSERT INTO symbol_temporal_state" in e[0]])
    assert n1 == 1
    await ch.flush(pool)                     # debounced immediately after → no new INSERT
    n2 = len([e for e in pool.executed if "INSERT INTO symbol_temporal_state" in e[0]])
    assert n2 == 1
