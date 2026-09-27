"""RC3 (arousal tracks the most-acute drive) + RC2 (starved-drive 'simmer') — both default-off.

Root causes (verified against a live agent): (RC3) arousal's only drives term reads
`drive_pressure_mean`, a flat mean over ALL drives, so a couple of maxed drives (social pinned near
max, novelty pinned by the curiosity mirror) are diluted by many idle ones → low arousal → a
perpetual 'boredom'/'satisfaction' label. (RC2) the event-driven intrinsic drives have net-negative
passive drift + tiny event deltas vs high thresholds, so weak/infrequent inputs drain before they
build.

RC3 fix: a new `drive_pressure_peak` signal = MAX over per-drive `_felt_pressure` (genuine diffuse +
arbitration-BOUNDED concern, saturated at max_pressure); arousal reads it only when
`emotion_arousal_peak` is on. RC2 fix: `drives_starved_simmer` softens decay_rate for starved
closed-loop drives at registry build. Both default OFF ⇒ byte-identical; the off-path tests assert
that.
"""
import pytest

from nmem_sym import config
from nmem_sym.drives import DriveAccumulator, DriveParams, _apply_starved_simmer
from nmem_sym.interoception import Interoceptor
from nmem_sym import drive_registry


@pytest.fixture
def acc(monkeypatch):
    monkeypatch.setattr(config.settings, "concerns_enabled", True)
    return DriveAccumulator()


class _FakePool:
    """Tolerant async pool: every DB read returns a benign default so _collect_signals' DB tail
    (all try/except-guarded) yields defaults and the pre-DB signals we assert on are unaffected."""
    async def fetchval(self, *a, **k):
        return 1

    async def fetchrow(self, *a, **k):
        return None

    async def fetch(self, *a, **k):
        return []


# ── RC3: _felt_pressure ─────────────────────────────────────────────────────

def test_felt_pressure_lets_genuine_diffuse_register(acc):
    """A chronically-high DIFFUSE drive (e.g. social pinned near max) must register its genuine
    pressure — unlike _total_pressure, whose arbitration cap (a Law-3 'just above threshold'
    setpoint on capped drives) crushes it and reads 'calm' when the agent is anything but."""
    d = acc.drives["coherence"]
    d.pressure = 2.99
    felt = acc._felt_pressure("coherence", d)
    total = acc._total_pressure("coherence", d)
    assert felt == pytest.approx(2.99, abs=0.01)          # genuine diffuse passes through
    assert total < felt                                    # arbitration cap crushes _total below it
    assert total <= acc._arbitration_cap("coherence", d) + 1e-9


def test_felt_pressure_bounds_the_curiosity_mirror(acc):
    """The always-on curiosity-mirror concern channel pins novelty's concern aggregate at
    max_pressure. _felt_pressure must bound the CONCERN at the arbitration cap so the mirror can't
    pin arousal at max, while a raw diffuse+concern total would saturate."""
    if "novelty" not in acc.drives:
        pytest.skip("novelty not built in this config")
    d = acc.drives["novelty"]
    d.pressure = 0.0
    maxp = d.params.max_pressure
    # Flood the novelty concern channel well past its arbitration cap.
    acc.concerns.reinforce("novelty", "curiosity_gap", {"topic": "x"}, maxp, "mirror", maxp)
    felt = acc._felt_pressure("novelty", d)
    cap = acc._arbitration_cap("novelty", d)
    raw_total = min(maxp, d.pressure + acc.concerns.aggregate("novelty", maxp))
    assert felt == pytest.approx(cap, abs=1e-6)           # concern bounded at the arbitration cap
    assert felt < raw_total                                # ...strictly below the unbounded total
    assert cap < maxp                                      # (novelty_concern_cap is actually biting)


@pytest.mark.asyncio
async def test_peak_signal_recorded_and_reflects_hot_drive(acc):
    d = acc.drives["coherence"]
    d.pressure = 2.99
    sig = await Interoceptor()._collect_signals(acc, _FakePool(), None)
    assert "drive_pressure_peak" in sig
    # peak ≈ felt(coherence)/max_pressure ≈ ~1.0, and strictly above the diluted mean
    assert sig["drive_pressure_peak"] == pytest.approx(2.99 / d.params.max_pressure, abs=0.02)
    assert sig["drive_pressure_peak"] > sig["drive_pressure_mean"]


@pytest.mark.asyncio
async def test_peak_does_not_mutate_the_mean(acc):
    """Regression: adding drive_pressure_peak must not touch drive_pressure_mean's diffuse-only
    semantics (a concern-backed drive with 0 diffuse keeps mean == 0)."""
    acc.concerns.reinforce("coherence", "edge_pair", {"existing_edge_id": 7}, 0.5, "x", 3.0)
    sig = await Interoceptor()._collect_signals(acc, _FakePool(), None)
    assert sig["drive_pressures"]["coherence"] == pytest.approx(0.0)
    assert sig["drive_pressure_mean"] == pytest.approx(0.0)   # unchanged: still diffuse-only
    # ...but the peak DOES see the concern-backed tension (Michelle's 'stoic/numb' case)
    assert sig["drive_pressure_peak"] > 0.0


# ── RC3: arousal flag switch ─────────────────────────────────────────────────

def _signals(mean, peak):
    return {"drive_pressure_mean": mean, "drive_pressure_peak": peak,
            "dead_end_rate": 0.0, "error_rate": 0.0, "obligation_pressure": 0.0}


def test_arousal_flag_off_reads_mean(monkeypatch):
    monkeypatch.setattr(config.settings, "emotion_arousal_peak", False)
    a = Interoceptor()._compute_arousal(_signals(mean=0.1, peak=0.8), stability=1.0)
    # drives term uses the mean (0.1); with stability 1.0 the instability term is 0.
    assert a == pytest.approx(config.settings.emotion_arousal_weight_drives * 0.1, abs=1e-9)


def test_arousal_flag_on_reads_peak(monkeypatch):
    monkeypatch.setattr(config.settings, "emotion_arousal_peak", True)
    a = Interoceptor()._compute_arousal(_signals(mean=0.1, peak=0.8), stability=1.0)
    assert a == pytest.approx(config.settings.emotion_arousal_weight_drives * 0.8, abs=1e-9)


def test_arousal_peak_lifts_out_of_low_band(monkeypatch):
    """The whole point: a hot drive that the mean diluted now lifts arousal materially."""
    off = Interoceptor()
    monkeypatch.setattr(config.settings, "emotion_arousal_peak", False)
    a_off = off._compute_arousal(_signals(mean=0.14, peak=0.80), stability=1.0)
    monkeypatch.setattr(config.settings, "emotion_arousal_peak", True)
    a_on = off._compute_arousal(_signals(mean=0.14, peak=0.80), stability=1.0)
    assert a_on - a_off == pytest.approx(
        config.settings.emotion_arousal_weight_drives * (0.80 - 0.14), abs=1e-9)
    assert a_on > a_off


# ── RC2: starved-drive simmer ────────────────────────────────────────────────

def test_simmer_off_is_byte_identical(monkeypatch):
    monkeypatch.setattr(config.settings, "drives_starved_simmer", False)
    a = DriveAccumulator()
    for name, spec in drive_registry.DRIVE_REGISTRY.items():
        if name in a.drives:
            assert a.drives[name].params.decay_rate == spec.params_kwargs["decay_rate"]


def _expected_softened(spec, factor):
    """new_decay = passive_rate + (decay_rate - passive_rate) * factor (margin-scaled)."""
    dr = spec.params_kwargs["decay_rate"]
    return spec.passive_rate + (dr - spec.passive_rate) * factor


def test_simmer_on_softens_only_starved_closed_loop(monkeypatch):
    monkeypatch.setattr(config.settings, "drives_starved_simmer", True)
    monkeypatch.setattr(config.settings, "drives_starved_simmer_factor", 0.5)
    a = DriveAccumulator()
    reg = drive_registry.DRIVE_REGISTRY
    # Starved closed-loop intrinsic drives with positive feeds + net-negative drift → softened.
    for name in ("coherence", "uncertainty", "competence"):
        if name in a.drives:
            got = a.drives[name].params.decay_rate
            assert got == pytest.approx(_expected_softened(reg[name], 0.5))
            assert got > reg[name].passive_rate            # net drift stays STRICTLY negative
    # Excluded: autonomously-pumped (novelty), host-actuated (integration), event-free (recall/guilt).
    for name in ("novelty", "integration", "recall", "guilt"):
        if name in a.drives:
            assert a.drives[name].params.decay_rate == pytest.approx(
                reg[name].params_kwargs["decay_rate"])


def test_simmer_helper_selection_rule():
    """Directly exercise the qualification predicate for each exclusion reason."""
    reg = drive_registry.DRIVE_REGISTRY
    with_flag = lambda spec: _apply_starved_simmer(
        spec, DriveParams(**spec.params_kwargs)).decay_rate
    orig = lambda spec: spec.params_kwargs["decay_rate"]
    config.settings.drives_starved_simmer = True
    config.settings.drives_starved_simmer_factor = 0.5
    try:
        assert with_flag(reg["coherence"]) == pytest.approx(_expected_softened(reg["coherence"], 0.5))
        assert with_flag(reg["integration"]) == orig(reg["integration"])   # host-actuated
        assert with_flag(reg["novelty"]) == orig(reg["novelty"])           # autonomous pump
        assert with_flag(reg["guilt"]) == orig(reg["guilt"])               # event-free
    finally:
        config.settings.drives_starved_simmer = False


def test_simmer_never_flips_net_drift_positive():
    """Codex P2 regression: at ANY valid factor (incl. an aggressive 0.25), softened decay must stay
    STRICTLY above passive_rate — otherwise the drive would accumulate pressure from nothing."""
    reg = drive_registry.DRIVE_REGISTRY
    config.settings.drives_starved_simmer = True
    try:
        for factor in (0.25, 0.1, 0.01, 0.5, 1.0):
            config.settings.drives_starved_simmer_factor = factor
            for name in ("coherence", "uncertainty", "competence"):
                spec = reg[name]
                softened = _apply_starved_simmer(spec, DriveParams(**spec.params_kwargs)).decay_rate
                assert softened > spec.passive_rate, (name, factor, softened, spec.passive_rate)
    finally:
        config.settings.drives_starved_simmer = False
        config.settings.drives_starved_simmer_factor = 0.5


def test_simmer_softened_decay_retains_pressure_longer(monkeypatch):
    """Behavioural: with a softened decay_rate, event pressure lingers longer, so weak/infrequent
    events can accumulate toward threshold instead of draining between them."""
    p_fast = DriveParams(decay_rate=0.003)
    p_slow = DriveParams(decay_rate=0.0015)   # simmer ×0.5
    from nmem_sym.drives import Drive
    fast, slow = Drive("x", params=p_fast), Drive("x", params=p_slow)
    fast.pressure = slow.pressure = 0.3
    fast.decay(60.0)
    slow.decay(60.0)
    assert slow.pressure > fast.pressure       # softer decay retains more after the same idle gap
    # neither drifts UP from nothing (no artificial pressure)
    assert slow.pressure <= 0.3 and fast.pressure <= 0.3


# ── RC2: concern-backed event streams simmer too (codex P2 #2) ────────────────

def test_simmer_off_leaves_concern_decay_at_default(monkeypatch):
    monkeypatch.setattr(config.settings, "concerns_enabled", True)
    monkeypatch.setattr(config.settings, "drives_starved_simmer", False)
    a = DriveAccumulator()
    # a starved drive's concerns decay at the global concern_decay (no slow override installed)
    assert a.concerns.decay_rate_for("coherence") == pytest.approx(config.settings.concern_decay)


def test_simmer_on_softens_starved_concern_decay(monkeypatch):
    monkeypatch.setattr(config.settings, "concerns_enabled", True)
    monkeypatch.setattr(config.settings, "drives_starved_simmer", True)
    monkeypatch.setattr(config.settings, "drives_starved_simmer_factor", 0.5)
    a = DriveAccumulator()
    expected = config.settings.concern_decay * 0.5
    for name in ("coherence", "uncertainty", "competence"):
        if name in a.drives:
            assert a.concerns.decay_rate_for(name) == pytest.approx(expected)
    # excluded drives keep the global concern decay
    for name in ("integration", "recall", "guilt"):
        if name in a.drives and name not in a.concerns._drive_decay_overrides:
            assert a.concerns.decay_rate_for(name) == pytest.approx(config.settings.concern_decay)


def test_simmer_concern_retains_more_pressure(monkeypatch):
    """Behavioural through the concern store: a coherence contradiction concern drains less over a
    fixed idle span with simmer on than off."""
    monkeypatch.setattr(config.settings, "concerns_enabled", True)

    def _coherence_concern_after_idle(simmer_on):
        monkeypatch.setattr(config.settings, "drives_starved_simmer", simmer_on)
        monkeypatch.setattr(config.settings, "drives_starved_simmer_factor", 0.5)
        a = DriveAccumulator()
        a.concerns.reinforce("coherence", "edge_pair", {"existing_edge_id": 1}, 0.3, "x", 3.0)
        a.concerns.decay_all(30.0)     # a short idle gap (linear decay; both stay above the 0.05 floor)
        return a.concerns.aggregate("coherence", 3.0)

    on = _coherence_concern_after_idle(True)
    off = _coherence_concern_after_idle(False)
    assert on > off > 0.0               # simmer retains more concern-backed pressure; both survive


def test_simmer_does_not_disable_suppression(monkeypatch):
    """Codex P2 #3 regression: simmering a drive's concern decay must NOT exempt it from emotional
    suppression (scale_all). A coherence concern must still be dampened by regulation's `suppress`
    even with simmer on — the retain override changes retention only, not regulation."""
    monkeypatch.setattr(config.settings, "concerns_enabled", True)
    monkeypatch.setattr(config.settings, "drives_starved_simmer", True)
    monkeypatch.setattr(config.settings, "drives_starved_simmer_factor", 1.0)   # documented no-op
    a = DriveAccumulator()
    a.concerns.reinforce("coherence", "edge_pair", {"existing_edge_id": 2}, 0.8, "x", 3.0)
    a.concerns.scale_all(0.5)           # emotional suppression
    assert a.concerns.aggregate("coherence", 3.0) == pytest.approx(0.4, abs=1e-6)
    # coherence must NOT have leaked into the suppression-exempt tiers
    assert "coherence" not in a.concerns._slow_decay_overrides
    assert "coherence" not in a.concerns._drive_decay_overrides
