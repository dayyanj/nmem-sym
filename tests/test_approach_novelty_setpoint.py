"""Approach-mode novelty is setpoint-seeking, not an unconditional pump.

Regression for the novelty-domination pathology: a flat +0.1/tick approach injection outpaced decay
and the learning-discharge events, pinning novelty at max_pressure (3.0, ~4x its 0.7 threshold) where
it dominated arbitration and never relaxed on a young graph. Approach now injects only the HEADROOM up
to `approach_novelty_setpoint` — dominant early (setpoint > threshold), but bounded and dischargeable.

DriveAccumulator + Regulator are both DB-free, so this is a pure in-memory unit test."""
from nmem_sym.drives import DriveAccumulator
from nmem_sym.regulation import Regulator
from nmem_sym import config


def _apply_approach(reg, acc):
    # the approach branch ignores `emotion`; pass None (it is only read by other strategies)
    return reg._apply_strategy("approach", None, acc, {})


def test_approach_injects_headroom_and_saturates_at_setpoint():
    sp = config.settings.approach_novelty_setpoint
    assert sp < 3.0, "setpoint must be below max_pressure or the temper is a no-op"
    reg, acc = Regulator(), DriveAccumulator()
    nov = acc.drives["novelty"]

    # from 0, one tick injects a full 0.1 step (plenty of headroom)
    assert nov.pressure == 0.0
    mod = _apply_approach(reg, acc)
    assert abs(nov.pressure - 0.1) < 1e-9
    assert mod["novelty_injection"] == 0.1

    # just below the setpoint → inject only the remaining headroom, landing exactly on setpoint
    nov.pressure = sp - 0.04
    mod = _apply_approach(reg, acc)
    assert abs(nov.pressure - sp) < 1e-9
    assert abs(mod["novelty_injection"] - 0.04) < 1e-9

    # at/above the setpoint → inject nothing (no runaway to max_pressure)
    nov.pressure = sp
    mod = _apply_approach(reg, acc)
    assert abs(nov.pressure - sp) < 1e-9
    assert mod["novelty_injection"] == 0.0


def test_repeated_approach_never_exceeds_setpoint():
    sp = config.settings.approach_novelty_setpoint
    reg, acc = Regulator(), DriveAccumulator()
    nov = acc.drives["novelty"]
    # many ticks with NO discharge (the young-graph case) — legacy would have climbed to 3.0
    for _ in range(200):
        _apply_approach(reg, acc)
    assert nov.pressure <= sp + 1e-9
    assert nov.pressure > nov.params.threshold          # still DOMINANT early (newborn prior intact)


# ── Completing the temper: the ARBITRATION cap on the concern channel ──────────────
# The setpoint above only bounds the emotion PUMP (diffuse). The always-on curiosity-mirror
# concern channel independently re-pins novelty's AGGREGATE at max_pressure, bypassing the
# setpoint — so under the winner-take-all arbiter novelty starves every other drive. These
# cover novelty_concern_cap: capping the arbitration total (diffuse + concern aggregate) too.
from nmem_sym.concerns import ConcernStore                                    # noqa: E402
import pytest                                                                 # noqa: E402


@pytest.fixture
def cap_flag():
    """Toggle novelty_concern_cap around a test, restoring the prior value. Also pins the §7.3b
    maturity schedule OFF (default-ON in production) so `_arbitration_cap` returns the fixed base
    setpoint these cap tests assert; the maturity modulation is tested in tests/test_drive_maturity."""
    orig = config.settings.novelty_concern_cap
    orig_mat = config.settings.drives_maturity_schedule
    config.settings.drives_maturity_schedule = False

    def _set(on: bool):
        config.settings.novelty_concern_cap = on
    yield _set
    config.settings.novelty_concern_cap = orig
    config.settings.drives_maturity_schedule = orig_mat


def _acc_with_pinned_novelty():
    """A DriveAccumulator whose novelty concern channel is pinned at max via curiosity mirrors
    (two 2.0 concerns → aggregate saturates), the live pathology on a young agent."""
    acc = DriveAccumulator()
    acc.concerns = ConcernStore(floor=0.05, max_per_drive=50, decay_rate=0.1)
    maxp = acc.drives["novelty"].params.max_pressure
    acc.concerns.reinforce("novelty", "curiosity_signal", {"id": 1}, 2.0, "", maxp)
    acc.concerns.reinforce("novelty", "curiosity_signal", {"id": 2}, 2.0, "", maxp)
    return acc


def test_arbitration_cap_is_max_pressure_off_and_setpoint_on(cap_flag):
    acc = DriveAccumulator()
    nov, comp = acc.drives["novelty"], acc.drives["competence"]
    sp = config.settings.approach_novelty_setpoint
    cap_flag(False)
    assert acc._arbitration_cap("novelty", nov) == nov.params.max_pressure    # off → byte-identical
    comp_cap_off = acc._arbitration_cap("competence", comp)
    cap_flag(True)
    assert acc._arbitration_cap("novelty", nov) == sp                          # novelty capped
    # The novelty flag affects ONLY novelty. Every always-on drive now carries its OWN absolute
    # Phase-1 setpoint (competence/coherence/uncertainty/integration), so none is an "uncapped"
    # control — the invariant is flag-INVARIANCE: competence's cap is its own setpoint regardless of
    # the novelty flag.
    assert acc._arbitration_cap("competence", comp) == comp_cap_off
    assert acc._arbitration_cap("competence", comp) == config.settings.competence_setpoint


def test_off_state_leaves_novelty_pinned_at_max(cap_flag):
    cap_flag(False)
    acc = _acc_with_pinned_novelty()
    nov = acc.drives["novelty"]
    assert acc._total_pressure("novelty", nov) == pytest.approx(nov.params.max_pressure)


def test_cap_on_bounds_novelty_total_at_setpoint(cap_flag):
    cap_flag(True)
    acc = _acc_with_pinned_novelty()
    nov = acc.drives["novelty"]
    sp = config.settings.approach_novelty_setpoint
    assert acc._total_pressure("novelty", nov) == pytest.approx(sp)
    assert acc._fire_pressure("novelty", nov) == pytest.approx(sp)     # firing agrees with total
    assert sp > nov.params.threshold                                   # still DOMINANT over idle field


def test_cap_lets_a_real_drive_overtake_novelty(cap_flag):
    """The starvation fix: a drive that accrues real pressure ABOVE the setpoint wins the
    arbiter when the cap is on, but loses to pinned-at-max novelty when it is off."""
    sp = config.settings.approach_novelty_setpoint
    acc = _acc_with_pinned_novelty()
    acc.drives["uncertainty"].pressure = sp + 0.3      # e.g. a couple of overdue-prediction concerns' worth

    cap_flag(False)
    assert acc.dominant_drive()[0] == "novelty"        # pinned at 3.0 → starves uncertainty

    cap_flag(True)
    assert acc.dominant_drive()[0] == "uncertainty"    # novelty capped at setpoint → real pressure wins


def test_cap_never_disables_novelty_below_its_threshold(cap_flag, monkeypatch):
    """codex P2: a setpoint <= novelty's threshold must NOT cap (which would silently make novelty
    unable to fire even with a saturated concern channel). Below/at threshold → no cap; the drive
    stays eligible. A sane setpoint (threshold < sp < max) still caps."""
    cap_flag(True)
    acc = _acc_with_pinned_novelty()
    nov = acc.drives["novelty"]
    thr, maxp = nov.params.threshold, nov.params.max_pressure

    monkeypatch.setattr(config.settings, "approach_novelty_setpoint", thr - 0.1)
    assert acc._arbitration_cap("novelty", nov) == maxp                 # degenerate → no cap
    assert acc._total_pressure("novelty", nov) == pytest.approx(maxp)   # novelty NOT disabled
    assert acc._fire_pressure("novelty", nov) >= thr                    # still firing-eligible

    monkeypatch.setattr(config.settings, "approach_novelty_setpoint", thr)      # == threshold → no cap
    assert acc._arbitration_cap("novelty", nov) == maxp

    monkeypatch.setattr(config.settings, "approach_novelty_setpoint", thr + 0.5)  # sane → caps
    assert acc._arbitration_cap("novelty", nov) == pytest.approx(thr + 0.5)


def test_cap_applies_on_diffuse_only_path_when_no_concern_store(cap_flag):
    """codex P2: with concerns=None the cap must still bound diffuse novelty (was bypassed by the
    early `return drive.pressure`). Off-state stays byte-identical (cap == max_pressure)."""
    sp = config.settings.approach_novelty_setpoint
    acc = DriveAccumulator()
    acc.concerns = None
    acc.drives["novelty"].pressure = 3.0
    nov = acc.drives["novelty"]

    cap_flag(False)
    assert acc._total_pressure("novelty", nov) == pytest.approx(3.0)    # off → diffuse unchanged
    cap_flag(True)
    assert acc._total_pressure("novelty", nov) == pytest.approx(sp)     # on → capped even sans store
    assert acc._actionable_pressure("novelty", nov, None) == pytest.approx(sp)


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
