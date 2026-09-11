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


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
