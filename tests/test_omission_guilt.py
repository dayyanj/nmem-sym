"""Loop 2e — omission guilt (willful blindness vs naivety).

Unit-covers the pure, no-DB pieces of the perception-time damping + maturation loop:
  • the conscience-gated damping gate (_should_damp) + the shared conscience hook;
  • damping mints an attenuated coherence concern + a durable-but-evictable '_damped' stamp;
  • a damped signal that RECURS while its stamp is alive matures into an A7 papered_over guilt
    concern (and retires the stamp), while a stamp that times out leaves NO guilt (naivety);
  • the '_damped' stamp is slow-decaying yet NOT durable (it evicts — the naivety window);
  • the flag coerces the whole affective stack.
The DB-bound reckon/clawback is the A7 path (already validated); omission guilt reuses it verbatim.
"""
import random
import warnings

import pytest

from nmem_sym import config as sym_config
from nmem_sym.concerns import ConcernStore, concern_key
from nmem_sym.drives import DriveAccumulator, DAMPED_DRIVE, DAMPABLE_EVENTS


# ── fixtures ──────────────────────────────────────────────────────────────

def _omission_settings(monkeypatch, on=True):
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    monkeypatch.setattr(sym_config.settings, "drives_relief_engine", True)
    monkeypatch.setattr(sym_config.settings, "drives_affective_integrity", True)
    monkeypatch.setattr(sym_config.settings, "drives_omission_guilt", on)


def _disputed(hyp_id=1):
    return {"type": "hypothesis.disputed", "data": {"hypothesis_id": hyp_id, "description": "H"}}


def _coh_key(hyp_id=1):
    return concern_key("coherence", "hypothesis", {"hypothesis_id": hyp_id})


def _stamp_key(hyp_id=1):
    return concern_key(DAMPED_DRIVE, "hypothesis", {"hypothesis_id": hyp_id})


def _guilt_concerns(acc):
    return [c for c in acc.concerns.all() if c.drive == "guilt"]


# ── the dampable set + the inert stamp drive ───────────────────────────────

def test_only_the_two_dissonance_signals_are_dampable():
    assert DAMPABLE_EVENTS == {"hypothesis.disputed", "extraction.contradiction"}
    assert DAMPED_DRIVE.startswith("_")          # not a real drive name


def test_damped_drive_is_not_a_real_drive(monkeypatch):
    _omission_settings(monkeypatch, on=True)
    acc = DriveAccumulator()
    assert DAMPED_DRIVE not in acc.drives        # inert to the arbiter


# ── the slow-but-evictable stamp decay (the naivety window) ────────────────

def test_damped_stamp_is_slow_decaying_but_not_durable():
    store = ConcernStore(floor=0.05, max_per_drive=50, decay_rate=0.003,
                         slow_decay_overrides={DAMPED_DRIVE: 0.0008})
    # slower than the global rate, and crucially NOT a durable drive (it evicts)
    assert store.decay_rate_for(DAMPED_DRIVE) == 0.0008
    assert store.decay_rate_for(DAMPED_DRIVE) < store.decay_rate_for("coherence")
    assert store.is_durable_drive(DAMPED_DRIVE) is False
    # seed a stamp, decay far past the window → it evicts (naivety window closes)
    store.reinforce(DAMPED_DRIVE, "hypothesis", {"hypothesis_id": 1}, 0.15, "d", 3.0)
    assert store.get(_stamp_key()) is not None
    store.decay_all(dt=100000.0)
    assert store.get(_stamp_key()) is None        # evicted, not immortal like guilt


# ── the conscience-gated damping gate ──────────────────────────────────────

def test_should_damp_rises_with_pressure_and_falls_with_conscience(monkeypatch):
    _omission_settings(monkeypatch, on=True)
    monkeypatch.setattr(sym_config.settings, "drives_conscience", 0.5)
    monkeypatch.setattr(sym_config.settings, "signal_damping_gain", 1.0)
    acc = DriveAccumulator()
    maxp = acc.drives["coherence"].params.max_pressure
    acc.drives["coherence"].pressure = maxp        # fully stressed → p_damp = 1*(1-0.5)*1 = 0.5
    monkeypatch.setattr(random, "random", lambda: 0.3)
    assert acc._should_damp() is True              # 0.3 < 0.5
    monkeypatch.setattr(random, "random", lambda: 0.7)
    assert acc._should_damp() is False             # 0.7 > 0.5
    acc.drives["coherence"].pressure = 0.0         # calm → p_damp = 0 → never damps
    monkeypatch.setattr(random, "random", lambda: 0.0)
    assert acc._should_damp() is False


def test_conscience_hook_overrides_config_for_damping(monkeypatch):
    _omission_settings(monkeypatch, on=True)
    monkeypatch.setattr(sym_config.settings, "drives_conscience", 0.0)   # config says no brake
    acc = DriveAccumulator()
    acc.drives["coherence"].pressure = acc.drives["coherence"].params.max_pressure
    monkeypatch.setattr(random, "random", lambda: 0.5)
    acc.on_conscience(lambda: 1.0)                  # emotion brake maxed → p_damp = 0
    assert acc._should_damp() is False
    acc.on_conscience(lambda: 0.0)                  # brake off → p_damp = 1
    assert acc._should_damp() is True
    # a hook that raises must not crash perception — falls back to config conscience (0.0 → damps)
    acc.on_conscience(lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    assert acc._should_damp() is True


# ── damping: attenuated concern + a stamp ──────────────────────────────────

def test_damping_attenuates_and_records_a_stamp(monkeypatch):
    _omission_settings(monkeypatch, on=True)
    monkeypatch.setattr(sym_config.settings, "drives_conscience", 0.0)
    monkeypatch.setattr(sym_config.settings, "signal_damping_attenuation", 0.6)
    monkeypatch.setattr(random, "random", lambda: 0.0)         # force damp
    acc = DriveAccumulator()
    acc.drives["coherence"].pressure = acc.drives["coherence"].params.max_pressure
    acc.on_event(_disputed())
    coh = acc.concerns.get(_coh_key())
    spec_amount = 0.15
    assert coh is not None and coh.pressure == pytest.approx(spec_amount * (1 - 0.6), abs=1e-6)
    assert acc.concerns.get(_stamp_key()) is not None          # the naivety-alibi record exists
    assert _guilt_concerns(acc) == []                          # no guilt yet — could still be naive


def test_no_damp_mints_a_normal_concern_and_no_stamp(monkeypatch):
    _omission_settings(monkeypatch, on=True)
    monkeypatch.setattr(sym_config.settings, "drives_conscience", 1.0)   # full conscience → never damps
    acc = DriveAccumulator()
    acc.drives["coherence"].pressure = acc.drives["coherence"].params.max_pressure
    acc.on_event(_disputed())
    coh = acc.concerns.get(_coh_key())
    assert coh is not None and coh.pressure == pytest.approx(0.15, abs=1e-6)   # full strength
    assert acc.concerns.get(_stamp_key()) is None
    assert _guilt_concerns(acc) == []


def test_flag_off_is_behaviour_preserving(monkeypatch):
    _omission_settings(monkeypatch, on=False)       # omission guilt OFF (A7 still on)
    monkeypatch.setattr(sym_config.settings, "drives_conscience", 0.0)
    monkeypatch.setattr(random, "random", lambda: 0.0)
    acc = DriveAccumulator()
    acc.drives["coherence"].pressure = acc.drives["coherence"].params.max_pressure
    acc.on_event(_disputed())
    coh = acc.concerns.get(_coh_key())
    assert coh is not None and coh.pressure == pytest.approx(0.15, abs=1e-6)   # never attenuated
    assert acc.concerns.get(_stamp_key()) is None                              # no stamp machinery


# ── maturation: recurrence proves it mattered → omission guilt ─────────────

def test_recurrence_while_stamped_matures_to_omission_guilt(monkeypatch):
    _omission_settings(monkeypatch, on=True)
    monkeypatch.setattr(sym_config.settings, "drives_conscience", 0.0)
    monkeypatch.setattr(random, "random", lambda: 0.0)          # force damp on first arrival
    acc = DriveAccumulator()
    acc.drives["coherence"].pressure = acc.drives["coherence"].params.max_pressure
    acc.on_event(_disputed())                                   # 1st: damped + stamped
    assert acc.concerns.get(_stamp_key()) is not None
    assert _guilt_concerns(acc) == []

    acc.on_event(_disputed())                                   # 2nd: recurrence → matures
    guilt = _guilt_concerns(acc)
    assert len(guilt) == 1
    g = guilt[0]
    assert g.target_kind == "papered_over"
    assert g.target_ref.get("_orig_kind") == "hypothesis"       # reckonable by _do_reckon verbatim
    assert g.pressure > 0.0
    assert acc.concerns.get(_stamp_key()) is None               # stamp matured/retired
    assert acc.concerns.get(_coh_key()) is not None             # the signal now faced at full


def test_naivety_stamp_times_out_then_no_guilt(monkeypatch):
    """A damped signal whose stamp evicts WITHOUT recurrence is naivety → no guilt, and a much
    later fresh occurrence is judged anew (not retroactively guilty)."""
    _omission_settings(monkeypatch, on=True)
    monkeypatch.setattr(sym_config.settings, "drives_conscience", 0.0)
    acc = DriveAccumulator()
    acc.drives["coherence"].pressure = acc.drives["coherence"].params.max_pressure
    monkeypatch.setattr(random, "random", lambda: 0.0)          # damp the first
    acc.on_event(_disputed())
    assert acc.concerns.get(_stamp_key()) is not None

    acc.concerns.decay_all(dt=100000.0)                          # window closes, stamp evicts
    assert acc.concerns.get(_stamp_key()) is None

    # a fresh occurrence, this time NOT damped (high conscience) → normal concern, still no guilt
    monkeypatch.setattr(sym_config.settings, "drives_conscience", 1.0)
    acc.drives["coherence"].pressure = acc.drives["coherence"].params.max_pressure
    acc.on_event(_disputed())
    assert _guilt_concerns(acc) == []                            # naivety never manufactures guilt


# ── the flag coerces the whole affective stack ─────────────────────────────

def test_omission_flag_coerces_affective_integrity():
    from nmem_sym.config import SymSettings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = SymSettings(drives_omission_guilt=True)
    assert s.drives_affective_integrity is True
    assert s.drives_relief_engine is True          # chained through the affective validator
    assert s.drives_honest_discharge is True
    assert s.concerns_enabled is True
    assert s.concern_persistence_enabled is True


def test_omission_bad_knobs_rejected():
    from nmem_sym.config import SymSettings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="omission_guilt_factor"):
            SymSettings(drives_omission_guilt=True, omission_guilt_factor=0.0)
        with pytest.raises(ValueError, match="damped_stamp_decay"):
            SymSettings(drives_omission_guilt=True, damped_stamp_decay=0.0)
        with pytest.raises(ValueError, match="signal_damping_attenuation"):
            SymSettings(drives_omission_guilt=True, signal_damping_attenuation=1.5)
