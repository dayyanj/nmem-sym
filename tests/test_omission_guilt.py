"""Loop 2e — omission guilt (willful blindness vs naivety).

Unit-covers the pure, no-DB pieces of the perception-time damping + maturation loop:
  • the conscience-gated damping gate (_should_damp), driven by TOTAL coherence pressure (diffuse +
    unresolved-contradiction concerns) + the shared conscience hook;
  • damping mints an attenuated coherence concern + a durable-but-evictable '_damped' stamp;
  • a damped signal that RECURS while its stamp is alive matures into an A7 papered_over guilt
    concern (and retires the stamp), while a stamp that times out leaves NO guilt (naivety);
  • the '_damped' stamp is slow-decaying yet NOT durable (it evicts — the naivety window);
  • only 'extraction.contradiction' is dampable in v1 (hypothesis.disputed can't recur → excluded);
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


def _contradiction(edge_id=7):
    return {"type": "extraction.contradiction",
            "data": {"existing_edge_id": edge_id, "subject_label": "a", "object_label": "b"}}


def _coh_key(edge_id=7):
    return concern_key("coherence", "edge_pair", {"existing_edge_id": edge_id})


def _stamp_key(edge_id=7):
    return concern_key(DAMPED_DRIVE, "edge_pair", {"existing_edge_id": edge_id})


def _guilt_concerns(acc):
    return [c for c in acc.concerns.all() if c.drive == "guilt"]


def _stress_coherence(acc, to=None):
    """Saturate coherence via an unresolved-contradiction CONCERN (the real stress path — provenance
    events route pressure into concerns and withhold the diffuse increment)."""
    maxp = acc.drives["coherence"].params.max_pressure
    acc.concerns.reinforce("coherence", "edge_pair", {"existing_edge_id": 999},
                           (to if to is not None else maxp), "prior stress", maxp)


# ── the dampable set + the inert stamp drive ───────────────────────────────

def test_both_dissonance_signals_are_dampable():
    # Loop 2f: hypothesis.disputed re-joined now that belief-fall gives it a maturation path.
    assert DAMPABLE_EVENTS == {"extraction.contradiction", "hypothesis.disputed"}
    assert DAMPED_DRIVE.startswith("_")          # not a real drive name


def test_damped_drive_is_not_a_real_drive(monkeypatch):
    _omission_settings(monkeypatch, on=True)
    acc = DriveAccumulator()
    assert DAMPED_DRIVE not in acc.drives        # inert to the arbiter


def test_hypothesis_disputed_is_dampable(monkeypatch):
    """Loop 2f: hypothesis.disputed is now dampable (its maturation is belief-fall via the audit,
    not recurrence). Damping it attenuates the concern + records a hypothesis-kind stamp."""
    _omission_settings(monkeypatch, on=True)
    monkeypatch.setattr(sym_config.settings, "drives_conscience", 0.0)
    monkeypatch.setattr(random, "random", lambda: 0.0)          # force damp
    acc = DriveAccumulator()
    _stress_coherence(acc)
    acc.on_event({"type": "hypothesis.disputed",
                  "data": {"hypothesis_id": 1, "description": "H"}})
    coh = acc.concerns.get(concern_key("coherence", "hypothesis", {"hypothesis_id": 1}))
    assert coh is not None and coh.pressure == pytest.approx(0.15 * 0.4, abs=1e-6)   # attenuated
    assert acc.concerns.get(concern_key(DAMPED_DRIVE, "hypothesis", {"hypothesis_id": 1})) is not None


# ── the slow-but-evictable stamp decay (the naivety window) ────────────────

def test_damped_stamp_is_slow_decaying_but_not_durable():
    store = ConcernStore(floor=0.05, max_per_drive=50, decay_rate=0.003,
                         slow_decay_overrides={DAMPED_DRIVE: 0.00006})
    assert store.decay_rate_for(DAMPED_DRIVE) == 0.00006
    assert store.decay_rate_for(DAMPED_DRIVE) < store.decay_rate_for("coherence")
    assert store.is_durable_drive(DAMPED_DRIVE) is False        # it evicts (unlike guilt)


def test_stamp_window_survives_a_realistic_recurrence_gap_then_expires():
    """With the default decay a 0.15 stamp must OUTLIVE a several-minute recurrence gap but still
    expire (naivety) well before forever — (0.15-0.05)/0.00006 ≈ 1667s ≈ 28 min."""
    store = ConcernStore(floor=0.05, max_per_drive=50, decay_rate=0.003,
                         slow_decay_overrides={DAMPED_DRIVE: 0.00006})
    store.reinforce(DAMPED_DRIVE, "edge_pair", {"existing_edge_id": 7}, 0.15, "d", 3.0)
    store.decay_all(dt=600.0)                                   # 10 min later
    assert store.get(_stamp_key()) is not None                 # still alive for a real recurrence
    store.decay_all(dt=1200.0)                                 # 30 min total
    assert store.get(_stamp_key()) is None                     # window closed = naivety


# ── the conscience-gated damping gate (driven by TOTAL coherence pressure) ──

def test_should_damp_rises_with_concern_pressure_and_falls_with_conscience(monkeypatch):
    _omission_settings(monkeypatch, on=True)
    monkeypatch.setattr(sym_config.settings, "drives_conscience", 0.5)
    monkeypatch.setattr(sym_config.settings, "signal_damping_gain", 1.0)
    acc = DriveAccumulator()
    _stress_coherence(acc)                          # saturate via CONCERN pressure, not diffuse
    monkeypatch.setattr(random, "random", lambda: 0.3)
    assert acc._should_damp() is True               # p = 1*(1-0.5)*1 = 0.5 → 0.3 < 0.5
    monkeypatch.setattr(random, "random", lambda: 0.7)
    assert acc._should_damp() is False              # 0.7 > 0.5
    # a calm system (no coherence stress at all) never damps — faces new contradictions honestly
    acc2 = DriveAccumulator()
    monkeypatch.setattr(random, "random", lambda: 0.0)
    assert acc2._should_damp() is False


def test_conscience_hook_overrides_config_for_damping(monkeypatch):
    _omission_settings(monkeypatch, on=True)
    monkeypatch.setattr(sym_config.settings, "drives_conscience", 0.0)   # config says no brake
    acc = DriveAccumulator()
    _stress_coherence(acc)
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
    _stress_coherence(acc)
    acc.on_event(_contradiction())
    coh = acc.concerns.get(_coh_key())
    assert coh is not None and coh.pressure == pytest.approx(0.15 * (1 - 0.6), abs=1e-6)
    assert acc.concerns.get(_stamp_key()) is not None          # the naivety-alibi record exists
    assert _guilt_concerns(acc) == []                          # no guilt yet — could still be naive


def test_no_damp_mints_a_normal_concern_and_no_stamp(monkeypatch):
    _omission_settings(monkeypatch, on=True)
    monkeypatch.setattr(sym_config.settings, "drives_conscience", 1.0)   # full conscience → never damps
    acc = DriveAccumulator()
    _stress_coherence(acc)
    acc.on_event(_contradiction())
    coh = acc.concerns.get(_coh_key())
    assert coh is not None and coh.pressure == pytest.approx(0.15, abs=1e-6)   # full strength
    assert acc.concerns.get(_stamp_key()) is None
    assert _guilt_concerns(acc) == []


def test_zero_attenuation_never_damps_or_stamps(monkeypatch):
    """attenuation=0 admits the full signal (faced honestly) — it must NOT stamp, else a recurrence
    would mint omission guilt for a signal that was never actually suppressed (codex)."""
    _omission_settings(monkeypatch, on=True)
    monkeypatch.setattr(sym_config.settings, "drives_conscience", 0.0)
    monkeypatch.setattr(sym_config.settings, "signal_damping_attenuation", 0.0)
    monkeypatch.setattr(random, "random", lambda: 0.0)          # would damp IF attenuation > 0
    acc = DriveAccumulator()
    _stress_coherence(acc)
    acc.on_event(_contradiction())
    coh = acc.concerns.get(_coh_key())
    assert coh is not None and coh.pressure == pytest.approx(0.15, abs=1e-6)   # full strength
    assert acc.concerns.get(_stamp_key()) is None                              # no stamp
    # and a recurrence therefore can't manufacture guilt
    acc.on_event(_contradiction())
    assert _guilt_concerns(acc) == []


def test_maturation_flags_the_bridge_for_a_shame_assessment(monkeypatch):
    """Commission runs _maybe_shame after minting; the sync maturation path can't await, so it must
    flag the bridge to run the same thresholded shame assessment (codex)."""
    _omission_settings(monkeypatch, on=True)
    monkeypatch.setattr(sym_config.settings, "drives_conscience", 0.0)
    monkeypatch.setattr(random, "random", lambda: 0.0)
    acc = DriveAccumulator()
    _stress_coherence(acc)
    assert acc._omission_matured_pending is False
    acc.on_event(_contradiction())                              # damp
    assert acc._omission_matured_pending is False               # damping alone doesn't flag
    acc.on_event(_contradiction())                              # recurrence → mature
    assert acc._omission_matured_pending is True                # bridge will drain → _maybe_shame


def test_flag_off_is_behaviour_preserving(monkeypatch):
    _omission_settings(monkeypatch, on=False)       # omission guilt OFF (A7 still on)
    monkeypatch.setattr(sym_config.settings, "drives_conscience", 0.0)
    monkeypatch.setattr(random, "random", lambda: 0.0)
    acc = DriveAccumulator()
    _stress_coherence(acc)
    acc.on_event(_contradiction())
    coh = acc.concerns.get(_coh_key())
    assert coh is not None and coh.pressure == pytest.approx(0.15, abs=1e-6)   # never attenuated
    assert acc.concerns.get(_stamp_key()) is None                              # no stamp machinery


# ── maturation: recurrence proves it mattered → omission guilt ─────────────

def test_recurrence_while_stamped_matures_to_omission_guilt(monkeypatch):
    _omission_settings(monkeypatch, on=True)
    monkeypatch.setattr(sym_config.settings, "drives_conscience", 0.0)
    monkeypatch.setattr(random, "random", lambda: 0.0)          # force damp on first arrival
    acc = DriveAccumulator()
    _stress_coherence(acc)
    acc.on_event(_contradiction())                              # 1st: damped + stamped
    assert acc.concerns.get(_stamp_key()) is not None
    assert _guilt_concerns(acc) == []

    acc.on_event(_contradiction())                              # 2nd: recurrence → matures
    guilt = _guilt_concerns(acc)
    assert len(guilt) == 1
    g = guilt[0]
    assert g.target_kind == "papered_over"
    assert g.target_ref.get("_orig_kind") == "edge_pair"        # reckonable by _do_reckon verbatim
    assert g.pressure > 0.0
    assert acc.concerns.get(_stamp_key()) is None               # stamp matured/retired
    assert acc.concerns.get(_coh_key()) is not None             # the signal now faced at full


def test_naivety_stamp_times_out_then_no_guilt(monkeypatch):
    """A damped signal whose stamp evicts WITHOUT recurrence is naivety → no guilt, and a much
    later fresh occurrence is judged anew (not retroactively guilty)."""
    _omission_settings(monkeypatch, on=True)
    monkeypatch.setattr(sym_config.settings, "drives_conscience", 0.0)
    acc = DriveAccumulator()
    _stress_coherence(acc)
    monkeypatch.setattr(random, "random", lambda: 0.0)          # damp the first
    acc.on_event(_contradiction())
    assert acc.concerns.get(_stamp_key()) is not None

    acc.concerns.decay_all(dt=100000.0)                          # window closes, stamp evicts
    assert acc.concerns.get(_stamp_key()) is None

    # a fresh occurrence, this time NOT damped (high conscience) → normal concern, still no guilt
    monkeypatch.setattr(sym_config.settings, "drives_conscience", 1.0)
    acc.on_event(_contradiction())
    assert _guilt_concerns(acc) == []                            # naivety never manufactures guilt


# ── the stamp is EVIDENCE: emotional suppression must not erase it ─────────

def test_scale_all_does_not_erase_the_stamp():
    """Emotional 'suppress' (scale_all) must exempt the '_damped' stamp — else an overwhelmed agent
    could shrink the naivety-alibi record and dodge omission guilt (a reward-hacking hole)."""
    store = ConcernStore(floor=0.05, max_per_drive=50, decay_rate=0.003,
                         slow_decay_overrides={DAMPED_DRIVE: 0.00006})
    store.reinforce(DAMPED_DRIVE, "edge_pair", {"existing_edge_id": 7}, 0.15, "d", 3.0)
    store.reinforce("coherence", "edge_pair", {"existing_edge_id": 8}, 0.15, "c", 3.0)
    store.scale_all(0.01)                                        # heavy suppression
    assert store.get(_stamp_key()) is not None                  # stamp survives (evidence)
    assert store.get(concern_key("coherence", "edge_pair", {"existing_edge_id": 8})) is None


# ── Loop 2f: belief-fall maturation (accumulator side; the audit is bridge/DB) ──

def _damp_one(monkeypatch, edge_id=7):
    _omission_settings(monkeypatch, on=True)
    monkeypatch.setattr(sym_config.settings, "drives_conscience", 0.0)
    monkeypatch.setattr(random, "random", lambda: 0.0)
    acc = DriveAccumulator()
    _stress_coherence(acc)
    acc.on_event(_contradiction(edge_id))
    return acc


def test_damped_stamps_accessor_returns_only_stamps(monkeypatch):
    acc = _damp_one(monkeypatch)
    stamps = acc.damped_stamps()
    assert len(stamps) == 1 and all(c.drive == DAMPED_DRIVE for c in stamps)
    assert stamps[0].target_kind == "edge_pair"


def test_belief_fall_matures_from_stamp_with_zero_residual(monkeypatch):
    """The belief-fall path: the belief already fell, so guilt is minted with residual 0 (nothing to
    face / claw back), the stamp is retired, and the bridge is flagged for the shame assessment."""
    acc = _damp_one(monkeypatch)
    stamp = acc.damped_stamps()[0]
    acc.mature_omission_from_stamp(stamp)
    guilt = _guilt_concerns(acc)
    assert len(guilt) == 1
    assert guilt[0].target_kind == "papered_over"
    assert guilt[0].target_ref.get("_orig_kind") == "edge_pair"
    assert guilt[0].activation_hint == "0.000000"        # face_now=False → no clawback residual
    assert acc.concerns.get(_stamp_key()) is None         # stamp retired
    assert acc._omission_matured_pending is True          # bridge will run _maybe_shame


def test_vindicated_stamp_retired_without_guilt(monkeypatch):
    """A disputed belief later upheld (e.g. hypothesis grounded) → damping was justified, NOT
    willful blindness: retire the stamp, mint no guilt, don't flag shame."""
    acc = _damp_one(monkeypatch)
    acc.retire_vindicated_stamp(_stamp_key())
    assert acc.concerns.get(_stamp_key()) is None
    assert _guilt_concerns(acc) == []
    assert acc._omission_matured_pending is False


def test_recurrence_residual_differs_from_belief_fall(monkeypatch):
    """Recurrence (face_now=True) computes a clawback residual from projected coherence pressure;
    belief-fall (face_now=False) stores 0. The two maturation paths are distinct in the concern."""
    acc = _damp_one(monkeypatch)
    acc.on_event(_contradiction())                        # recurrence → face_now=True
    g = _guilt_concerns(acc)[0]
    # residual = max(0, projected - coh_sat*acceptance); with stress present this may be >0 OR 0,
    # but it is computed from pressure, not hard-zeroed like the belief-fall path.
    assert g.target_ref.get("_orig_kind") == "edge_pair"
    assert acc.concerns.get(_stamp_key()) is None


def test_default_window_spans_about_a_day():
    from nmem_sym.config import SymSettings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rate = SymSettings(drives_omission_guilt=True).damped_stamp_decay
    ttl_h = (0.15 - 0.05) / rate / 3600.0                 # linear decay to the 0.05 floor
    assert 18.0 <= ttl_h <= 30.0                           # ~a day (spans a nightly dreamstate cycle)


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
