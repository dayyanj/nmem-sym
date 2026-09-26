"""A7b — emotion coupling: making the conscience FELT + self-correcting.

Covers the pure/unit-testable pieces: carried epistemic guilt drags valence and dominance down,
a deeply-negative low-dominance state classifies as SHAME, and a felt shame/guilt emotion brakes
the self-deception fork (raises effective conscience). The live wiring is validated on agent-a.
"""
import types
import pytest

from nmem_sym import config as sym_config


def test_guilt_lowers_valence():
    from nmem_sym.interoception import Interoceptor
    io = Interoceptor()
    base = dict(somatic_marker_avg=0.0, prediction_accuracy=0.5, hypothesis_hit_rate=0.2,
                error_rate=0.0, obligation_reliability=1.0)
    v_clean = io._compute_valence({**base, "guilt_pressure": 0.0})
    v_guilty = io._compute_valence({**base, "guilt_pressure": 1.0})
    assert v_guilty < v_clean                      # carrying guilt hurts (lower valence)


def test_guilt_lowers_dominance_toward_shame():
    from nmem_sym.interoception import Interoceptor
    io = Interoceptor()
    base = dict(myelination_ratio=0.3, procedure_match_rate=0.3, impasse_rate=0.0)
    d_clean = io._compute_dominance({**base, "guilt_pressure": 0.0})
    d_guilty = io._compute_dominance({**base, "guilt_pressure": 1.0})
    assert d_guilty < d_clean                      # chronic guilt = loss of agency (lower dominance)
    assert 0.0 <= d_guilty <= 1.0                   # stays normalised


def test_deeply_guilty_state_classifies_as_shame_when_affective_on(monkeypatch):
    from nmem_sym.appraisal import _classify
    from nmem_sym.interoception import InteroceptiveState
    monkeypatch.setattr(sym_config.settings, "drives_affective_integrity", True)
    # deep negative valence + VERY low dominance + sunken arousal → shame
    shame_state = InteroceptiveState(arousal=0.35, valence=-0.7, dominance=0.1)
    cat, intensity, action = _classify(shame_state)
    assert cat == "shame"
    assert action == "withdraw"
    # a moderate failure state (higher dominance) stays GUILT, not shame
    guilt_state = InteroceptiveState(arousal=0.5, valence=-0.5, dominance=0.35)
    assert _classify(guilt_state)[0] == "guilt"


def test_shame_region_skipped_when_affective_off(monkeypatch):
    """With affective integrity OFF, the shame region doesn't participate — a low-valence/low-
    dominance state keeps its prior (guilt) classification, so enabling emotions alone is
    behaviour-preserving (codex)."""
    from nmem_sym.appraisal import _classify
    from nmem_sym.interoception import InteroceptiveState
    monkeypatch.setattr(sym_config.settings, "drives_affective_integrity", False)
    state = InteroceptiveState(arousal=0.35, valence=-0.7, dominance=0.1)
    assert _classify(state)[0] != "shame"          # falls back to the prior region (guilt)


def test_shame_action_maps_to_a_real_regulation_strategy():
    """shame's 'withdraw' action tendency must resolve to a real strategy (not the 'none' fallback),
    so shame actually modulates the drives via the regulator (codex)."""
    from nmem_sym.regulation import DEFAULT_STRATEGIES
    assert DEFAULT_STRATEGIES.get("withdraw") == "avoid"   # raise thresholds = withdrawal/caution


def _fake_bridge(emotion_category=None, intensity=1.0):
    from nmem_sym.bridge import SymbolBridge
    coh = types.SimpleNamespace(params=types.SimpleNamespace(max_pressure=3.0))
    drives = types.SimpleNamespace(drives={"coherence": coh})
    emo = None
    if emotion_category is not None:
        emo = types.SimpleNamespace(category=emotion_category, intensity=intensity)
    fake = types.SimpleNamespace(_drives=drives,
                                 _emotion=types.SimpleNamespace(current_emotion=emo))
    # _should_self_deceive delegates the conscience+brake logic to _effective_conscience — bind the
    # real method so this test exercises the true refactored path.
    fake._effective_conscience = SymbolBridge._effective_conscience.__get__(fake)
    return fake


def test_shame_emotion_brakes_self_deception(monkeypatch):
    """A felt shame emotion raises effective conscience → the SAME situation that self-deceives
    when calm does NOT self-deceive when ashamed (the homeostatic brake)."""
    from nmem_sym.bridge import SymbolBridge
    import random
    monkeypatch.setattr(sym_config.settings, "drives_conscience", 0.5)
    monkeypatch.setattr(sym_config.settings, "self_deception_temptation_gain", 1.0)
    monkeypatch.setattr(sym_config.settings, "shame_conscience_boost", 0.3)
    monkeypatch.setattr(random, "random", lambda: 0.3)   # fixed roll

    # no emotion: p = (3/3)*(1-0.5)*1 = 0.5 → 0.3 < 0.5 → self-deceives
    assert SymbolBridge._should_self_deceive(_fake_bridge(), 3.0) is True
    # shame (intensity 1.0): conscience → 0.8, p = 1*0.2*1 = 0.2 → 0.3 < 0.2 is False → does NOT
    assert SymbolBridge._should_self_deceive(_fake_bridge("shame", 1.0), 3.0) is False
    # guilt emotion brakes too
    assert SymbolBridge._should_self_deceive(_fake_bridge("guilt", 1.0), 3.0) is False


# ── interoception: unbounded dead_end_rate must not pin arousal (overwhelm bug) ──

def test_arousal_saturates_unbounded_dead_end_rate():
    """dead_end_rate is an unbounded ratio (dead-ends per hop, ≫1 on a fragmented graph). It must be
    saturated to [0,1] before weighting, else it single-handedly pins arousal → chronic spurious
    'overwhelm' (agent-a t0: dead_end_rate ~5.89 → arousal ~0.92 with every other signal at zero)."""
    from nmem_sym.interoception import Interoceptor
    io = Interoceptor()
    quiet = dict(drive_pressure_mean=0.0, error_rate=0.0, obligation_pressure=0.0)
    a_frag = io._compute_arousal({**quiet, "dead_end_rate": 5.89}, stability=0.99)
    a_sat = io._compute_arousal({**quiet, "dead_end_rate": 1.0}, stability=0.99)
    assert a_frag == pytest.approx(a_sat)          # 5.89 clamps to 1.0 → identical arousal
    assert a_frag < 0.25                            # a quiet system now reads LOW arousal, not ~0.9
    # and it still scales monotonically within [0,1]
    assert io._compute_arousal({**quiet, "dead_end_rate": 0.0}, stability=0.99) \
        < io._compute_arousal({**quiet, "dead_end_rate": 0.5}, stability=0.99) < a_sat


def test_arousal_saturates_unnormalized_drive_pressure_mean():
    """T077: drive_pressure_mean is a 0..max_pressure (default 3) mean, but the arousal weight expects
    a [0,1] rate. Fed raw a pressured system pins arousal (same class as dead_end_rate). It is
    normalized at source; _compute_arousal also clamps defensively so a raw value can't pin."""
    from nmem_sym.interoception import Interoceptor
    io = Interoceptor()
    quiet = dict(dead_end_rate=0.0, error_rate=0.0, obligation_pressure=0.0)
    a_max = io._compute_arousal({**quiet, "drive_pressure_mean": 3.0}, stability=0.99)
    a_one = io._compute_arousal({**quiet, "drive_pressure_mean": 1.0}, stability=0.99)
    assert a_max == pytest.approx(a_one)            # 3.0 clamps to 1.0 → identical, no over-pin
    # still scales monotonically within [0,1]
    a_lo = io._compute_arousal({**quiet, "drive_pressure_mean": 0.0}, stability=0.99)
    a_mid = io._compute_arousal({**quiet, "drive_pressure_mean": 0.5}, stability=0.99)
    assert a_lo < a_mid < a_one
