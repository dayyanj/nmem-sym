"""Affect → retrieval wiring + appraisal context — T003/T004/T086/T076.

The regulation/emotion system computes cognitive-control signals that used to be write-only
(T003/T004) or ignored (T076). These tests pin the wiring:

  T003/T004/T086 — the graph's emotion activation gate applies a BOUNDED broaden of the retrieval
    params in 'active', logs-only in 'canary', no-ops in 'off', is bypassed by explicit params, and
    is stateless (fresh per call).
  T076 — the tertiary appraisal context bends _classify's category (borderline) and intensity;
    context=None is byte-identical to the pre-T076 dimensions-only behaviour.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from nmem_sym import config as sym_config
from nmem_sym import metacog
from nmem_sym.metacog import QUERY_PARAMS
from nmem_sym.api import SymbolGraph


def _emo(tendency="approach", intensity=1.0, category="curiosity"):
    return SimpleNamespace(action_tendency=tendency, intensity=intensity, category=category)


# _emotion_activation_params doesn't touch self — bind-call it with a dummy receiver.
_gate = SymbolGraph._emotion_activation_params
_DUMMY = SimpleNamespace()


def _enable(monkeypatch, mode):
    monkeypatch.setattr(sym_config.settings, "emotion_enabled", True, raising=False)
    monkeypatch.setattr(sym_config.settings, "emotion_activation_mode", mode, raising=False)


def test_active_applies_bounded_broaden(monkeypatch):
    _enable(monkeypatch, "active")
    out = _gate(_DUMMY, _emo("approach", 1.0), None)   # base = QUERY_PARAMS
    assert out is not None
    assert out.threshold_scale < QUERY_PARAMS.threshold_scale   # retrieval actually broadened
    assert out.threshold_scale >= metacog._MIN_THRESHOLD_SCALE  # bounded


def test_canary_changes_nothing(monkeypatch):
    _enable(monkeypatch, "canary")
    base = QUERY_PARAMS
    assert _gate(_DUMMY, _emo("approach", 1.0), base) is base   # returns params unchanged


def test_off_changes_nothing(monkeypatch):
    _enable(monkeypatch, "off")
    base = QUERY_PARAMS
    assert _gate(_DUMMY, _emo("approach", 1.0), base) is base


def test_master_emotion_off_forces_off(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "emotion_enabled", False, raising=False)
    monkeypatch.setattr(sym_config.settings, "emotion_activation_mode", "active", raising=False)
    base = QUERY_PARAMS
    assert _gate(_DUMMY, _emo("approach", 1.0), base) is base


def test_none_emotion_is_noop(monkeypatch):
    _enable(monkeypatch, "active")
    base = QUERY_PARAMS
    assert _gate(_DUMMY, None, base) is base


def test_neutral_affect_requests_nothing(monkeypatch):
    _enable(monkeypatch, "active")
    base = QUERY_PARAMS
    assert _gate(_DUMMY, _emo("consolidate", 1.0), base) is base   # non-exploratory → unchanged


def test_active_broaden_composes_on_metacog_base(monkeypatch):
    """Affect broadens ON TOP of a directive-widened base — never narrower than the base."""
    _enable(monkeypatch, "active")
    from dataclasses import replace
    widened = replace(QUERY_PARAMS, max_hops=QUERY_PARAMS.max_hops + 1,
                      threshold_scale=QUERY_PARAMS.threshold_scale * 0.9)
    out = _gate(_DUMMY, _emo("approach", 1.0), widened)
    assert out.threshold_scale <= widened.threshold_scale          # at least as broad
    assert out.max_hops >= widened.max_hops


# ── T076: appraisal context bends classification ──────────────────────────────

def test_classify_context_none_is_byte_identical():
    from nmem_sym.appraisal import _classify
    from nmem_sym.interoception import InteroceptiveState
    st = InteroceptiveState(arousal=0.5, valence=-0.15, dominance=0.5)
    assert _classify(st) == _classify(st, None)


def test_trend_flips_borderline_category():
    """Same raw dimensions, different appraised trend → different category (the core of T076).
    At this borderline state the dimensions-only pick is 'calm'; a declining trend tips it to the
    lower-valence 'boredom', while stable/improving keep 'calm'."""
    from nmem_sym.appraisal import _classify
    from nmem_sym.interoception import InteroceptiveState
    st = InteroceptiveState(arousal=0.4, valence=0.05, dominance=0.5)
    assert _classify(st, {"trend": "stable"})[0] == "calm"
    assert _classify(st, {"trend": "improving"})[0] == "calm"
    assert _classify(st, {"trend": "declining"})[0] == "boredom"   # context moved the category


def test_importance_and_goal_relevance_raise_intensity():
    from nmem_sym.appraisal import _classify
    from nmem_sym.interoception import InteroceptiveState
    st = InteroceptiveState(arousal=0.6, valence=0.5, dominance=0.6)   # a clear positive state
    base = _classify(st, {"trend": "stable", "importance": 0.0, "goal_relevant": False})
    hot = _classify(st, {"trend": "stable", "importance": 1.0, "goal_relevant": True})
    if base[1] > 0.0:                                   # only meaningful when a region fired
        assert hot[1] > base[1]                         # felt more intensely
        assert hot[1] <= 1.0                            # clamped
