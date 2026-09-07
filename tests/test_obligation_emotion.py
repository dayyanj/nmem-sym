"""
Obligations → emotional stack (0.9.0 Phase 4).

Obligation load raises arousal; the reliability deficit becomes guilt in valence
(scaled by temperament); a guilt emotion region; reliability as a self-model
dimension.
"""
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import pytest

from nmem_sym import config
from nmem_sym.extrinsic import ObligationLedger
from nmem_sym.interoception import Interoceptor, InteroceptiveState
from nmem_sym.appraisal import _classify

NOW = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


def test_emotional_summary_reports_pressure_and_reliability():
    L = ObligationLedger()
    r = L.register_requestor("f", authority=1.0)
    L.impose(r.id, "x", deadline=NOW + timedelta(hours=1), now=NOW)
    r.obligations_missed = 2
    s = L.emotional_summary(NOW)
    assert s["live_count"] == 1
    assert s["obligation_pressure"] > 0.0
    assert s["reliability"] < 1.0


def test_obligation_load_raises_arousal():
    io = Interoceptor()
    lo = io._compute_arousal({"drive_pressure_mean": 0.3}, stability=0.8)
    hi = io._compute_arousal(
        {"drive_pressure_mean": 0.3, "obligation_pressure": 1.0}, stability=0.8)
    assert hi > lo


def test_reliability_deficit_becomes_guilt_in_valence(monkeypatch):
    monkeypatch.setattr(config.settings, "conscientiousness", 0.8)
    monkeypatch.setattr(config.settings, "failure_valence_cost", 0.8)
    io = Interoceptor()
    reliable = io._compute_valence({"obligation_reliability": 1.0})
    guilty = io._compute_valence({"obligation_reliability": 0.2})
    assert guilty < reliable


def test_detached_temperament_feels_no_guilt(monkeypatch):
    monkeypatch.setattr(config.settings, "conscientiousness", 0.0)   # doesn't care
    monkeypatch.setattr(config.settings, "failure_valence_cost", 0.1)
    io = Interoceptor()
    reliable = io._compute_valence({"obligation_reliability": 1.0})
    unreliable = io._compute_valence({"obligation_reliability": 0.0})
    assert unreliable == pytest.approx(reliable)            # temperament mutes it


def test_guilt_emotion_region_classifies():
    # negative valence, only moderate arousal, low dominance → guilt, not anxiety
    st = InteroceptiveState(arousal=0.5, valence=-0.5, dominance=0.2,
                            energy=0.5, stability=0.5)
    category, _intensity, _action = _classify(st)
    assert category == "guilt"


def test_emotional_load_ignores_action_cooldown():
    """Codex P2: an obligation still weighs on you while you're acting on it, so
    emotional_summary must not skip cooldown obligations the way top() does."""
    L = ObligationLedger()
    r = L.register_requestor("f", authority=1.0)
    o = L.impose(r.id, "x", deadline=NOW + timedelta(hours=1), now=NOW)
    L.mark_acted(o.id, NOW)                       # now in action cooldown
    assert L.top(NOW) is None                     # arbiter skips it...
    assert L.emotional_summary(NOW)["obligation_pressure"] > 0.0   # ...emotion doesn't


def test_guilt_action_maps_to_a_regulation_strategy():
    """Codex P2: the guilt region's make_amends action is consumed by the regulator."""
    from nmem_sym.regulation import DEFAULT_STRATEGIES
    from nmem_sym.appraisal import EMOTION_REGIONS
    guilt = next(r for r in EMOTION_REGIONS if r["name"] == "guilt")
    assert guilt["action"] in DEFAULT_STRATEGIES
    assert DEFAULT_STRATEGIES[guilt["action"]] != "none"


@pytest.mark.asyncio
async def test_analyze_reliability_flags_low_but_not_healthy(monkeypatch):
    from nmem_sym.self_model import analyze_reliability
    monkeypatch.setattr(config.settings, "reliability_min_observations", 3)
    monkeypatch.setattr(config.settings, "reliability_concern_threshold", 0.6)

    pool = AsyncMock()
    pool.fetchrow = AsyncMock(return_value={"fulfilled": 1, "missed": 4})   # 20%
    obs = await analyze_reliability(pool)
    assert len(obs) == 1 and obs[0].trigger == "low_reliability"

    pool.fetchrow = AsyncMock(return_value={"fulfilled": 9, "missed": 1})   # 90%
    assert await analyze_reliability(pool) == []

    pool.fetchrow = AsyncMock(return_value={"fulfilled": 0, "missed": 1})   # too few
    assert await analyze_reliability(pool) == []
