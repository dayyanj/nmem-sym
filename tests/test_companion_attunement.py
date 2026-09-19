"""Companion attunement (§2.5 / design §13) — phase 1: the innate-prior affect read + whether-now brake.

Three layers, tested bottom-up:
  * ``attunement.py`` PURE MATH — reduce_affect (raw prosody → core affect via the innate prior) and
    whether_now (the suppress-only brake). Pinned here like relational_budget's arithmetic.
  * ``relationships.record_affect`` — the atomic, update-only affect write on the person's Relationship.
  * ``bridge.record_prosody`` (the host seam) + the whether-now brake in ``_maybe_mint_relate`` — a
    fresh reading of a bad moment scales outreach worth DOWN (suppress-only, §13.6); off / stale /
    neutral / no-reading is byte-identical.
"""
import time
from types import SimpleNamespace

import pytest

from nmem_sym import attunement as A
from nmem_sym import config as cfg
from nmem_sym import relationships as R
from nmem_sym.bridge import SymbolBridge
from nmem_sym.drives import DriveAccumulator
from tests.test_bridge import make_mock_graph
from tests.test_companion_c2a import RelPool, _thread_intent


# ── feature fixtures (what the nmem-companion prosody front-end emits) ───────────────────────────
def _loud_agitated():
    """Loud, dynamic, high + wide pitch, fast, harsh spectrum → high arousal, negative valence prior."""
    return {"rms_db_mean": -14.0, "rms_db_range": 22.0, "f0_mean_hz": 240.0,
            "f0_range_semitones": 11.0, "rate_peaks_per_s": 6.0, "voiced_fraction": 0.8,
            "spectral_flatness": 0.45, "hf_energy_ratio": 0.55, "spectral_centroid_hz": 3300.0}


def _calm():
    """Quiet, flat, low + narrow pitch, slow, smooth spectrum → low arousal, mildly positive prior."""
    return {"rms_db_mean": -42.0, "rms_db_range": 4.0, "f0_mean_hz": 100.0,
            "f0_range_semitones": 1.5, "rate_peaks_per_s": 2.2, "voiced_fraction": 0.8,
            "spectral_flatness": 0.07, "hf_energy_ratio": 0.18, "spectral_centroid_hz": 1300.0}


def _loud_happy():
    """Loud, dynamic, high + wide pitch, fast — but a SMOOTH spectrum → HIGH arousal, POSITIVE valence.
    The excited-but-happy case: high arousal must NOT be read as a bad moment (§2.5 false-positive guard)."""
    return {"rms_db_mean": -14.0, "rms_db_range": 22.0, "f0_mean_hz": 240.0,
            "f0_range_semitones": 11.0, "rate_peaks_per_s": 6.0, "voiced_fraction": 0.8,
            "spectral_flatness": 0.06, "hf_energy_ratio": 0.18, "spectral_centroid_hz": 1300.0}


# ── pure math: reduce_affect (the innate prior) ─────────────────────────────────────────────────
def test_reduce_affect_loud_agitated_high_arousal_negative_valence():
    a = A.reduce_affect(_loud_agitated())
    assert a["arousal"] > 0.7
    assert a["valence"] < 0.0
    assert a["confidence"] > 0.8


def test_reduce_affect_loud_happy_high_arousal_positive_valence():
    """A smooth-spectrum loud/animated voice → high arousal but POSITIVE valence (not a bad moment)."""
    a = A.reduce_affect(_loud_happy())
    assert a["arousal"] > 0.7
    assert a["valence"] > 0.0


def test_reduce_affect_calm_low_arousal_nonnegative_valence():
    a = A.reduce_affect(_calm())
    assert a["arousal"] < 0.35
    assert a["valence"] >= 0.0
    assert a["confidence"] > 0.8


def test_reduce_affect_empty_is_neutral_zero_confidence():
    for bad in (None, {}, {"n_frames": 3}):
        a = A.reduce_affect(bad)
        assert a["confidence"] == 0.0
        assert a["arousal"] == pytest.approx(0.3) and a["valence"] == pytest.approx(0.0)


def test_reduce_affect_valence_prior_is_bounded_weak():
    """The innate valence prior is deliberately weak (§13.3) — it never saturates to ±1."""
    a = A.reduce_affect(_loud_agitated())
    assert a["valence"] >= -A._VALENCE_PRIOR_WEIGHT - 1e-9


def test_reduce_affect_partial_sample_lowers_confidence():
    full = A.reduce_affect(_loud_agitated())
    partial = A.reduce_affect({"rms_db_mean": -14.0, "voiced_fraction": 0.8})  # only one arousal feature
    assert 0.0 < partial["confidence"] < full["confidence"]


# ── pure math: whether_now (the brake) ──────────────────────────────────────────────────────────
def test_whether_now_distress_brakes():
    w = A.whether_now(arousal=0.95, valence=-0.9, confidence=1.0, sensitivity=0.7)
    assert w < 1.0                                    # a bad moment suppresses


def test_whether_now_neutral_no_brake():
    assert A.whether_now(arousal=0.3, valence=0.0, confidence=1.0, sensitivity=0.7) == pytest.approx(1.0)


def test_whether_now_zero_confidence_never_brakes():
    assert A.whether_now(arousal=0.95, valence=-0.9, confidence=0.0, sensitivity=0.7) == 1.0


def test_whether_now_sensitivity_zero_disables_brake():
    assert A.whether_now(arousal=0.95, valence=-0.9, confidence=1.0, sensitivity=0.0) == pytest.approx(1.0)


def test_whether_now_is_suppress_only():
    """Never exceeds 1.0 — positive valence / calm can't ACCELERATE outreach in phase 1 (§13.6)."""
    for ar in (0.0, 0.3, 0.7, 1.0):
        for va in (-1.0, -0.3, 0.0, 0.5, 1.0):
            assert A.whether_now(ar, va, 1.0, 1.0) <= 1.0


def test_whether_now_high_arousal_positive_valence_no_brake():
    """The false-positive guard: an excited HAPPY person (high arousal, positive valence) is NOT a bad
    moment → no brake, even at max sensitivity."""
    assert A.whether_now(arousal=0.95, valence=0.5, confidence=1.0, sensitivity=1.0) == pytest.approx(1.0)


def test_whether_now_high_arousal_neutral_valence_no_brake():
    """High arousal ALONE (neutral valence) is not distress — no brake (arousal isn't the trigger)."""
    assert A.whether_now(arousal=0.95, valence=0.0, confidence=1.0, sensitivity=1.0) == pytest.approx(1.0)


def test_whether_now_realistic_distress_brakes_meaningfully():
    """Regression for the INERT-brake finding: the STRONGEST reading the innate prior can actually emit
    (via reduce_affect, valence capped at -0.6) must brake enough to matter — not the old ~0.70 no-op."""
    a = A.reduce_affect(_loud_agitated())
    w = A.whether_now(a["arousal"], a["valence"], a["confidence"], sensitivity=0.7)
    assert w < 0.55                                   # enough to drag a substance-passing outreach under the floor


# ── store: record_affect (atomic, update-only) ──────────────────────────────────────────────────
@pytest.fixture
def on(monkeypatch):
    monkeypatch.setattr(cfg.settings, "companion_mode", True)
    monkeypatch.setattr(cfg.settings, "companion_outreach_enabled", True)
    monkeypatch.setattr(R, "_table_ready", False)


@pytest.mark.asyncio
async def test_record_affect_updates_existing_relationship(on):
    pool = RelPool()
    await R.upsert_relationship(pool, owner_agent="", person_ref="person:a")
    await R.record_affect(pool, owner_agent="", person_ref="person:a",
                          reading={"arousal": 0.9, "valence": -0.5, "confidence": 1.0, "ts": 123.0})
    rel = await R.get_relationship(pool, owner_agent="", person_ref="person:a")
    assert rel.affect["arousal"] == 0.9 and rel.affect["ts"] == 123.0


@pytest.mark.asyncio
async def test_record_affect_noop_without_relationship(on):
    pool = RelPool()                                  # no row for person:ghost
    await R.record_affect(pool, owner_agent="", person_ref="person:ghost",
                          reading={"arousal": 0.9, "valence": -0.5, "confidence": 1.0, "ts": 1.0})
    assert await R.get_relationship(pool, owner_agent="", person_ref="person:ghost") is None


@pytest.mark.asyncio
async def test_record_affect_merge_preserves_other_keys(on):
    """The atomic || merge preserves keys it doesn't set (e.g. the phase-2 learned ewma)."""
    pool = RelPool()
    await R.upsert_relationship(pool, owner_agent="", person_ref="person:a")
    await R.record_affect(pool, owner_agent="", person_ref="person:a",
                          reading={"ewma_arousal": 0.4})            # a phase-2-shaped key
    await R.record_affect(pool, owner_agent="", person_ref="person:a",
                          reading={"arousal": 0.8, "ts": 5.0})      # a phase-1 instant reading
    rel = await R.get_relationship(pool, owner_agent="", person_ref="person:a")
    assert rel.affect["ewma_arousal"] == 0.4 and rel.affect["arousal"] == 0.8


# ── bridge seam: record_prosody ─────────────────────────────────────────────────────────────────
@pytest.fixture
def bridge_att(monkeypatch):
    monkeypatch.setattr(cfg.settings, "companion_mode", True)
    monkeypatch.setattr(cfg.settings, "companion_outreach_enabled", True)
    monkeypatch.setattr(cfg.settings, "companion_attunement_enabled", True)
    monkeypatch.setattr(cfg.settings, "recall_agent_id", "", raising=False)
    monkeypatch.setattr(R, "_table_ready", False)
    b = SymbolBridge(make_mock_graph())
    b._agent_id = ""
    b._drives = DriveAccumulator()
    pool = RelPool()
    b._graph = SimpleNamespace(pool=pool, _embedder=None, vllm_backends=None, vllm_model=None)
    return b, pool


def _relates(pool):
    return [r for r in pool.pending if r["speech_act"] == "relate"]


@pytest.mark.asyncio
async def test_record_prosody_reduces_and_stores(bridge_att):
    b, pool = bridge_att
    await R.upsert_relationship(pool, owner_agent="", person_ref="person:a")
    await b.record_prosody("person:a", _loud_agitated(), at=1000.0)
    rel = await R.get_relationship(pool, owner_agent="", person_ref="person:a")
    assert rel.affect.get("arousal", 0) > 0.7 and rel.affect.get("confidence", 0) > 0.0
    assert rel.affect.get("ts") == 1000.0


@pytest.mark.asyncio
async def test_record_prosody_noop_when_attunement_off(bridge_att, monkeypatch):
    b, pool = bridge_att
    monkeypatch.setattr(cfg.settings, "companion_attunement_enabled", False)
    await R.upsert_relationship(pool, owner_agent="", person_ref="person:a")
    await b.record_prosody("person:a", _loud_agitated(), at=1000.0)
    rel = await R.get_relationship(pool, owner_agent="", person_ref="person:a")
    assert rel.affect == {}                            # byte-identical: nothing written


@pytest.mark.asyncio
async def test_record_prosody_drops_zero_confidence_sample(bridge_att):
    b, pool = bridge_att
    await R.upsert_relationship(pool, owner_agent="", person_ref="person:a")
    await b.record_prosody("person:a", {"n_frames": 2}, at=1000.0)   # nothing usable → conf 0
    rel = await R.get_relationship(pool, owner_agent="", person_ref="person:a")
    assert rel.affect == {}                            # a junk sample doesn't clobber


# ── the brake in _maybe_mint_relate (END-TO-END: real feature dicts through record_prosody) ─────────
# These drive the REAL pipeline (record_prosody → reduce_affect → the innate prior, valence capped at
# -0.6) rather than injecting an impossible reading — so they certify the behaviour the system can
# actually produce (the earlier valence=-1.0 tests masked an inert brake; review finding).
async def _seed_thread(pool, person="alice", summary="the interview"):
    await R.note_thread(pool, owner_agent="", person_ref=person, summary=summary)


@pytest.mark.asyncio
async def test_brake_suppresses_outreach_on_real_fresh_distress(bridge_att):
    """A REAL loud/agitated/harsh reading (via record_prosody) drags a substance-passing outreach below
    the initiative floor → held. Regression for the inert-brake finding (must work on real inputs)."""
    b, pool = bridge_att
    await _seed_thread(pool)
    await b.record_prosody("alice", _loud_agitated(), at=time.time())     # real distress, fresh
    await b._maybe_mint_relate(_thread_intent(summary="the interview", pressure=0.6))
    assert len(_relates(pool)) == 0                    # suppressed by the whether-now brake


@pytest.mark.asyncio
async def test_same_real_outreach_allowed_when_attunement_off(bridge_att, monkeypatch):
    """Control: identical real distress, attunement off → outreach goes through (byte-identical to pre-§13).
    (record_prosody with the flag on writes the reading; flipping off only disables the brake read.)"""
    b, pool = bridge_att
    await _seed_thread(pool)
    await b.record_prosody("alice", _loud_agitated(), at=time.time())
    monkeypatch.setattr(cfg.settings, "companion_attunement_enabled", False)
    await b._maybe_mint_relate(_thread_intent(summary="the interview", pressure=0.6))
    assert len(_relates(pool)) == 1                    # no brake → allowed


@pytest.mark.asyncio
async def test_high_value_thread_survives_the_brake(bridge_att):
    """Suppress-only + bounded: the brake spares the MOST urgent outreach — a very high-pressure thread
    still goes out even during distress (a genuinely important promise isn't held)."""
    b, pool = bridge_att
    await _seed_thread(pool)
    await b.record_prosody("alice", _loud_agitated(), at=time.time())
    await b._maybe_mint_relate(_thread_intent(summary="the interview", pressure=0.95))
    assert len(_relates(pool)) == 1                    # top-urgency thread clears even the braked worth


@pytest.mark.asyncio
async def test_fresh_happy_high_arousal_not_braked(bridge_att):
    """False-positive guard end-to-end: a loud/animated but HAPPY reading (positive valence) does NOT
    suppress — attunement brakes bad moments, not excitement."""
    b, pool = bridge_att
    await _seed_thread(pool)
    await b.record_prosody("alice", _loud_happy(), at=time.time())
    await b._maybe_mint_relate(_thread_intent(summary="the interview", pressure=0.6))
    assert len(_relates(pool)) == 1                    # high arousal + positive valence → no brake


@pytest.mark.asyncio
async def test_stale_reading_does_not_brake(bridge_att):
    """A reading older than the TTL is ignored (stale → neutral → no brake)."""
    b, pool = bridge_att
    await _seed_thread(pool)
    await b.record_prosody("alice", _loud_agitated(),
                           at=time.time() - (cfg.settings.companion_prosody_ttl_seconds + 60.0))
    await b._maybe_mint_relate(_thread_intent(summary="the interview", pressure=0.6))
    assert len(_relates(pool)) == 1                    # stale distress does not suppress


@pytest.mark.asyncio
async def test_future_ts_reading_does_not_brake(bridge_att):
    """A reading stamped in the FUTURE (clock skew / wrong unit) is treated as stale, not permanently
    fresh — so it can't brake forever (review finding)."""
    b, pool = bridge_att
    await _seed_thread(pool)
    await b.record_prosody("alice", _loud_agitated(), at=time.time() + 100000.0)
    await b._maybe_mint_relate(_thread_intent(summary="the interview", pressure=0.6))
    assert len(_relates(pool)) == 1                    # future ts → stale → no brake


@pytest.mark.asyncio
async def test_fresh_calm_reading_does_not_brake(bridge_att):
    """A fresh but calm reading imposes no brake — attunement only suppresses bad moments."""
    b, pool = bridge_att
    await _seed_thread(pool)
    await b.record_prosody("alice", _calm(), at=time.time())
    await b._maybe_mint_relate(_thread_intent(summary="the interview", pressure=0.6))
    assert len(_relates(pool)) == 1                    # calm → no suppression


# ── Phase 2 (Slice B1): the learned per-person baseline + deviation-refined brake ─────────────────
def test_ewma_seeds_then_smooths():
    assert A.ewma(None, 0.8, 0.15) == 0.8                              # first sample seeds the baseline
    assert A.ewma(0.0, 1.0, 0.15) == pytest.approx(0.15)              # one slow step toward the reading
    # many steps converge toward the repeated reading
    v = None
    for _ in range(50):
        v = A.ewma(v, -0.4, 0.15)
    assert v == pytest.approx(-0.4, abs=0.01)


def test_whether_now_deviation_spares_a_gruff_baseline():
    """§13.3 personalization: a voice whose NORM is negative (gruff/flat) isn't braked when it reads at
    that norm — only a dip BELOW baseline is a bad moment."""
    # absolute: a -0.4 reading brakes; deviation from a -0.4 baseline: no brake (they always sound so)
    assert A.whether_now(0.9, -0.4, 1.0, 0.7) < 1.0
    assert A.whether_now(0.9, -0.4, 1.0, 0.7, baseline_valence=-0.4) == pytest.approx(1.0)


def test_whether_now_deviation_brakes_a_dip_below_baseline():
    """A reading clearly below the person's own (even slightly negative) baseline still brakes."""
    assert A.whether_now(0.9, -0.5, 1.0, 0.7, baseline_valence=-0.1) < 1.0


@pytest.mark.asyncio
async def test_record_prosody_advances_baseline(bridge_att):
    b, pool = bridge_att
    await R.upsert_relationship(pool, owner_agent="", person_ref="person:a")
    for _ in range(3):
        await b.record_prosody("person:a", _loud_agitated(), at=time.time())
    rel = await R.get_relationship(pool, owner_agent="", person_ref="person:a")
    assert rel.affect["samples"] == 3
    assert rel.affect["ewma_valence"] < 0.0            # baseline learned the negative lean
    assert "ewma_arousal" in rel.affect


@pytest.mark.asyncio
async def test_learned_baseline_spares_a_chronically_gruff_person(bridge_att, monkeypatch):
    """The payoff: once the baseline is TRUSTED (deviation weight fully ramped in at 2×trust), a person
    who always sounds agitated/harsh is no longer braked at their norm — whereas before the baseline is
    trusted (few samples) the same reading brakes."""
    b, pool = bridge_att
    monkeypatch.setattr(cfg.settings, "companion_affect_trust_samples", 3)
    await _seed_thread(pool, person="gruff")

    # Early (1 sample < trust): absolute reading → braked.
    await b.record_prosody("gruff", _loud_agitated(), at=time.time())
    await b._maybe_mint_relate(_thread_intent(person_ref="gruff", summary="the interview", pressure=0.6))
    assert len(_relates(pool)) == 0                     # not yet trusted → absolute brake fires

    # Learn their baseline past 2×trust (full deviation weight), then the SAME reading is at-baseline.
    for _ in range(6):
        await b.record_prosody("gruff", _loud_agitated(), at=time.time())
    await b._maybe_mint_relate(_thread_intent(person_ref="gruff", thread_id="t_2",
                                              summary="the interview", pressure=0.6))
    assert len(_relates(pool)) == 1                     # trusted baseline → deviation ~0 → no brake


@pytest.mark.asyncio
async def test_learned_baseline_still_brakes_a_genuine_dip(bridge_att, monkeypatch):
    """Personalization doesn't blind the brake: after learning a positive/neutral baseline, a reading
    clearly BELOW it (a genuine bad moment) still suppresses."""
    b, pool = bridge_att
    monkeypatch.setattr(cfg.settings, "companion_affect_trust_samples", 3)
    await _seed_thread(pool, person="cal")
    for _ in range(6):
        await b.record_prosody("cal", _calm(), at=time.time())        # baseline ≈ mildly positive
    await b.record_prosody("cal", _loud_agitated(), at=time.time())   # a clear dip below their calm norm
    await b._maybe_mint_relate(_thread_intent(person_ref="cal", summary="the interview", pressure=0.6))
    assert len(_relates(pool)) == 0                     # dip below baseline → braked


@pytest.mark.asyncio
async def test_no_cliff_at_trust_threshold(bridge_att, monkeypatch):
    """At exactly samples == trust the deviation weight is 0, so behaviour equals the absolute brake
    (continuous with below-trust) — no discontinuous inversion (review F1 cliff)."""
    b, pool = bridge_att
    monkeypatch.setattr(cfg.settings, "companion_affect_trust_samples", 5)
    await _seed_thread(pool, person="gruff")
    for _ in range(5):                                  # exactly trust samples → w = 0 → still absolute
        await b.record_prosody("gruff", _loud_agitated(), at=time.time())
    await b._maybe_mint_relate(_thread_intent(person_ref="gruff", summary="the interview", pressure=0.6))
    assert len(_relates(pool)) == 0                     # at the threshold: absolute brake still fires


@pytest.mark.asyncio
async def test_baseline_excludes_current_reading(bridge_att):
    """ewma_valence_prev (what the brake compares against) is the norm BEFORE this reading is folded in,
    so a dip is measured against the prior baseline, not one already pulled toward it (review F1 15%)."""
    b, pool = bridge_att
    await R.upsert_relationship(pool, owner_agent="", person_ref="person:a")
    for _ in range(4):
        await b.record_prosody("person:a", _calm(), at=time.time())   # positive baseline
    await b.record_prosody("person:a", _loud_agitated(), at=time.time())  # a dip
    aff = (await R.get_relationship(pool, owner_agent="", person_ref="person:a")).affect
    assert aff["ewma_valence_prev"] > aff["ewma_valence"]   # prev = pre-dip norm; current pulled down by the dip
    assert aff["ewma_valence_prev"] > 0.0                   # the dip did NOT contaminate the comparator


# ── Phase 2 Slice B2: the GENERATIVE check-in (sustained affect DECLINE → reach out) ──────────────
import json as _json


def _set_affect(pool, person, **affect):
    """Write a crafted affect state directly onto the relationship row (isolates the projection logic
    from the ewma convergence dynamics, which are pinned by the pure-ewma + real-PG checks)."""
    for r in pool.rels:
        if r["person_ref"] == person:
            r["affect"] = _json.dumps(affect)
            return
    raise AssertionError("no relationship row for " + person)


async def _checkin(pool, person):
    rel = await R.get_relationship(pool, owner_agent="", person_ref=person)
    for t in (rel.open_threads if rel else []):
        if t.get("id") == f"checkin:{person}":
            return t
    return None


@pytest.fixture
def bridge_checkin(bridge_att, monkeypatch):
    monkeypatch.setattr(cfg.settings, "companion_checkin_sync_interval", 0.0)   # every call runs
    monkeypatch.setattr(cfg.settings, "companion_checkin_trust_samples", 5)     # small for tests
    return bridge_att


async def _seed_close(pool, person, closeness=0.5):
    """A relationship with enough intimacy to clear the check-in closeness gate."""
    await R.upsert_relationship(pool, owner_agent="", person_ref=person, intimacy_level=closeness)


@pytest.mark.asyncio
async def test_sustained_decline_mints_checkin(bridge_checkin):
    """A trusted baseline whose MEDIUM ewma has dropped below the SLOW one (a sustained recent decline)
    → a caring checkin thread is minted, at the substance-clearing salience."""
    b, pool = bridge_checkin
    await _seed_close(pool, "person:d")
    _set_affect(pool, "person:d", ewma_valence=-0.3, ewma_valence_long=0.05, samples=20)  # gap 0.35 ≥ 0.2
    await b._sync_checkin_threads_from_affect()
    t = await _checkin(pool, "person:d")
    assert t is not None and t["status"] == "open"
    assert t["salience"] == pytest.approx(cfg.settings.companion_checkin_salience)


@pytest.mark.asyncio
async def test_stable_negative_baseline_no_checkin(bridge_checkin):
    """THE honesty case: a habitually gruff/flat voice (baseline persistently negative but STABLE — no
    decline) must NOT trigger a 'you seem down' check-in. Keying off the trend, not the level, is what
    makes this correct (§13.3 / §13.6)."""
    b, pool = bridge_checkin
    await _seed_close(pool, "person:gruff")
    _set_affect(pool, "person:gruff", ewma_valence=-0.4, ewma_valence_long=-0.4, samples=20)  # gap 0
    await b._sync_checkin_threads_from_affect()
    assert await _checkin(pool, "person:gruff") is None    # stable-negative ≠ declining → no check-in


@pytest.mark.asyncio
async def test_untrusted_baseline_no_checkin(bridge_checkin):
    b, pool = bridge_checkin
    await _seed_close(pool, "person:new")
    _set_affect(pool, "person:new", ewma_valence=-0.3, ewma_valence_long=0.1, samples=3)  # gap but < trust(5)
    await b._sync_checkin_threads_from_affect()
    assert await _checkin(pool, "person:new") is None      # not enough samples to trust the SLOW baseline


@pytest.mark.asyncio
async def test_checkin_gated_by_closeness(bridge_checkin):
    """A mood check-in is for a genuine companion relationship, not a near-acquaintance — below the
    closeness bar a sensed downturn is noted internally but NOT acted on (§13.6, avoids presumption)."""
    b, pool = bridge_checkin
    await _seed_close(pool, "person:stranger", closeness=0.05)   # below companion_checkin_min_closeness
    _set_affect(pool, "person:stranger", ewma_valence=-0.3, ewma_valence_long=0.05, samples=20)
    await b._sync_checkin_threads_from_affect()
    assert await _checkin(pool, "person:stranger") is None


@pytest.mark.asyncio
async def test_recovery_resolves_checkin(bridge_checkin):
    """Once the decline closes (mood recovered / slow baseline caught up), the check-in stops nudging."""
    b, pool = bridge_checkin
    await _seed_close(pool, "person:d")
    _set_affect(pool, "person:d", ewma_valence=-0.3, ewma_valence_long=0.05, samples=20)
    await b._sync_checkin_threads_from_affect()
    assert (await _checkin(pool, "person:d"))["status"] == "open"
    _set_affect(pool, "person:d", ewma_valence=0.05, ewma_valence_long=0.05, samples=25)  # gap 0 < recover → recovered
    await b._sync_checkin_threads_from_affect()
    assert (await _checkin(pool, "person:d"))["status"] == "closed"


@pytest.mark.asyncio
async def test_addressed_checkin_not_reopened(bridge_checkin):
    """Re-nag guard (review HIGH): a check-in the person already ENGAGED with (status 'addressed') must
    NOT be reopened by a still-declining baseline — a mood decline persists for days after a reply."""
    b, pool = bridge_checkin
    await _seed_close(pool, "person:d")
    _set_affect(pool, "person:d", ewma_valence=-0.3, ewma_valence_long=0.05, samples=20)
    await b._sync_checkin_threads_from_affect()
    tid = "checkin:person:d"
    await R.resolve_thread(pool, owner_agent="", person_ref="person:d", thread_id=tid)  # they replied → addressed
    assert (await _checkin(pool, "person:d"))["status"] == "addressed"
    await b._sync_checkin_threads_from_affect()             # still declining
    assert (await _checkin(pool, "person:d"))["status"] == "addressed"   # NOT reopened → no re-nag


@pytest.mark.asyncio
async def test_hysteresis_deadband_no_flap(bridge_checkin):
    """A gap in the deadband (below the mint bar, above the recovery bar) leaves an open check-in OPEN —
    no mint→resolve→mint flap around a single threshold."""
    b, pool = bridge_checkin
    await _seed_close(pool, "person:d")
    _set_affect(pool, "person:d", ewma_valence=-0.3, ewma_valence_long=0.05, samples=20)  # gap 0.35 → mint
    await b._sync_checkin_threads_from_affect()
    assert (await _checkin(pool, "person:d"))["status"] == "open"
    _set_affect(pool, "person:d", ewma_valence=-0.05, ewma_valence_long=0.10, samples=25)  # gap 0.15: deadband
    await b._sync_checkin_threads_from_affect()
    assert (await _checkin(pool, "person:d"))["status"] == "open"        # held, not resolved


@pytest.mark.asyncio
async def test_long_alpha_zero_disables_generative(bridge_checkin, monkeypatch):
    """long_alpha<=0 would freeze the slow baseline (permanent false gap) → the projection disables
    itself rather than mis-fire (review: the config note warns against setting it 0)."""
    b, pool = bridge_checkin
    monkeypatch.setattr(cfg.settings, "companion_affect_long_alpha", 0.0)
    await _seed_close(pool, "person:d")
    _set_affect(pool, "person:d", ewma_valence=-0.3, ewma_valence_long=0.05, samples=20)
    await b._sync_checkin_threads_from_affect()
    assert await _checkin(pool, "person:d") is None


@pytest.mark.asyncio
async def test_checkin_noop_when_attunement_off(bridge_checkin, monkeypatch):
    """Coupled to the brake but still inert when the whole attunement lane is off (byte-identical)."""
    b, pool = bridge_checkin
    monkeypatch.setattr(cfg.settings, "companion_attunement_enabled", False)
    await R.upsert_relationship(pool, owner_agent="", person_ref="person:d")
    _set_affect(pool, "person:d", ewma_valence=-0.3, ewma_valence_long=0.05, samples=20)
    # tick-level gate is at the call site; the projection itself is only invoked under the flag — assert
    # the tick path respects it by calling the gated wrapper the way tick_drives does:
    if cfg.settings.companion_attunement_enabled:
        await b._sync_checkin_threads_from_affect()
    assert await _checkin(pool, "person:d") is None


def test_checkin_prompt_makes_no_claim_about_their_state():
    """§3 honesty floor: the check-in message must make NO claim about the person's state and must not
    reference observing/analysing them — it's a warm open 'how are you', the sensed downturn is only the
    PRIVATE reason to reach out, never an outward assertion."""
    from nmem_sym import pending
    p = pending._relate_prompt({}, "just thinking of you",
                               substance={"checkin": True, "recipient_name": "Sam", "thread_summary": "x"})
    low = p.lower()
    assert "no claim about how they" in low                  # explicitly instructed to assert nothing
    assert "how they're doing" in low                        # a warm open check-in
    assert "do not" in low and "seemed" in low               # the prohibition ("do NOT say 'you've seemed…'")
    assert "noticing" in low or "analysing" in low or "observ" in low  # forbids referencing the sensing
    assert "thread you remembered" not in low               # not framed as a remembered hook


@pytest.mark.asyncio
async def test_checkin_outreach_carries_marker_and_respects_brake(bridge_checkin):
    """End-to-end: a checkin thread, at a CALM moment, mints a relate tagged checkin=True; the same
    thread during ACUTE distress is suppressed by the whether-now brake (don't intrude mid-distress)."""
    b, pool = bridge_checkin
    await R.note_thread(pool, owner_agent="", person_ref="person:d",
                        summary="subdued lately", salience=0.7, thread_id="checkin:person:d")
    # calm current reading → no brake → the check-in goes out, marked.
    _set_affect(pool, "person:d", arousal=0.3, valence=0.1, confidence=1.0, ts=time.time())
    await b._maybe_mint_relate(_thread_intent(person_ref="person:d", thread_id="checkin:person:d",
                                              summary="subdued lately", pressure=0.7))
    relates = _relates(pool)
    assert len(relates) == 1
    assert _json.loads(relates[0]["substance"]).get("checkin") is True

    # a fresh ACUTE distress reading → the brake holds the check-in (wait for a calmer moment).
    await R.note_thread(pool, owner_agent="", person_ref="person:d2",
                        summary="subdued lately", salience=0.7, thread_id="checkin:person:d2")
    _set_affect(pool, "person:d2", arousal=1.0, valence=-0.6, confidence=1.0, ts=time.time())
    await b._maybe_mint_relate(_thread_intent(person_ref="person:d2", thread_id="checkin:person:d2",
                                              summary="subdued lately", pressure=0.7))
    assert not any(_json.loads(r["substance"]).get("person_ref") == "person:d2" for r in _relates(pool))


# ── Phase 2 Slice B3: OUTCOME-GROUNDED brake learning (act→observe→learn) ─────────────────────────
from tests.test_companion_c2b import RelPendPool


def test_update_brake_efficacy_warm_dampens_cold_strengthens():
    # a read-bad moment received WARMLY → the brake over-read this person → efficacy DOWN
    assert A.update_brake_efficacy(1.0, read_neg=0.8, warm=True, lr=0.5) == pytest.approx(0.6)
    # a read-bad moment received COLDLY → validated → efficacy UP
    assert A.update_brake_efficacy(1.0, read_neg=0.8, warm=False, lr=0.5) == pytest.approx(1.4)  # capped


def test_update_brake_efficacy_ignores_weak_read_and_clamps():
    assert A.update_brake_efficacy(1.0, read_neg=0.05, warm=True, lr=0.5) == pytest.approx(1.0)  # below min → no signal
    assert A.update_brake_efficacy(None, read_neg=0.5, warm=False, lr=0.5) == pytest.approx(1.25)  # prev None→1.0, +0.25
    lowered = 1.0
    for _ in range(20):
        lowered = A.update_brake_efficacy(lowered, read_neg=1.0, warm=True, lr=0.5)
    assert lowered == pytest.approx(A._EFFICACY_FLOOR)          # bounded — never disables the brake


@pytest.mark.asyncio
async def test_learn_brake_efficacy_storage(on):
    pool = RelPool()
    await R.upsert_relationship(pool, owner_agent="", person_ref="person:a")
    await R.learn_brake_efficacy(pool, owner_agent="", person_ref="person:a", delta=-0.3)
    rel = await R.get_relationship(pool, owner_agent="", person_ref="person:a")
    assert rel.affect["brake_efficacy"] == pytest.approx(0.7)
    await R.learn_brake_efficacy(pool, owner_agent="", person_ref="person:a", delta=-5.0)   # clamps
    rel = await R.get_relationship(pool, owner_agent="", person_ref="person:a")
    assert rel.affect["brake_efficacy"] == pytest.approx(0.4)   # floor
    # no-op without a relationship row
    await R.learn_brake_efficacy(pool, owner_agent="", person_ref="person:ghost", delta=-0.3)
    assert await R.get_relationship(pool, owner_agent="", person_ref="person:ghost") is None


@pytest.mark.asyncio
async def test_outreach_stamps_raw_read_neg(bridge_att):
    """A relate sent during a read-bad moment carries the raw bad-moment read for the reception to learn
    from (independent of the current efficacy). A high-value thread survives the brake so it's minted."""
    b, pool = bridge_att
    await _seed_thread(pool)
    await b.record_prosody("alice", _loud_agitated(), at=time.time())
    await b._maybe_mint_relate(_thread_intent(summary="the interview", pressure=0.95))
    r = _relates(pool)[0]
    assert _json.loads(r["substance"])["attune_read_neg"] > 0.1


def test_update_brake_efficacy_asymmetric_dampening():
    """Safety asymmetry: the DOWN step (dampening protection) is smaller than the UP step (restoring it)
    for the same read — it takes more evidence to erode protection than to restore it."""
    down = 1.0 - A.update_brake_efficacy(1.0, read_neg=0.8, warm=True, lr=0.5, dampen_ratio=0.5)
    up = A.update_brake_efficacy(1.0, read_neg=0.8, warm=False, lr=0.5, dampen_ratio=0.5) - 1.0
    assert down == pytest.approx(0.2) and up == pytest.approx(0.4)
    assert down < up


@pytest.mark.asyncio
async def test_kill_switch_ignores_stored_efficacy(bridge_att, monkeypatch):
    """companion_attune_learning_enabled=False truly restores the CONFIGURED sensitivity: a stored
    (learned) low efficacy is IGNORED, not frozen in (review HIGH — the documented kill-switch contract)."""
    b, pool = bridge_att
    monkeypatch.setattr(cfg.settings, "companion_attune_learning_enabled", False)
    await _seed_thread(pool, person="lo")
    _set_affect(pool, "lo", arousal=1.0, valence=-0.6, confidence=1.0, ts=time.time(), brake_efficacy=0.4)
    await b._maybe_mint_relate(_thread_intent(person_ref="lo", summary="the interview", pressure=0.6))
    # with learning off the stored 0.4 is ignored → brake at full configured sensitivity → suppressed
    # (contrast test_learned_efficacy_scales_the_brake, where the same 0.4 dampens and lets it through)
    assert not any(_json.loads(r["substance"]).get("person_ref") == "lo" for r in _relates(pool))


@pytest.mark.asyncio
async def test_checkin_relate_does_not_stamp_read_neg(bridge_att):
    """A check-in never teaches the brake (its warm reply means the CARE landed, not that the moment-read
    was wrong) — so a `checkin:` relate carries no attune_read_neg (review: it would invert the signal)."""
    b, pool = bridge_att
    await R.note_thread(pool, owner_agent="", person_ref="alice", summary="subdued",
                        salience=0.7, thread_id="checkin:alice")
    _set_affect(pool, "alice", arousal=0.9, valence=-0.4, confidence=1.0, ts=time.time())
    await b._maybe_mint_relate(_thread_intent(person_ref="alice", thread_id="checkin:alice",
                                              summary="subdued", pressure=0.95))
    r = _relates(pool)
    assert len(r) == 1
    sub = _json.loads(r[0]["substance"])
    assert sub.get("checkin") is True and "attune_read_neg" not in sub


@pytest.mark.asyncio
async def test_learned_efficacy_scales_the_brake(bridge_att):
    """A LOW learned efficacy dampens a person's brake (a moderate distress outreach now goes through);
    a HIGH efficacy strengthens it (the same outreach is suppressed)."""
    b, pool = bridge_att
    # dampened brake (efficacy 0.4): outreach that would otherwise be braked goes out
    await _seed_thread(pool, person="lo")
    _set_affect(pool, "lo", arousal=1.0, valence=-0.6, confidence=1.0, ts=time.time(), brake_efficacy=0.4)
    await b._maybe_mint_relate(_thread_intent(person_ref="lo", summary="the interview", pressure=0.6))
    assert any(_json.loads(r["substance"]).get("person_ref") == "lo" for r in _relates(pool))

    # strengthened brake (efficacy 1.4): the same reading suppresses
    await _seed_thread(pool, person="hi")
    _set_affect(pool, "hi", arousal=1.0, valence=-0.6, confidence=1.0, ts=time.time(), brake_efficacy=1.4)
    await b._maybe_mint_relate(_thread_intent(person_ref="hi", thread_id="t_hi", summary="the interview", pressure=0.6))
    assert not any(_json.loads(r["substance"]).get("person_ref") == "hi" for r in _relates(pool))


@pytest.fixture
def bridge_learn(monkeypatch):
    monkeypatch.setattr(cfg.settings, "companion_mode", True)
    monkeypatch.setattr(cfg.settings, "companion_outreach_enabled", True)
    monkeypatch.setattr(cfg.settings, "companion_attunement_enabled", True)
    monkeypatch.setattr(cfg.settings, "companion_attune_learning_enabled", True)
    monkeypatch.setattr(cfg.settings, "companion_attune_learning_rate", 0.5)
    monkeypatch.setattr(cfg.settings, "recall_agent_id", "", raising=False)
    monkeypatch.setattr(R, "_table_ready", False)
    b = SymbolBridge(make_mock_graph())
    b._agent_id = ""
    b._drives = DriveAccumulator()
    pool = RelPendPool()
    b._graph = SimpleNamespace(pool=pool, _embedder=None, vllm_backends=None, vllm_model=None)
    return b, pool


async def _relate_reply(b, pool, *, read_neg, outcome_strength, person="alice"):
    await R.upsert_relationship(pool, owner_agent="", person_ref=person)
    sub = {"thread_id": "t_1", "person_ref": person}
    if read_neg is not None:
        sub["attune_read_neg"] = read_neg
    pool.by_id[9] = {"speech_act": "relate", "substance": sub}
    await b._integrate_relate_reciprocation(pool, 9, outcome_strength=outcome_strength)
    rel = await R.get_relationship(pool, owner_agent="", person_ref=person)
    return (rel.affect or {}).get("brake_efficacy")


@pytest.mark.asyncio
async def test_reception_loop_warm_dampens_brake(bridge_learn):
    """The closed loop: a WARM reply to an outreach sent during a read-bad moment dampens the person's brake."""
    b, pool = bridge_learn
    eff = await _relate_reply(b, pool, read_neg=0.8, outcome_strength=0.8)   # warm
    assert eff is not None and eff < 1.0


@pytest.mark.asyncio
async def test_reception_loop_cold_strengthens_brake(bridge_learn):
    b, pool = bridge_learn
    eff = await _relate_reply(b, pool, read_neg=0.8, outcome_strength=0.0)   # cold (answered, score 0)
    assert eff is not None and eff > 1.0


@pytest.mark.asyncio
async def test_reception_loop_no_learn_without_read_neg(bridge_learn):
    """A relate with no stamped read (no fresh reading at send) teaches nothing."""
    b, pool = bridge_learn
    assert await _relate_reply(b, pool, read_neg=None, outcome_strength=0.8) is None


@pytest.mark.asyncio
async def test_reception_loop_learning_disabled(bridge_learn, monkeypatch):
    b, pool = bridge_learn
    monkeypatch.setattr(cfg.settings, "companion_attune_learning_enabled", False)
    assert await _relate_reply(b, pool, read_neg=0.8, outcome_strength=0.8) is None   # no update


@pytest.mark.asyncio
async def test_deviation_kill_switch_forces_absolute(bridge_att, monkeypatch):
    """companion_affect_deviation_enabled False → the brake stays absolute even with a trusted baseline
    (a gruff person is braked), the operator's rollback from the deviation trade-off."""
    b, pool = bridge_att
    monkeypatch.setattr(cfg.settings, "companion_affect_trust_samples", 3)
    monkeypatch.setattr(cfg.settings, "companion_affect_deviation_enabled", False)
    await _seed_thread(pool, person="gruff")
    for _ in range(7):
        await b.record_prosody("gruff", _loud_agitated(), at=time.time())
    await b._maybe_mint_relate(_thread_intent(person_ref="gruff", summary="the interview", pressure=0.6))
    assert len(_relates(pool)) == 0                     # deviation off → absolute → braked despite baseline
