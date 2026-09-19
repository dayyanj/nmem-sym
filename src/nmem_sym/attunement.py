"""Attunement — reading a person's affect from voice prosody, to time proactive outreach (§2.5 / §13).

PURE MATH (like ``relational_budget``): no DB, no I/O, byte-identical when the lane is off. The
companion/voice session's ``prosody.extract_prosody`` (nmem-companion) emits RAW per-utterance features
(loudness, pitch, rate, spectral shape); this module applies the **innate prior** (§13.3) that reduces
those raw features to core-affect dims (``arousal``/``valence``) — the small, near-universal,
signal-physics mapping we DO hardcode, because it is innate, not learned. Meaning beyond that (what a
given tone means *for this person*) is the LEARNED per-person layer (§13, phase 2) built on top; it is
NOT here.

The reduction deliberately does NOT route through ``appraisal.appraise`` — that constructor is coupled
to the agent's OWN drive intents / source-signals (secondary/tertiary appraisal), so feeding it a
per-interlocutor state would misfire. We reuse the ``InteroceptiveState`` *representation* (the five
dims) as the affect carrier and compute the per-person reduction + the whether-now brake here (a
build-time correction to §13.7 step 1, mirroring the §13.4 ingest-path correction).

Safety asymmetry (§13.6): on this still-un-personalised innate signal, attunement may only SUPPRESS
(``whether_now`` ∈ [0,1], a multiplier that can lower outreach worth, never raise it). The generative
"presence matters here" raise is unlocked only by the trusted learned layer (phase 2), not here.
"""
from __future__ import annotations


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def _norm(v: float, lo: float, hi: float) -> float:
    """Map ``v`` from [lo, hi] onto [0, 1], clamped. ``hi == lo`` → 0.0 (degenerate range)."""
    if hi <= lo:
        return 0.0
    return _clamp((v - lo) / (hi - lo), 0.0, 1.0)


# ── The innate prior: raw prosody feature → normalised [0,1] contribution ────────────────────────
# Ranges are typical speech physics (NOT per-speaker calibration — that is the learned layer). Each
# entry: (feature_key, low, high). A feature ABSENT from the sample (e.g. pitch on an unvoiced sample —
# prosody.py omits, never NaNs) simply doesn't contribute; the axis averages over whatever is present.
# AROUSAL ↑ with loudness, loudness dynamics, pitch height, pitch range, and speaking rate (§13.3 /
# nmem-companion prosody.PROSODY_TO_AFFECT_HINTS["arousal"]).
_AROUSAL_FEATURES = (
    ("rms_db_mean", -45.0, -12.0),        # quiet → loud (dBFS-ish; speech sits well below 0)
    ("rms_db_range", 3.0, 25.0),          # flat → dynamic
    ("f0_mean_hz", 90.0, 260.0),          # low → high pitch (broad adult band; personalised in phase 2)
    ("f0_range_semitones", 1.0, 12.0),    # monotone → expressive
    ("rate_peaks_per_s", 2.0, 6.5),       # slow → fast delivery
)
# VALENCE prior: a NEGATIVE lean with a rougher / sharper / brighter spectrum (harshness ≈ distress/
# anger in the innate prior); a smoother spectrum leans mildly positive. Kept deliberately WEAK — the
# valence prior is the least reliable innate signal (§13.3), so it must not dominate the brake.
# (nmem-companion prosody.PROSODY_TO_AFFECT_HINTS["valence_prior"].)
_VALENCE_NEG_FEATURES = (
    ("spectral_flatness", 0.05, 0.5),     # tonal → noisy/rough
    ("hf_energy_ratio", 0.15, 0.6),       # mellow → sharp/harsh
    ("spectral_centroid_hz", 1200.0, 3500.0),  # dark → bright/sharp
)
_VALENCE_PRIOR_WEIGHT = 0.6               # cap |valence| from the innate prior (it is weak evidence)

# Defaults when a sample carries nothing usable for an axis (neither present nor computable): neutral.
_NEUTRAL_AROUSAL = 0.3                     # matches InteroceptiveState's resting arousal default
_NEUTRAL_VALENCE = 0.0


def reduce_affect(features: dict | None) -> dict:
    """Reduce a raw prosody feature dict to core affect via the innate prior. Returns
    ``{"arousal": 0..1, "valence": -1..1, "confidence": 0..1}``. Fail-soft: ``None`` / empty / all-
    missing → neutral affect at confidence 0 (the caller treats zero-confidence as "no reading").

    ``confidence`` = the fraction of prior features actually present in the sample (a sparse sample —
    e.g. unvoiced, so no pitch — is a weaker reading), lightly damped by voiced_fraction when present.
    """
    if not features or not isinstance(features, dict):
        return {"arousal": _NEUTRAL_AROUSAL, "valence": _NEUTRAL_VALENCE, "confidence": 0.0}

    def _axis(feats):
        vals = []
        for key, lo, hi in feats:
            if key in features and features[key] is not None:
                try:
                    vals.append(_norm(float(features[key]), lo, hi))
                except (TypeError, ValueError):
                    continue
        return vals

    ar_vals = _axis(_AROUSAL_FEATURES)
    va_vals = _axis(_VALENCE_NEG_FEATURES)
    present = len(ar_vals) + len(va_vals)
    total = len(_AROUSAL_FEATURES) + len(_VALENCE_NEG_FEATURES)
    if present == 0:
        return {"arousal": _NEUTRAL_AROUSAL, "valence": _NEUTRAL_VALENCE, "confidence": 0.0}

    arousal = sum(ar_vals) / len(ar_vals) if ar_vals else _NEUTRAL_AROUSAL
    # valence: rougher/sharper spectrum → negative. Mean of the "negative" features → [0,1] harshness;
    # map to a weak [-w, +w] lean (0 harshness = mildly positive, 1 = strongly negative-within-cap).
    if va_vals:
        harsh = sum(va_vals) / len(va_vals)
        valence = _clamp((0.5 - harsh) * 2.0, -1.0, 1.0) * _VALENCE_PRIOR_WEIGHT
    else:
        valence = _NEUTRAL_VALENCE

    confidence = present / total
    vf = features.get("voiced_fraction")
    if vf is not None:
        try:
            confidence *= _clamp(float(vf) * 1.5, 0.2, 1.0)  # mostly-unvoiced sample → damp confidence
        except (TypeError, ValueError):
            pass
    return {"arousal": _clamp(arousal, 0.0, 1.0),
            "valence": _clamp(valence, -1.0, 1.0),
            "confidence": _clamp(confidence, 0.0, 1.0)}


# A bad moment REQUIRES a negative valence lean — high arousal ALONE is not distress (an excited,
# animated, HAPPY person is high-arousal too, and must NOT be suppressed: that is the opposite of
# attunement, §2.5). Below this negative-valence threshold there is no brake at all.
_BAD_MOMENT_NEG_THRESHOLD = 0.1
# When it IS a bad moment, the brake DEPTH is driven by the RELIABLE arousal magnitude (not by the weak,
# capped valence prior — a product of the two would make the brake inert, since valence ≤ 0.6). Valence
# only *modulates* depth within [_DEPTH_FLOOR·arousal .. arousal], so a clearly-negative reading brakes
# nearly as hard as arousal warrants while a marginally-negative one brakes less.
_DEPTH_FLOOR = 0.6


def ewma(prev: float | None, new: float, alpha: float) -> float:
    """One exponential-moving-average step for the per-person affect BASELINE (§13 phase 2):
    ``alpha·new + (1−alpha)·prev``. ``prev is None`` (first sample) → ``new`` (seed the baseline).
    Mirrors the atomic SQL in relationships.record_affect — keep the two formulas in sync."""
    a = _clamp(alpha, 0.0, 1.0)
    if prev is None:
        return new
    return a * new + (1.0 - a) * prev


# Per-person BRAKE EFFICACY (§13 outcome-grounded learning): a learned multiplier on the brake's
# sensitivity, updated from how outreach sent during a read-as-bad moment was actually RECEIVED. Bounded
# so learning can dampen a mis-calibrated brake or strengthen a validated one, but never disable it
# (floor > 0) nor let it run away (cap). Neutral default 1.0.
_EFFICACY_FLOOR = 0.4
_EFFICACY_CAP = 1.4
_EFFICACY_MIN_READ = 0.1          # below this the brake wasn't meaningfully engaged → no learning signal


def update_brake_efficacy(prev: float | None, read_neg: float, warm: bool, lr: float,
                          dampen_ratio: float = 1.0) -> float:
    """One outcome-grounded update of a person's brake efficacy (§13). ``read_neg`` = the RAW
    bad-moment magnitude the brake read at send time (0..1, independent of the current efficacy, so
    learning can't lock in). ``warm`` = the reception (True = warm reply, False = cold). Rule: a
    read-bad moment that was received WARMLY is evidence the brake OVER-reads this person → efficacy
    DOWN; a read-bad moment received COLDLY validates it → efficacy UP. A read that wasn't meaningfully
    bad (``read_neg`` below the floor) carries no signal (the brake wasn't the reason) → unchanged.

    ASYMMETRY (safety, ``dampen_ratio`` < 1): the DOWN step (dampening — reducing a person's protection)
    is scaled by ``dampen_ratio`` while the UP step (restoring protection) is full. Reception is a
    confounded signal (a warm reply may be about the message, not the timing), and UNDER-protecting a
    genuinely distressed person is the worse error than being occasionally too quiet — so it takes MORE
    consistent warm-despite-bad-read evidence to erode protection than to restore it. Bounded to [floor,
    cap] (floor > 0 → the brake is never fully learned away). Pure — mirrors the SQL delta in the bridge
    learning hook + relationships.learn_brake_efficacy's clamp."""
    base = 1.0 if prev is None else prev
    rn = _clamp(read_neg, 0.0, 1.0)
    if rn < _EFFICACY_MIN_READ:
        return _clamp(base, _EFFICACY_FLOOR, _EFFICACY_CAP)
    step = rn * (-_clamp(dampen_ratio, 0.0, 1.0) if warm else 1.0)   # warm → down (damped); cold → up (full)
    return _clamp(base + _clamp(lr, 0.0, 1.0) * step, _EFFICACY_FLOOR, _EFFICACY_CAP)


def whether_now(arousal: float, valence: float, confidence: float, sensitivity: float,
                *, baseline_valence: float | None = None) -> float:
    """The whether-now BRAKE (§2.5): how appropriate is proactive outreach GIVEN the person's read
    state? Returns a multiplier ∈ [0,1] applied to outreach worth — **1.0 = no brake** (fine to reach
    out / no reliable reading / not a bad moment), lower = a worse moment. SUPPRESS-ONLY: it never
    exceeds 1.0 (§13.6 — the generative raise is phase 2, on the learned signal).

    A BAD MOMENT is a NEGATIVE-valence reading (upset/distressed), NOT mere high arousal — an excited,
    happily-animated person is high-arousal and must not be braked (that would be the opposite of
    attunement). Given a bad moment, the brake depth tracks the RELIABLE arousal magnitude (the innate
    valence prior is deliberately weak/capped, so depth must not be a product of it — that was inert),
    with valence modulating depth. Scaled by ``sensitivity`` (companion_attunement_sensitivity) and the
    reading ``confidence`` (a weak/absent reading barely brakes — we don't suppress on noise).

    PHASE 2 (§13.3 learned layer): when ``baseline_valence`` is given (a trusted per-person baseline), the
    bad-moment signal is the DEVIATION below that baseline (``valence − baseline_valence``), not the
    absolute valence — so a person who simply SOUNDS gruff/flat isn't read as distressed, only a genuine
    dip below THEIR own norm is. ``None`` (untrusted / phase-1) → absolute valence (Slice-A behaviour)."""
    conf = _clamp(confidence, 0.0, 1.0)
    if conf <= 0.0:
        return 1.0                                   # no reliable reading → no brake
    eff_valence = valence if baseline_valence is None else (valence - baseline_valence)
    neg = _clamp(-eff_valence, 0.0, 1.0)             # only a NEGATIVE (below-baseline) lean is a bad moment
    if neg <= _BAD_MOMENT_NEG_THRESHOLD:
        return 1.0                                   # neutral / positive (incl. happy-excited) → no brake
    ar = _clamp(arousal, 0.0, 1.0)
    neg_ratio = _clamp(neg / _VALENCE_PRIOR_WEIGHT, 0.0, 1.0)   # how negative within the prior's range
    distress = ar * (_DEPTH_FLOOR + (1.0 - _DEPTH_FLOOR) * neg_ratio)   # ∈ [_DEPTH_FLOOR·ar .. ar]
    brake = _clamp(distress, 0.0, 1.0) * _clamp(sensitivity, 0.0, 1.0) * conf
    return _clamp(1.0 - brake, 0.0, 1.0)
