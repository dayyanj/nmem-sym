"""Relational budget — the companion lane's anti-clinginess arithmetic (Companion C3).

See ``_design/design/companion-social-drive.md`` §2.6 / §4b / §4c. These are the mechanics that keep
a proactive companion *secure and lightly-present* rather than needy — enforced numerically, not just
prompt-asserted (§7). Three durable per-``Relationship`` signals, all clamped, all recovering:

* **Presence budget** (``contact_cost``) — §2.6/§4c. Rises with each outreach (× a modality weight:
  a spoken voice interjection costs more than text), recovers on a half-life with elapsed time AND on
  a warm reply. It enters the delivery worth as a penalty: ``worth = relational_value − effective_cost``.
  A run of unreciprocated outreach drives the cost up until worth goes negative and the companion
  *mechanically* backs off — "back off fast" is arithmetic, not a prompt.
* **Cadence** (§2.2/§4b.1). The minimum interval before the next proactive contact: a baseline from
  ``companion_baseline_cadence`` tightened per-person by the reciprocity credit (a warmly-reciprocating
  relationship earns a closer rhythm), bounded ``[_CADENCE_FLOOR, baseline]``. Rhythm, not frequency —
  *more is not better*.
* **Backoff** (§4c graceful backoff, opt-in ``drives_contract_social``). Cadence LENGTHENING for a
  chronic non-responder is time-derived, NOT learned from realised send gaps (which would ratchet
  monotonically). ``backoff_multiplier`` scales the cadence by the LIVE length of the current
  UNRECIPROCATED streak (``now − streak_start`` = the actual elapsed unaddressed time), capped so the
  companion stays gently reachable; any reply to a relate clears the streak → baseline rhythm. No
  runaway: the gate compares ``now − last_contact`` (grows at rate 1) against ``cadence × multiplier``
  (whose span grows at rate ≤ steepness < 1 and is hard-capped), so it always converges and fires.
  This keys off elapsed TIME, immune to being pinned by the per-thread relate dedup — but that dedup
  still gates same-thread re-outreach, so the backoff mainly paces a MULTI-thread person's aggregate
  proactive contact (a single ignored thread is already spaced by the dedup's ~30-day delivered TTL).
* **Reciprocity ledger** (``reciprocation_ewma``) — §4b.3. A CREDIT in [0,1] earned by warm replies
  and eroded by cold ones. It only ever HELPS (never penalises a cold-start relationship): a warmly
  reciprocating relationship discounts the effective cost and tightens the allowed cadence, so
  give-and-take earns more presence. The *one-sided* penalty comes from ``contact_cost`` climbing
  (and, under the C3b contract, the ``drive_backoff`` suspension) — not from this credit going low.

Everything here is a pure, side-effect-free function over floats/seconds: no config reads, no IO, no
clock. The bridge reads the live ``companion_*`` knobs + the per-relationship state, calls these to
decide/advance, and persists via ``relationships.upsert_relationship``. Kept out of the bridge so the
arithmetic is unit-testable in isolation, and out of ``relationships.py`` so persistence stays thin.
Inert unless companion outreach is on (the bridge gates every call site).
"""
from __future__ import annotations

# ── Tuning constants (internal; the studio-facing dials are the companion_* config knobs) ─────────
# contact_cost recovers on a half-life: at cost_recovery_rate = 1.0 it halves every _COST_HALFLIFE_BASE
# seconds, and proportionally slower as the rate drops (rate = 0 → never recovers).
_COST_HALFLIFE_BASE = 3600.0            # 1h half-life at recovery_rate = 1.0
# Ceiling on the accumulated cost so a burst of sends can't overflow the worth math (a few outreaches'
# worth of headroom above the [0,1] relational_value scale — enough to drive worth firmly negative).
_COST_MAX = 4.0
# reciprocation_ewma (a warm-reply credit in [0,1]) only ever helps: it discounts the effective cost
# and tightens the allowed cadence, by up to these fractions at full credit.
_RECIP_COST_DISCOUNT = 0.5              # a maximally-trusted relationship pays ≥ 50% of the raw cost
_RECIP_CADENCE_TIGHTEN = 0.5           # ...and may be contacted at ≥ 50% of the baseline interval
_RECIP_ALPHA = 0.34                    # EWMA weight per reply outcome (≈ a 3-reply memory)
# baseline_cadence (0..1, higher = reaches out more often) maps to a minimum inter-contact interval.
_CADENCE_MIN_INTERVAL = 3600.0         # highest cadence → floor ~1h between proactive contacts
_CADENCE_MAX_INTERVAL = 7.0 * 86400.0  # lowest cadence → ~weekly
_CADENCE_FLOOR = _CADENCE_MIN_INTERVAL * 0.25   # even a warm rel keeps ~15m between proactive contacts
_INITIATIVE_FLOOR_SCALE = 0.5          # how strongly initiative_balance raises the worth bar
_BACKOFF_MAX_MULTIPLIER = 8.0          # a chronic non-responder's rhythm stretches to ≤ 8× the
                                       # (reciprocity-adjusted) cadence — gently reachable, never gives up


def clamp01(x: float | None) -> float:
    """Coerce to a float in [0, 1]; None / non-numeric → 0.0 (fail toward the neutral, safe value)."""
    try:
        v = float(x)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0
    if v < 0.0:
        return 0.0
    return 1.0 if v > 1.0 else v


def baseline_interval(baseline_cadence: float | None) -> float:
    """Map the ``companion_baseline_cadence`` knob (0..1, higher = more often) to a minimum
    inter-contact interval in seconds. Higher cadence → shorter interval (linear between weekly and
    hourly)."""
    b = clamp01(baseline_cadence)
    return _CADENCE_MAX_INTERVAL + (_CADENCE_MIN_INTERVAL - _CADENCE_MAX_INTERVAL) * b


def effective_interval(baseline_cadence: float | None, reciprocation_ewma: float | None) -> float:
    """The minimum interval that must elapse before the next proactive contact: the knob-derived
    baseline, tightened per-person by the reciprocity credit (a warmly-reciprocating relationship
    earns a shorter rhythm), floored so even a fully-trusted relationship is never contacted more
    often than ``_CADENCE_FLOOR``, and never longer than the baseline (cadence LENGTHENING on
    non-response is the C3b backoff's job, not a monotonic learned ratchet — see the module docstring).
    """
    base = baseline_interval(baseline_cadence)
    tightened = base * (1.0 - clamp01(reciprocation_ewma) * _RECIP_CADENCE_TIGHTEN)
    return max(_CADENCE_FLOOR, tightened)


def backoff_multiplier(unreciprocated_span_seconds: float | None, baseline_interval_seconds: float,
                       steepness: float | None) -> float:
    """Lengthen the cadence for a person in a prolonged UNRECIPROCATED streak (§4c graceful backoff),
    as a multiple of the baseline rhythm: 1.0 while the streak is short, growing linearly with the
    streak length measured in baseline-cadence units, scaled by ``steepness`` (companion_backoff_steepness),
    and capped at ``_BACKOFF_MAX_MULTIPLIER`` so the companion stays gently reachable and never gives up.

    ``unreciprocated_span_seconds`` is the LIVE elapsed silence (``now − streak_start``); the caller
    caps nothing here — the multiplier itself is capped at ``_BACKOFF_MAX_MULTIPLIER`` and the gate's
    convergence (see the module docstring) prevents runaway. Time-derived, not send-counted (so the
    per-thread relate dedup can't pin it). A reply clears the streak → span 0 → multiplier 1.0. Note the
    result is a multiple of the caller's cadence (which may be reciprocity-tightened), so the realized
    ceiling is 8× the *effective* cadence, not necessarily 8× the untightened baseline.
    """
    base = float(baseline_interval_seconds or 0.0)
    if base <= 0.0 or unreciprocated_span_seconds is None or unreciprocated_span_seconds <= 0.0:
        return 1.0
    periods = float(unreciprocated_span_seconds) / base
    return min(_BACKOFF_MAX_MULTIPLIER, 1.0 + clamp01(steepness) * periods)


def decay_cost(stored_cost: float, elapsed_seconds: float, recovery_rate: float | None) -> float:
    """Recover the stored presence cost by elapsed time on a half-life (rate = 0 → never recovers)."""
    stored = max(0.0, float(stored_cost or 0.0))
    r = clamp01(recovery_rate)
    if r <= 0.0 or stored <= 0.0 or elapsed_seconds <= 0.0:
        return stored
    halflife = _COST_HALFLIFE_BASE / r
    return stored * (0.5 ** (elapsed_seconds / halflife))


def effective_cost(stored_cost: float, elapsed_seconds: float, recovery_rate: float | None,
                   reciprocation_ewma: float | None) -> float:
    """The presence cost that enters the worth calc: the time-decayed stored cost, discounted by the
    reciprocity credit (a warm relationship is cheaper to reach into)."""
    base = decay_cost(stored_cost, elapsed_seconds, recovery_rate)
    return base * (1.0 - clamp01(reciprocation_ewma) * _RECIP_COST_DISCOUNT)


def rise_cost(stored_cost: float, per_outreach_cost: float | None, modality_weight: float | None) -> float:
    """Raise the presence cost for one outreach: add ``companion_contact_cost`` × the modality weight
    (voice > text), capped at ``_COST_MAX``. Pass the ALREADY-decayed stored cost so recovery and rise
    compose correctly."""
    try:
        w = float(modality_weight)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        w = 1.0
    w = max(1.0, w)                                   # text is the floor; a modality never discounts
    return min(_COST_MAX, max(0.0, float(stored_cost or 0.0)) + clamp01(per_outreach_cost) * w)


def recover_cost_on_reciprocation(stored_cost: float, recovery_rate: float | None) -> float:
    """A warm reply is an immediate presence-budget refund: drop the (already time-decayed) cost by
    ``cost_recovery_rate`` — a fully-recovering companion zeroes the cost, a reluctant one barely
    refunds. Distinct from time decay, which also applies; the two compose."""
    return max(0.0, float(stored_cost or 0.0)) * (1.0 - clamp01(recovery_rate))


def step_reciprocation(ewma: float | None, observation: float, alpha: float = _RECIP_ALPHA) -> float:
    """EWMA step for the reciprocity credit: a warm reply (observation 1.0) earns credit, a cold one
    (0.0) erodes it. Clamped to [0, 1]."""
    a = clamp01(alpha)
    return clamp01((1.0 - a) * clamp01(ewma) + a * clamp01(observation))


_INTIMACY_STEP = 0.1                    # max closeness gained per mutual (warm) exchange, before pacing


def deepen_intimacy(current_intimacy: float | None, intimacy_pacing: float | None) -> float:
    """Grow closeness on a MUTUAL (warm-reciprocated) exchange — slowly and reciprocally (§2.8): a
    small step (``_INTIMACY_STEP`` × ``companion_intimacy_pacing``) toward 1.0. Only warm reciprocation
    calls this (the caller gates it), so closeness deepens with give-and-take, never from one-sided
    outreach; and the composer gates disclosure on the CURRENT closeness, so there is no instant
    over-intimacy — a reserved-pacing relationship takes many warm exchanges to open up."""
    return clamp01(clamp01(current_intimacy) + _INTIMACY_STEP * clamp01(intimacy_pacing))


def cool_intimacy(current_intimacy: float | None, intimacy_pacing: float | None) -> float:
    """Erode closeness on a COLD (answered-but-unwarm) exchange — the mutual disclosure broke down, and
    §2.8 closeness is RECIPROCAL (both directions), not a one-way ratchet. Symmetric to deepen_intimacy:
    one paced step DOWN, floored at 0.0. (Pure silence — no reply at all — is handled by the C3b backoff
    suppressing contact, not here, since there's no observed signal to erode on.)"""
    return clamp01(clamp01(current_intimacy) - _INTIMACY_STEP * clamp01(intimacy_pacing))


def initiative_floor(initiative_balance: float | None) -> float:
    """The worth bar an outreach must clear to be worth initiating. A LOW ``initiative_balance``
    (human-led, the default) raises the bar (the agent initiates only high-value contact); a high one
    lowers it (the agent reaches out more freely)."""
    return (1.0 - clamp01(initiative_balance)) * _INITIATIVE_FLOOR_SCALE


def outreach_worth(relational_value: float | None, eff_cost: float) -> float:
    """Delivery worth (§6): the relational value of this contact net of its presence cost."""
    return clamp01(relational_value) - max(0.0, eff_cost)


def may_initiate(relational_value: float | None, eff_cost: float,
                 initiative_balance: float | None) -> bool:
    """Whether a proactive outreach clears the presence-budget + initiative-balance bar."""
    return outreach_worth(relational_value, eff_cost) >= initiative_floor(initiative_balance)
