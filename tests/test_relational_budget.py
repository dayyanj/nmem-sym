"""Companion C3 — the relational-budget arithmetic (pure, no DB/graph/clock).

Unit tests for ``relational_budget`` — the presence budget (§2.6/§4c), learned cadence (§2.2/§4b.1),
and reciprocity ledger (§4b.3) math. The bridge wiring that reads these + persists the result is
covered in ``test_companion_c3``; here we pin the arithmetic itself.
"""
import pytest

from nmem_sym import relational_budget as rb


# ── clamp01 ────────────────────────────────────────────────────────────────────
def test_clamp01_bounds_and_none():
    assert rb.clamp01(0.5) == 0.5
    assert rb.clamp01(9.0) == 1.0
    assert rb.clamp01(-9.0) == 0.0
    assert rb.clamp01(None) == 0.0          # None / non-numeric → neutral-safe 0.0
    assert rb.clamp01("nope") == 0.0


# ── cadence interval mapping ─────────────────────────────────────────────────────
def test_baseline_interval_higher_cadence_is_shorter():
    slow = rb.baseline_interval(0.0)        # lowest cadence → longest interval
    fast = rb.baseline_interval(1.0)        # highest cadence → shortest
    assert slow > fast
    assert fast == pytest.approx(rb._CADENCE_MIN_INTERVAL)
    assert slow == pytest.approx(rb._CADENCE_MAX_INTERVAL)


def test_effective_interval_is_the_baseline_at_zero_credit():
    # with no reciprocity credit the effective interval is exactly the knob-derived baseline (a fresh
    # relationship is neither penalised nor rewarded) — never a monotonic learned ratchet
    assert rb.effective_interval(0.5, 0.0) == pytest.approx(rb.baseline_interval(0.5))


def test_effective_interval_reciprocity_tightens_but_floors():
    base = rb.effective_interval(0.5, 0.0)
    warm = rb.effective_interval(0.5, 1.0)          # full reciprocity credit → shorter rhythm
    assert warm < base
    # even at full credit + highest baseline cadence the interval never drops below the floor
    assert rb.effective_interval(1.0, 1.0) >= rb._CADENCE_FLOOR
    # ...and it never LENGTHENS past the baseline (backoff-lengthening is C3b's job, not this)
    assert rb.effective_interval(0.5, 0.0) <= rb.baseline_interval(0.5)


# ── presence budget: decay / rise / recover ──────────────────────────────────────
def test_decay_cost_halflife_and_no_recovery_when_rate_zero():
    halflife = rb._COST_HALFLIFE_BASE       # rate 1.0 → halves every _COST_HALFLIFE_BASE
    assert rb.decay_cost(1.0, halflife, 1.0) == pytest.approx(0.5, abs=1e-6)
    assert rb.decay_cost(1.0, 2 * halflife, 1.0) == pytest.approx(0.25, abs=1e-6)
    assert rb.decay_cost(1.0, 10_000.0, 0.0) == 1.0     # rate 0 → never recovers
    assert rb.decay_cost(1.0, 0.0, 1.0) == 1.0          # no elapsed time → unchanged


def test_effective_cost_discounted_by_reciprocity_credit():
    raw = rb.effective_cost(1.0, 0.0, 0.0, 0.0)         # no decay, no credit
    assert raw == pytest.approx(1.0)
    warm = rb.effective_cost(1.0, 0.0, 0.0, 1.0)        # full credit → cheaper
    assert warm == pytest.approx(1.0 * (1 - rb._RECIP_COST_DISCOUNT))
    assert warm < raw


def test_rise_cost_adds_modality_weighted_and_caps():
    base = rb.rise_cost(0.0, 0.4, 1.0)                  # text: +0.4
    assert base == pytest.approx(0.4)
    voice = rb.rise_cost(0.0, 0.4, 2.0)                 # voice: +0.8 (more intrusive)
    assert voice == pytest.approx(0.8)
    assert voice > base
    assert rb.rise_cost(0.0, 0.4, 0.2) == pytest.approx(0.4)   # weight floored at 1.0 (never discounts)
    assert rb.rise_cost(10.0, 1.0, 1.0) == rb._COST_MAX        # capped


def test_recover_cost_on_reciprocation_drops_by_rate():
    assert rb.recover_cost_on_reciprocation(1.0, 0.5) == pytest.approx(0.5)
    assert rb.recover_cost_on_reciprocation(1.0, 1.0) == pytest.approx(0.0)   # full recovery → zero
    assert rb.recover_cost_on_reciprocation(1.0, 0.0) == pytest.approx(1.0)   # reluctant → no refund


# ── reciprocity ledger ───────────────────────────────────────────────────────────
def test_step_reciprocation_warm_up_cold_down_clamped():
    warm = rb.step_reciprocation(0.5, 1.0)
    cold = rb.step_reciprocation(0.5, 0.0)
    assert warm > 0.5 and cold < 0.5
    # a run of warm replies converges toward 1.0 (credit accrues, never exceeds 1)
    x = 0.0
    for _ in range(50):
        x = rb.step_reciprocation(x, 1.0)
    assert 0.99 <= x <= 1.0


# ── graceful backoff (unreciprocated-streak cadence multiplier) ──────────────────
def test_backoff_multiplier_unity_when_no_streak():
    B = rb.baseline_interval(0.35)
    assert rb.backoff_multiplier(0.0, B, 0.6) == 1.0        # no streak → baseline rhythm
    assert rb.backoff_multiplier(None, B, 0.6) == 1.0
    assert rb.backoff_multiplier(5 * B, 0.0, 0.6) == 1.0    # no baseline → can't scale


def test_backoff_multiplier_grows_with_streak_and_caps():
    B = rb.baseline_interval(0.35)
    m1 = rb.backoff_multiplier(B, B, 0.6)                   # 1 period unreciprocated
    m3 = rb.backoff_multiplier(3 * B, B, 0.6)               # 3 periods → longer
    assert 1.0 < m1 < m3
    assert m1 == pytest.approx(1.0 + 0.6 * 1.0)             # 1 + steepness·periods
    # a very long streak saturates at the cap (gently reachable, never gives up)
    assert rb.backoff_multiplier(1000 * B, B, 0.6) == pytest.approx(rb._BACKOFF_MAX_MULTIPLIER)


def test_backoff_multiplier_scales_with_steepness():
    B = rb.baseline_interval(0.35)
    gentle = rb.backoff_multiplier(2 * B, B, 0.3)
    steep = rb.backoff_multiplier(2 * B, B, 0.9)
    assert steep > gentle                                   # steeper knob → faster backoff


# ── initiative-balance worth gate ────────────────────────────────────────────────
def test_initiative_floor_human_led_raises_the_bar():
    human_led = rb.initiative_floor(0.2)     # low balance → agent initiates only high-value contact
    agent_led = rb.initiative_floor(0.9)
    assert human_led > agent_led


def test_may_initiate_gates_on_worth_net_of_cost():
    # high value, no cost → initiate
    assert rb.may_initiate(0.9, 0.0, 0.3) is True
    # same value, high cost → worth collapses below the floor → hold
    assert rb.may_initiate(0.9, 0.9, 0.3) is False
    # worth is value minus cost
    assert rb.outreach_worth(0.9, 0.4) == pytest.approx(0.5)
