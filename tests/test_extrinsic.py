"""
Extrinsic motivation — obligation ledger (0.9.0 Phase 1).

Deadline-driven pressure curve, missed→grace→breach lifecycle, reliability,
and temperament modulation. Pure/in-memory — deterministic with fixed `now`.

See .dev-notes/0.9.0-obligation-extrinsic-motivation.md.
"""
from datetime import datetime, timedelta, timezone

import pytest

from nmem_sym.extrinsic import ObligationLedger, Requestor


NOW = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


def _ledger(**kw):
    kw.setdefault("tau_hours", 48)
    kw.setdefault("grace_hours", 24)
    kw.setdefault("conscientiousness", 0.0)   # no reliability modulation by default
    kw.setdefault("failure_drive", 0.0)
    return ObligationLedger(**kw)


# ── Requestor reliability ───────────────────────────────────────

def test_reliability_optimistic_prior_then_degrades():
    r = Requestor(id=1, name="x")
    assert r.reliability == pytest.approx(1.0)        # no failures ⇒ reliable
    r.obligations_missed = 1
    assert r.reliability == pytest.approx(2 / 3)
    r.obligations_missed = 3
    assert r.reliability == pytest.approx(0.4)
    r.obligations_fulfilled = 8
    assert r.reliability > 0.7                         # track record recovers


# ── Pressure curve ──────────────────────────────────────────────

def test_pressure_rises_exponentially_toward_deadline():
    L = _ledger()
    req = L.register_requestor("founder", authority=1.0)
    o = L.impose(req.id, "ship", deadline=NOW + timedelta(days=10), now=NOW)

    far = L.pressure(o, NOW)
    two_days = L.pressure(o, NOW + timedelta(days=8))
    two_hours = L.pressure(o, NOW + timedelta(days=10, hours=-2))
    at = L.pressure(o, NOW + timedelta(days=10))

    assert far < 0.05                                  # flat when far off
    assert far < two_days < two_hours < at             # monotonic, accelerating
    assert at == pytest.approx(1.0, abs=1e-6)          # authority 1 × urgency 1 × mod 1


def test_authority_weight_scales_pressure():
    L = _ledger()
    hi = L.register_requestor("founder", authority=1.0)
    lo = L.register_requestor("random", authority=0.2)
    a = L.impose(hi.id, "a", deadline=NOW + timedelta(hours=1), now=NOW)
    b = L.impose(lo.id, "b", deadline=NOW + timedelta(hours=1), now=NOW)
    assert L.pressure(a, NOW) > L.pressure(b, NOW)


def test_importance_folds_into_authority_weight():
    L = _ledger()
    req = L.register_requestor("r", authority=0.5)
    o = L.impose(req.id, "x", deadline=NOW + timedelta(hours=1), importance=2.0, now=NOW)
    assert o.authority_weight == pytest.approx(1.0)     # 0.5 × 2.0


def test_closed_obligations_have_no_pressure():
    L = _ledger()
    req = L.register_requestor("r", authority=1.0)
    o = L.impose(req.id, "x", deadline=NOW + timedelta(hours=1), now=NOW)
    L.fulfill(o.id, now=NOW)
    assert L.pressure(o, NOW) == 0.0


# ── Reliability modulation (temperament) ────────────────────────

def test_overcompensation_raises_pressure_for_unreliable_requestor():
    L = _ledger(conscientiousness=1.0, failure_drive=1.0)   # anxious-pleaser end
    req = L.register_requestor("r", authority=1.0)
    o = L.impose(req.id, "x", deadline=NOW + timedelta(hours=1), now=NOW)
    base = L.pressure(o, NOW)
    req.obligations_missed = 3                              # reliability drops
    assert L.pressure(o, NOW) > base                        # try harder


def test_withdrawal_lowers_pressure_for_unreliable_requestor():
    L = _ledger(conscientiousness=1.0, failure_drive=-1.0)  # burnout end
    req = L.register_requestor("r", authority=1.0)
    o = L.impose(req.id, "x", deadline=NOW + timedelta(hours=1), now=NOW)
    base = L.pressure(o, NOW)
    req.obligations_missed = 3
    assert L.pressure(o, NOW) < base                        # learned helplessness


def test_detached_ignores_reliability():
    L = _ledger(conscientiousness=0.0, failure_drive=1.0)   # doesn't care
    req = L.register_requestor("r", authority=1.0)
    o = L.impose(req.id, "x", deadline=NOW + timedelta(hours=1), now=NOW)
    base = L.pressure(o, NOW)
    req.obligations_missed = 5
    assert L.pressure(o, NOW) == pytest.approx(base)         # unaffected


# ── Missed → grace → breach lifecycle ───────────────────────────

def test_missed_then_breached_lifecycle():
    L = _ledger(grace_hours=24)
    req = L.register_requestor("founder", authority=1.0)
    o = L.impose(req.id, "x", deadline=NOW + timedelta(hours=1), now=NOW)

    # before deadline: no transition
    assert L.tick(NOW) == []
    assert o.status == "active"

    # past deadline: missed + grace window set, pressure spikes to max-urgency
    ev = L.tick(NOW + timedelta(hours=1, seconds=1))
    assert [e.kind for e in ev] == ["missed"]
    assert o.status == "missed" and o.grace_until is not None
    assert L.pressure(o, NOW + timedelta(hours=1, seconds=1)) == pytest.approx(1.0, abs=1e-6)

    # within grace: still missed, no breach
    assert L.tick(NOW + timedelta(hours=10)) == []
    assert o.status == "missed"

    # past grace: breached, pressure released, reliability hit
    ev = L.tick(NOW + timedelta(hours=26))
    assert [e.kind for e in ev] == ["breached"]
    assert o.status == "breached"
    assert L.pressure(o, NOW + timedelta(hours=26)) == 0.0
    assert req.obligations_missed == 1


def test_fulfill_late_credits_and_flags():
    L = _ledger()
    req = L.register_requestor("r", authority=1.0)
    o = L.impose(req.id, "x", deadline=NOW + timedelta(hours=1), now=NOW)
    L.tick(NOW + timedelta(hours=2))                         # → missed
    ev = L.fulfill(o.id, now=NOW + timedelta(hours=3))
    assert ev is not None and ev.kind == "fulfilled" and ev.meta["late"] is True
    assert o.status == "fulfilled" and req.obligations_fulfilled == 1


def test_renegotiate_resets_onto_fresh_curve():
    L = _ledger()
    req = L.register_requestor("r", authority=1.0)
    o = L.impose(req.id, "x", deadline=NOW + timedelta(hours=1), now=NOW)
    L.tick(NOW + timedelta(hours=2))                         # → missed
    assert o.status == "missed"
    L.renegotiate(o.id, new_deadline=NOW + timedelta(days=5))
    assert o.status == "renegotiated" and o.grace_until is None
    # far from the new deadline ⇒ pressure drops back down
    assert L.pressure(o, NOW + timedelta(hours=2)) < 0.2


def test_abandon_has_no_reliability_cost():
    L = _ledger()
    req = L.register_requestor("r", authority=1.0)
    o = L.impose(req.id, "x", deadline=NOW + timedelta(hours=1), now=NOW)
    L.abandon(o.id)
    assert o.status == "abandoned"
    assert req.obligations_missed == 0
    assert L.pressure(o, NOW) == 0.0


# ── top() arbiter helper ────────────────────────────────────────

def test_register_requestor_dedups_by_name():
    """Repeated commitments from the same requestor share one requestor (and thus one
    reliability track record). Re-registration UPDATES the standing authority to the latest
    value (Phase 6-B: deference re-grounds over time) rather than freezing the first."""
    L = _ledger()
    a = L.register_requestor("founder", authority=1.0)
    b = L.register_requestor("founder", authority=0.5)   # same name, new standing
    assert a.id == b.id
    assert b.authority == 0.5                             # latest standing wins (a is b)


def test_register_requestor_dedup_is_deterministic_with_legacy_duplicates():
    """Codex P2: if persisted data already has duplicate names, dedup must pick
    deterministically (lowest id), not rely on dict/load order."""
    from nmem_sym.extrinsic import Requestor
    L = _ledger()
    L._requestors[5] = Requestor(id=5, name="founder", authority=0.5)
    L._requestors[2] = Requestor(id=2, name="founder", authority=0.9)
    assert L.register_requestor("founder").id == 2


def test_impose_rejects_unknown_requestor():
    """Codex P2: only registered requestors can impose (safety §11)."""
    L = _ledger()
    with pytest.raises(ValueError):
        L.impose(999, "x", deadline=NOW + timedelta(hours=1), now=NOW)


def test_breach_is_prompt_when_first_ticked_long_after_grace():
    """Codex P2: grace is anchored to the deadline, so an obligation first
    noticed long after deadline+grace (e.g. after downtime) breaches at once."""
    L = _ledger(grace_hours=24)
    req = L.register_requestor("r", authority=1.0)
    o = L.impose(req.id, "x", deadline=NOW + timedelta(hours=1), now=NOW)

    ev = L.tick(NOW + timedelta(hours=100))          # first tick, 100h later
    assert [e.kind for e in ev] == ["missed", "breached"]   # both, same tick
    assert o.status == "breached"
    assert o.grace_until == o.deadline + timedelta(hours=24)  # anchored, not now-based
    assert req.obligations_missed == 1


def test_top_returns_highest_pressure_live_obligation():
    L = _ledger()
    req = L.register_requestor("r", authority=1.0)
    near = L.impose(req.id, "near", deadline=NOW + timedelta(hours=1), now=NOW)
    L.impose(req.id, "far", deadline=NOW + timedelta(days=20), now=NOW)
    top = L.top(NOW)
    assert top is not None and top[0].id == near.id
    assert L.live_count() == 2


# ── Standing (authority) re-registration — Phase 6-B deference propagation ───

def test_reregister_updates_authority_preserving_track_record():
    # Authority is the requestor's STANDING and can change as learned deference re-grounds:
    # re-registering by name UPDATES it in place (so a later impose snapshots the new value),
    # while the reliability track record is preserved and no duplicate requestor is created.
    L = _ledger()
    r0 = L.register_requestor("operator", authority=0.5)          # first contact, ungrounded
    r0.obligations_fulfilled, r0.obligations_missed = 3, 1      # accrued track record
    early = L.impose(r0.id, "a", deadline=NOW + timedelta(hours=1), now=NOW)
    assert early.authority_weight == pytest.approx(0.5)

    r1 = L.register_requestor("operator", authority=0.875)        # deference later grounds
    assert r1.id == r0.id                                       # same requestor (dedup)
    assert r1.authority == pytest.approx(0.875)                 # standing updated in place
    assert (r1.obligations_fulfilled, r1.obligations_missed) == (3, 1)   # track record kept
    assert len([r for r in L._requestors.values() if r.name == "operator"]) == 1  # no dup

    late = L.impose(r1.id, "b", deadline=NOW + timedelta(hours=1), now=NOW)
    assert late.authority_weight == pytest.approx(0.875)        # new obligation binds harder
    assert early.authority_weight == pytest.approx(0.5)         # the earlier snapshot is frozen


def test_reregister_clamps_authority():
    L = _ledger()
    L.register_requestor("x", authority=0.5)
    assert L.register_requestor("x", authority=9.0).authority == 1.0
    assert L.register_requestor("x", authority=-9.0).authority == 0.0
