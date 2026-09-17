"""A6 — the deliberative relief-action engine.

Covers the three pieces that replace coherence→dreamstate:
  1. the structural relief-action SELECTOR (relief.select_relief_action) — pure routing;
  2. TWO-STAGE relief in the drive loop — a small start payment when the action begins, the
     remainder on verified success, RESTORE on failure (outcome 0.0);
  3. the in-flight GUARD — a concern with an action running is skipped by top() until it
     completes or the guard times out.

The churn-defining invariant: 'dreamstate' is not in the relief vocabulary and the selector
never returns it.
"""
import pytest

from nmem_sym import config as sym_config
from nmem_sym.concerns import Concern, ConcernStore, concern_key
from nmem_sym.drives import DriveAccumulator
from nmem_sym import relief
from nmem_sym.relief import (
    select_relief_action, RELIEF_ACTIONS,
    RECONCILE, SEEK_EXPLORE, VERIFY, EXTRACT, GROUND_SENSORY, RECALL, DEFER, COMMUNICATE,
)


# ── 1. Selector — pure structural routing ────────────────────────────────

def _concern(drive, kind, ref=None):
    return Concern(drive=drive, target_kind=kind, target_ref=ref or {"id": 1})


def test_dreamstate_is_not_a_relief_action():
    """The whole point: sleep is never a relief action."""
    assert "dreamstate" not in RELIEF_ACTIONS
    # every drive default, on every concern kind, must avoid dreamstate
    for d in relief.DRIVE_DEFAULT_RELIEF.values():
        assert d != "dreamstate"


@pytest.mark.parametrize("kind,expected", [
    ("hypothesis", RECONCILE),
    ("edge_pair", RECONCILE),
    ("prediction", VERIFY),
    ("capability", EXTRACT),
    ("region", SEEK_EXPLORE),
    ("link", GROUND_SENSORY),
    ("sensory_cluster", GROUND_SENSORY),
    ("recall_query", RECALL),
    ("curiosity_signal", SEEK_EXPLORE),
])
def test_concern_kind_routes_to_real_action(kind, expected):
    d = select_relief_action("coherence", _concern("coherence", kind))
    assert d.action == expected
    assert d.action in RELIEF_ACTIONS


def test_coherence_diffuse_reconciles_not_sleeps():
    d = select_relief_action("coherence", None)
    assert d.action == RECONCILE           # was 'dreamstate'
    assert d.ambiguous                      # diffuse coherence is a candidate for LLM refinement


def test_unknown_concern_kind_falls_back_to_drive_default_and_flags_ambiguous():
    d = select_relief_action("novelty", _concern("novelty", "some_new_kind"))
    assert d.action == SEEK_EXPLORE         # novelty's default
    assert d.ambiguous


def test_unknown_drive_defers():
    d = select_relief_action("no_such_drive", None)
    assert d.action == DEFER
    assert d.ambiguous


# ── Slice 3a (ASK-human): needs_outward routes to communicate ────────────

def test_curiosity_signal_without_needs_outward_explores_internally():
    """Byte-identical default: an ordinary curiosity concern seeks info internally."""
    c = _concern("uncertainty", "curiosity_signal", {"curiosity_signal_id": 7})
    assert c.needs_outward is False
    assert select_relief_action("uncertainty", c).action == SEEK_EXPLORE


def test_needs_outward_curiosity_asks_a_person():
    """A gap the agent can't resolve alone (needs_outward) → communicate (ask), not explore."""
    c = _concern("uncertainty", "curiosity_signal", {"curiosity_signal_id": 7})
    c.needs_outward = True
    d = select_relief_action("uncertainty", c)
    assert d.action == COMMUNICATE
    assert "resolve" in d.rationale.lower()


def test_needs_outward_overrides_the_kind_route():
    """The outward override wins over the concern-kind table (which would say explore)."""
    c = _concern("uncertainty", "curiosity_signal")
    c.needs_outward = True
    assert select_relief_action("uncertainty", c).action == COMMUNICATE


# ── 2. Two-stage relief in the drive loop ────────────────────────────────

def _engine_acc(monkeypatch):
    """A DriveAccumulator with concerns + honest discharge + the relief engine on."""
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    monkeypatch.setattr(sym_config.settings, "drives_relief_engine", True)
    monkeypatch.setattr(sym_config.settings, "drives_start_fraction", 0.2)
    return DriveAccumulator()


def _seed_coherence_concern(acc, pressure=1.0):
    # native coherence/hypothesis concern (resolve_on_action=False), over the 0.8 threshold
    acc.concerns.reinforce("coherence", "hypothesis", {"hypothesis_id": 1},
                           pressure, "disputed h1", 3.0)
    return concern_key("coherence", "hypothesis", {"hypothesis_id": 1})


@pytest.mark.asyncio
async def test_start_payment_on_success_totals_full_satisfaction(monkeypatch):
    """Stage 1 (0.2×0.5=0.1) + stage 2 remainder == satisfaction (0.5) on a full outcome.
    1.0 → 0.5. And the in-flight guard is released."""
    acc = _engine_acc(monkeypatch)
    key = _seed_coherence_concern(acc, 1.0)

    async def reconciled_fully(_intent):
        return 1.0                          # the reconcile action succeeded

    acc.on_intent(reconciled_fully)
    await acc.tick(dt=0.0)

    c = acc.concerns.get(key)
    assert c is not None
    assert c.pressure == pytest.approx(0.5)     # 1.0 − satisfaction(0.5)
    assert c.acting is False                     # guard released on completion


@pytest.mark.asyncio
async def test_failure_restores_the_start_payment(monkeypatch):
    """On a 0.0 outcome the start payment is restored — the concern re-pressurizes to where it
    was, so it re-fires. Nothing was achieved, nothing is discharged."""
    acc = _engine_acc(monkeypatch)
    key = _seed_coherence_concern(acc, 1.0)

    async def achieved_nothing(_intent):
        return 0.0

    acc.on_intent(achieved_nothing)
    await acc.tick(dt=0.0)

    c = acc.concerns.get(key)
    assert c is not None
    assert c.pressure == pytest.approx(1.0)     # start payment restored → back to original
    assert c.acting is False


@pytest.mark.asyncio
async def test_partial_outcome_discharges_proportionally(monkeypatch):
    """A 0.5 outcome discharges satisfaction×0.5 total (start 0.1 + remainder 0.15). 1.0 → 0.75."""
    acc = _engine_acc(monkeypatch)
    key = _seed_coherence_concern(acc, 1.0)

    async def half(_intent):
        return 0.5

    acc.on_intent(half)
    await acc.tick(dt=0.0)

    c = acc.concerns.get(key)
    assert c is not None
    assert c.pressure == pytest.approx(0.75)    # 1.0 − 0.5×0.5


@pytest.mark.asyncio
async def test_start_payment_never_evicts_low_pressure_concern(monkeypatch):
    """A drive fires on AGGREGATE pressure, so its top concern can carry less than the nominal
    start payment. The payment must be capped to headroom so the concern is never evicted — else
    a 0.0 outcome could not refund it and the unmet need would be permanently lost (codex P2)."""
    acc = _engine_acc(monkeypatch)
    acc.drives["coherence"].pressure = 0.8          # diffuse pushes the drive over threshold
    key = _seed_coherence_concern(acc, 0.1)          # but the concern itself is tiny (floor 0.05)

    async def achieved_nothing(_intent):
        return 0.0

    acc.on_intent(achieved_nothing)
    await acc.tick(dt=0.0)

    c = acc.concerns.get(key)
    assert c is not None                              # NOT evicted — the need survives
    assert c.pressure == pytest.approx(0.1)           # start payment fully refunded on failure
    assert c.acting is False


@pytest.mark.asyncio
async def test_all_handlers_abstain_refunds_and_clears_guard(monkeypatch):
    """When every handler abstains (outcome 0.0 but handler_acted False), the start payment must
    still be refunded and the guard released — the settlement runs unconditionally (codex P2)."""
    acc = _engine_acc(monkeypatch)
    key = _seed_coherence_concern(acc, 1.0)

    async def abstains(_intent):
        return None                                   # not this handler's action

    acc.on_intent(abstains)
    await acc.tick(dt=0.0)

    c = acc.concerns.get(key)
    assert c is not None
    assert c.pressure == pytest.approx(1.0)           # refunded despite no handler acting
    assert c.acting is False                          # guard released (not stuck until timeout)


@pytest.mark.asyncio
async def test_small_positive_outcome_refunds_excess_start_payment(monkeypatch):
    """0 < outcome < start_fraction: net relief must equal what was EARNED (satisfaction×outcome),
    not the larger start payment — refund the difference (codex P2)."""
    acc = _engine_acc(monkeypatch)
    key = _seed_coherence_concern(acc, 1.0)

    async def barely(_intent):
        return 0.1                                    # earned 0.5×0.1 = 0.05 < start payment 0.1

    acc.on_intent(barely)
    await acc.tick(dt=0.0)

    c = acc.concerns.get(key)
    assert c.pressure == pytest.approx(0.95)          # 1.0 − earned(0.05), not 1.0 − start(0.1)


@pytest.mark.asyncio
async def test_engine_off_is_single_stage_legacy(monkeypatch):
    """Flag off: no start payment, legacy single-stage relief (1.0 → 0.5 on full) — byte-identical
    to the pre-A6 contract."""
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    monkeypatch.setattr(sym_config.settings, "drives_relief_engine", False)   # OFF
    acc = DriveAccumulator()
    key = _seed_coherence_concern(acc, 1.0)

    async def reconciled_fully(_intent):
        return 1.0

    acc.on_intent(reconciled_fully)
    await acc.tick(dt=0.0)

    c = acc.concerns.get(key)
    assert c.pressure == pytest.approx(0.5)
    assert c.acting is False                      # never marked (engine off)


# ── 2b. Outward (host-actuated) actions — guarded, no payment, host completes ────

@pytest.mark.asyncio
async def test_outward_action_is_guarded_but_takes_no_start_payment(monkeypatch):
    """A host-actuated OUTWARD action (drives_outward_actions) marks the concern in-flight (so it
    isn't re-dispatched) but takes NO start payment, and the guard PERSISTS across the tick — the
    host completes the work later via discharge(). This is what prevents duplicate outstanding
    outward work (codex P2)."""
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    monkeypatch.setattr(sym_config.settings, "drives_relief_engine", True)
    monkeypatch.setattr(sym_config.settings, "drives_outward_actions", ["explore"])
    acc = DriveAccumulator()
    acc.concerns.reinforce("novelty", "region", {"region": "x"}, 1.0, "gap", 3.0)  # → 'explore'
    key = concern_key("novelty", "region", {"region": "x"})

    async def outward_stub(_intent):
        return 0.0                                   # internal stub; host does the real work later

    acc.on_intent(outward_stub)
    await acc.tick(dt=0.0)

    c = acc.concerns.get(key)
    assert c is not None
    assert c.pressure == pytest.approx(1.0)          # no start payment taken for an outward action
    assert c.acting is True                           # guard PERSISTS (host completes it async)


@pytest.mark.asyncio
async def test_outward_internal_credit_keeps_guard(monkeypatch):
    """An outward action reporting only PARTIAL internal side-effect credit (<1.0) keeps its guard
    — the host's real work is still outstanding, so the concern must not be re-dispatched (codex)."""
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    monkeypatch.setattr(sym_config.settings, "drives_relief_engine", True)
    monkeypatch.setattr(sym_config.settings, "drives_outward_actions", ["explore"])
    acc = DriveAccumulator()
    acc.concerns.reinforce("novelty", "region", {"region": "x"}, 1.0, "gap", 3.0)
    key = concern_key("novelty", "region", {"region": "x"})

    async def internal_credit(_intent):
        return 0.2                                    # side-effect credit; host work still pending

    acc.on_intent(internal_credit)
    await acc.tick(dt=0.0)
    assert acc.concerns.get(key).acting is True       # guard PERSISTS (host work outstanding)


@pytest.mark.asyncio
async def test_outward_partial_credit_does_not_evict_small_concern(monkeypatch):
    """An outward action's partial internal credit must not drain a small concern below the floor
    and drop its in-flight guard while the host's real work is still pending (codex)."""
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    monkeypatch.setattr(sym_config.settings, "drives_relief_engine", True)
    monkeypatch.setattr(sym_config.settings, "drives_outward_actions", ["explore"])
    acc = DriveAccumulator()
    acc.drives["novelty"].pressure = 0.7                       # diffuse pushes over threshold
    acc.concerns.reinforce("novelty", "region", {"region": "x"}, 0.1, "gap", 3.0)  # tiny concern
    key = concern_key("novelty", "region", {"region": "x"})

    async def partial(_intent):
        return 0.5                                             # relief (0.4×0.5=0.2) exceeds 0.1

    acc.on_intent(partial)
    await acc.tick(dt=0.0)

    c = acc.concerns.get(key)
    assert c is not None                                       # NOT evicted despite over-relief
    assert c.acting is True                                    # guard preserved (host work pending)


@pytest.mark.asyncio
async def test_outward_full_completion_releases_guard(monkeypatch):
    """If a host handler does the whole outward job in its callback and reports a FULL outcome
    (1.0), the guard is released — that is genuine completion, not partial internal credit."""
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    monkeypatch.setattr(sym_config.settings, "drives_relief_engine", True)
    monkeypatch.setattr(sym_config.settings, "drives_outward_actions", ["explore"])
    acc = DriveAccumulator()
    acc.concerns.reinforce("novelty", "region", {"region": "x"}, 1.0, "gap", 3.0)
    key = concern_key("novelty", "region", {"region": "x"})

    async def full_completion(_intent):
        return 1.0

    acc.on_intent(full_completion)
    await acc.tick(dt=0.0)
    c = acc.concerns.get(key)
    assert c is None or c.acting is False             # released (genuine completion)


@pytest.mark.asyncio
async def test_discharge_releases_the_named_in_flight_guard(monkeypatch):
    """The host reporting completion through discharge(concern_key=...) releases THAT concern's
    guard — and only that one, even when a higher-pressure concern has since arrived for the same
    drive (concern identity is preserved through the completion API, codex P2)."""
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
    monkeypatch.setattr(sym_config.settings, "drives_relief_engine", True)
    acc = DriveAccumulator()
    acc.concerns.reinforce("novelty", "region", {"region": "x"}, 1.0, "gapx", 3.0)   # dispatched
    key_x = concern_key("novelty", "region", {"region": "x"})
    acc.concerns.mark_acting(key_x)
    # a HIGHER-pressure concern arrives for novelty AFTER x was dispatched, and is itself in flight
    acc.concerns.reinforce("novelty", "region", {"region": "y"}, 2.0, "gapy", 3.0)
    key_y = concern_key("novelty", "region", {"region": "y"})
    acc.concerns.mark_acting(key_y)

    await acc.discharge("novelty", outcome_strength=1.0, concern_key=key_x)

    assert acc.concerns.get(key_x).acting is False    # the completed concern is unguarded
    assert acc.concerns.get(key_y).acting is True     # the other in-flight concern is untouched


@pytest.mark.asyncio
async def test_discharge_missing_named_concern_is_noop(monkeypatch):
    """A keyed completion for an ALREADY-RESOLVED concern (e.g. a grounding event removed it first)
    must be a no-op — it must NOT fall through to relieve unrelated diffuse pressure (codex)."""
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
    monkeypatch.setattr(sym_config.settings, "drives_relief_engine", True)
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    acc = DriveAccumulator()
    acc.drives["novelty"].pressure = 0.5

    ok = await acc.discharge("novelty", outcome_strength=1.0, concern_key="does-not-exist")

    assert ok is True
    assert acc.drives["novelty"].pressure == pytest.approx(0.5, abs=0.01)   # diffuse NOT relieved


def test_relief_engine_coerces_honest_discharge_on():
    """The engine's settlement is outcome-gated, so enabling it without honest discharge is a
    misconfiguration; the dependency is enforced by coercing honest discharge ON (codex)."""
    from nmem_sym.config import SymSettings
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = SymSettings(drives_relief_engine=True, drives_honest_discharge=False)
    assert s.drives_relief_engine is True
    assert s.drives_honest_discharge is True         # coerced on — engine settlement is outcome-gated


# ── 3. In-flight guard (ConcernStore.top) ────────────────────────────────

def test_guard_skips_acting_concern_then_re_eligible_after_timeout():
    s = ConcernStore(floor=0.05, max_per_drive=50, decay_rate=0.1)
    s.reinforce("coherence", "hypothesis", {"hypothesis_id": 1}, 1.0, "h1", 3.0)
    key = concern_key("coherence", "hypothesis", {"hypothesis_id": 1})

    # not guarded → selectable
    assert s.top("coherence", exclude_guarded_timeout=600.0).key == key

    s.mark_acting(key)
    # guarded → skipped (no other concern → None)
    assert s.top("coherence", exclude_guarded_timeout=600.0) is None
    # but a zero timeout means the guard is already stale → re-eligible (and cleared)
    assert s.top("coherence", exclude_guarded_timeout=0.0).key == key
    assert s.get(key).acting is False              # stale guard was released


def test_aggregate_excludes_guarded_concerns():
    s = ConcernStore(floor=0.05, max_per_drive=50, decay_rate=0.1)
    s.reinforce("novelty", "region", {"r": "x"}, 1.0, "", 3.0)
    key = concern_key("novelty", "region", {"r": "x"})
    assert s.aggregate("novelty", 3.0) == pytest.approx(1.0)
    s.mark_acting(key)
    assert s.aggregate("novelty", 3.0) == pytest.approx(1.0)                    # full sum unchanged
    assert s.aggregate("novelty", 3.0, exclude_guarded_timeout=600.0) == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_guarded_only_pressure_does_not_fire_spurious_diffuse(monkeypatch):
    """A drive whose over-threshold pressure is ENTIRELY from a guarded (in-flight) concern must
    not fire — else it dispatches a spurious diffuse action while the original work runs (codex)."""
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
    monkeypatch.setattr(sym_config.settings, "drives_relief_engine", True)
    acc = DriveAccumulator()
    acc.concerns.reinforce("novelty", "region", {"region": "x"}, 1.0, "gap", 3.0)
    key = concern_key("novelty", "region", {"region": "x"})
    acc.concerns.mark_acting(key)                # in-flight — its pressure isn't actionable

    fired = []

    async def handler(intent):
        fired.append(intent.action)
        return 1.0

    acc.on_intent(handler)
    intents = await acc.tick(dt=0.0)

    assert intents == []                          # nothing fired (only guarded pressure over thr)
    assert fired == []
    assert acc.concerns.get(key).acting is True   # left in flight, untouched


def test_decay_does_not_evict_in_flight_concern():
    """A concern left barely above the floor by a start payment must survive decay while its action
    is in flight — otherwise the failure refund would boost() a missing key and lose it (codex)."""
    s = ConcernStore(floor=0.05, max_per_drive=50, decay_rate=0.1)
    s.reinforce("coherence", "hypothesis", {"h": 1}, 0.0500001, "", 3.0)   # a hair above floor
    key = concern_key("coherence", "hypothesis", {"h": 1})
    s.mark_acting(key)
    s.decay_all(dt=1.0)                              # would drop it below floor
    assert s.get(key) is not None                    # protected while in flight
    s.clear_acting(key)
    s.decay_all(dt=1.0)
    assert s.get(key) is None                        # evictable again once settled


def test_guard_ignored_when_timeout_none_legacy():
    """exclude_guarded_timeout=None (engine off) → top() ignores the guard entirely."""
    s = ConcernStore(floor=0.05, max_per_drive=50, decay_rate=0.1)
    s.reinforce("coherence", "hypothesis", {"hypothesis_id": 1}, 1.0, "h1", 3.0)
    key = concern_key("coherence", "hypothesis", {"hypothesis_id": 1})
    s.mark_acting(key)
    assert s.top("coherence").key == key           # legacy top() — guard not consulted
