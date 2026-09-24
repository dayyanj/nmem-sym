"""
Per-problem pressure — Concerns (0.8.0).

Covers the ConcernStore in isolation and its integration with the
DriveAccumulator: event→concern routing, diffuse/total split, targeted
intents, targeted (and deferred) relief, and backward compatibility when
concerns are disabled.

See .dev-notes/0.8.0-per-problem-concerns.md.
"""
import pytest

from nmem_sym import config
from nmem_sym.concerns import ConcernStore, concern_key
from nmem_sym.drives import DriveAccumulator


def _store(floor=0.05, cap=50, decay=0.1):
    return ConcernStore(floor=floor, max_per_drive=cap, decay_rate=decay)


# ── ConcernStore unit ───────────────────────────────────────────

def test_reinforce_dedups_same_target():
    s = _store()
    c1 = s.reinforce("coherence", "hypothesis", {"hypothesis_id": 1}, 0.2, "h1", 3.0)
    c2 = s.reinforce("coherence", "hypothesis", {"hypothesis_id": 1}, 0.2, "h1", 3.0)
    assert s.count() == 1
    assert c1.key == c2.key == concern_key("coherence", "hypothesis", {"hypothesis_id": 1})
    assert c2.pressure == pytest.approx(0.4)
    assert c2.times_reinforced == 2


def test_distinct_targets_are_separate():
    s = _store()
    s.reinforce("coherence", "hypothesis", {"hypothesis_id": 1}, 0.2, "", 3.0)
    s.reinforce("coherence", "hypothesis", {"hypothesis_id": 2}, 0.2, "", 3.0)
    assert s.count() == 2


def test_aggregate_saturates_at_max():
    s = _store()
    s.reinforce("coherence", "node", {"n": "a"}, 2.0, "", 3.0)
    s.reinforce("coherence", "node", {"n": "b"}, 2.0, "", 3.0)
    assert s.aggregate("coherence", 3.0) == pytest.approx(3.0)  # 4.0 capped
    assert s.aggregate("novelty", 3.0) == 0.0


def test_top_returns_highest_pressure():
    s = _store()
    s.reinforce("novelty", "region", {"r": "x"}, 0.3, "", 3.0)
    s.reinforce("novelty", "region", {"r": "y"}, 0.7, "", 3.0)
    assert s.top("novelty").target_ref == {"r": "y"}
    assert s.top("coherence") is None


def test_relieve_resolves_below_floor():
    s = _store(floor=0.05)
    s.reinforce("coherence", "node", {"n": "a"}, 0.1, "", 3.0)
    key = concern_key("coherence", "node", {"n": "a"})
    assert s.relieve(key, 0.02) is not None      # 0.08 survives
    assert s.relieve(key, 0.05) is None           # 0.03 <= floor → resolved
    assert s.count() == 0


def test_decay_all_evicts_drained():
    s = _store(floor=0.05, decay=0.1)
    s.reinforce("coherence", "node", {"n": "a"}, 0.1, "", 3.0)
    s.decay_all(dt=1.0)                            # 0.1 - 0.1 = 0.0
    assert s.count() == 0


def test_suspended_concern_excluded_from_firing_but_preserved():
    """§10/R4: a concern with suspended_until in the future is excluded from top()/aggregate() and
    is NOT decay-evicted (codex: zeroing pressure evicts it), then becomes selectable again once
    suspension clears — WITHOUT a re-seed."""
    import time
    s = _store(floor=0.05, decay=0.1)
    c = s.reinforce("recall", "recall_query", {"q": "x"}, 0.72, "x", 3.0)
    c.suspended_until = time.time() + 9999
    assert s.top("recall") is None                 # excluded from selection
    assert s.aggregate("recall", 3.0) == 0.0       # excluded from firing aggregate
    for _ in range(30):                            # decay FAR past the floor (0.72 @ rate 0.1 → ~7s)
        s.decay_all(dt=1.0)
        s.scale_all(0.1)                           # and emotional suppression
    assert s.get(c.key) is not None                # preserved (not evicted)...
    assert c.pressure == 0.72                      # ...at FULL pressure — suspension skips decay
    c.suspended_until = 0.0                         # backoff expired
    assert s.top("recall") is c                     # eligible again at full pressure, no re-seed


def test_contract_concern_isolated_from_legacy_paths():
    """§10/R5: a contract concern (is_contract) is immune to legacy resolve / resolve_target /
    relieve-eviction / cap-eviction; ONLY resolve(authorized=True) — the contract's own settlement
    — removes it."""
    s = _store(floor=0.05, cap=1)
    c = s.reinforce("recall", "recall_query", {"q": "x"}, 0.72, "x", 3.0)
    c.is_contract = True
    # legacy resolve() and resolve_target() are refused (concern preserved)
    assert s.resolve(c.key) is None
    assert s.get(c.key) is not None
    assert s.resolve_target("recall", "recall_query", {"q": "x"}) is None
    assert s.get(c.key) is not None
    # relieve below the floor does NOT evict a contract concern
    s.relieve(c.key, 10.0)
    assert s.get(c.key) is not None
    # cap eviction (a 2nd, lower-pressure recall concern forces overflow at cap=1) skips the contract one
    s.reinforce("recall", "recall_query", {"q": "y"}, 0.10, "y", 3.0)
    assert s.get(c.key) is not None
    # the contract's authorized settlement DOES remove it
    assert s.resolve(c.key, authorized=True) is not None
    assert s.get(c.key) is None


def test_scale_all_preserves_contract_concern():
    """§10/R5 (T038): emotion-suppression scale_all must not silently evict a contract concern at
    the floor — only its contract's authorized settlement may remove it (mirrors relieve/_enforce_cap).
    An ordinary concern at the same pressure is still evicted."""
    s = _store(floor=0.05)
    c = s.reinforce("recall", "recall_query", {"q": "x"}, 0.72, "x", 3.0)
    c.is_contract = True
    n = s.reinforce("recall", "recall_query", {"q": "y"}, 0.72, "y", 3.0)   # ordinary
    s.scale_all(0.001)                            # both driven far below the floor
    assert s.get(c.key) is not None               # contract concern preserved (not evicted)
    assert s.get(c.key).pressure < 0.05           # ...but its pressure WAS dampened (row survives)
    assert s.get(n.key) is None                   # ordinary concern evicted at floor


def test_decay_all_preserves_contract_concern():
    """§10/R5 (T038): normal decay-to-floor must not evict a contract concern either — its contract
    governs removal. An ordinary concern at the same pressure IS decay-evicted."""
    s = _store(floor=0.05, decay=0.5)
    c = s.reinforce("recall", "recall_query", {"q": "x"}, 0.2, "x", 3.0)
    c.is_contract = True
    n = s.reinforce("recall", "recall_query", {"q": "y"}, 0.2, "y", 3.0)   # ordinary
    s.decay_all(dt=1.0)                            # 0.2 − 0.5 → below floor for both
    assert s.get(c.key) is not None               # contract concern not decay-evicted
    assert s.get(n.key) is None                   # ordinary concern decay-evicted


def test_mirror_marks_contract_before_cap():
    """§10/R5 (codex): mirror() sets is_contract BEFORE the contract-immune _enforce_cap, so a new
    contract concern added to an already-full contract bucket isn't evicted before it's flagged."""
    s = _store(cap=1)
    a = s.mirror("recall", "recall_query", {"q": "a"}, 0.9, "a", 3.0, is_contract=True)
    b = s.mirror("recall", "recall_query", {"q": "b"}, 0.5, "b", 3.0, is_contract=True)
    assert b.is_contract is True
    assert s.get(a.key) is not None and s.get(b.key) is not None   # neither cap-evicted


def test_cap_evicts_lowest_pressure():
    s = _store(cap=2)
    s.reinforce("coherence", "node", {"n": "low"}, 0.1, "", 3.0)
    s.reinforce("coherence", "node", {"n": "mid"}, 0.2, "", 3.0)
    s.reinforce("coherence", "node", {"n": "high"}, 0.3, "", 3.0)
    assert s.count() == 2
    assert s.top("coherence").target_ref == {"n": "high"}
    remaining = {c.target_ref["n"] for c in s._concerns.values()}
    assert remaining == {"mid", "high"}           # "low" evicted


# ── DriveAccumulator integration ────────────────────────────────

@pytest.fixture
def acc(monkeypatch):
    monkeypatch.setattr(config.settings, "concerns_enabled", True)
    # These tests assert the LEGACY concern→static-action routing (e.g. coherence→dreamstate).
    # v1.0.0 defaults the relief engine on (which re-routes coherence→reconcile), so pin the
    # relief/affective layer off for this baseline fixture.
    monkeypatch.setattr(config.settings, "drives_relief_engine", False)
    monkeypatch.setattr(config.settings, "drives_affective_integrity", False)
    return DriveAccumulator()


def test_disputed_event_routes_to_concern_not_diffuse(acc):
    acc.on_event({"type": "hypothesis.disputed",
                  "data": {"hypothesis_id": 7, "description": "X"}})
    assert acc.concerns.count() == 1
    top = acc.concerns.top("coherence")
    assert top.target_ref == {"hypothesis_id": 7}
    # coherence's positive delta went to the concern, NOT the diffuse scalar...
    assert acc.drives["coherence"].pressure == 0.0
    # ...but the event's other diffuse deltas still applied
    assert acc.drives["uncertainty"].pressure == pytest.approx(0.1)


def test_missing_provenance_falls_back_to_diffuse(acc):
    acc.on_event({"type": "hypothesis.disputed", "data": {}})  # no hypothesis_id
    assert acc.concerns.count() == 0
    assert acc.drives["coherence"].pressure == pytest.approx(0.15)  # diffuse


@pytest.mark.asyncio
async def test_targeted_fire_and_specific_relief(acc):
    for _ in range(6):
        acc.on_event({"type": "hypothesis.disputed",
                      "data": {"hypothesis_id": 7, "description": "X causes Y"}})
    intents = await acc.tick(dt=0.0)
    assert len(intents) == 1
    i = intents[0]
    assert i.drive_name == "coherence" and i.action == "dreamstate"
    assert i.context["target"]["ref"] == {"hypothesis_id": 7}
    assert i.context["reason"] == "hypothesis: X causes Y"
    # h7 was 0.9 (6×0.15); relieved by coherence satisfaction 0.5 → 0.4
    assert acc.concerns.top("coherence").pressure == pytest.approx(0.4)


@pytest.mark.asyncio
async def test_failed_handler_does_not_relieve_concern(acc):
    for _ in range(6):
        acc.on_event({"type": "hypothesis.disputed",
                      "data": {"hypothesis_id": 7, "description": "X"}})

    async def boom(_intent):
        raise RuntimeError("action failed")

    acc.on_intent(boom)
    before = acc.concerns.top("coherence").pressure
    await acc.tick(dt=0.0)
    assert acc.concerns.top("coherence").pressure == before  # untouched


def test_confirm_event_resolves_concern(acc):
    acc.on_event({"type": "hypothesis.disputed",
                  "data": {"hypothesis_id": 7, "description": "X"}})
    assert acc.concerns.count() == 1
    acc.on_event({"type": "hypothesis.confirmed", "data": {"hypothesis_id": 7}})
    assert acc.concerns.count() == 0


def test_concerns_disabled_is_pure_diffuse(monkeypatch):
    monkeypatch.setattr(config.settings, "concerns_enabled", False)
    acc = DriveAccumulator()
    assert acc.concerns is None
    acc.on_event({"type": "hypothesis.disputed",
                  "data": {"hypothesis_id": 7, "description": "X"}})
    # No concern layer → coherence's positive delta applies diffusely (0.7.0)
    assert acc.drives["coherence"].pressure == pytest.approx(0.15)


@pytest.mark.asyncio
async def test_two_problems_compete_highest_fires(acc):
    # Problem A (coherence) reinforced hard; problem B (novelty region) lightly.
    for _ in range(6):
        acc.on_event({"type": "hypothesis.disputed",
                      "data": {"hypothesis_id": 1, "description": "A"}})
    acc.on_event({"type": "self_model.coverage_gap", "data": {"region": "chem"}})

    intents = await acc.tick(dt=0.0)
    assert intents[0].drive_name == "coherence"          # the heavier problem wins
    assert intents[0].context["target"]["ref"] == {"hypothesis_id": 1}


# ── Phase 2: mirrored concerns + resolution callback ────────────

def test_mirror_is_idempotent_and_flags_resolve_on_action():
    s = _store()
    c1 = s.mirror("novelty", "curiosity_signal", {"curiosity_signal_id": 5}, 0.6, "d", 3.0)
    c2 = s.mirror("novelty", "curiosity_signal", {"curiosity_signal_id": 5}, 0.6, "d", 3.0)
    assert s.count() == 1
    assert c1.resolve_on_action is True
    assert c2.pressure == pytest.approx(0.6)              # SET, not added
    c3 = s.mirror("novelty", "curiosity_signal", {"curiosity_signal_id": 5}, 0.9, "d", 3.0)
    assert c3.pressure == pytest.approx(0.9)              # tracks the external score


def test_keys_of_kind_partitions_by_target_kind():
    s = _store()
    s.mirror("novelty", "curiosity_signal", {"curiosity_signal_id": 1}, 0.5, "", 3.0)
    s.reinforce("coherence", "hypothesis", {"hypothesis_id": 2}, 0.3, "", 3.0)
    assert len(s.keys_of_kind("curiosity_signal")) == 1
    assert len(s.keys_of_kind("hypothesis")) == 1


@pytest.mark.asyncio
async def test_mirrored_concern_resolves_on_action_and_fires_callback(acc):
    d = acc.drives["novelty"]
    acc.concerns.mirror("novelty", "curiosity_signal", {"curiosity_signal_id": 3},
                        0.9, "explore chem", d.params.max_pressure)
    resolved = []

    async def on_res(info):
        resolved.append(info)

    acc.on_concern_resolved(on_res)
    intents = await acc.tick(dt=0.0)

    assert intents[0].drive_name == "novelty"
    assert acc.concerns.count() == 0                      # resolved outright
    assert resolved and resolved[0]["target_ref"] == {"curiosity_signal_id": 3}


@pytest.mark.asyncio
async def test_native_concern_fires_callback_only_when_drained(monkeypatch):
    monkeypatch.setattr(config.settings, "concerns_enabled", True)
    from nmem_sym.drives import DriveParams, DriveAccumulator
    # satisfaction big enough to drain the concern in one action
    acc = DriveAccumulator(params={"coherence": DriveParams(
        threshold=0.5, decay_rate=0.003, satisfaction=2.0, cooldown=60)})
    acc.concerns.reinforce("coherence", "hypothesis", {"hypothesis_id": 1}, 0.6,
                           "h", acc.drives["coherence"].params.max_pressure)
    resolved = []

    async def on_res(info):
        resolved.append(info)

    acc.on_concern_resolved(on_res)
    await acc.tick(dt=0.0)
    assert acc.concerns.count() == 0
    assert resolved and resolved[0]["target_kind"] == "hypothesis"


def test_scale_all_dampens_and_evicts_below_floor():
    s = _store(floor=0.05)
    s.reinforce("coherence", "node", {"n": "big"}, 1.0, "", 3.0)
    s.reinforce("coherence", "node", {"n": "small"}, 0.08, "", 3.0)
    s.scale_all(0.5)
    assert s.top("coherence").pressure == pytest.approx(0.5)   # 1.0 → 0.5
    # 0.08 → 0.04 ≤ floor → evicted
    assert s.count() == 1


@pytest.mark.asyncio
async def test_regulation_suppress_scales_concerns():
    """The suppress strategy must dampen object-bound pressure, not only diffuse."""
    from nmem_sym.regulation import Regulator
    from nmem_sym.appraisal import AppraisalResult
    import nmem_sym.config as cfg

    class _Acc:  # minimal stand-in with the attributes Regulator touches
        def __init__(self, store):
            self.drives = {}
            self.concerns = store

    store = _store(floor=0.05)
    store.reinforce("coherence", "node", {"n": "x"}, 1.0, "", 3.0)
    acc = _Acc(store)

    reg = Regulator()
    emotion = AppraisalResult(category="overwhelm", intensity=0.9,
                              action_tendency="freeze")
    # EMOTION_REGULATION_LEARNING off → deterministic default-strategy path
    orig = cfg.settings.emotion_regulation_learning
    cfg.settings.emotion_regulation_learning = False
    try:
        action = await reg.regulate(emotion, acc, {}, pool=None)
    finally:
        cfg.settings.emotion_regulation_learning = orig

    assert action.strategy == "suppress"
    assert store.top("coherence").pressure == pytest.approx(0.5)  # 1.0 × 0.5


# ── Phase 3 #3: persistence serialization ───────────────────────

def test_serialize_native_excludes_mirrored():
    s = _store()
    s.reinforce("coherence", "hypothesis", {"hypothesis_id": 1}, 0.7, "d", 3.0)
    s.mirror("novelty", "curiosity_signal", {"curiosity_signal_id": 2}, 0.6, "m", 3.0)
    rows = s.serialize_native()
    assert len(rows) == 1
    assert rows[0]["target_kind"] == "hypothesis"
    assert s.native_keys() == {rows[0]["key"]}


def test_to_row_from_row_round_trip():
    from nmem_sym.concerns import Concern
    c = Concern(drive="coherence", target_kind="hypothesis",
                target_ref={"hypothesis_id": 5}, description="d",
                pressure=0.7, times_reinforced=3,
                created_at=100.0, last_reinforced=200.0)
    c2 = Concern.from_row(c.to_row())
    assert (c2.key, c2.pressure, c2.times_reinforced, c2.last_reinforced) == \
           (c.key, 0.7, 3, 200.0)
    assert c2.resolve_on_action is False    # persisted concerns are native


def test_rehydrate_skips_duplicates():
    from nmem_sym.concerns import Concern
    s = _store()
    s.reinforce("coherence", "hypothesis", {"hypothesis_id": 1}, 0.7, "d", 3.0)
    dup = Concern(drive="coherence", target_kind="hypothesis",
                  target_ref={"hypothesis_id": 1}, pressure=0.2)
    fresh = Concern(drive="coherence", target_kind="hypothesis",
                    target_ref={"hypothesis_id": 9}, pressure=0.5)
    added = s.rehydrate([dup, fresh])
    assert added == 1                        # dup skipped, fresh added
    assert s.count() == 2


# ── Phase 3 #4: per-concern neglect ─────────────────────────────

def test_boost_adds_pressure_to_specific_concern():
    s = _store()
    s.reinforce("coherence", "hypothesis", {"hypothesis_id": 1}, 0.3, "", 3.0)
    key = concern_key("coherence", "hypothesis", {"hypothesis_id": 1})
    assert s.boost(key, 0.2, 3.0).pressure == pytest.approx(0.5)
    assert s.boost("nonexistent", 0.2, 3.0) is None
    assert len(s.all()) == 1


def test_times_acted_round_trips():
    from nmem_sym.concerns import Concern
    c = Concern(drive="coherence", target_kind="hypothesis",
                target_ref={"hypothesis_id": 1}, pressure=0.5,
                created_at=1.0, last_reinforced=1.0, times_acted=2)
    assert Concern.from_row(c.to_row()).times_acted == 2


@pytest.mark.asyncio
async def test_action_increments_times_acted(acc):
    for _ in range(6):
        acc.on_event({"type": "hypothesis.disputed",
                      "data": {"hypothesis_id": 7, "description": "X"}})
    await acc.tick(dt=0.0)                    # coherence fires, concern survives
    top = acc.concerns.top("coherence")
    assert top is not None and top.times_acted == 1


def test_analyze_concern_neglect_flags_only_the_neglected():
    from nmem_sym.self_model import analyze_concern_neglect
    from nmem_sym.concerns import Concern
    s = _store()
    now = 10_000.0
    neglected = Concern(drive="coherence", target_kind="hypothesis",
                        target_ref={"hypothesis_id": 1}, description="A vs B",
                        pressure=0.5, times_reinforced=8, times_acted=0,
                        created_at=now - 400, last_reinforced=now - 10)
    acted = Concern(drive="coherence", target_kind="hypothesis",
                    target_ref={"hypothesis_id": 2}, pressure=0.5,
                    times_reinforced=8, times_acted=1,
                    created_at=now - 400, last_reinforced=now - 10)
    young = Concern(drive="novelty", target_kind="region",
                    target_ref={"region": "x"}, pressure=0.5,
                    times_reinforced=8, times_acted=0,
                    created_at=now - 10, last_reinforced=now - 5)
    s.rehydrate([neglected, acted, young])

    obs = analyze_concern_neglect(s, now)
    assert len(obs) == 1
    assert obs[0].trigger == "concern_neglect"
    assert obs[0].data["target_ref"] == {"hypothesis_id": 1}


# ── concern_signals(): live controller read (§18.8 fix A) ────
def test_concern_signals_aggregates_uncertainty_coherence_named():
    from nmem_sym.concerns import ConcernStore
    s = ConcernStore(floor=0.05, max_per_drive=50, decay_rate=0.1)
    s.reinforce("uncertainty", "node", {"n": 1}, 0.3, "", 3.0)
    s.reinforce("uncertainty", "node", {"n": 2}, 0.7, "", 3.0)   # max wins
    s.reinforce("coherence", "edge_pair", {"e": 1}, 0.6, "", 3.0)  # NAMED contradiction
    unc, coh, named = s.concern_signals()
    assert unc == pytest.approx(0.7)
    assert coh == pytest.approx(0.6)
    assert named is True


def test_concern_signals_empty_store_is_none():
    from nmem_sym.concerns import ConcernStore
    s = ConcernStore(floor=0.05, max_per_drive=50, decay_rate=0.1)
    assert s.concern_signals() == (None, None, False)


def test_concern_signals_coherence_on_plain_node_not_named():
    from nmem_sym.concerns import ConcernStore
    s = ConcernStore(floor=0.05, max_per_drive=50, decay_rate=0.1)
    s.reinforce("coherence", "node", {"n": 1}, 0.5, "", 3.0)
    unc, coh, named = s.concern_signals()
    assert unc is None and coh == pytest.approx(0.5) and named is False


# ── multi-axis in-flight guard: sibling axis-concerns share the guard (codex P2) ──
def test_mark_acting_guards_signal_siblings():
    from nmem_sym.concerns import ConcernStore
    s = ConcernStore(floor=0.05, max_per_drive=50, decay_rate=0.1)
    # two axis-concerns mirrored from the SAME curiosity signal (id 42), different drives
    nov = s.mirror("novelty", "curiosity_signal", {"curiosity_signal_id": 42, "axis": "novelty"},
                   0.8, "n", 3.0)
    unc = s.mirror("uncertainty", "curiosity_signal", {"curiosity_signal_id": 42, "axis": "uncertainty"},
                   0.3, "u", 3.0)
    other = s.mirror("novelty", "curiosity_signal", {"curiosity_signal_id": 99, "axis": "novelty"},
                     0.5, "x", 3.0)
    s.mark_acting(nov.key)
    assert nov.acting is True and unc.acting is True          # sibling guarded too
    assert other.acting is False                              # unrelated signal untouched
    s.clear_acting(nov.key)
    assert nov.acting is False and unc.acting is False        # released together
