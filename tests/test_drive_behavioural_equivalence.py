"""Phase-0 — behavioural regression guard for the registry refactor.

Deep-equal maps are necessary but NOT sufficient proof of byte-identity (codex): the runtime
also depends on `on_event`'s concern-*withholding*, its data-dependent special cases, and concern
resolution. These tests pin those behaviours directly, so when Stage B (step 5) generates the
event maps from the registry, any semantic drift surfaces here — not silently in production.

Note on ordering: no event in `EVENT_PRESSURE_MAP` lists the same drive twice, so each
`accumulate()` touches a distinct drive and the per-event `(drive, delta)` list order is
runtime-irrelevant. These tests assert the *pressures*, which is the property that must hold.
"""
import pytest

from nmem_sym import config as sym_config
from nmem_sym.drives import DriveAccumulator


@pytest.fixture
def concerns_acc(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
    return DriveAccumulator()


# ── Concern-withholding: a minting event withholds only its concern-drive's +delta ──

def test_minting_event_withholds_concern_drive_positive_delta(concerns_acc):
    """`hypothesis.disputed` mints a coherence concern and applies its OTHER diffuse deltas
    (uncertainty +0.1, novelty −0.05), but WITHHOLDS the coherence +0.15 (now object-bound)."""
    acc = concerns_acc
    coh0 = acc.drives["coherence"].pressure
    unc0 = acc.drives["uncertainty"].pressure
    nov0 = acc.drives["novelty"].pressure

    acc.on_event({"type": "hypothesis.disputed",
                  "data": {"hypothesis_id": 7, "description": "h7 disputed"}})

    # coherence diffuse unchanged (the +0.15 went to a concern), concern minted instead
    assert acc.drives["coherence"].pressure == pytest.approx(coh0)
    assert acc.concerns.top("coherence") is not None
    assert acc.concerns.top("coherence").target_kind == "hypothesis"
    # the non-concern deltas still applied diffusely
    assert acc.drives["uncertainty"].pressure == pytest.approx(unc0 + 0.1)
    assert acc.drives["novelty"].pressure == pytest.approx(max(0.0, nov0 - 0.05))


def test_minting_falls_back_to_diffuse_when_ref_key_missing(concerns_acc):
    """No `hypothesis_id` in the data → no concern can mint → the coherence +0.15 applies
    diffusely (the withhold is conditional on a mintable target)."""
    acc = concerns_acc
    coh0 = acc.drives["coherence"].pressure
    acc.on_event({"type": "hypothesis.disputed", "data": {"description": "no id"}})
    assert acc.concerns.top("coherence") is None
    assert acc.drives["coherence"].pressure == pytest.approx(coh0 + 0.15)


def test_coverage_gap_withholds_novelty_and_mints_region(concerns_acc):
    acc = concerns_acc
    nov0 = acc.drives["novelty"].pressure
    acc.on_event({"type": "self_model.coverage_gap", "data": {"region": "geometry"}})
    assert acc.drives["novelty"].pressure == pytest.approx(nov0)     # +0.1 withheld
    top = acc.concerns.top("novelty")
    assert top is not None and top.target_kind == "region"


# ── Concern resolution: a resolving event clears the bound concern ────────────

def test_hypothesis_confirmed_resolves_coherence_concern(concerns_acc):
    acc = concerns_acc
    acc.on_event({"type": "hypothesis.disputed",
                  "data": {"hypothesis_id": 9, "description": "h9"}})
    assert acc.concerns.top("coherence") is not None
    acc.on_event({"type": "hypothesis.confirmed", "data": {"hypothesis_id": 9}})
    assert acc.concerns.top("coherence") is None                    # resolved by the confirm


# ── Data-dependent special cases (applied AFTER the map loop) ─────────────────

@pytest.mark.parametrize("count,delta", [(0, 0.15), (2, 0.05), (5, -0.03)])
def test_search_executed_result_count_branches(count, delta):
    acc = DriveAccumulator()
    base = acc.drives["competence"].pressure
    acc.on_event({"type": "search.executed", "data": {"result_count": count}})
    assert acc.drives["competence"].pressure == pytest.approx(max(0.0, base + delta))


def test_search_executed_autonomy_source_is_ignored():
    """A nmem-initiated (autonomy) retrieve must not feed back as competence pressure."""
    acc = DriveAccumulator()
    base = acc.drives["competence"].pressure
    acc.on_event({"type": "search.executed",
                  "data": {"result_count": 0, "source": "autonomy"}})
    assert acc.drives["competence"].pressure == pytest.approx(base)


def test_activation_complete_timeout_and_shallow():
    acc = DriveAccumulator()
    # Start above the floor so the base map's −0.03 isn't swallowed by the per-step 0.0 clamp
    # (from-zero, −0.03 clamps to 0 then +0.1 → 0.1; that per-accumulate clamping is itself part
    # of the behaviour Stage B must preserve).
    acc.drives["competence"].pressure = 0.5
    coh0 = acc.drives["coherence"].pressure
    acc.on_event({"type": "activation.complete",
                  "data": {"timeout_hit": True, "total_nodes": 5, "hops": 1}})
    # base map: activation.complete → competence −0.03; then timeout +0.1, shallow coherence +0.03
    assert acc.drives["competence"].pressure == pytest.approx(0.5 - 0.03 + 0.1)
    assert acc.drives["coherence"].pressure == pytest.approx(coh0 + 0.03)


def test_activation_complete_from_zero_clamps_negative_then_adds():
    """From zero, the base −0.03 clamps to 0 BEFORE the +0.1 special-case (per-step clamping), so
    competence lands at 0.1, not 0.07 — pins the exact accumulation order (codex)."""
    acc = DriveAccumulator()
    acc.drives["competence"].pressure = 0.0
    acc.on_event({"type": "activation.complete", "data": {"timeout_hit": True}})
    assert acc.drives["competence"].pressure == pytest.approx(0.1)


# ── Clamp independence: distinct drives clamp independently regardless of order ─

def test_multi_drive_relief_applies_the_real_negative_deltas():
    """POSITIVE-pressure relief case (codex): starting each drive well above 0, `dreamstate.complete`
    subtracts its real deltas (coherence −0.4, novelty −0.2, uncertainty −0.15) — so a Stage-B bug
    that dropped the negative deltas would show here (a zero-start case would not)."""
    acc = DriveAccumulator()
    acc.drives["coherence"].pressure = 1.0
    acc.drives["novelty"].pressure = 1.0
    acc.drives["uncertainty"].pressure = 1.0
    acc.on_event({"type": "dreamstate.complete", "data": {}})
    assert acc.drives["coherence"].pressure == pytest.approx(0.6)
    assert acc.drives["novelty"].pressure == pytest.approx(0.8)
    assert acc.drives["uncertainty"].pressure == pytest.approx(0.85)


def test_multi_drive_event_clamps_each_drive_independently():
    """`dreamstate.complete` relieves coherence/novelty/uncertainty; starting them all at 0 leaves
    each clamped at 0 independently (no cross-drive order effect)."""
    acc = DriveAccumulator()
    for d in ("coherence", "novelty", "uncertainty"):
        acc.drives[d].pressure = 0.0
    acc.on_event({"type": "dreamstate.complete", "data": {}})
    for d in ("coherence", "novelty", "uncertainty"):
        assert acc.drives[d].pressure == pytest.approx(0.0)
