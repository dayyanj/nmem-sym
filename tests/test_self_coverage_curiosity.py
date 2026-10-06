"""Facet 5b (anchored-identity Phase B): the self_coverage → curiosity wire.

`emit_coverage_gap_curiosity` turns each NEWLY-sparse self_coverage assessment into a
`self_model.coverage_gap` drive event carrying `region=<domain>` — feeding the previously emitter-less
`_NOVELTY_FEEDS` entry so a region-keyed novelty concern forms. Default-OFF → no emit (byte-identical).
A STANDING gap is NOT re-minted every cycle (cross-cycle memory) — the anti-churn guard. Mock-stub units
over the emit logic; live concern-formation is verified on the Michelle canary.
"""
import pytest

import nmem_sym.self_model as sm
from nmem_sym import config
from nmem_sym.self_model import SelfAssessment, emit_coverage_gap_curiosity, SCOPE_TYPE, SCOPE_CLUSTER


def _sparse(domain, scope=SCOPE_TYPE, conf=0.5):
    return SelfAssessment(label=f"I have sparse coverage of {domain}", node_type="self_coverage",
                          domain=domain, confidence=conf, kind="coverage", scope=scope)


def _limitation(domain):  # a non-coverage limitation that must be ignored
    return SelfAssessment(label=f"I struggle with {domain}", node_type="self_limitation",
                          domain=domain, confidence=0.4, kind="capability", scope=SCOPE_TYPE)


@pytest.fixture
def captured(monkeypatch):
    calls = []

    async def _fake_emit(event_type, data=None):
        calls.append((event_type, data or {}))

    monkeypatch.setattr(sm, "drive_emit", _fake_emit)
    return calls


@pytest.mark.asyncio
async def test_off_by_default_emits_nothing(monkeypatch, captured):
    monkeypatch.setattr(config.settings, "self_coverage_curiosity_enabled", False)
    out = await emit_coverage_gap_curiosity([_sparse("equipment"), _sparse("pricing")])
    assert captured == []                     # byte-identical: no drive events
    assert out == set()                       # no tracking while off → arming later emits current gaps


@pytest.mark.asyncio
async def test_emits_one_region_keyed_event_per_new_gap(monkeypatch, captured):
    monkeypatch.setattr(config.settings, "self_coverage_curiosity_enabled", True)
    out = await emit_coverage_gap_curiosity(
        [_sparse("equipment"), _limitation("timing"), _sparse("pricing", scope=SCOPE_CLUSTER)])
    assert [c[0] for c in captured] == ["self_model.coverage_gap", "self_model.coverage_gap"]
    regions = {c[1]["region"] for c in captured}
    assert regions == {"equipment", "pricing"}   # non-coverage limitation ignored; region ref_key present
    assert out == {"equipment", "pricing"}       # both emitted → both carried forward


@pytest.mark.asyncio
async def test_payload_is_region_keyed_for_both_scopes(monkeypatch, captured):
    monkeypatch.setattr(config.settings, "self_coverage_curiosity_enabled", True)
    await emit_coverage_gap_curiosity([_sparse("equipment", scope=SCOPE_TYPE),
                                       _sparse("black hole thermodynamics", scope=SCOPE_CLUSTER)])
    for _ev, data in captured:
        assert "region" in data and data["region"] in ("equipment", "black hole thermodynamics")
        assert data["scope"] in (SCOPE_TYPE, SCOPE_CLUSTER)      # scope rides along for observability


@pytest.mark.asyncio
async def test_off_resets_tracking_so_a_toggle_doesnt_leave_stale_membership(monkeypatch, captured):
    # emit A (on) → disable (tracking must reset) → A resolves while off → re-enable with A reopened:
    # A must emit again (no stale suppression surviving the off window).
    monkeypatch.setattr(config.settings, "self_coverage_curiosity_enabled", True)
    prev = await emit_coverage_gap_curiosity([_sparse("equipment")])
    assert {c[1]["region"] for c in captured} == {"equipment"}
    captured.clear()
    monkeypatch.setattr(config.settings, "self_coverage_curiosity_enabled", False)
    prev = await emit_coverage_gap_curiosity([], prev)           # A resolved while off
    assert prev == set()                                         # tracking cleared while off
    monkeypatch.setattr(config.settings, "self_coverage_curiosity_enabled", True)
    await emit_coverage_gap_curiosity([_sparse("equipment")], prev)   # A reopened
    assert {c[1]["region"] for c in captured} == {"equipment"}   # emits again, not stale-suppressed


@pytest.mark.asyncio
async def test_standing_gap_not_reminted_but_new_one_is(monkeypatch, captured):
    monkeypatch.setattr(config.settings, "self_coverage_curiosity_enabled", True)
    # cycle 1: equipment is newly sparse → emitted
    prev = await emit_coverage_gap_curiosity([_sparse("equipment")])
    assert {c[1]["region"] for c in captured} == {"equipment"}
    captured.clear()
    # cycle 2: equipment STILL sparse (standing) + pricing newly sparse → only pricing emits
    prev = await emit_coverage_gap_curiosity([_sparse("equipment"), _sparse("pricing")], prev)
    assert {c[1]["region"] for c in captured} == {"pricing"}          # no re-mint of the standing gap
    assert prev == {"equipment", "pricing"}
    captured.clear()
    # cycle 3: equipment filled (gone), then if it RE-opens later it emits again
    prev = await emit_coverage_gap_curiosity([_sparse("pricing")], prev)   # equipment resolved
    assert captured == []                                            # pricing still standing, nothing new
    prev = await emit_coverage_gap_curiosity([_sparse("pricing"), _sparse("equipment")], prev)
    assert {c[1]["region"] for c in captured} == {"equipment"}       # re-opened gap emits again


@pytest.mark.asyncio
async def test_caps_at_five_new_per_cycle(monkeypatch, captured):
    monkeypatch.setattr(config.settings, "self_coverage_curiosity_enabled", True)
    out = await emit_coverage_gap_curiosity([_sparse(f"region_{i}") for i in range(9)])
    assert len(captured) == 5                                        # flood guard on emits
    assert len(out) == 5                                             # only emitted are retained...
    # ...so the 4 un-emitted overflow count as fresh next cycle and rotate in (not dropped forever)
    captured.clear()
    out2 = await emit_coverage_gap_curiosity([_sparse(f"region_{i}") for i in range(9)], out)
    assert len(captured) == 4                                        # the remaining 4 get their turn
    assert out2 == {f"region_{i}" for i in range(9)}
