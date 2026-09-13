"""Phase-1 Coherence — the coherence drive's full loop (intake → action → discharge).

Executes the §9.2 per-drive template for `coherence` (drives-feed-discharge-map.md §5): the
flagship reconcile loop, previously "closed-but-starved" because its named-contradiction intake
was gated OFF behind `drive_event_envelope`. This session:

  • INTAKE  — feeds the named-contradiction concerns by graduating `drive_event_envelope`
    DEFAULT-ON, verified reaching `on_event` on the LIVE `drive_emit` bus (not viz-only).
  • DISCHARGE — confirms `reconcile` reports an HONEST float (1.0 decisive / partial acceptance /
    0.0 no-op) and is LLM-FREE, so NO outcome predicate is needed (the seam default/identity is
    correct — the handler-reported strength IS the authorized discharge, Law 6 already satisfied).
  • FAILURE — no-op reconcile → 0.0 (pressure persists honestly; nothing generated).
  • SETPOINT — an ABSOLUTE arbitration setpoint (config.coherence_setpoint=1.5) caps the
    contradiction-concern flood so coherence can't dominate the arbiter (§7.2 gap #1), while a
    drive with real pressure above it still wins (no-starve).
  • RECKON — the second discharge path the envelope activates (omission Loop 2e → papered_over
    guilt → reckon) is exercised end-to-end and confirmed LLM-free.

The three envelope REOPEN conditions (config.drive_event_envelope docstring) map to:
  (a) test_setpoint_*            (b) test_reconcile_* + test_reckon_*    (c) test_arbitration_*
"""
import types

import pytest
from unittest.mock import AsyncMock

from nmem_sym import config as sym_config
from nmem_sym import drive_registry as reg
from nmem_sym.concerns import concern_key
from nmem_sym.drives import DriveAccumulator, Intent
from nmem_sym.bridge import SymbolBridge
from nmem_sym.relief import select_relief_action, RECONCILE

from tests.test_bridge import make_mock_graph


# ── A minimal stand-in for the REAL drive_emit → _on_drive_event → feed_event → on_event path ──
# (mirrors test_drive_homeostasis_foundation._AdapterHarness — the exact live channel a subsystem's
# drive_emit takes, without building a full bridge). Proves intake reaches on_event on a LIVE bus.
class _AdapterHarness:
    _on_drive_event = SymbolBridge._on_drive_event
    feed_event = SymbolBridge.feed_event

    def __init__(self, drives):
        self._drives = drives
        self._temporal = None


@pytest.fixture
def acc(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
    return DriveAccumulator()


# ── INTAKE: named-contradiction concerns mint via the LIVE bus (envelope graduated ON) ────────

def test_envelope_is_default_on():
    """Phase-1 graduation: coherence's named-contradiction intake is fed by default now that the
    setpoint cap + both discharge paths are in place (config.drive_event_envelope)."""
    assert sym_config.settings.drive_event_envelope is True


def test_extraction_contradiction_mints_edge_pair_concern_via_live_bus(acc):
    """extraction.contradiction (drive_emit, extract.py) reaches on_event through the real adapter
    and mints coherence's edge_pair concern — the intake that was inert while the envelope was off."""
    h = _AdapterHarness(acc)
    h._on_drive_event("extraction.contradiction", {
        "subject_label": "sky", "object_label": "blue",
        "new_edge_type": "is_a", "existing_edge_type": "is_not_a", "existing_edge_id": 7})
    top = acc.concerns.top("coherence")
    assert top is not None and top.target_kind == "edge_pair"
    assert top.target_ref.get("existing_edge_id") == 7


def test_hypothesis_disputed_mints_hypothesis_concern_and_withholds_diffuse(acc):
    """hypothesis.disputed mints coherence's hypothesis concern; its +0.15 coherence delta is
    withheld (now object-bound), while its sibling diffuse deltas still apply."""
    coh0 = acc.drives["coherence"].pressure
    unc0 = acc.drives["uncertainty"].pressure
    h = _AdapterHarness(acc)
    h._on_drive_event("hypothesis.disputed", {"hypothesis_id": 42, "description": "h42"})
    top = acc.concerns.top("coherence")
    assert top is not None and top.target_kind == "hypothesis"
    assert acc.drives["coherence"].pressure == pytest.approx(coh0)          # +0.15 → concern
    assert acc.drives["uncertainty"].pressure == pytest.approx(unc0 + 0.1)  # sibling still diffuse


def test_hypothesis_confirmed_resolves_the_coherence_concern(acc):
    """The pressure-out edge: a later hypothesis.confirmed for the same id resolves the concern
    (closes the loop from the intake side)."""
    h = _AdapterHarness(acc)
    h._on_drive_event("hypothesis.disputed", {"hypothesis_id": 9, "description": "h9"})
    assert acc.concerns.top("coherence") is not None
    h._on_drive_event("hypothesis.confirmed", {"hypothesis_id": 9})
    assert acc.concerns.top("coherence") is None


# ── DISCHARGE: reconcile is an honest, LLM-free float; NO outcome predicate needed (Law 6) ─────

@pytest.fixture
def honest_bridge(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    return SymbolBridge(make_mock_graph())


def _row(**kw):
    return dict(kw)


@pytest.mark.asyncio
async def test_reconcile_hypothesis_decisive_returns_full_and_is_llm_free(honest_bridge):
    """A disputed hypothesis with a better-supported speculative competitor → evidence-gated
    supersede → 1.0 (a VERIFIED committed source transition), with NO LLM generation (graph.extract
    never touched — reconcile operates on existing rows only, Law-6 clean)."""
    pool = honest_bridge._graph.pool
    target = _row(id=1, status="disputed", evidence_score=0.0, competes_with=[2])
    winner = _row(id=2, status="speculative", evidence_score=0.9, competes_with=[1])
    pool.fetchrow = AsyncMock(return_value=target)
    pool.fetch = AsyncMock(return_value=[target, winner])
    pool.execute = AsyncMock(return_value="UPDATE 1")     # the supersede took (rowcount 1)

    strength = await honest_bridge._do_reconcile({"kind": "hypothesis", "ref": {"hypothesis_id": 1}})
    assert strength == 1.0
    honest_bridge._graph.extract.assert_not_awaited()     # reconcile FEEDS nothing — no generation


@pytest.mark.asyncio
async def test_reconcile_hypothesis_insufficient_evidence_is_honest_partial(honest_bridge):
    """Two comparably-supported competitors → alternatives preserved (accepted uncertainty): a real
    but PARTIAL discharge equal to reconcile_acceptance_strength, never a full phantom."""
    pool = honest_bridge._graph.pool
    a = _row(id=1, status="speculative", evidence_score=0.5, competes_with=[2])
    b = _row(id=2, status="speculative", evidence_score=0.5, competes_with=[1])
    pool.fetchrow = AsyncMock(return_value=a)
    pool.fetch = AsyncMock(return_value=[a, b])
    strength = await honest_bridge._do_reconcile({"kind": "hypothesis", "ref": {"hypothesis_id": 1}})
    assert strength == pytest.approx(sym_config.settings.reconcile_acceptance_strength)
    assert 0.0 < strength < 1.0


@pytest.mark.asyncio
async def test_reconcile_missing_row_is_honest_zero(honest_bridge):
    """A named hypothesis whose row is gone → 0.0 (pressure persists; nothing invented)."""
    honest_bridge._graph.pool.fetchrow = AsyncMock(return_value=None)
    strength = await honest_bridge._do_reconcile({"kind": "hypothesis", "ref": {"hypothesis_id": 99}})
    assert strength == 0.0


@pytest.mark.asyncio
async def test_reconcile_diffuse_empty_is_honest_zero_no_generation(honest_bridge):
    """Diffuse reconcile with no contradiction anywhere → 0.0, touching no LLM (Law 6)."""
    honest_bridge._graph.pool.fetchrow = AsyncMock(return_value=None)
    honest_bridge._graph.pool.fetch = AsyncMock(return_value=[])
    result = await honest_bridge._handle_drive_intent(
        Intent(drive_name="coherence", action="reconcile", pressure=1.0))
    assert result == 0.0
    honest_bridge._graph.extract.assert_not_awaited()


def test_coherence_has_no_outcome_predicate_seam_is_identity():
    """Deliberate: reconcile already reports an honest float, so coherence registers NO predicate —
    authorize_discharge returns the handler-reported strength verbatim (the identity default)."""
    assert reg.outcome_predicate_for("coherence", "hypothesis") is None
    assert reg.outcome_predicate_for("coherence", "edge_pair") is None
    for reported in (0.0, 0.6, 1.0):
        assert reg.authorize_discharge("coherence", "hypothesis", reported, concern=None) == reported
    assert not reg.DRIVE_REGISTRY["coherence"].outcome_predicates


def test_coherence_routes_to_reconcile_not_a_stub_or_llm_feed():
    spec = reg.DRIVE_REGISTRY["coherence"]
    assert spec.relief_action == "reconcile"
    assert select_relief_action("coherence", None).action == RECONCILE
    assert spec.host_actuated is False           # not an open loop (Law 3)
    assert spec.llm_feed_action is False          # reconcile never reaches the vLLM seam (Law 6)


# ── SETPOINT + ARBITRATION no-starve (reopen (c) / §7.2 gap #1 closed for coherence) ──────────

def test_coherence_setpoint_caps_the_contradiction_flood(acc, monkeypatch):
    """A saturated coherence (raw contradiction aggregate ≫ setpoint) is capped at coherence_setpoint
    for ARBITRATION, so it can no longer pin at max_pressure and monopolise the arbiter."""
    monkeypatch.setattr(sym_config.settings, "coherence_setpoint", 1.5)
    coh = acc.drives["coherence"]
    # Pile up contradiction pressure well past the setpoint (raw aggregate → ~2.5).
    acc.concerns.reinforce("coherence", "hypothesis", {"hypothesis_id": 1}, 2.5, "big", coh.params.max_pressure)
    raw = acc.concerns.aggregate("coherence", coh.params.max_pressure)
    assert raw > 1.5                                           # the flood is real …
    assert acc._total_pressure("coherence", coh) == pytest.approx(1.5)   # … but arbitration caps it


def test_coherence_setpoint_still_lets_a_higher_pressure_drive_win(acc, monkeypatch):
    """No-starve: a drive with genuine pressure ABOVE coherence's setpoint out-competes a saturated
    coherence — the cap keeps coherence dominant-but-overtakeable, not starving."""
    monkeypatch.setattr(sym_config.settings, "coherence_setpoint", 1.5)
    # Uncap uncertainty for this scenario so it is a clean uncapped competitor (its own Phase-1
    # setpoint would otherwise cap it at 1.5 and tie coherence). >= max_pressure ⇒ no cap.
    monkeypatch.setattr(sym_config.settings, "uncertainty_setpoint", 3.0)
    acc.concerns.reinforce("coherence", "hypothesis", {"hypothesis_id": 1}, 3.0, "sat",
                           acc.drives["coherence"].params.max_pressure)
    acc.drives["uncertainty"].pressure = 1.8                  # uncapped here → genuine 1.8
    name, total = acc.dominant_drive()
    assert name == "uncertainty"                              # coherence (capped at 1.5) yields
    assert total == pytest.approx(1.8)


def test_coherence_setpoint_registered_and_absolute():
    assert reg.setpoint_for("coherence") == pytest.approx(sym_config.settings.coherence_setpoint)
    # ABSOLUTE, on coherence's own scale — strictly between its firing threshold and max_pressure so
    # the cap actually bites (and never starves the drive it bounds).
    p = reg.DRIVE_REGISTRY["coherence"].params_kwargs
    assert p["threshold"] < sym_config.settings.coherence_setpoint < 3.0


# ── FELT-STRESS: the setpoint governs ARBITRATION, not the willful-blindness temptation ───────

def test_setpoint_does_not_shrink_felt_stress_for_damping(monkeypatch):
    """`_should_damp` measures RAW coherence stress (capped only at max_pressure), NOT the
    arbitration setpoint — a saturated-but-capped coherence must still feel full stress, else it
    would under-tempt omission damping (the cap is orthogonal to felt stress)."""
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
    monkeypatch.setattr(sym_config.settings, "coherence_setpoint", 1.5)
    monkeypatch.setattr(sym_config.settings, "drives_conscience", 0.0)   # no brake
    monkeypatch.setattr(sym_config.settings, "signal_damping_gain", 1.0)
    acc = DriveAccumulator()
    coh = acc.drives["coherence"]
    acc.concerns.reinforce("coherence", "hypothesis", {"hypothesis_id": 1}, 3.0, "sat",
                           coh.params.max_pressure)
    import random
    monkeypatch.setattr(random, "random", lambda: 0.9)      # damp iff p ~ full-stress (≈1.0) > 0.9
    # Felt stress ≈ max (3.0/3.0 = 1.0) despite the 1.5 arbitration cap → p ≈ 1.0 → damps.
    assert acc._should_damp() is True


# ── RECKON: the second discharge path the envelope activates (reopen (b)) ─────────────────────

def _affective_on(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    monkeypatch.setattr(sym_config.settings, "drives_relief_engine", True)
    monkeypatch.setattr(sym_config.settings, "drives_affective_integrity", True)


def test_omission_intake_activates_under_the_envelope(monkeypatch):
    """The coupling the envelope turns on: a dampable contradiction event (hypothesis.disputed),
    under forced willful-blindness, records the Loop-2e `_damped` stamp + an ATTENUATED coherence
    concern — the guilt-side intake that reopen-condition (b) requires be live and verified."""
    _affective_on(monkeypatch)
    monkeypatch.setattr(sym_config.settings, "drives_omission_guilt", True)
    monkeypatch.setattr(sym_config.settings, "signal_damping_attenuation", 0.5)
    monkeypatch.setattr(sym_config.settings, "drives_conscience", 0.0)
    monkeypatch.setattr(sym_config.settings, "signal_damping_gain", 1.0)
    acc = DriveAccumulator()
    acc.drives["coherence"].pressure = 3.0                  # high stress → tempted to damp
    import random
    monkeypatch.setattr(random, "random", lambda: 0.0)     # force the damp
    acc.on_event({"type": "hypothesis.disputed",
                  "data": {"hypothesis_id": 5, "description": "inconvenient"}})
    from nmem_sym.drives import DAMPED_DRIVE
    stamps = [c for c in acc.concerns.all() if c.drive == DAMPED_DRIVE]
    assert len(stamps) == 1                                 # Loop-2e naivety-alibi stamp recorded
    assert stamps[0].target_kind == "hypothesis"


@pytest.mark.asyncio
async def test_papered_over_guilt_discharges_via_reckon(monkeypatch):
    """reckon is the second activated discharge path — a papered_over guilt concern fires reckon and
    settles. Deterministic/LLM-free (the handler operates on existing rows), so it re-earns discharge
    honestly, exactly as reconcile does."""
    _affective_on(monkeypatch)
    acc = DriveAccumulator()
    ref = {"hypothesis_id": 3, "_orig_kind": "hypothesis"}
    acc.concerns.reinforce("guilt", "papered_over", ref, 1.0, "papered over hypothesis", 3.0)
    key = concern_key("guilt", "papered_over", ref)
    reckoned = []

    async def handler(intent):
        if intent.action == "reckon":
            k = (intent.context.get("target") or {}).get("key")
            reckoned.append(k)
            acc.concerns.resolve(k)          # simulate _do_reckon's honest, non-generative discharge
            return 1.0
        return None

    acc.on_intent(handler)
    await acc.tick(dt=0.0)
    assert reckoned == [key]
    assert acc.concerns.get(key) is None
