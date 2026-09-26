"""Phase-1 per-drive standardisation — novelty (the ``explore`` loop).

Verdict (`_design/drives-feed-discharge-map.md` §5): novelty's loop is **closed** — a live,
well-fed intake and a genuine, deterministic (Law-6-clean) ``explore`` discharge. This module
pins that closed loop end-to-end (intake → discharge → failure path → setpoint → seam) so a
regression is caught, and covers the one Law-1 gap this session closed:

  * ``explore`` on an empty / fully-activated graph now reports an **honest 0.0** (nothing was
    activated) instead of a phantom ``None → 1.0`` full discharge.

Novelty's real open question is its **relative** arbitration setpoint vs the other drives — that
is Phase 2 (cross-drive balance), deliberately NOT tuned here. The setpoint test below only pins
the **absolute** newborn-prior cap semantics.

Design notes worth stating (they are the reason novelty needs *near-zero* loop work):
  * ``explore`` is deterministic graph activation (embedding + traversal, no LLM generation), so
    it is Law-6-clean — the LLM never authorises this discharge (``llm_feed_action=False``).
  * novelty registers **no** ``OutcomePredicate``: the honest-0 judgement needs LIVE graph state
    ("did any node actually activate?"), so it is computed in the handler
    (``bridge._do_exploration``, the projection pattern) and passed through the seam unchanged
    (identity). The pure seam is the wrong home for a graph read.
  * novelty has **no** ``BackoffPolicy`` (unlike recall/competence): ``explore`` is not a
    scarce-external-resource retry that can be persistently futile — a failed activation defers
    relief via the raise path (pressure kept) and passive drift re-pressures, so a target-keyed
    futility ledger would be manufacturing futility from absence (Law 5 forbids that).
"""
from unittest.mock import AsyncMock

import pytest

from nmem_sym import config as sym_config
from nmem_sym import drive_registry as reg
from nmem_sym.drives import DriveAccumulator, Intent
from nmem_sym.concerns import concern_key
from nmem_sym.bridge import SymbolBridge

from tests.test_bridge import make_mock_graph


# ── 1. INTAKE: a live feed mints novelty's object-bound concern ───────────────

def test_intake_mints_region_concern_from_coverage_gap(monkeypatch):
    """`procedure.coverage_gap` reaches `on_event` on a LIVE channel (procedural.py → bridge
    feed_event) and mints a novelty `region` concern; the diffuse +0.15 novelty delta is WITHHELD
    (now object-bound, not double-counted) while the co-listed competence +0.1 still applies."""
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
    acc = DriveAccumulator()
    assert acc.concerns is not None

    acc.on_event({"type": "procedure.coverage_gap", "data": {"region": "chemistry"}})

    key = concern_key("novelty", "region", {"region": "chemistry"})
    concern = acc.concerns.get(key)
    assert concern is not None, "coverage_gap must mint a novelty region concern"
    assert concern.pressure == pytest.approx(0.15)          # the ConcernSpec amount
    assert acc.drives["novelty"].pressure == pytest.approx(0.0)   # positive diffuse withheld
    assert acc.drives["competence"].pressure == pytest.approx(0.1)  # co-listed diffuse still applies


def test_intake_live_diffuse_raiser_and_reliever(monkeypatch):
    """A live diffuse raiser (`temporal.silence`, direct `on_event`, +0.2) and a live reliever
    (`dreamstate.complete`, −0.2) both move novelty's diffuse scalar — the loop breathes."""
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", False)
    acc = DriveAccumulator()
    acc.on_event({"type": "temporal.silence", "data": {}})
    assert acc.drives["novelty"].pressure == pytest.approx(0.2)
    acc.on_event({"type": "dreamstate.complete", "data": {}})
    assert acc.drives["novelty"].pressure == pytest.approx(0.0)   # 0.2 − 0.2 (clamped ≥ 0)


def test_magnitude_scales_positive_delta_not_relief(monkeypatch):
    """T079: a per-event `magnitude` multiplier scales the ACCUMULATING diffuse delta (urgency scales
    with severity) but a relief (negative) delta stays flat; absent magnitude ⇒ ×1 (byte-identical)."""
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", False)
    acc = DriveAccumulator()
    acc.on_event({"type": "temporal.silence", "data": {"magnitude": 2.0}})
    assert acc.drives["novelty"].pressure == pytest.approx(0.4)    # 0.2 × 2.0
    # a relief delta is a fixed credit — magnitude must NOT amplify it
    acc.on_event({"type": "dreamstate.complete", "data": {"magnitude": 3.0}})
    assert acc.drives["novelty"].pressure == pytest.approx(0.2)    # 0.4 − 0.2 (relief flat)
    # magnitude is clamped to [0,4] so it can't blow past a drive's cap
    acc2 = DriveAccumulator()
    acc2.on_event({"type": "temporal.silence", "data": {"magnitude": 99.0}})
    assert acc2.drives["novelty"].pressure == pytest.approx(0.2 * 4.0)


def test_knowledge_stale_mints_region_concern(monkeypatch):
    """T080: temporal.knowledge_stale now carries a scalar `region` (the stalest node_type), so it
    mints an object-bound novelty `region` concern (→ explore actuator) instead of only diffuse
    pressure with nothing to act on; the positive novelty diffuse delta is withheld (object-bound)."""
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
    acc = DriveAccumulator()
    assert acc.concerns is not None
    acc.on_event({"type": "temporal.knowledge_stale",
                  "data": {"node_type": "chemistry", "stale_region_count": 3, "magnitude": 1.6}})
    key = concern_key("novelty", "region", {"node_type": "chemistry"})
    concern = acc.concerns.get(key)
    assert concern is not None, "knowledge_stale must mint a novelty region concern"
    assert concern.pressure == pytest.approx(0.1)                  # the ConcernSpec amount (unscaled)
    assert acc.drives["novelty"].pressure == pytest.approx(0.0)    # positive diffuse withheld


# ── 2. DISCHARGE: targeted explore does genuine work → honest full discharge ──

@pytest.mark.asyncio
async def test_genuine_discharge_activates_named_region(monkeypatch):
    """A targeted `explore` activates the concern's named region (the source-state change) and,
    under honest discharge, reports a full 1.0 — genuine work, genuinely discharged (Law 1)."""
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    graph = make_mock_graph()
    bridge = SymbolBridge(graph)
    intent = Intent(drive_name="novelty", action="explore", pressure=1.0,
                    context={"target": {"kind": "region", "ref": {"region": "chemistry"}}})

    result = await bridge._handle_drive_intent(intent)

    graph.activate.assert_awaited_once_with("chemistry")   # the exact region the pressure named
    assert result == 1.0
    assert bridge.stats.explorations_run == 1


@pytest.mark.asyncio
async def test_genuine_discharge_diffuse_activates_underexplored(monkeypatch):
    """Diffuse `explore` (no target) with under-explored nodes present activates them and reports
    a full 1.0 — the fallback path is genuine when there IS something to explore."""
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    graph = make_mock_graph()
    graph.pool.fetch = AsyncMock(return_value=[{"id": 1, "label": "widget"}])
    bridge = SymbolBridge(graph)

    result = await bridge._handle_drive_intent(
        Intent(drive_name="novelty", action="explore", pressure=1.0))

    graph.activate.assert_awaited_once_with("widget")
    assert result == 1.0
    assert bridge.stats.explorations_run == 1


@pytest.mark.asyncio
async def test_stale_node_type_reactivates_actual_nodes(monkeypatch):
    """T080 (review Finding 1): a knowledge-staleness concern names a stale NODE_TYPE. explore must
    re-activate the actual stalest NODES of that type (so their last_activated advances and the region
    refreshes) — NOT activate the type WORD, which would spread by semantic similarity to the wrong
    nodes and falsely discharge novelty without draining the region."""
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    graph = make_mock_graph()
    graph.pool.fetch = AsyncMock(return_value=[{"label": "photosynthesis"}, {"label": "mitosis"}])
    bridge = SymbolBridge(graph)
    intent = Intent(drive_name="novelty", action="explore", pressure=1.0,
                    context={"target": {"kind": "region", "ref": {"node_type": "concept"}}})

    result = await bridge._handle_drive_intent(intent)

    activated = [c.args[0] for c in graph.activate.await_args_list]
    assert activated == ["photosynthesis", "mitosis"]      # the real stale nodes
    assert "concept" not in activated                       # NOT the type-word
    assert result == 1.0
    assert bridge.stats.explorations_run == 1


# ── 3. HONEST-0 ON NO-OP: explore that activates nothing must not discharge ───

@pytest.mark.asyncio
async def test_honest_zero_on_empty_graph_noop(monkeypatch):
    """The Law-1 gap this session closed: a diffuse `explore` on an empty / fully-activated graph
    activates NO node — it must report 0.0 (novelty keeps its pressure), never a phantom 1.0. The
    honest signal is computed from live graph state in the handler (projection pattern)."""
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    graph = make_mock_graph()
    graph.pool.fetch = AsyncMock(return_value=[])          # nothing under-explored
    bridge = SymbolBridge(graph)

    result = await bridge._handle_drive_intent(
        Intent(drive_name="novelty", action="explore", pressure=1.0))

    graph.activate.assert_not_awaited()                    # genuinely did nothing
    assert result == 0.0                                   # … so it discharges nothing
    assert bridge.stats.explorations_run == 0


@pytest.mark.asyncio
async def test_do_exploration_returns_none_on_genuine_zero_on_noop(monkeypatch):
    """Unit-level contract of the handler itself: None ⇒ genuine (caller votes 1.0), 0.0 ⇒ no-op."""
    graph = make_mock_graph()
    bridge = SymbolBridge(graph)
    # targeted → genuine → None
    assert await bridge._do_exploration({"kind": "region", "ref": {"region": "x"}}) is None
    # diffuse, empty graph → honest 0.0
    graph.pool.fetch = AsyncMock(return_value=[])
    assert await bridge._do_exploration(None) == 0.0
    # diffuse, has rows → genuine → None
    graph.pool.fetch = AsyncMock(return_value=[{"id": 1, "label": "n"}])
    assert await bridge._do_exploration(None) is None


# ── 4. FAILURE PATH: a genuine failure defers relief (no false discharge) ─────

@pytest.mark.asyncio
async def test_failure_defers_relief(monkeypatch):
    """A genuine failure inside `explore` (e.g. the DB read raises) must DEFER relief — the handler
    re-raises so the accumulator keeps novelty's pressure, never discharging for work that failed.
    (Novelty needs no backoff ledger: passive drift re-pressures and the target isn't a scarce
    external resource — see the module docstring.)"""
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    graph = make_mock_graph()
    graph.pool.fetch = AsyncMock(side_effect=RuntimeError("db down"))
    bridge = SymbolBridge(graph)

    with pytest.raises(RuntimeError):
        await bridge._handle_drive_intent(
            Intent(drive_name="novelty", action="explore", pressure=1.0))
    assert bridge.stats.errors_by_subsystem.get("drive_explore") == 1


# ── 5. SETPOINT: absolute newborn-prior cap (relative tuning is Phase 2) ──────

def test_setpoint_is_novelty_only_and_flag_gated(monkeypatch):
    """Novelty's OWN setpoint contract: resolved LIVE from config — the approach setpoint when
    `novelty_concern_cap` is on, else no cap (the legacy uncapped pump). This test asserts only
    novelty's contract; it deliberately does NOT assert anything about which OTHER drives are
    capped. As of Phase 1, absolute anti-domination setpoints on multiple drives are EXPECTED,
    not forbidden (novelty §7.3a, coherence/competence/uncertainty §7.2 gap-#1, the host-actuated
    Law-3 caps on communication/integration) — the authoritative cap-membership oracle lives in
    test_drive_registry.py, not here. Relative cross-drive tuning is still Phase 2."""
    monkeypatch.setattr(sym_config.settings, "approach_novelty_setpoint", 1.2)
    monkeypatch.setattr(sym_config.settings, "novelty_concern_cap", True)
    assert reg.setpoint_for("novelty") == pytest.approx(1.2)

    monkeypatch.setattr(sym_config.settings, "novelty_concern_cap", False)
    assert reg.setpoint_for("novelty") is None            # flag off ⇒ uncapped (legacy pump)


def test_setpoint_keeps_novelty_dominant_but_overtakeable(monkeypatch):
    """The absolute cap keeps novelty DOMINANT over an idle field (setpoint > threshold) yet
    OVERTAKEABLE by a drive that accrues real pressure above the setpoint — the anti-domination
    property. (This pins the ABSOLUTE semantics; the relative values are Phase 2.)"""
    monkeypatch.setattr(sym_config.settings, "novelty_concern_cap", True)
    monkeypatch.setattr(sym_config.settings, "approach_novelty_setpoint", 1.2)
    monkeypatch.setattr(sym_config.settings, "drives_maturity_schedule", False)  # ABSOLUTE base cap
    acc = DriveAccumulator()
    nov = acc.drives["novelty"]
    nov.pressure = 3.0                                     # pinned at max
    assert acc._arbitration_cap("novelty", nov) == pytest.approx(1.2)
    assert acc._total_pressure("novelty", nov) == pytest.approx(1.2)   # capped at setpoint
    assert 1.2 > nov.params.threshold                      # still dominant over idle

    acc.drives["uncertainty"].pressure = 1.5              # real pressure above novelty's cap
    assert acc.dominant_drive()[0] == "uncertainty"       # novelty is overtakeable


# ── 6. PREDICATE / SEAM: identity pass-through (no seam predicate by design) ──

def test_predicate_authorizes_identity_passthrough():
    """Novelty registers no `OutcomePredicate` (its honest-0 lives in the handler), so the Law-1/6
    seam is identity: `authorize_discharge` returns the handler-reported strength verbatim."""
    assert reg.DRIVE_REGISTRY["novelty"].outcome_predicates == {}
    assert reg.outcome_predicate_for("novelty", "region") is None
    for reported in (0.0, 0.5, 1.0):
        assert reg.authorize_discharge("novelty", "region", reported) == pytest.approx(reported)


# ── 7. CI GUARDS are green for novelty ────────────────────────────────────────

def test_novelty_is_not_an_open_loop():
    """Law 3: novelty's `explore` is real in-repo work, not a host-actuated 0.0 stub."""
    spec = reg.DRIVE_REGISTRY["novelty"]
    assert spec.host_actuated is False
    assert spec.relief_action not in reg.build_host_actuated_actions()


def test_novelty_is_not_an_llm_discharge_violation():
    """Law 6: `explore` never reaches the LLM generation seam, so novelty is not in the computed
    violation set (`llm_feed_action and not has_outcome_predicate`)."""
    spec = reg.DRIVE_REGISTRY["novelty"]
    assert spec.llm_feed_action is False
    violations = {n for n, s in reg.DRIVE_REGISTRY.items()
                  if s.llm_feed_action and not s.has_outcome_predicate}
    assert "novelty" not in violations


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
