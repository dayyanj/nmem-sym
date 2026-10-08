"""Metacognitive control (Level 4) — metacog.py.

Pure-mapping tests (compute_directive), bounded-actuator tests
(activation_params_for), fail-open gather, and the flag-gated resolver. Everything
defaults OFF; a disabled gate must be byte-identical to an un-gated call.
"""
import pytest

from nmem_sym import config as ccfg
from nmem_sym import metacog
from nmem_sym.activation import ActivationParams, QUERY_PARAMS
from nmem_sym.metacog import (
    ControlContext,
    ControlDirective,
    DeferAction,
    InputState,
    SelfSignals,
    activation_params_for,
    bind_directive,
    compute_directive,
    directive_for,
    gather_signals,
)


# ── compute_directive: pure mapping ──────────────────────────

def test_empty_signals_are_neutral_missing():
    d = compute_directive(SelfSignals(), ControlContext())
    assert d.input_state is InputState.MISSING
    assert d.deliberation == 0.0
    assert d.action is DeferAction.NONE
    assert not d.invoke_specialist
    assert d.decision_confidence == 0.0


def test_partial_signal_evidence_only_survives():
    # evidence alone is real self-state — must not be discarded as empty (codex P2)
    d = compute_directive(SelfSignals(evidence=1.0), ControlContext())
    assert d.input_state is InputState.OK
    assert d.evidence_sufficiency == 1.0
    assert d.decision_confidence > 0.0


def test_partial_signal_predicted_success_only_survives():
    d = compute_directive(SelfSignals(predicted_success=0.8), ControlContext())
    assert d.input_state is InputState.OK
    assert d.predicted_success == 0.8


def test_unfamiliar_high_stakes_gathers_evidence_not_specialist():
    # unfamiliar == MISSING evidence, NOT demonstrated weakness (codex B3)
    sig = SelfSignals(stance="unfamiliar", success_rate=0.0, evidence=0.1, known=False)
    d = compute_directive(sig, ControlContext(stakes=0.9))
    assert d.seek_corroboration is True
    assert d.action is DeferAction.CLARIFY
    assert d.invoke_specialist is False          # never on unfamiliarity


def test_demonstrated_weak_high_stakes_invokes_specialist_and_raises_deliberation():
    sig = SelfSignals(stance="weak", success_rate=0.2, evidence=1.0, known=True)
    d = compute_directive(sig, ControlContext(stakes=0.8))
    assert d.invoke_specialist is True
    assert d.deliberation > 0.0                  # weakness pushes deliberation up


def test_demonstrated_strong_lowers_deliberation():
    weak = compute_directive(
        SelfSignals(stance="weak", evidence=1.0, known=True, uncertainty_pressure=0.6),
        ControlContext(stakes=0.8),
    )
    strong = compute_directive(
        SelfSignals(stance="strong", evidence=1.0, known=True, uncertainty_pressure=0.6),
        ControlContext(stakes=0.8),
    )
    assert strong.deliberation < weak.deliberation


def test_weak_with_thin_evidence_moves_deliberation_less_than_solid_evidence():
    thin = compute_directive(
        SelfSignals(stance="weak", evidence=0.1, known=True), ControlContext())
    solid = compute_directive(
        SelfSignals(stance="weak", evidence=1.0, known=True), ControlContext())
    assert thin.deliberation < solid.deliberation   # evidence-weighted


def test_named_contradiction_under_coherence_pressure_seeks_corroboration():
    sig = SelfSignals(named_contradiction=True, coherence_pressure=0.5)
    d = compute_directive(sig, ControlContext(stakes=0.1))
    assert d.seek_corroboration is True


def test_pressures_raise_and_clamp_deliberation():
    sig = SelfSignals(uncertainty_pressure=5.0, ambiguity_ratio=5.0, recent_surprise=5.0)
    d = compute_directive(sig, ControlContext())
    assert d.deliberation == 1.0                 # clamped to [0,1]


def test_unfamiliar_low_stakes_does_not_clarify():
    sig = SelfSignals(stance="unfamiliar", evidence=0.1, known=False)
    d = compute_directive(sig, ControlContext(stakes=0.2))
    assert d.action is DeferAction.NONE
    assert d.seek_corroboration is False


# ── activation_params_for: bounded, per-call, immutable ──────

def test_zero_deliberation_equals_base():
    p = activation_params_for(ControlDirective(deliberation=0.0))
    assert p == QUERY_PARAMS                      # byte-identical to un-gated


def test_full_deliberation_is_bounded_by_ceilings():
    p = activation_params_for(ControlDirective(deliberation=1.0))
    assert p.max_hops == metacog._HOPS_CEILING            # +2 capped at 5
    assert p.threshold_scale == metacog._MIN_THRESHOLD_SCALE
    assert p.timeout_ms <= metacog._TIMEOUT_CEILING_MS
    assert p.max_hops > QUERY_PARAMS.max_hops             # it DID broaden


def test_out_of_range_deliberation_still_clamped():
    p = activation_params_for(ControlDirective(deliberation=99.0))
    assert p.max_hops <= metacog._HOPS_CEILING
    assert p.threshold_scale >= metacog._MIN_THRESHOLD_SCALE
    assert p.timeout_ms <= metacog._TIMEOUT_CEILING_MS


def test_no_accumulation_across_calls():
    d = ControlDirective(deliberation=0.8)
    first = activation_params_for(d)
    second = activation_params_for(d)
    assert first == second                        # frozen, per-call, no shared state


# ── emotion_activation_params: bounded affect broaden-on-top (T003/T004/T086) ──

from types import SimpleNamespace


def _emo(tendency, intensity, category="curiosity"):
    return SimpleNamespace(action_tendency=tendency, intensity=intensity, category=category)


def test_exploratory_emotion_broadens_bounded():
    # 'approach' (→ 'approach' strategy) lowers the firing threshold; full intensity is clamped
    # to the same floor as the deliberation gate, and never exceeds the hop ceiling.
    p = metacog.emotion_activation_params(_emo("approach", 1.0))
    assert p is not None
    assert p.threshold_scale < QUERY_PARAMS.threshold_scale        # broadened (lower threshold)
    assert p.threshold_scale >= metacog._MIN_THRESHOLD_SCALE       # clamped
    assert p.max_hops <= metacog._HOPS_CEILING
    # 'persist' (→ 'reappraise') also adds a hop.
    p2 = metacog.emotion_activation_params(_emo("persist", 1.0))
    assert p2.max_hops > QUERY_PARAMS.max_hops


def test_neutral_or_narrowing_emotion_requests_nothing():
    assert metacog.emotion_activation_params(_emo("consolidate", 1.0)) is None   # neutral tendency
    assert metacog.emotion_activation_params(_emo("avoid", 1.0)) is None          # narrowing → no broaden
    assert metacog.emotion_activation_params(_emo("approach", 0.0)) is None       # zero intensity


def test_emotion_broaden_scales_with_intensity():
    mild = metacog.emotion_activation_params(_emo("approach", 0.2))
    strong = metacog.emotion_activation_params(_emo("approach", 1.0))
    assert strong.threshold_scale < mild.threshold_scale          # stronger feeling broadens more


def test_emotion_broaden_is_fresh_per_call():
    a = metacog.emotion_activation_params(_emo("approach", 0.5))
    b = metacog.emotion_activation_params(_emo("approach", 0.5))
    assert a == b and a is not b                                  # frozen, no shared/accumulated state


def test_emotion_activation_mode_gated_by_emotion_enabled(monkeypatch):
    monkeypatch.setattr(ccfg.settings, "emotion_enabled", False, raising=False)
    monkeypatch.setattr(ccfg.settings, "emotion_activation_mode", "active", raising=False)
    assert metacog.emotion_activation_mode() == "off"             # emotion off forces off
    monkeypatch.setattr(ccfg.settings, "emotion_enabled", True, raising=False)
    assert metacog.emotion_activation_mode() == "active"


# ── activation_mode gate ─────────────────────────────────────

def test_mode_off_by_default(monkeypatch):
    monkeypatch.setattr(ccfg.settings, "metacog_enabled", False, raising=False)
    monkeypatch.setattr(ccfg.settings, "metacog_activation_mode", "active", raising=False)
    assert metacog.activation_mode() == "off"     # master off forces off


def test_mode_active_when_enabled(monkeypatch):
    monkeypatch.setattr(ccfg.settings, "metacog_enabled", True, raising=False)
    monkeypatch.setattr(ccfg.settings, "metacog_activation_mode", "active", raising=False)
    assert metacog.activation_mode() == "active"


def test_unknown_mode_resolves_off(monkeypatch):
    monkeypatch.setattr(ccfg.settings, "metacog_enabled", True, raising=False)
    monkeypatch.setattr(ccfg.settings, "metacog_activation_mode", "bogus", raising=False)
    assert metacog.activation_mode() == "off"


# ── gather_signals: fail-open async read ─────────────────────

class _Pool:
    def __init__(self, row=None, rows=None, raise_on=None):
        self._row = row              # fetchrow → competence
        self._rows = rows or []      # fetch → concern rows
        self._raise_on = raise_on

    async def fetchrow(self, sql, *args):
        if self._raise_on == "fetchrow":
            raise RuntimeError("boom")
        return self._row

    async def fetch(self, sql, *args):
        if self._raise_on == "fetch":
            raise RuntimeError("no such table")
        return self._rows


def _concern(drive, target_kind="node", pressure=0.5):
    return {"drive": drive, "target_kind": target_kind, "pressure": pressure}


@pytest.fixture
def _concerns_producer_on(monkeypatch):
    """Enable the concern producer flags so persisted signals are considered fresh."""
    for flag in ("drives_enabled", "concerns_enabled", "concern_persistence_enabled"):
        monkeypatch.setattr(ccfg.settings, flag, True, raising=False)


def _scoped_row(node_id=7, label="spwig", capability="",
                succ=8, fail=2, samples=10, sum_ts=8.0):
    return {"scope_node_id": node_id, "scope_label": label, "capability": capability,
            "success_count": succ, "failure_count": fail, "sample_size": samples,
            "sum_task_success": sum_ts}


@pytest.mark.asyncio
async def test_gather_signals_reads_scoped_competence(monkeypatch):
    monkeypatch.setattr(ccfg.settings, "metacog_scoped_competence_enabled", True, raising=False)
    sig = await gather_signals(
        _Pool(row=_scoped_row()),
        ControlContext(scope_node_id=7))
    assert sig.stance == "strong"
    assert sig.known is True
    assert sig.evidence == pytest.approx(0.5)     # 10 / CONFIDENT_N(20)


@pytest.mark.asyncio
async def test_gather_signals_skips_competence_without_scope_node(monkeypatch):
    monkeypatch.setattr(ccfg.settings, "metacog_scoped_competence_enabled", True, raising=False)
    # no scope_node_id → competence stays None (the activation gate has no learned node)
    sig = await gather_signals(_Pool(row=_scoped_row()), ControlContext())
    assert sig.stance is None


@pytest.mark.asyncio
async def test_gather_signals_reads_drive_pressure_and_named_contradiction(_concerns_producer_on):
    rows = [
        _concern("uncertainty", pressure=0.3),
        _concern("uncertainty", pressure=0.7),          # max wins
        _concern("coherence", "edge_pair", pressure=0.6),  # NAMED contradiction
    ]
    sig = await gather_signals(_Pool(rows=rows), ControlContext())
    assert sig.uncertainty_pressure == pytest.approx(0.7)
    assert sig.coherence_pressure == pytest.approx(0.6)
    assert sig.named_contradiction is True
    assert not sig.is_empty()


@pytest.mark.asyncio
async def test_coherence_on_plain_node_is_not_a_named_contradiction(_concerns_producer_on):
    rows = [_concern("coherence", "node", pressure=0.5)]
    sig = await gather_signals(_Pool(rows=rows), ControlContext())
    assert sig.coherence_pressure == pytest.approx(0.5)
    assert sig.named_contradiction is False


@pytest.mark.asyncio
async def test_producer_disabled_ignores_stale_concern_rows(monkeypatch):
    # Rows exist but drives/concerns/persistence are OFF → the read must not consume
    # stale pressure (codex P2). v1.0.0 defaults these on, so this test disables them explicitly.
    for f in ("drives_enabled", "concerns_enabled", "concern_persistence_enabled"):
        monkeypatch.setattr(ccfg.settings, f, False, raising=False)
    rows = [_concern("uncertainty", pressure=0.9)]
    sig = await gather_signals(_Pool(rows=rows), ControlContext())
    assert sig.uncertainty_pressure is None
    assert sig.is_empty()


@pytest.mark.asyncio
async def test_gather_signals_no_domain_no_concerns_is_neutral(monkeypatch):
    monkeypatch.setattr(ccfg.settings, "self_capability_enabled", True, raising=False)
    sig = await gather_signals(_Pool(), ControlContext())     # no domain, no rows
    assert sig.is_empty()


@pytest.mark.asyncio
async def test_gather_signals_failopen_on_competence_error(monkeypatch):
    monkeypatch.setattr(ccfg.settings, "metacog_scoped_competence_enabled", True, raising=False)
    sig = await gather_signals(
        _Pool(raise_on="fetchrow"), ControlContext(scope_node_id=7))
    assert sig.is_empty()                          # error → neutral, never raises


@pytest.mark.asyncio
async def test_gather_signals_failopen_on_missing_concerns_table():
    # symbol_concerns absent (concerns never enabled) → fetch raises → neutral
    sig = await gather_signals(_Pool(raise_on="fetch"), ControlContext())
    assert sig.uncertainty_pressure is None
    assert sig.is_empty()


# ── directive_for: composition, fail-open ────────────────────

class _RaisingPool:
    async def fetchrow(self, *a):
        raise RuntimeError("boom")

    async def fetch(self, *a):
        raise RuntimeError("boom")


@pytest.fixture
def _metacog_master_on(monkeypatch):
    monkeypatch.setattr(ccfg.settings, "metacog_enabled", True, raising=False)


@pytest.mark.asyncio
async def test_directive_for_composes_gather_and_compute(_metacog_master_on, _concerns_producer_on):
    rows = [_concern("uncertainty", pressure=0.8)]
    d = await directive_for(_Pool(rows=rows), ControlContext())
    assert d.input_state is InputState.OK
    assert d.deliberation > 0.0


@pytest.mark.asyncio
async def test_directive_for_master_off_is_disabled_even_with_live_signals(_concerns_producer_on, monkeypatch):
    # metacog_enabled defaults False; live concern producers + pressure MUST NOT leak a
    # directive through the host seam (codex 2a P2). No recommendation is bound.
    monkeypatch.setattr(ccfg.settings, "metacog_enabled", False, raising=False)
    rows = [_concern("uncertainty", pressure=0.8)]
    d = await directive_for(_Pool(rows=rows), ControlContext())
    assert d.input_state is InputState.DISABLED
    assert d.deliberation == 0.0
    assert bind_directive(d, frozenset({"reasoning_effort"})) == {}


@pytest.mark.asyncio
async def test_directive_for_failopen_is_neutral_error(_metacog_master_on):
    # With metacog ON, if gather raises past its own guards directive_for stays neutral.
    d = await directive_for(_RaisingPool(), ControlContext())
    assert d.input_state in (InputState.MISSING, InputState.ERROR)
    assert d.deliberation == 0.0


# ── bind_directive: abstract → host levers, actuator-filtered ─

_ALL = frozenset({"reasoning_effort", "model_tier", "retrieval", "defer"})


def test_bind_neutral_directive_is_empty():
    assert bind_directive(ControlDirective.neutral(InputState.MISSING), _ALL) == {}


def test_bind_bare_neutral_is_empty():
    # bare neutral() must NOT recommend anything (default state is non-OK) — else it
    # would emit 'low' and downgrade host effort (codex 2a should-fix).
    assert bind_directive(ControlDirective.neutral(), {"reasoning_effort"}) == {}


def test_bind_no_actuators_is_empty():
    d = ControlDirective(deliberation=0.9, input_state=InputState.OK)
    assert bind_directive(d, frozenset()) == {}      # host honours nothing → no-op


def _delib(**kw):
    # a directive carrying a real DELIBERATION-bearing signal (provenance), so bind_directive
    # emits reasoning_effort (§21.6 P2-6: it now requires such a signal, not just input_state OK)
    kw.setdefault("provenance", {"uncertainty_pressure": kw.get("deliberation", 0.0)})
    kw.setdefault("input_state", InputState.OK)
    return ControlDirective(**kw)


def test_bind_deliberation_bands():
    assert bind_directive(_delib(deliberation=0.9),
                          {"reasoning_effort"})["reasoning_effort"] == "high"
    assert bind_directive(_delib(deliberation=0.5),
                          {"reasoning_effort"})["reasoning_effort"] == "medium"
    assert bind_directive(_delib(deliberation=0.1),
                          {"reasoning_effort"})["reasoning_effort"] == "low"


def test_bind_novelty_only_does_not_recommend_reasoning_effort():
    """§21.6 P2-6: a novelty-only directive (input_state OK, deliberation 0, exploration_breadth>0)
    must NOT recommend reasoning_effort — that would silently downgrade the host to 'low'."""
    d = ControlDirective(deliberation=0.0, exploration_breadth=0.8, input_state=InputState.OK,
                         provenance={"novelty_pressure": 0.8})
    assert bind_directive(d, {"reasoning_effort", "model_tier"}) == {}


def test_bind_only_includes_declared_actuators():
    d = ControlDirective(deliberation=0.9, invoke_specialist=True,
                         seek_corroboration=True, action=DeferAction.CLARIFY,
                         input_state=InputState.OK)
    # host only honours model_tier + defer
    rec = bind_directive(d, {"model_tier", "defer"})
    assert rec == {"model_tier": "escalate", "defer_action": "clarify"}
    assert "reasoning_effort" not in rec and "pre_answer_retrieval" not in rec


def test_bind_full_set():
    d = _delib(deliberation=0.9, invoke_specialist=True,
               seek_corroboration=True, action=DeferAction.CLARIFY)
    rec = bind_directive(d, _ALL)
    assert rec == {"reasoning_effort": "high", "model_tier": "escalate",
                   "pre_answer_retrieval": True, "defer_action": "clarify"}


# ── SymbolBridge.control_recommendations (step 2b seam) ──────

from unittest.mock import AsyncMock                     # noqa: E402
from tests.test_bridge import make_mock_graph          # noqa: E402
from nmem_sym.bridge import SymbolBridge                # noqa: E402


@pytest.mark.asyncio
async def test_bridge_control_recs_master_off_is_empty(monkeypatch):
    monkeypatch.setattr(ccfg.settings, "metacog_enabled", False, raising=False)
    bridge = SymbolBridge(make_mock_graph())
    rec = await bridge.control_recommendations({"actuators": ["reasoning_effort"]})
    assert rec == {}                                    # master off → no gating


@pytest.mark.asyncio
async def test_bridge_control_recs_binds_from_live_pressure(
        _metacog_master_on, _concerns_producer_on, monkeypatch):
    monkeypatch.setattr(ccfg.settings, "metacog_recommend_mode", "active", raising=False)
    graph = make_mock_graph()
    graph.pool.fetch = AsyncMock(
        return_value=[{"drive": "uncertainty", "target_kind": "node", "pressure": 0.9}])
    bridge = SymbolBridge(graph)
    rec = await bridge.control_recommendations({"actuators": ["reasoning_effort"]})
    assert rec.get("reasoning_effort") in ("low", "medium", "high")


@pytest.mark.asyncio
async def test_bridge_control_recs_failopen_to_empty(_metacog_master_on, monkeypatch):
    monkeypatch.setattr(ccfg.settings, "metacog_recommend_mode", "active", raising=False)
    graph = make_mock_graph()
    graph.pool.fetch = AsyncMock(side_effect=RuntimeError("boom"))
    graph.pool.fetchrow = AsyncMock(side_effect=RuntimeError("boom"))
    bridge = SymbolBridge(graph)
    # signals fail-open to neutral inside directive_for → bind → {}
    rec = await bridge.control_recommendations({"actuators": ["reasoning_effort"]})
    assert rec == {}


# ── recommend_mode resolver + control_recommendations gate ───

def test_recommend_mode_off_by_default(monkeypatch):
    monkeypatch.setattr(ccfg.settings, "metacog_enabled", False, raising=False)
    monkeypatch.setattr(ccfg.settings, "metacog_recommend_mode", "active", raising=False)
    assert metacog.recommend_mode() == "off"        # master off forces off


def test_recommend_mode_active_when_enabled(monkeypatch):
    monkeypatch.setattr(ccfg.settings, "metacog_enabled", True, raising=False)
    monkeypatch.setattr(ccfg.settings, "metacog_recommend_mode", "active", raising=False)
    assert metacog.recommend_mode() == "active"


@pytest.mark.asyncio
async def test_bridge_control_recs_mode_gate(_metacog_master_on, _concerns_producer_on, monkeypatch):
    graph = make_mock_graph()
    graph.pool.fetch = AsyncMock(
        return_value=[{"drive": "uncertainty", "target_kind": "node", "pressure": 0.9}])
    bridge = SymbolBridge(graph)
    ctx = {"actuators": ["reasoning_effort"]}
    # off → {} even with live pressure
    monkeypatch.setattr(ccfg.settings, "metacog_recommend_mode", "off", raising=False)
    assert await bridge.control_recommendations(ctx) == {}
    # canary → observe only, {} returned (host applies nothing)
    monkeypatch.setattr(ccfg.settings, "metacog_recommend_mode", "canary", raising=False)
    assert await bridge.control_recommendations(ctx) == {}
    # active → recs returned
    monkeypatch.setattr(ccfg.settings, "metacog_recommend_mode", "active", raising=False)
    rec = await bridge.control_recommendations(ctx)
    assert rec.get("reasoning_effort") in ("low", "medium", "high")


# ── canary sampler (tick observer) ───────────────────────────

@pytest.mark.asyncio
async def test_metacog_canary_sample_logs_on_pressure(_metacog_master_on, _concerns_producer_on, caplog):
    import logging
    graph = make_mock_graph()
    graph.pool.fetch = AsyncMock(
        return_value=[{"drive": "uncertainty", "target_kind": "node", "pressure": 0.9}])
    bridge = SymbolBridge(graph)
    with caplog.at_level(logging.INFO):
        await bridge._metacog_canary_sample()
    assert "metacog canary" in caplog.text          # deliberation>0 → logs


@pytest.mark.asyncio
async def test_metacog_canary_sample_master_off_is_silent(monkeypatch, caplog):
    import logging
    monkeypatch.setattr(ccfg.settings, "metacog_enabled", False, raising=False)
    bridge = SymbolBridge(make_mock_graph())
    with caplog.at_level(logging.INFO):
        await bridge._metacog_canary_sample()
    assert "metacog canary" not in caplog.text      # master off → no observation


@pytest.mark.asyncio
async def test_metacog_canary_sample_dedups_identical(_metacog_master_on, _concerns_producer_on, caplog):
    import logging
    graph = make_mock_graph()
    graph.pool.fetch = AsyncMock(
        return_value=[{"drive": "uncertainty", "target_kind": "node", "pressure": 0.9}])
    bridge = SymbolBridge(graph)
    with caplog.at_level(logging.INFO):
        await bridge._metacog_canary_sample()       # logs (first)
        await bridge._metacog_canary_sample()       # identical → suppressed
        await bridge._metacog_canary_sample()       # identical → suppressed
    assert caplog.text.count("metacog canary") == 1  # only the change is logged


# ── EVAL-ONLY per-request arm control (design §16.7) ─────────
from nmem_sym.metacog import (                             # noqa: E402
    arm_recommendations, eval_enabled, _only_uncertainty,
    _validate_competence_override, _parse_fixed_level,
)

_RE = frozenset({"reasoning_effort"})


@pytest.fixture
def _eval_on(monkeypatch):
    monkeypatch.setattr(ccfg.settings, "metacog_enabled", True, raising=False)
    monkeypatch.setattr(ccfg.settings, "metacog_eval_enabled", True, raising=False)


def _inject_signals(monkeypatch, signals):
    async def _fake(pool, ctx, **kw):        # accept live_concerns= kwarg (§18.8 fix A)
        return signals
    monkeypatch.setattr(metacog, "gather_signals", _fake)


def test_eval_enabled_requires_both_flags(monkeypatch):
    monkeypatch.setattr(ccfg.settings, "metacog_enabled", True, raising=False)
    monkeypatch.setattr(ccfg.settings, "metacog_eval_enabled", False, raising=False)
    assert eval_enabled() is False
    monkeypatch.setattr(ccfg.settings, "metacog_eval_enabled", True, raising=False)
    assert eval_enabled() is True
    monkeypatch.setattr(ccfg.settings, "metacog_enabled", False, raising=False)
    assert eval_enabled() is False               # eval never supersedes the master (P1-4)


def test_only_uncertainty_is_a_positive_whitelist():
    s = SelfSignals(stance="strong", success_rate=0.9, evidence=0.8, known=True,
                    uncertainty_pressure=0.6, coherence_pressure=0.5,
                    named_contradiction=True, ambiguity_ratio=0.4,
                    predicted_success=0.7, recent_surprise=0.3)
    u = _only_uncertainty(s)
    assert u.uncertainty_pressure == 0.6
    assert u.predicted_success is None           # the P3-10 leak a replace(...) missed
    assert u.stance is None and u.known is None and u.coherence_pressure is None
    assert u.named_contradiction is False


@pytest.mark.parametrize("ov", [
    None, "notadict", {}, {"stance": "strong"},
    {"stance": "bogus", "known": True, "success_rate": 0.5, "evidence": 0.5},
    {"stance": "strong", "known": "yes", "success_rate": 0.5, "evidence": 0.5},   # known not bool
    {"stance": "strong", "known": True, "success_rate": 1.5, "evidence": 0.5},    # out of range
    {"stance": "strong", "known": True, "success_rate": float("nan"), "evidence": 0.5},
    {"stance": "strong", "known": True, "success_rate": True, "evidence": 0.5},   # bool not number
])
def test_validate_competence_override_rejects_malformed(ov):
    assert _validate_competence_override(ov) is None


def test_validate_competence_override_accepts_valid():
    comp = _validate_competence_override(
        {"stance": "weak", "known": True, "success_rate": 0.2, "evidence": 0.9})
    assert comp == {"stance": "weak", "known": True, "success_rate": 0.2, "evidence": 0.9}


def test_parse_fixed_level():
    assert _parse_fixed_level("fixed:medium") == "medium"
    assert _parse_fixed_level("fixed:garbage") is None
    assert _parse_fixed_level("on") is None


@pytest.mark.asyncio
async def test_arm_off_returns_empty_but_records_baseline(monkeypatch):
    _inject_signals(monkeypatch, SelfSignals(uncertainty_pressure=0.9))
    out = await arm_recommendations(None, ControlContext(actuators=_RE), "off")
    assert out.recs == {} and out.status == "off"
    assert out.audit["baseline_signals"]["uncertainty_pressure"] == 0.9   # covariate present


@pytest.mark.asyncio
async def test_arm_fixed_applies_constant_level(monkeypatch):
    _inject_signals(monkeypatch, SelfSignals(uncertainty_pressure=0.0))
    out = await arm_recommendations(None, ControlContext(actuators=_RE), "fixed:medium")
    assert out.recs == {"reasoning_effort": "medium"} and out.status == "applied"


@pytest.mark.asyncio
async def test_arm_fixed_without_actuator_is_off(monkeypatch):
    _inject_signals(monkeypatch, SelfSignals(uncertainty_pressure=0.0))
    out = await arm_recommendations(None, ControlContext(actuators=frozenset()), "fixed:medium")
    assert out.recs == {} and out.status == "off"


@pytest.mark.asyncio
async def test_arm_fixed_garbage_level_rejected(monkeypatch):
    _inject_signals(monkeypatch, SelfSignals(uncertainty_pressure=0.0))
    out = await arm_recommendations(None, ControlContext(actuators=_RE), "fixed:garbage")
    assert out.recs == {} and out.status == "rejected"


@pytest.mark.asyncio
async def test_arm_unknown_is_rejected_not_applied(monkeypatch):
    _inject_signals(monkeypatch, SelfSignals(uncertainty_pressure=0.9))
    out = await arm_recommendations(None, ControlContext(actuators=_RE), "make_me_a_sandwich")
    assert out.recs == {} and out.status == "rejected"      # never falls through to production


@pytest.mark.asyncio
async def test_arm_on_high_uncertainty_thinks(monkeypatch):
    _inject_signals(monkeypatch, SelfSignals(uncertainty_pressure=1.0))   # delib = 0.5·1.0
    out = await arm_recommendations(None, ControlContext(actuators=_RE), "on")
    assert out.status == "applied"
    assert out.recs.get("reasoning_effort") == "medium"
    assert out.audit["directive"]["deliberation"] == pytest.approx(0.5)


@pytest.mark.asyncio
async def test_arm_on_equals_uncertainty_only_on_current_wiring(monkeypatch):
    # codex P1-1 regression guard: with only uncertainty available, the full controller and
    # the uncertainty-only ablation are IDENTICAL. C14 needs competence threaded (Phase 3).
    _inject_signals(monkeypatch, SelfSignals(uncertainty_pressure=0.8))
    on = await arm_recommendations(None, ControlContext(actuators=_RE), "on")
    uo = await arm_recommendations(None, ControlContext(actuators=_RE), "uncertainty_only")
    assert on.recs == uo.recs
    assert on.audit["directive"]["deliberation"] == uo.audit["directive"]["deliberation"]


@pytest.mark.asyncio
async def test_arm_uncertainty_only_ignores_competence(monkeypatch):
    # strong demonstrated competence LOWERS deliberation under `on`; the ablation ignores it
    _inject_signals(monkeypatch, SelfSignals(uncertainty_pressure=1.0, stance="strong",
                                             known=True, evidence=1.0))
    on = await arm_recommendations(None, ControlContext(actuators=_RE), "on")
    uo = await arm_recommendations(None, ControlContext(actuators=_RE), "uncertainty_only")
    assert on.audit["directive"]["deliberation"] == pytest.approx(0.1)   # 0.5 - 0.4·1.0
    assert uo.audit["directive"]["deliberation"] == pytest.approx(0.5)


@pytest.mark.asyncio
async def test_arm_competence_shuffled_applies_override(monkeypatch):
    _inject_signals(monkeypatch, SelfSignals(uncertainty_pressure=1.0))
    ov = {"stance": "strong", "known": True, "success_rate": 0.9, "evidence": 1.0}
    out = await arm_recommendations(None, ControlContext(actuators=_RE),
                                    "competence_shuffled", competence_override=ov)
    assert out.status == "applied"
    assert out.audit["directive"]["deliberation"] == pytest.approx(0.1)   # 0.5 - 0.4·1.0


@pytest.mark.asyncio
async def test_arm_competence_shuffled_malformed_override_rejected(monkeypatch):
    _inject_signals(monkeypatch, SelfSignals(uncertainty_pressure=1.0))
    out = await arm_recommendations(None, ControlContext(actuators=_RE),
                                    "competence_shuffled", competence_override={"stance": "nope"})
    assert out.recs == {} and out.status == "rejected"


@pytest.mark.asyncio
async def test_arm_recommendations_failopen(monkeypatch):
    async def _boom(pool, ctx, **kw):
        raise RuntimeError("db down")
    monkeypatch.setattr(metacog, "gather_signals", _boom)
    out = await arm_recommendations(None, ControlContext(actuators=_RE), "on")
    assert out.recs == {} and out.status == "error"


@pytest.mark.asyncio
async def test_bridge_arm_path_returns_sentinel_under_eval(_eval_on, monkeypatch):
    _inject_signals(monkeypatch, SelfSignals(uncertainty_pressure=1.0))
    bridge = SymbolBridge(make_mock_graph())
    out = await bridge.control_recommendations(
        {"agent_id": "agent_a", "task": "x", "actuators": ["reasoning_effort"], "arm": "on"})
    assert out["__metacog_arm__"] is True
    assert out["recs"].get("reasoning_effort") == "medium"
    assert out["audit"]["arm"] == "on"
    assert out["audit"]["baseline_signals"]["uncertainty_pressure"] == 1.0


@pytest.mark.asyncio
async def test_bridge_arm_ignored_when_eval_off(_metacog_master_on, monkeypatch):
    # master ON but eval OFF → arm is IGNORED; env-gated path (recommend_mode off → {}).
    monkeypatch.setattr(ccfg.settings, "metacog_eval_enabled", False, raising=False)
    monkeypatch.setattr(ccfg.settings, "metacog_recommend_mode", "off", raising=False)
    bridge = SymbolBridge(make_mock_graph())
    out = await bridge.control_recommendations(
        {"agent_id": "agent_a", "task": "x", "actuators": ["reasoning_effort"], "arm": "on"})
    assert out == {}                    # not a sentinel dict — arm silently ignored


# ── Phase 3 / 2c: scoped-competence writer core (§18.1) ──────
import nmem_sym.episodes as _episodes           # noqa: E402
import nmem_sym.capability as _capability        # noqa: E402


@pytest.fixture
def _scoped_writer_on(monkeypatch):
    # Legacy scoped-writer path: competence_axis graduated default-on 2026-10-08 and suppresses it,
    # so pin it off to exercise the pre-axis writer these tests assert on.
    monkeypatch.setattr(ccfg.settings, "competence_axis", False, raising=False)
    monkeypatch.setattr(ccfg.settings, "metacog_scoped_competence_enabled", True, raising=False)
    monkeypatch.setattr(ccfg.settings, "self_capability_enabled", True, raising=False)


def _patch_outcome_sinks(monkeypatch):
    """Capture the episode forward + the scoped write; returns (episode_calls, scoped_calls)."""
    ep, sc = [], []

    async def fake_episode(pool, **kwargs):
        ep.append(kwargs)
        return 123

    async def fake_scoped(pool, **kwargs):
        sc.append(kwargs)
        return True

    monkeypatch.setattr(_episodes, "record_action_outcome", fake_episode)
    monkeypatch.setattr(_capability, "record_scoped_capability_outcome", fake_scoped)
    return ep, sc


@pytest.mark.asyncio
async def test_scoped_writer_pops_scope_and_writes_readers_key(_scoped_writer_on, monkeypatch):
    ep, sc = _patch_outcome_sinks(monkeypatch)
    graph = make_mock_graph()
    bridge = SymbolBridge(graph)
    bridge._agent_id = "agent_a"
    await bridge.record_action_outcome(
        scope_node_id=7, action_type="answer",
        status="success", utility={"task_success": 0.9})
    # §12.1 #1: scope_node_id must be POPPED before the episode forward (else TypeError).
    assert "scope_node_id" not in ep[0]
    assert ep[0]["action_type"] == "answer"
    # §12.3 #2: scoped write uses the reader's exact key — the learned node + capability='' + agent_id.
    assert len(sc) == 1
    assert sc[0]["scope_node_id"] == 7
    assert sc[0]["capability"] == "" and sc[0]["agent_id"] == "agent_a"
    assert sc[0]["success"] is True and sc[0]["task_success"] == 0.9


@pytest.mark.asyncio
async def test_scoped_writer_skipped_without_scope(_scoped_writer_on, monkeypatch):
    ep, sc = _patch_outcome_sinks(monkeypatch)
    bridge = SymbolBridge(make_mock_graph())
    await bridge.record_action_outcome(action_type="answer", status="success")
    assert ep and not sc            # no venture/domain → coarse-only, no scoped row


@pytest.mark.asyncio
async def test_scoped_writer_skipped_when_flag_off(monkeypatch):
    monkeypatch.setattr(ccfg.settings, "metacog_scoped_competence_enabled", False, raising=False)
    ep, sc = _patch_outcome_sinks(monkeypatch)
    bridge = SymbolBridge(make_mock_graph())
    await bridge.record_action_outcome(
        venture="acme", domain="architecture", action_type="answer", status="success")
    assert ep and not sc            # flag off → byte-identical to before (no scoped write)


@pytest.mark.asyncio
async def test_scoped_writer_skips_blocked_status(_scoped_writer_on, monkeypatch):
    ep, sc = _patch_outcome_sinks(monkeypatch)
    bridge = SymbolBridge(make_mock_graph())
    await bridge.record_action_outcome(
        venture="acme", domain="architecture", action_type="answer", status="blocked")
    assert not sc                   # 'blocked' is not an attempt — excluded (§12.3 #4)


# ── §18.8 fix A: live-concern-signal source for the controller ──
class _FakeStore:
    def __init__(self, unc, coh, named):
        self._s = (unc, coh, named)
    def concern_signals(self):
        return self._s


@pytest.mark.asyncio
async def test_gather_signals_reads_live_concerns_when_enabled(monkeypatch):
    monkeypatch.setattr(ccfg.settings, "metacog_live_concern_signals", True, raising=False)
    sig = await gather_signals(_Pool(), ControlContext(),
                               live_concerns=_FakeStore(0.9, 0.3, True))
    assert sig.uncertainty_pressure == pytest.approx(0.9)
    assert sig.coherence_pressure == pytest.approx(0.3)
    assert sig.named_contradiction is True


@pytest.mark.asyncio
async def test_gather_signals_ignores_live_when_flag_off(_concerns_producer_on, monkeypatch):
    # flag off → read the PERSISTED table (byte-identical), NOT the live store
    monkeypatch.setattr(ccfg.settings, "metacog_live_concern_signals", False, raising=False)
    rows = [_concern("uncertainty", pressure=0.7)]
    sig = await gather_signals(_Pool(rows=rows), ControlContext(),
                               live_concerns=_FakeStore(0.1, 0.1, False))
    assert sig.uncertainty_pressure == pytest.approx(0.7)     # DB value; live ignored


@pytest.mark.asyncio
async def test_gather_signals_live_none_falls_back_to_db(_concerns_producer_on, monkeypatch):
    # flag ON but no live store supplied → still the DB path (byte-identical)
    monkeypatch.setattr(ccfg.settings, "metacog_live_concern_signals", True, raising=False)
    rows = [_concern("uncertainty", pressure=0.4)]
    sig = await gather_signals(_Pool(rows=rows), ControlContext(), live_concerns=None)
    assert sig.uncertainty_pressure == pytest.approx(0.4)


@pytest.mark.asyncio
async def test_directive_for_uses_live_concerns(_metacog_master_on, monkeypatch):
    monkeypatch.setattr(ccfg.settings, "metacog_live_concern_signals", True, raising=False)
    d = await directive_for(_Pool(), ControlContext(), live_concerns=_FakeStore(1.0, None, False))
    assert d.input_state is InputState.OK
    assert d.deliberation > 0.0        # live uncertainty drove deliberation


# ── §21 novelty → exploration_breadth (the falsification-harness substrate) ──

def test_novelty_only_signal_is_not_empty_and_sets_breadth():
    s = SelfSignals(novelty_pressure=0.8)
    assert not s.is_empty()                     # §21.6 P2-7: novelty-only must not read as empty
    d = compute_directive(s, ControlContext())
    assert d.input_state is InputState.OK
    assert d.deliberation == 0.0                # novelty does NOT touch deliberation
    assert d.exploration_breadth == pytest.approx(0.8)   # W_NOVELTY=1.0
    assert "novelty_pressure" in d.provenance
    # and it must NOT carry a deliberation-bearing provenance key → no reasoning_effort
    assert bind_directive(d, {"reasoning_effort"}) == {}


def test_activation_gate_deepens_on_novelty_alone():
    """max(deliberation, exploration_breadth): novelty-only (deliberation 0) still expands
    the activation gate — the whole point of the §21 pivot."""
    d = compute_directive(SelfSignals(novelty_pressure=0.9), ControlContext())
    p = activation_params_for(d)
    assert p.max_hops > QUERY_PARAMS.max_hops            # novelty broadened the search
    assert p.threshold_scale < QUERY_PARAMS.threshold_scale


def test_novelty_varies_hops_across_range():
    """0.61 vs 0.90 novelty give different depth (allocatable), unlike a flat signal."""
    lo = activation_params_for(compute_directive(SelfSignals(novelty_pressure=0.61), ControlContext()))
    hi = activation_params_for(compute_directive(SelfSignals(novelty_pressure=0.90), ControlContext()))
    assert hi.max_hops >= lo.max_hops
    assert hi.max_hops == QUERY_PARAMS.max_hops + 2 and lo.max_hops == QUERY_PARAMS.max_hops + 1


def test_deliberation_still_wins_when_higher():
    """Union: a higher deliberation masks novelty (documented coupling, §21.6 P2-6)."""
    d = ControlDirective(deliberation=0.9, exploration_breadth=0.2, input_state=InputState.OK)
    assert activation_params_for(d).max_hops == activation_params_for(
        ControlDirective(deliberation=0.9, input_state=InputState.OK)).max_hops


def test_bind_legacy_directive_without_provenance_still_binds():
    """§21.6 P2-3: the reasoning_effort confinement touches NOVELTY-only directives only.
    A non-novelty OK directive (even with empty provenance) keeps legacy binding."""
    d = ControlDirective(deliberation=0.9, input_state=InputState.OK)   # no provenance, no novelty
    assert bind_directive(d, {"reasoning_effort"})["reasoning_effort"] == "high"
    # a genuine uncertainty=0 reading still binds 'low' (legacy), because it's not novelty-only
    d0 = ControlDirective(deliberation=0.0, input_state=InputState.OK,
                          provenance={"uncertainty_pressure": 0.0})
    assert bind_directive(d0, {"reasoning_effort"})["reasoning_effort"] == "low"
