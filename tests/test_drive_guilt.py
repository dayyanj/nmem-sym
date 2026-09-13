"""Phase-1 (Reference) — the `guilt` drive's standardized closed loop, regression-locked.

`_design/drives-feed-discharge-map.md` §5 marks guilt ✅ **closed** (accumulate-until-reckon):
its whole loop is deliberately event-free and self-contained, so this session's job is to VERIFY
the loop against the six Laws (§6) and lock each property so a future refactor can't silently
reopen it. The complementary modules stay authoritative for their slices — `test_affective.py`
(commission self-deception + reckon routing + repayment integrity) and `test_omission_guilt.py`
(perception-time damping + omission maturation); this module owns the **loop-standardization**
invariants: event-free intake, honest-0 discharge, the Law-1/6 seam, the absolute setpoint, and
the two CI guards' verdict for guilt.

The DB-bound genuine-discharge internals (`_do_reckon`'s honest re-reconcile + clawback restore)
are validated live, as reconcile is; here we exercise the no-op/failure edge and the drive wiring.
"""
import asyncio
import types

import pytest

from nmem_sym import config as sym_config
from nmem_sym import drive_registry as reg
from nmem_sym.concerns import Concern, concern_key
from nmem_sym.drives import DriveAccumulator, Intent
from nmem_sym.relief import RECKON, select_relief_action


# ── shared setup ───────────────────────────────────────────────────────────

def _affective_settings(monkeypatch, on=True):
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    monkeypatch.setattr(sym_config.settings, "drives_relief_engine", True)
    monkeypatch.setattr(sym_config.settings, "drives_affective_integrity", on)


GUILT = reg.DRIVE_REGISTRY["guilt"]


# ── the DriveSpec declares a closed, self-contained loop ─────────────────────

def test_guilt_spec_shape_is_the_closed_accumulate_until_reckon_loop():
    """The registry declaration matches §5's verdict: reckon relief, papered_over→reckon routing,
    no passive drift, gated on affective integrity."""
    assert GUILT.relief_action == RECKON and GUILT.legacy_action == RECKON
    assert GUILT.kind_relief == {"papered_over": RECKON}
    assert GUILT.passive_rate == 0.0                       # accrues only from self-deception
    assert GUILT.optional_flag == "drives_affective_integrity"
    # diffuse guilt AND an object-bound papered_over concern both route to reckon
    assert select_relief_action("guilt", None).action == RECKON
    c = Concern(drive="guilt", target_kind="papered_over", target_ref={"hypothesis_id": 1})
    assert select_relief_action("guilt", c).action == RECKON


def test_guilt_intake_is_event_free_self_deception_only():
    """Law 2 intake: guilt has NO event feed — it is never minted by an on_event delta, only by
    self-deception (commission `_self_deceive` / omission maturation) as a `papered_over` concern.
    So it must be absent from every generated event map and from passive drift."""
    assert GUILT.feeds == ()
    # no event contributes a diffuse delta to guilt …
    for event, rows in reg.build_event_pressure_map().items():
        assert all(drive != "guilt" for drive, _ in rows), f"{event} feeds guilt diffusely"
    # … no event mints a guilt concern …
    for event, spec in reg.build_event_concern_map().items():
        assert spec.drive != "guilt", f"{event} mints a guilt concern"
    # … no event resolves a guilt concern, and guilt has no passive drift.
    for event, (drive, _kind, _keys) in reg.build_event_concern_resolve().items():
        assert drive != "guilt", f"{event} resolves a guilt concern"
    assert "guilt" not in reg.build_passive_pressures()


# ── Law 6: reckon is LLM-free, and the seam is a pass-through for guilt ───────

def test_guilt_is_not_an_llm_feed_violation():
    """Law 6: `reckon` never reaches the vLLM generation seam (it re-reconciles existing rows), so
    guilt is neither flagged as an LLM feed nor a member of the guard's violation set."""
    assert GUILT.llm_feed_action is False
    violations = {name for name, s in reg.DRIVE_REGISTRY.items()
                  if s.llm_feed_action and not s.has_outcome_predicate}
    assert "guilt" not in violations


def test_guilt_discharge_authority_is_the_handler_not_the_seam():
    """§9.2/Law-1: guilt's discharge decision (did the re-reconcile resolve/accept, was the clawback
    residual retained) is DB-dependent, so it lives in `_do_reckon`, NOT the pure seam. The seam
    therefore registers NO predicate and passes the handler-reported strength through verbatim —
    every reachable consult is papered_over with a real concern, so a predicate could only be
    identity. This locks that deliberate choice (a future accidental predicate here would fail)."""
    assert GUILT.outcome_predicates == {}
    assert reg.outcome_predicate_for("guilt", "papered_over") is None
    c = Concern(drive="guilt", target_kind="papered_over", target_ref={"hypothesis_id": 1})
    # authorize_discharge is the single dispatch consult point — it must not alter guilt's strength
    for reported in (0.0, 0.37, 1.0):
        assert reg.authorize_discharge("guilt", "papered_over", reported, concern=c) == reported
    # a diffuse guilt firing (no target concern) is likewise verbatim
    assert reg.authorize_discharge("guilt", None, 0.0) == 0.0


# ── the absolute setpoint: uncapped, so the conscience can seize the wheel ────

def test_guilt_setpoint_is_uncapped_by_design(monkeypatch):
    """§7.3a absolute setpoint: guilt is intentionally uncapped (setpoint None ⇒ bounded only by
    max_pressure). Accumulated guilt MUST be able to out-compete the intrinsic drives to force a
    reckoning; a cap would let the agent escape its own clawback. Verified behaviourally: a guilt
    saturated with papered_over concerns reaches max_pressure, uncapped, in real arbitration."""
    assert GUILT.setpoint is None
    assert reg.setpoint_for("guilt") is None
    _affective_settings(monkeypatch, on=True)
    acc = DriveAccumulator()
    g = acc.drives["guilt"]
    maxp = g.params.max_pressure
    for i in range(20):
        acc.concerns.reinforce("guilt", "papered_over", {"h": i}, 1.0, "papered over", maxp)
    assert acc._arbitration_cap("guilt", g) == maxp             # no cap applied
    assert acc._total_pressure("guilt", g) == pytest.approx(maxp)  # can dominate arbitration
    # and it out-competes the two drives that DO have a setpoint cap today
    assert acc._total_pressure("guilt", g) > sym_config.settings.approach_novelty_setpoint


# ── discharge: genuine relief on real work, honest-0 on a no-op ──────────────

@pytest.mark.asyncio
async def test_guilt_fires_reckon_and_discharges_on_genuine_work(monkeypatch):
    """End-to-end drive wiring (no DB): a papered_over concern over threshold fires guilt → the
    reckon intent targets that concern → a handler doing real work (1.0) discharges it."""
    _affective_settings(monkeypatch, on=True)
    acc = DriveAccumulator()
    ref = {"hypothesis_id": 1, "_orig_kind": "hypothesis"}
    acc.concerns.reinforce("guilt", "papered_over", ref, 1.0, "papered over hypothesis", 3.0)
    key = concern_key("guilt", "papered_over", ref)
    fired = []

    async def handler(intent):
        if intent.action == RECKON:
            fired.append((intent.context.get("target") or {}).get("key"))
            acc.concerns.resolve(fired[-1])       # simulate _do_reckon facing + discharging it
            return 1.0
        return None

    acc.on_intent(handler)
    await acc.tick(dt=0.0)
    assert fired == [key]
    assert acc.concerns.get(key) is None          # genuinely discharged


@pytest.mark.asyncio
async def test_guilt_honest_zero_leaves_the_debt_intact(monkeypatch):
    """Law 5 failure path: when reckon does no real work (reports 0.0 — nothing faced / clawback
    not retained), the guilt concern is NOT discharged; the start payment is refunded so the debt
    persists at full pressure and re-fires. Self-deception can never be quieted for free."""
    _affective_settings(monkeypatch, on=True)
    acc = DriveAccumulator()
    ref = {"hypothesis_id": 2, "_orig_kind": "hypothesis"}
    acc.concerns.reinforce("guilt", "papered_over", ref, 1.0, "papered over hypothesis", 3.0)
    key = concern_key("guilt", "papered_over", ref)

    async def handler(intent):
        return 0.0 if intent.action == RECKON else None    # honest no-op

    acc.on_intent(handler)
    await acc.tick(dt=0.0)
    c = acc.concerns.get(key)
    assert c is not None and c.pressure == pytest.approx(1.0)   # debt intact, refunded


@pytest.mark.asyncio
async def test_reckon_handler_honest_zero_when_nothing_to_face():
    """The bridge handler's own honest-0: a `reckon` intent with no papered-over concern to face
    (e.g. a diffuse guilt firing) reports 0.0 — no phantom discharge (matches the Law-6 guard's
    no-op contract). Exercised through the real dispatch with a mock graph, no DB."""
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
    from test_bridge import make_mock_graph
    from nmem_sym.bridge import SymbolBridge

    prev = dict(concerns_enabled=sym_config.settings.concerns_enabled,
                honest=sym_config.settings.drives_honest_discharge,
                engine=sym_config.settings.drives_relief_engine,
                aff=sym_config.settings.drives_affective_integrity)
    try:
        sym_config.settings.concerns_enabled = True
        sym_config.settings.drives_honest_discharge = True
        sym_config.settings.drives_relief_engine = True
        sym_config.settings.drives_affective_integrity = True
        bridge = SymbolBridge(make_mock_graph())
        result = await bridge._handle_drive_intent(
            Intent(drive_name="guilt", action=RECKON, pressure=1.0))
        assert result == 0.0
    finally:
        sym_config.settings.concerns_enabled = prev["concerns_enabled"]
        sym_config.settings.drives_honest_discharge = prev["honest"]
        sym_config.settings.drives_relief_engine = prev["engine"]
        sym_config.settings.drives_affective_integrity = prev["aff"]


# ── Law 3: guilt is a closed loop, not a host-actuated open loop ─────────────

def test_guilt_is_not_a_host_actuated_open_loop():
    """Law 3: `reckon` does real in-repo work (re-reconcile + clawback), so guilt is NOT
    host-actuated and its action is not among the pure-0.0 host stubs the open-loop guard tracks."""
    assert GUILT.host_actuated is False
    assert RECKON not in reg.build_host_actuated_actions()


# ── §15.4 ferment liveness: an outstanding debt always becomes reckonable ────

def test_guilt_ferment_can_cross_the_drives_firing_threshold(monkeypatch):
    """The closed loop's liveness guarantee: a lone below-threshold guilt festers up to the ferment
    ceiling, which is configured ABOVE the guilt drive's firing threshold — so it eventually crosses
    and forces a reckoning rather than sitting unscheduled forever (an immortal, unpayable debt)."""
    _affective_settings(monkeypatch, on=True)
    acc = DriveAccumulator()                    # construction enforces ferment_ceiling > threshold
    g = acc.drives["guilt"]
    assert sym_config.settings.guilt_ferment_ceiling > g.params.threshold
    assert sym_config.settings.guilt_ferment_rate > 0.0
    key = concern_key("guilt", "papered_over", {"h": 1})
    acc.concerns.reinforce("guilt", "papered_over", {"h": 1}, 0.2, "lone debt", 3.0)  # < threshold
    for _ in range(5000):
        acc.concerns.decay_all(dt=1.0)          # festers up (durable, never decays away)
    c = acc.concerns.get(key)
    assert c is not None and c.pressure > g.params.threshold    # now reckonable
