"""Communication drive — the host-actuated expression loop (Phase-1, drives-feed-discharge-map.md
§5 + §9.2 "Host-actuated" session, communication slice).

communication is **host-actuated by design** (desire-to-communicate.md: *"communication is an
actuator, not a drive"* — decision #2: *relief binds to the response, not to sending*). Its full
loop, and what this module proves:

  • INTAKE — external sensor events (communication.success/failure, recognition.known_object,
    grounding.new) reach `on_event` on the LIVE feed_event channel and move the drive's diffuse
    pressure. It mints NO concerns (all feeds are diffuse deltas) — correct for a diffuse
    host-actuated drive, so there is no concern-minting to repair.
  • DISCHARGE (honest-0 stub) — the built-in `communicate` handler only emits viz and reports
    0.0 under honest discharge: firing/sending is a FEED, never a discharge (Law 1/6). The need
    survives and re-fires until the host does real work.
  • GENUINE DISCHARGE — the ONLY real relief is the host reporting a real outcome via
    `discharge()` / `discharge_drive()` / `record_comms_response()` (the response landing is the
    observable source-state transition). `record_comms_response`'s three effects are covered in
    test_comms_return_loop.py; here we prove the drive-relief half for communication.
  • SETPOINT (Law 3) — with no in-repo discharge, an uncapped communication drive fed by external
    sensor events could dominate the arbiter on pressure it can't relieve itself. Its absolute
    setpoint caps arbitration JUST above threshold so it can SIGNAL (fire, be host-discharged) but
    never DOMINATE a drive with real intrinsic pressure.
  • NO LLM DISCHARGE / NO BACKOFF — `communicate` never reaches the vLLM seam, and the host path
    (not a deterministic seam predicate) re-earns discharge, so the drive declares no
    OutcomePredicate and no BackoffPolicy. The (drive, target_kind=None) diffuse path returns the
    host-reported strength verbatim.
"""
import pytest
from unittest.mock import AsyncMock

from nmem_sym import config as sym_config
from nmem_sym import drive_registry as reg
from nmem_sym.drives import (
    DriveAccumulator, Intent, DRIVE_ACTIONS, HOST_ACTUATED_ACTIONS,
)
from nmem_sym.relief import DRIVE_DEFAULT_RELIEF
from nmem_sym.bridge import SymbolBridge

from tests.test_bridge import make_mock_graph


@pytest.fixture
def enabled(monkeypatch):
    """Construct the optional communication drive (off by default)."""
    monkeypatch.setattr(sym_config.settings, "communication_drive_enabled", True)


# ── Construction + routing ───────────────────────────────────────────────────

def test_communication_drive_absent_by_default(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "communication_drive_enabled", False)
    assert "communication" not in DriveAccumulator().drives


def test_communication_drive_present_when_enabled(enabled):
    acc = DriveAccumulator()
    assert "communication" in acc.drives
    assert acc.drives["communication"].params.threshold == pytest.approx(0.8)


def test_communication_routes_to_the_host_actuated_stub():
    assert DRIVE_ACTIONS.get("communication") == "communicate"
    assert DRIVE_DEFAULT_RELIEF.get("communication") == "communicate"
    assert "communicate" in HOST_ACTUATED_ACTIONS
    spec = reg.DRIVE_REGISTRY["communication"]
    assert spec.host_actuated is True


# ── INTAKE: external sensor feeds reach on_event on a live channel ────────────

@pytest.mark.parametrize("event,delta", [
    ("communication.failure", 0.1),        # a failed exchange → more pressure to express
    ("recognition.known_object", 0.1),     # a namable object present → want to name it
    ("grounding.new", 0.05),               # a freshly grounded concept → want to use it
])
def test_intake_events_raise_communication_pressure(enabled, event, delta):
    acc = DriveAccumulator()
    drive = acc.drives["communication"]
    drive.pressure = 0.5                    # set AFTER construction; on_event settles ~0 drift
    acc.on_event({"type": event, "data": {}})
    assert drive.pressure == pytest.approx(0.5 + delta, abs=1e-3)


def test_communication_success_relieves_pressure(enabled):
    """A successful exchange (the sensor's positive feed) reduces the drive — a live relief feed."""
    acc = DriveAccumulator()
    drive = acc.drives["communication"]
    drive.pressure = 1.0
    acc.on_event({"type": "communication.success", "data": {}})
    assert drive.pressure == pytest.approx(1.0 - 0.3, abs=1e-3)


def test_intake_is_inert_when_drive_absent(monkeypatch):
    """The feeds are external-only: with the drive not constructed, on_event silently skips them
    (no KeyError) — they are correct-by-design external-sensor feeds, not a dormant in-repo path."""
    monkeypatch.setattr(sym_config.settings, "communication_drive_enabled", False)
    acc = DriveAccumulator()
    acc.on_event({"type": "communication.failure", "data": {}})   # must not raise
    assert "communication" not in acc.drives


def test_communication_mints_no_concerns():
    """All communication feeds are diffuse deltas — it is a diffuse host-actuated drive, so there
    is no object-bound concern minting to repair (contrast coherence/competence)."""
    spec = reg.DRIVE_REGISTRY["communication"]
    assert all(f.concern is None for f in spec.feeds)


# ── DISCHARGE: the stub is honest-0 (send is a feed, never a discharge) ───────

@pytest.mark.asyncio
async def test_communicate_stub_discharges_zero(monkeypatch):
    """The built-in handler only emits viz; under honest discharge it reports 0.0 — the act of
    firing/sending must NOT discharge the pressure it never satisfied (Law 1/6)."""
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    bridge = SymbolBridge(make_mock_graph())
    result = await bridge._handle_drive_intent(
        Intent(drive_name="communication", action="communicate", pressure=1.0))
    assert result == 0.0


# ── GENUINE DISCHARGE: only a host-reported outcome relieves the drive ────────

@pytest.mark.asyncio
async def test_host_discharge_relieves_communication(enabled):
    """`discharge()` (the host reporting real outward work / a landed response) is the ONLY genuine
    relief — proportional to the reported strength."""
    start = 1.0
    acc = DriveAccumulator()
    drive = acc.drives["communication"]
    drive.pressure = start
    ok = await acc.discharge("communication", outcome_strength=0.8)
    assert ok is True
    assert drive.pressure < start                  # host response reduced it


@pytest.mark.asyncio
async def test_host_zero_outcome_does_not_relieve(enabled):
    """An ignored utterance (score 0) relieves nothing — relief binds to the response, not the send."""
    acc = DriveAccumulator()
    drive = acc.drives["communication"]
    drive.pressure = 1.0
    await acc.discharge("communication", outcome_strength=0.0)
    assert drive.pressure == pytest.approx(1.0, abs=1e-3)


@pytest.mark.asyncio
async def test_record_comms_response_discharges_the_communication_drive(monkeypatch):
    """End-to-end return-loop for a communication-sourced utterance: a scored human response routes
    through record_comms_response → discharge_drive('communication', score) (desire-to-communicate
    decision #2). The pending/appraise SQL is exercised generically in test_comms_return_loop.py;
    here we assert the drive that gets relieved is communication."""
    from types import SimpleNamespace

    class _Pool:
        async def execute(self, sql, *a):
            return "UPDATE 1"          # record_response sees a transitioned 'delivered' row
        async def fetchrow(self, sql, *a):
            return None

    bridge = SymbolBridge(make_mock_graph())
    bridge._graph = SimpleNamespace(pool=_Pool())
    calls = []
    async def fake_discharge(name, outcome_strength=1.0):
        calls.append((name, outcome_strength))
        return True
    monkeypatch.setattr(bridge, "discharge_drive", fake_discharge)

    await bridge.record_comms_response(utterance_id=1, source="drive:communication",
                                       action_type="communicate", outcome_strength=0.7)
    assert calls == [("communication", 0.7)]


# ── SETPOINT (Law 3): cap just above threshold — signal, never dominate ───────

def test_communication_setpoint_caps_at_the_configured_value(enabled):
    acc = DriveAccumulator()
    drive = acc.drives["communication"]
    assert reg.setpoint_for("communication") == pytest.approx(sym_config.settings.communication_setpoint)
    assert acc._arbitration_cap("communication", drive) == pytest.approx(
        sym_config.settings.communication_setpoint)


def test_setpoint_is_live_from_config(enabled, monkeypatch):
    acc = DriveAccumulator()
    drive = acc.drives["communication"]
    monkeypatch.setattr(sym_config.settings, "communication_setpoint", 1.1)
    assert acc._arbitration_cap("communication", drive) == pytest.approx(1.1)
    # ≥ max_pressure is the documented uncapped escape hatch (sanity gate falls back to max)
    monkeypatch.setattr(sym_config.settings, "communication_setpoint", 3.0)
    assert acc._arbitration_cap("communication", drive) == pytest.approx(drive.params.max_pressure)


def test_cap_bounds_total_pressure_below_max(enabled):
    """Law 3: pressure pushed to max presents to arbitration only at the setpoint — it can never
    dominate on pressure it can't relieve in-repo."""
    acc = DriveAccumulator()
    drive = acc.drives["communication"]
    drive.pressure = drive.params.max_pressure
    total = acc._total_pressure("communication", drive)
    assert total == pytest.approx(sym_config.settings.communication_setpoint)
    assert total < drive.params.max_pressure


def test_cap_still_lets_it_signal_above_threshold(enabled):
    """The cap sits ABOVE threshold, so a genuinely-pressed communication drive still fires (can
    SIGNAL) — the cap bounds domination, it does not strand the drive below its own threshold."""
    acc = DriveAccumulator()
    drive = acc.drives["communication"]
    assert sym_config.settings.communication_setpoint > drive.params.threshold
    drive.pressure = drive.params.max_pressure
    assert acc._fire_pressure("communication", drive) >= drive.params.threshold


def test_cap_lets_a_real_drive_overtake_communication(enabled):
    """A saturated communication drive must NOT starve an intrinsic drive with real pressure above
    its setpoint — the winner-take-all arbiter picks the intrinsic one."""
    acc = DriveAccumulator()
    acc.drives["communication"].pressure = acc.drives["communication"].params.max_pressure
    acc.drives["uncertainty"].pressure = sym_config.settings.communication_setpoint + 0.3
    assert acc.dominant_drive()[0] == "uncertainty"


# ── LAW-6 / LAW-5 metadata: host path re-earns discharge; no LLM, no backoff ──

def test_communication_declares_no_llm_discharge_and_no_predicate():
    """`communicate` never reaches the vLLM seam and full discharge is re-earned by the HOST
    (not a pure seam predicate), so the spec declares neither an LLM feed nor an OutcomePredicate."""
    spec = reg.DRIVE_REGISTRY["communication"]
    assert spec.llm_feed_action is False
    assert spec.has_outcome_predicate is False
    assert spec.outcome_predicates == {}
    assert spec.backoff is None            # host-actuated: no negative-result ledger to keep


def test_diffuse_authorize_returns_reported_verbatim():
    """communication fires diffuse (target_kind=None → no seam predicate), so authorize_discharge
    returns the host-reported strength unchanged — the host IS the deterministic re-gate (the
    response landed), computed outside the pure seam (Law-6 host-actuated carve-out)."""
    assert reg.authorize_discharge("communication", None, 0.6) == pytest.approx(0.6)
    assert reg.outcome_predicate_for("communication", "anything") is None


# ── Slice 3a (ASK-human): the communicate actuator mints an ASK ───────────────

def _ask_intent(**target_over):
    target = {"kind": "curiosity_signal", "ref": {"curiosity_signal_id": 71},
              "activation": "how the billing cutover handles refunds"}
    target.update(target_over)
    return Intent(drive_name="uncertainty", action="communicate", pressure=1.2,
                  context={"target": target})


@pytest.mark.asyncio
async def test_communicate_mints_ask_for_outward_curiosity(monkeypatch):
    """With ask_human_enabled, a communicate firing on a curiosity_signal concern mints an ASK
    carrying the signal id (its slice-3b discharge provenance)."""
    monkeypatch.setattr(sym_config.settings, "ask_human_enabled", True)
    from nmem_sym import pending
    calls = []
    async def fake_consider(pool, payload, **kw):
        calls.append((payload, kw))
        return {"stored": True}
    monkeypatch.setattr(pending, "consider_utterance", fake_consider)

    bridge = SymbolBridge(make_mock_graph())
    await bridge._do_communicate(_ask_intent())

    assert len(calls) == 1
    payload, kw = calls[0]
    assert kw["speech_act"] == "ask"
    assert kw["recipient_kind"] == "human"
    assert kw["expects"] == "answer"
    assert payload["curiosity_signal_id"] == 71
    assert payload["gap"] == "how the billing cutover handles refunds"


@pytest.mark.asyncio
async def test_communicate_dedups_ask_for_same_signal(monkeypatch):
    """codex #3: a long-unanswered ASK re-fires after the acting-timeout while the curiosity signal
    stays pending — don't mint a second ASK row for the same curiosity_signal_id."""
    monkeypatch.setattr(sym_config.settings, "ask_human_enabled", True)
    from nmem_sym import pending
    calls = []
    async def fake_consider(pool, payload, **kw):
        calls.append(1)
        return {"stored": True}
    monkeypatch.setattr(pending, "consider_utterance", fake_consider)

    graph = make_mock_graph()
    graph.pool.fetchval = AsyncMock(return_value=1)     # an open ASK for this signal already exists
    bridge = SymbolBridge(graph)
    await bridge._do_communicate(_ask_intent())
    assert calls == []                                  # deduped → not minted again


@pytest.mark.asyncio
async def test_communicate_does_not_mint_when_flag_off(monkeypatch):
    """Default off → byte-identical: viz-only, no ASK minted."""
    monkeypatch.setattr(sym_config.settings, "ask_human_enabled", False)
    from nmem_sym import pending
    calls = []
    async def fake_consider(pool, payload, **kw):
        calls.append(1)
        return {}
    monkeypatch.setattr(pending, "consider_utterance", fake_consider)

    bridge = SymbolBridge(make_mock_graph())
    await bridge._do_communicate(_ask_intent())
    assert calls == []


@pytest.mark.asyncio
async def test_communicate_does_not_mint_for_non_curiosity(monkeypatch):
    """A diffuse communicate (no target) or a non-curiosity concern never mints an ASK."""
    monkeypatch.setattr(sym_config.settings, "ask_human_enabled", True)
    from nmem_sym import pending
    calls = []
    async def fake_consider(pool, payload, **kw):
        calls.append(1)
        return {}
    monkeypatch.setattr(pending, "consider_utterance", fake_consider)

    bridge = SymbolBridge(make_mock_graph())
    await bridge._do_communicate(
        Intent(drive_name="communication", action="communicate", pressure=1.0))      # diffuse
    await bridge._do_communicate(_ask_intent(kind="region", ref={}))                  # wrong kind
    assert calls == []


@pytest.mark.asyncio
async def test_communicate_skips_mint_without_signal_id(monkeypatch):
    """A curiosity target missing its signal id can't be discharged later → no ASK."""
    monkeypatch.setattr(sym_config.settings, "ask_human_enabled", True)
    from nmem_sym import pending
    calls = []
    async def fake_consider(pool, payload, **kw):
        calls.append(1)
        return {}
    monkeypatch.setattr(pending, "consider_utterance", fake_consider)

    bridge = SymbolBridge(make_mock_graph())
    await bridge._do_communicate(_ask_intent(ref={}))
    assert calls == []
