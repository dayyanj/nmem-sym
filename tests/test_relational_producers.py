"""Relational self, Step 1 — the obligation → interaction-event mapper (pure) +
the bridge adapter that drives it. No real database is used."""
import types
from datetime import datetime, timedelta, timezone

import pytest

from nmem_sym import config as cfg
from nmem_sym import interaction_events as ie
from nmem_sym.interaction_events import COUNTERPART_TYPES, ROLES
from nmem_sym.relational_producers import obligation_event_kwargs

from tests.test_interaction_events import FakePool


# ── the pure mapper ───────────────────────────────────────────────────────

def test_fulfilled_ontime_is_positive():
    kw = obligation_event_kwargs(
        obligation_id=7, requester_id=1, requestor_name="founder",
        kind="fulfilled", late=False, owner_agent="michelle",
        created_epoch=1000, deadline_epoch=2000)
    assert kw["event_id"] == "obligation:michelle:7:1000:2000:fulfilled"
    assert kw["counterpart_ref"] == "founder"
    assert kw["counterpart_type"] in COUNTERPART_TYPES
    assert kw["role"] in ROLES and kw["role"] == "obligor"
    assert kw["outcome"] == "fulfilled"
    assert kw["owner_agent"] == "michelle"
    assert kw["valence"] > 0
    assert kw["source_kind"] == "obligation"
    assert kw["source_ref"] == {"obligation_id": 7, "requester_id": 1, "late": False}


def test_late_fulfilment_is_muted_positive():
    ontime = obligation_event_kwargs(
        obligation_id=7, requester_id=1, requestor_name="founder", kind="fulfilled")
    late = obligation_event_kwargs(
        obligation_id=7, requester_id=1, requestor_name="founder",
        kind="fulfilled", late=True)
    assert 0 < late["valence"] < ontime["valence"]     # still positive, but muted
    assert late["source_ref"]["late"] is True


def test_missed_and_breached_are_negative_and_ordered():
    missed = obligation_event_kwargs(
        obligation_id=9, requester_id=2, requestor_name="dj-ai", kind="missed")
    breached = obligation_event_kwargs(
        obligation_id=9, requester_id=2, requestor_name="dj-ai", kind="breached")
    assert missed["valence"] < 0 and breached["valence"] < 0
    assert breached["valence"] < missed["valence"]     # a breach cools more than a miss


def test_distinct_kinds_yield_distinct_event_ids():
    missed = obligation_event_kwargs(
        obligation_id=5, requester_id=1, requestor_name="founder", kind="missed")
    later = obligation_event_kwargs(
        obligation_id=5, requester_id=1, requestor_name="founder",
        kind="fulfilled", late=True)
    assert missed["event_id"] != later["event_id"]


def test_same_transition_is_idempotent_key():
    # Re-emitting the exact same transition (restart replay of a persisted
    # obligation) must produce an identical key so ON CONFLICT drops it.
    a = obligation_event_kwargs(obligation_id=5, requester_id=1,
                                requestor_name="founder", kind="fulfilled",
                                owner_agent="m", created_epoch=111, deadline_epoch=222)
    b = obligation_event_kwargs(obligation_id=5, requester_id=1,
                                requestor_name="founder", kind="fulfilled",
                                owner_agent="m", created_epoch=111, deadline_epoch=222)
    assert a["event_id"] == b["event_id"]


def test_reused_id_after_restart_does_not_collide():
    # Same integer id, but a NEW obligation created at a different time → distinct
    # key, so a post-restart id-reuse can't be dropped as a duplicate (codex #2).
    original = obligation_event_kwargs(obligation_id=1, requester_id=1,
                                       requestor_name="founder", kind="fulfilled",
                                       owner_agent="m", created_epoch=100)
    reused = obligation_event_kwargs(obligation_id=1, requester_id=1,
                                     requestor_name="founder", kind="fulfilled",
                                     owner_agent="m", created_epoch=999)
    assert original["event_id"] != reused["event_id"]


def test_renegotiated_deadline_distinguishes_two_misses():
    # A missed obligation renegotiated onto a new deadline can be missed again;
    # the two real misses must not collapse to one key (codex #3).
    first = obligation_event_kwargs(obligation_id=3, requester_id=1,
                                    requestor_name="founder", kind="missed",
                                    owner_agent="m", deadline_epoch=500)
    second = obligation_event_kwargs(obligation_id=3, requester_id=1,
                                     requestor_name="founder", kind="missed",
                                     owner_agent="m", deadline_epoch=900)
    assert first["event_id"] != second["event_id"]


def test_different_owners_do_not_collide():
    a = obligation_event_kwargs(obligation_id=1, requester_id=1,
                                requestor_name="founder", kind="fulfilled",
                                owner_agent="michelle")
    b = obligation_event_kwargs(obligation_id=1, requester_id=1,
                                requestor_name="founder", kind="fulfilled",
                                owner_agent="dj-ai")
    assert a["event_id"] != b["event_id"]


def test_missing_requestor_name_falls_back_to_namespaced_id():
    kw = obligation_event_kwargs(
        obligation_id=1, requester_id=42, requestor_name="", kind="fulfilled")
    assert kw["counterpart_ref"] == "requestor#42"     # '#' can't be a real name


def test_unknown_kind_is_skipped():
    assert obligation_event_kwargs(
        obligation_id=1, requester_id=1, requestor_name="x", kind="renegotiated") is None
    assert obligation_event_kwargs(
        obligation_id=1, requester_id=1, requestor_name="x", kind="abandoned") is None


# ── the bridge adapter (duck-typed self; real ledger + mapper + record path) ──

def _fake_self(ledger, pool, agent_id="michelle"):
    return types.SimpleNamespace(
        _obligations=ledger, _graph=types.SimpleNamespace(pool=pool),
        _agent_id=agent_id)


def _ledger_with_obligation():
    from nmem_sym.extrinsic import ObligationLedger
    led = ObligationLedger()
    r = led.register_requestor("founder", 0.9)
    dl = datetime.now(timezone.utc) + timedelta(hours=1)
    obl = led.impose(r.id, "ship the thing", dl, importance=1.0)
    return led, obl


@pytest.mark.asyncio
async def test_bridge_adapter_records_fulfilment(monkeypatch):
    monkeypatch.setattr(cfg.settings, "relational_self_enabled", True)
    monkeypatch.setattr(ie, "_table_ready", False)
    from nmem_sym.bridge import SymbolBridge
    led, obl = _ledger_with_obligation()
    ev = led.fulfill(obl.id)                       # ObligationEvent(kind="fulfilled")
    pool = FakePool()
    await SymbolBridge._record_obligation_interaction(_fake_self(led, pool), ev)

    assert len(pool.rows) == 1
    row = pool.rows[0]
    assert row["counterpart_ref"] == "founder"     # resolved from the ledger, not the id
    assert row["outcome"] == "fulfilled"
    assert row["owner_agent"] == "michelle"
    assert row["event_id"].startswith(f"obligation:michelle:{obl.id}:")


@pytest.mark.asyncio
async def test_bridge_adapter_is_noop_when_disabled(monkeypatch):
    monkeypatch.setattr(cfg.settings, "relational_self_enabled", False)
    from nmem_sym.bridge import SymbolBridge
    led, obl = _ledger_with_obligation()
    ev = led.fulfill(obl.id)
    pool = FakePool()
    await SymbolBridge._record_obligation_interaction(_fake_self(led, pool), ev)
    assert pool.rows == []
