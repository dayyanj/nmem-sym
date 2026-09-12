"""Relational self, Step 1 — the obligation → interaction-event mapper (pure) +
the bridge adapter that drives it. No real database is used."""
import types
from datetime import datetime, timedelta, timezone

import pytest

from nmem_sym import config as cfg
from nmem_sym import interaction_events as ie
from nmem_sym.interaction_events import COUNTERPART_TYPES, ROLES
from nmem_sym.relational_producers import (
    obligation_event_kwargs,
    record_engagement_from_ledger,
    surfacing_engagement_kwargs,
)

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
        _agent_id=agent_id, effective_owner=lambda: agent_id)   # obligation owner = effective_owner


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



# ── the ecological engagement mapper (pure) ───────────────────────────────

def test_engagement_entity_engaged_positive():
    kw = surfacing_engagement_kwargs(
        owner_agent="michelle", turn_id="t1", node_id=42, node_label="loyalty program",
        node_type="entity", outcome=0.8, weight=0.5, surface_kind="activation")
    assert kw["event_id"] == "engage:michelle:t1:42"       # keyed by TURN, not ledger row
    assert kw["counterpart_ref"] == "symbol_node:42"       # stable graph identity, not label
    assert kw["counterpart_type"] == "entity"
    assert kw["counterpart_node_id"] == 42
    assert kw["role"] == "engager"
    assert kw["outcome"] == "engaged"                      # honest: attention, not causal "helped"
    assert kw["valence"] == 0.8 and kw["weight"] == 0.5
    assert kw["metadata"]["label"] == "loyalty program"    # label kept as display metadata
    assert kw["source_ref"]["turn_id"] == "t1"
    assert kw["source_ref"]["surface_kind"] == "activation"


def test_engagement_clamps_valence_but_keeps_raw():
    kw = surfacing_engagement_kwargs(
        owner_agent="m", turn_id="t", node_id=7, node_label="pricing",
        node_type="concept", outcome=-3.0)
    assert kw["valence"] == -1.0                            # clamped
    assert kw["source_ref"]["raw_outcome"] == -3.0         # true value preserved


def test_engagement_rejects_nonfinite():
    for bad in (float("nan"), float("inf"), float("-inf")):
        assert surfacing_engagement_kwargs(
            owner_agent="m", turn_id="t", node_id=1, node_label="x",
            node_type="entity", outcome=bad) is None


def test_engagement_skips_ineligible_types():
    for t in ("agent", "self_coverage", "event", "property", "temporal"):
        assert surfacing_engagement_kwargs(
            owner_agent="m", turn_id="t", node_id=1, node_label="x",
            node_type=t, outcome=0.9) is None


def test_engagement_skips_below_floor():
    assert surfacing_engagement_kwargs(
        owner_agent="m", turn_id="t", node_id=1, node_label="x",
        node_type="entity", outcome=0.05) is None


# ── the batch reader (fake pool modelling the SELECTs, INSERT, and mark) ───

def _ledger_row(rid, node_ids, outcome, turn=None, agent="michelle", kind="activation"):
    return {"id": rid, "agent_id": agent, "turn_id": turn or f"t{rid}",
            "surface_kind": kind, "node_ids": node_ids, "outcome": outcome,
            "surfaced_at": None, "relational_processed_at": None}


def _node(nid, label, ntype):
    return {"id": nid, "normalized_label": label, "node_type": ntype}


class _EngagePool:
    def __init__(self, ledger_rows, node_rows):
        self.ledger_rows = ledger_rows
        self.node_rows = node_rows
        self.inserted: dict[str, dict] = {}

    async def execute(self, sql, *a):
        if "UPDATE symbol_surfacing_ledger" in sql:
            rid = a[0]
            for r in self.ledger_rows:
                if r["id"] == rid and r["relational_processed_at"] is None:
                    r["relational_processed_at"] = "now"
        return None  # DDL / ensure_table

    async def fetch(self, sql, *a):
        if "FROM symbol_surfacing_ledger" in sql:
            avail = [r for r in self.ledger_rows if r["relational_processed_at"] is None]
            return avail[:a[0]]                             # oldest-first (insertion order)
        if "FROM symbol_nodes" in sql:
            ids, types = set(a[0]), set(a[1])
            return [n for n in self.node_rows
                    if n["id"] in ids and n["node_type"] in types]
        raise AssertionError(f"unexpected fetch: {sql[:50]}")

    async def fetchval(self, sql, *a):
        if "INSERT INTO symbol_interaction_events" in sql:
            eid = a[0]
            if eid in self.inserted:
                return None                                 # ON CONFLICT dup
            self.inserted[eid] = {"counterpart_ref": a[2], "counterpart_type": a[3],
                                  "counterpart_node_id": a[4], "role": a[5],
                                  "outcome": a[6], "valence": a[8], "weight": a[9]}
            return len(self.inserted)
        raise AssertionError(f"unexpected fetchval: {sql[:50]}")


@pytest.fixture
def _engage_on(monkeypatch):
    monkeypatch.setattr(cfg.settings, "relational_self_enabled", True)
    monkeypatch.setattr(ie, "_table_ready", False)


@pytest.mark.asyncio
async def test_engagement_batch_records_eligible_nodes(_engage_on):
    ledger = [_ledger_row(1, [10, 11, 12], 0.7), _ledger_row(2, [11, 13], -0.5)]
    nodes = [_node(10, "loyalty", "entity"), _node(11, "pricing", "concept"),
             _node(12, "dj-ai", "agent"), _node(13, "cov", "self_coverage")]  # 12,13 excluded
    pool = _EngagePool(ledger, nodes)
    stats = await record_engagement_from_ledger(pool)
    assert stats["events"] == 3
    assert set(pool.inserted) == {"engage:michelle:t1:10",
                                  "engage:michelle:t1:11",
                                  "engage:michelle:t2:11"}
    assert all(v["role"] == "engager" and v["outcome"] == "engaged"
               for v in pool.inserted.values())
    # diffuse weight: row1 has 2 eligible -> 0.5; row2 has 1 -> 1.0
    assert pool.inserted["engage:michelle:t1:10"]["weight"] == 0.5
    assert pool.inserted["engage:michelle:t2:11"]["weight"] == 1.0
    assert stats["marked"] == 2


@pytest.mark.asyncio
async def test_engagement_same_turn_overlap_dedupes(_engage_on):
    # activation + hypothesis rows for the SAME turn both touch node 10 (codex #2).
    ledger = [_ledger_row(1, [10], 0.7, turn="T", kind="activation"),
              _ledger_row(2, [10], 0.7, turn="T", kind="hypothesis")]
    pool = _EngagePool(ledger, [_node(10, "loyalty", "entity")])
    stats = await record_engagement_from_ledger(pool)
    assert stats["events"] == 1 and len(pool.inserted) == 1   # one turn, one counterpart
    assert stats["marked"] == 2                               # both rows still marked done


@pytest.mark.asyncio
async def test_engagement_batch_covers_and_doesnt_reprocess(_engage_on):
    ledger = [_ledger_row(1, [10], 0.7)]
    pool = _EngagePool(ledger, [_node(10, "loyalty", "entity")])
    first = await record_engagement_from_ledger(pool)
    second = await record_engagement_from_ledger(pool)        # row now marked
    assert first["events"] == 1 and first["marked"] == 1
    assert second["rows"] == 0 and second["events"] == 0      # not re-scanned (coverage marker)


@pytest.mark.asyncio
async def test_engagement_insert_failure_defers_marking(_engage_on):
    class _BoomPool(_EngagePool):
        async def fetchval(self, sql, *a):
            raise RuntimeError("db boom")
    ledger = [_ledger_row(1, [10], 0.7)]
    pool = _BoomPool(ledger, [_node(10, "loyalty", "entity")])
    stats = await record_engagement_from_ledger(pool)
    assert stats["events"] == 0 and stats["deferred"] == 1 and stats["marked"] == 0
    assert ledger[0]["relational_processed_at"] is None       # left for retry


@pytest.mark.asyncio
async def test_engagement_batch_noop_when_disabled(monkeypatch):
    monkeypatch.setattr(cfg.settings, "relational_self_enabled", False)
    pool = _EngagePool([_ledger_row(1, [10], 0.7)], [_node(10, "x", "entity")])
    stats = await record_engagement_from_ledger(pool)
    assert stats["events"] == 0 and pool.inserted == {}
