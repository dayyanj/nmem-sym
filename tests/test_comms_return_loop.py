"""Phase 1 return-loop — close the communication loop.

Proves the reward-feedback path (desire-to-communicate.md decision #2): a delivered
utterance's response is recorded, folded into a per-(comms:source, action_type) comms-value
EWMA, and relieves the originating drive. `dispatch.py`'s forward use of that comms-value is
covered in test_dispatch.py.
"""
from types import SimpleNamespace

import pytest

from nmem_sym import config as sym_config
from nmem_sym.pending import record_response
from nmem_sym.bridge import SymbolBridge
from tests.test_bridge import make_mock_graph


# ── pending.record_response (status transition + score) ──────────

class _RRPool:
    def __init__(self, tag="UPDATE 1"):
        self.tag, self.calls = tag, []

    async def execute(self, sql, *args):
        self.calls.append((" ".join(sql.split()), args))
        return self.tag


@pytest.mark.asyncio
async def test_record_response_answered():
    pool = _RRPool("UPDATE 1")
    ok = await record_response(pool, 5, 0.8, answered=True)
    assert ok is True
    sql, args = pool.calls[0]
    assert "SET status = $2" in sql and "status = 'delivered'" in sql   # only closes a delivered row
    assert args == (5, "answered", 0.8)


@pytest.mark.asyncio
async def test_record_response_ignored_clamps_and_labels():
    pool = _RRPool("UPDATE 1")
    await record_response(pool, 5, -0.3, answered=False)   # clamped to 0.0
    assert pool.calls[0][1] == (5, "ignored", 0.0)


@pytest.mark.asyncio
async def test_record_response_no_delivered_row_is_false():
    # already answered / never delivered → UPDATE 0 → idempotent no-op.
    ok = await record_response(_RRPool("UPDATE 0"), 5, 0.8, answered=True)
    assert ok is False


# ── bridge.record_comms_response (the three effects) ─────────────

class _CommsPool:
    """Handles the pending UPDATE + the symbol_outcome_expectations read/seed/update.
    Simulates the `WHERE status='delivered'` guard: a second UPDATE of an already-answered id
    returns 'UPDATE 0' (so record_response reports not-transitioned)."""
    def __init__(self):
        self.exp, self.pending_updates, self._answered = {}, [], set()

    async def execute(self, sql, *args):
        s = " ".join(sql.split())
        if s.startswith("UPDATE symbol_pending_utterances"):
            uid = args[0]
            self.pending_updates.append(args)
            if uid in self._answered:
                return "UPDATE 0"          # already closed → not transitioned
            self._answered.add(uid)
            return "UPDATE 1"
        elif "INSERT INTO symbol_outcome_expectations" in s:
            self.exp[(args[0], args[1])] = {"n": 1, "pred_ewma": args[2], "surprise_ewma": 0.0}
        elif "UPDATE symbol_outcome_expectations" in s:
            r = self.exp.get((args[0], args[1]))
            if r:
                r["n"] += 1
                r["pred_ewma"], r["surprise_ewma"] = args[2], args[3]
        return "UPDATE 1"

    async def fetchrow(self, sql, *args):
        if "symbol_outcome_expectations" in sql and "SELECT" in sql:
            r = self.exp.get((args[0], args[1]))
            return dict(r) if r else None
        return None


def _bridge_with(pool, monkeypatch):
    b = SymbolBridge(make_mock_graph())
    b._graph = SimpleNamespace(pool=pool)
    b._drives = None
    calls = []
    async def fake_discharge(name, outcome_strength=1.0):
        calls.append((name, outcome_strength))
        return True
    monkeypatch.setattr(b, "discharge_drive", fake_discharge)
    return b, calls


@pytest.mark.asyncio
async def test_comms_response_updates_pending_learns_value_and_discharges(monkeypatch):
    pool = _CommsPool()
    b, discharges = _bridge_with(pool, monkeypatch)
    await b.record_comms_response(utterance_id=7, source="drive:coherence",
                                  action_type="verify", outcome_strength=0.9, answered=True)
    # 1. pending row closed
    assert pool.pending_updates and pool.pending_updates[0][0] == 7
    # 2. comms-value EWMA seeded under the comms: key (the forward signal dispatch reads)
    assert ("comms:drive:coherence", "verify") in pool.exp
    assert pool.exp[("comms:drive:coherence", "verify")]["pred_ewma"] == pytest.approx(0.9)
    # 3. relief binds to response — the originating drive is discharged by the score
    assert discharges == [("coherence", 0.9)]


@pytest.mark.asyncio
async def test_comms_response_nondrive_source_does_not_discharge(monkeypatch):
    pool = _CommsPool()
    b, discharges = _bridge_with(pool, monkeypatch)
    await b.record_comms_response(utterance_id=1, source="deep_cycle",
                                  action_type="web_research", outcome_strength=0.8,
                                  answered=True)
    assert ("comms:deep_cycle", "web_research") in pool.exp   # still learns comms-value
    assert discharges == []                                    # but no drive to relieve


@pytest.mark.asyncio
async def test_comms_response_ignored_does_not_discharge(monkeypatch):
    # An ignored utterance (score 0) relieves nothing — relief binds to the response.
    pool = _CommsPool()
    b, discharges = _bridge_with(pool, monkeypatch)
    await b.record_comms_response(utterance_id=2, source="drive:coherence",
                                  action_type="verify", outcome_strength=0.0, answered=False)
    assert discharges == []                                    # score 0 → no discharge
    assert ("comms:drive:coherence", "verify") in pool.exp     # but the 0 is still learned


@pytest.mark.asyncio
async def test_comms_response_idempotent_on_duplicate(monkeypatch):
    # A raced/duplicate correlation must NOT double-learn or double-discharge.
    pool = _CommsPool()
    b, discharges = _bridge_with(pool, monkeypatch)
    kw = dict(utterance_id=7, source="drive:coherence", action_type="verify",
              outcome_strength=0.9, answered=True)
    await b.record_comms_response(**kw)
    ewma_after_first = pool.exp[("comms:drive:coherence", "verify")]["pred_ewma"]
    await b.record_comms_response(**kw)                 # duplicate → row no longer 'delivered'
    # EWMA unchanged (no second appraise) and only one discharge.
    assert pool.exp[("comms:drive:coherence", "verify")]["pred_ewma"] == ewma_after_first
    assert discharges == [("coherence", 0.9)]


@pytest.mark.asyncio
async def test_comms_response_no_graph_is_noop(monkeypatch):
    b = SymbolBridge(make_mock_graph())
    b._graph = None
    await b.record_comms_response(utterance_id=1, source="drive:x", action_type="y",
                                  outcome_strength=0.5)   # must not raise
