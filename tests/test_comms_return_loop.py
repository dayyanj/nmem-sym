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

    speech_act = None      # what the SELECT speech_act guard sees (None → a normal TELL/ASK reply)

    async def fetchval(self, sql, *args):
        if "SELECT speech_act" in sql:
            return self.speech_act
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
async def test_comms_response_skips_a_request_action_row(monkeypatch):
    # codex #4: a REQUEST closes via record_request_result (no competence force-discharge). If a
    # host misroutes a request's reply through this human/comms path, the drive discharge must be
    # skipped — the row is a request_action.
    pool = _CommsPool()
    pool.speech_act = "request_action"
    b, discharges = _bridge_with(pool, monkeypatch)
    await b.record_comms_response(utterance_id=7, source="drive:competence",
                                  action_type="request_action", outcome_strength=1.0, answered=True)
    assert discharges == []                                    # guarded — no competence discharge
    assert ("comms:drive:competence", "request_action") not in pool.exp   # and no comms-value either


@pytest.mark.asyncio
async def test_comms_response_no_graph_is_noop(monkeypatch):
    b = SymbolBridge(make_mock_graph())
    b._graph = None
    await b.record_comms_response(utterance_id=1, source="drive:x", action_type="y",
                                  outcome_strength=0.5)   # must not raise


# ── ASK return path (slice 3b): answer → claim + discharge ───────

class _AskPool(_CommsPool):
    """Return-loop pool that also answers the ASK-row fetch in _integrate_ask_answer."""
    def __init__(self, *, speech_act="ask",
                 substance='{"curiosity_signal_id": 71, "gap": "how refunds clear"}',
                 text="I've hit something I can't resolve: how do refunds clear?",
                 addressee="dj"):
        super().__init__()
        self._askrow = {"speech_act": speech_act, "substance": substance,
                        "text": text, "addressee": addressee}

    async def fetchrow(self, sql, *args):
        if "FROM symbol_pending_utterances WHERE id" in sql:
            return dict(self._askrow)
        return await super().fetchrow(sql, *args)


class _FakeJournal:
    def __init__(self):
        self.added = []

    async def add(self, **kw):
        self.added.append(kw)
        return SimpleNamespace(id=1)


class _FakeCognitive:
    def __init__(self):
        self.resolved = []

    async def resolve_curiosity(self, sid, *, outcome="addressed", resolved_by="nmem"):
        self.resolved.append((sid, outcome, resolved_by))
        return True


class _FakeMem:
    def __init__(self):
        self.journal = _FakeJournal()
        self.cognitive = _FakeCognitive()


@pytest.fixture
def ask_on(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "ask_answer_integration", True)


@pytest.mark.asyncio
async def test_ask_answer_integrated_as_attributed_claim(ask_on, monkeypatch):
    pool = _AskPool()
    b, _ = _bridge_with(pool, monkeypatch)
    mem = _FakeMem()
    b._memory = mem
    await b.record_comms_response(utterance_id=7, source="how do refunds clear",
                                  action_type="ask", outcome_strength=0.8, answered=True,
                                  answer_text="Refunds clear on the next nightly batch.")
    # (a) answer stored as an ATTRIBUTED, UNVERIFIED claim (not ground truth). T129 axes:
    #     origin='human' (a person asserted it) + grounding='inferred' (the retired
    #     `source_material` value is gone).
    assert len(mem.journal.added) == 1
    j = mem.journal.added[0]
    assert j["record_type"] == "evidence"
    assert j["origin"] == "human"
    assert j["grounding"] == "inferred"
    assert j["grounding"] != "source_material"
    assert "Refunds clear on the next nightly batch." in j["content"]
    assert "from:dj" in j["tags"] and "curiosity:71" in j["tags"]
    # (b) originating uncertainty discharged via resolve_curiosity (signal id from the substance)
    assert mem.cognitive.resolved == [(71, "answered", "nmem-sym")]


@pytest.mark.asyncio
async def test_ask_integration_off_is_byte_identical(monkeypatch):
    # Flag off → no fetch, no claim, no discharge — the pre-3b return loop only. Explicit now that
    # ask_answer_integration is default-on (graduated 2026-10-07).
    monkeypatch.setattr(sym_config.settings, "ask_answer_integration", False)
    pool = _AskPool()
    b, _ = _bridge_with(pool, monkeypatch)
    mem = _FakeMem()
    b._memory = mem
    await b.record_comms_response(utterance_id=7, source="x", action_type="ask",
                                  outcome_strength=0.8, answered=True,
                                  answer_text="an answer")
    assert mem.journal.added == []
    assert mem.cognitive.resolved == []


@pytest.mark.asyncio
async def test_tell_row_is_not_integrated(ask_on, monkeypatch):
    # Flag on, but a TELL row is never integrated (only its engagement matters).
    pool = _AskPool(speech_act="tell")
    b, _ = _bridge_with(pool, monkeypatch)
    mem = _FakeMem()
    b._memory = mem
    await b.record_comms_response(utterance_id=7, source="drive:coherence", action_type="verify",
                                  outcome_strength=0.9, answered=True, answer_text="thanks!")
    assert mem.journal.added == []
    assert mem.cognitive.resolved == []


@pytest.mark.asyncio
async def test_ignored_ask_is_not_integrated(ask_on, monkeypatch):
    # An unanswered ASK (ignored) integrates nothing and does NOT discharge — the gap persists.
    pool = _AskPool()
    b, _ = _bridge_with(pool, monkeypatch)
    mem = _FakeMem()
    b._memory = mem
    await b.record_comms_response(utterance_id=7, source="x", action_type="ask",
                                  outcome_strength=0.0, answered=False, answer_text="")
    assert mem.journal.added == []
    assert mem.cognitive.resolved == []


@pytest.mark.asyncio
async def test_ask_answered_without_text_discharges_but_no_claim(ask_on, monkeypatch):
    # Answered but the host captured no raw text → still discharge the uncertainty (it WAS
    # answered), but store no claim (nothing to attribute).
    pool = _AskPool()
    b, _ = _bridge_with(pool, monkeypatch)
    mem = _FakeMem()
    b._memory = mem
    await b.record_comms_response(utterance_id=7, source="x", action_type="ask",
                                  outcome_strength=0.8, answered=True, answer_text=None)
    assert mem.journal.added == []                          # no content → no claim
    assert mem.cognitive.resolved == [(71, "answered", "nmem-sym")]   # but the gap is discharged


# ── REQUEST-ACTION closure (§5b): resolve the goal, do NOT force-discharge competence ──

class _ReqPool:
    """Handles record_response's row UPDATE + the acquisition-goal lookup for record_request_result."""
    def __init__(self, goal_ids=(101,)):
        self._goal_ids = list(goal_ids)
        self.row_updates = []

    async def execute(self, sql, *a):
        if "UPDATE symbol_pending_utterances" in sql:
            self.row_updates.append(a)
        return "UPDATE 1"

    async def fetch(self, sql, *a):
        if "source_type='acquisition'" in sql:
            return [{"id": gid} for gid in self._goal_ids]
        return []

    async def fetchrow(self, sql, *a):
        return None


@pytest.mark.asyncio
async def test_request_success_resolves_acquisition_goals(monkeypatch):
    from nmem_sym import goals
    pool = _ReqPool(goal_ids=[101, 102])
    b = SymbolBridge(make_mock_graph())
    b._graph = SimpleNamespace(pool=pool)
    resolved = []
    async def fake_resolve(pool_, gid, status, *, credit_procedures=True, owner_agent=None):
        resolved.append((gid, status, credit_procedures))
    monkeypatch.setattr(goals, "resolve_goal", fake_resolve)

    await b.record_request_result(utterance_id=9, capability="staging-db-credential", ok=True)
    # the 'Acquire capability' goals are marked achieved — NOT crediting A2 (a peer did it)
    assert resolved == [(101, "achieved", False), (102, "achieved", False)]
    assert pool.row_updates                                   # request row marked terminal


@pytest.mark.asyncio
async def test_request_failure_leaves_goal_parked(monkeypatch):
    from nmem_sym import goals
    pool = _ReqPool(goal_ids=[101])
    b = SymbolBridge(make_mock_graph())
    b._graph = SimpleNamespace(pool=pool)
    resolved = []
    async def fake_resolve(*a, **k):
        resolved.append(a)
    monkeypatch.setattr(goals, "resolve_goal", fake_resolve)

    await b.record_request_result(utterance_id=9, capability="x", ok=False)
    assert resolved == []                                     # not acquired → goal stays parked
    assert pool.row_updates                                   # but the row is closed (ignored)


@pytest.mark.asyncio
async def test_request_result_does_not_discharge_competence(monkeypatch):
    # Honest-discharge: the competence concern is a VERIFIED-RECOVERY contract, so a bare task
    # completion must NOT relieve the drive — recovery comes from re-exercising the capability.
    from nmem_sym import goals
    pool = _ReqPool(goal_ids=[101])
    b = SymbolBridge(make_mock_graph())
    b._graph = SimpleNamespace(pool=pool)
    async def fake_resolve(*a, **k):
        pass
    monkeypatch.setattr(goals, "resolve_goal", fake_resolve)
    discharges = []
    async def fake_discharge(name, outcome_strength=1.0):
        discharges.append((name, outcome_strength))
        return True
    monkeypatch.setattr(b, "discharge_drive", fake_discharge)

    await b.record_request_result(utterance_id=9, capability="x", ok=True)
    assert discharges == []                                   # no bare-completion competence discharge


@pytest.mark.asyncio
async def test_request_result_no_graph_is_noop():
    b = SymbolBridge(make_mock_graph())
    b._graph = None
    await b.record_request_result(utterance_id=1, capability="x", ok=True)   # must not raise


@pytest.mark.asyncio
async def test_ask_discharge_resolves_the_curiosity_concern(ask_on, monkeypatch):
    # The mirrored uncertainty concern for the answered signal is resolved (removed), so the
    # uncertainty stops re-firing.
    from nmem_sym.concerns import ConcernStore
    store = ConcernStore(floor=0.05, max_per_drive=10, decay_rate=0.01)
    c = store.mirror("uncertainty", "curiosity_signal", {"curiosity_signal_id": 71},
                     0.8, "curiosity[uncertainty]: how refunds clear", 3.0,
                     activation_hint="how refunds clear")
    store.mark_acting(c.key)                                 # guarded while the ASK was outstanding
    pool = _AskPool()
    b, _ = _bridge_with(pool, monkeypatch)
    b._memory = _FakeMem()
    b._drives = SimpleNamespace(concerns=store)
    await b.record_comms_response(utterance_id=7, source="x", action_type="ask",
                                  outcome_strength=0.8, answered=True,
                                  answer_text="next nightly batch")
    assert store.get(c.key) is None                          # concern resolved (removed)
    assert b._memory.cognitive.resolved == [(71, "answered", "nmem-sym")]
