"""Companion C2b — relate DELIVERY discharge + reciprocation return loop (nmem-sym side).

The nmem-sym half of C2b: when a delivered `relate` gets a reciprocated reply, `record_comms_response`
(a) discharges the `social` drive via the `drive:social` source prefix (relief binds to the response,
§4c), and (b) closes the RELATIONAL loop — resolves the thread's standing concern, marks the thread
addressed, and stamps last_reciprocated_at. An ignored relate relieves/resolves nothing.

(The delivery trigger — CommsLoop firing on the `socialize` intent + the companion wire gate — lives
in the nmem repo and is tested there.)
"""
from types import SimpleNamespace

import pytest

from nmem_sym import config as cfg
from nmem_sym import relationships as R
from nmem_sym.bridge import SymbolBridge
from nmem_sym.drives import DriveAccumulator
from tests.test_bridge import make_mock_graph
from tests.test_comms_return_loop import _CommsPool, _bridge_with
from tests.test_companion_c2a import RelPool


# ── routing + discharge (record_comms_response) ───────────────────────────────

class _RelateCommsPool(_CommsPool):
    speech_act = "relate"      # the SELECT speech_act guard sees a relate row


@pytest.fixture
def outreach_on(monkeypatch):
    monkeypatch.setattr(cfg.settings, "companion_mode", True)
    monkeypatch.setattr(cfg.settings, "companion_outreach_enabled", True)
    monkeypatch.setattr(R, "_table_ready", False)


@pytest.mark.asyncio
async def test_relate_is_excluded_from_generic_discharge_and_routes(monkeypatch, outreach_on):
    """The generic `drive:`-prefix discharge must NOT fire for a relate (its discharge lives in the
    answered-gated relate branch, so an ignored-but-scored reply can't soothe the drive). The reply
    is routed to _integrate_relate_reciprocation WITH the score."""
    pool = _RelateCommsPool()
    b, discharges = _bridge_with(pool, monkeypatch)
    seen = []
    async def spy(p, uid, score):
        seen.append((uid, score))
    monkeypatch.setattr(b, "_integrate_relate_reciprocation", spy)
    await b.record_comms_response(utterance_id=9, source="drive:social",
                                  action_type="relate", outcome_strength=0.8, answered=True)
    assert discharges == []                     # NOT discharged by the generic line (relate excluded)
    assert seen == [(9, 0.8)]                    # routed to the relate branch, score threaded


@pytest.mark.asyncio
async def test_ignored_relate_neither_discharges_nor_resolves(monkeypatch, outreach_on):
    pool = _RelateCommsPool()
    b, discharges = _bridge_with(pool, monkeypatch)
    seen = []
    async def spy(p, uid, score):
        seen.append(uid)
    monkeypatch.setattr(b, "_integrate_relate_reciprocation", spy)
    await b.record_comms_response(utterance_id=9, source="drive:social",
                                  action_type="relate", outcome_strength=0.0, answered=False)
    assert discharges == []                     # ignored → the social drive relieves nothing
    assert seen == []                           # ...and the thread stays open (not resolved)


@pytest.mark.asyncio
async def test_relate_reciprocation_gated_off(monkeypatch):
    monkeypatch.setattr(cfg.settings, "companion_outreach_enabled", False)
    pool = _RelateCommsPool()
    b, discharges = _bridge_with(pool, monkeypatch)
    seen = []
    async def spy(p, uid, score):
        seen.append(uid)
    monkeypatch.setattr(b, "_integrate_relate_reciprocation", spy)
    await b.record_comms_response(utterance_id=9, source="drive:social",
                                  action_type="relate", outcome_strength=0.8, answered=True)
    assert seen == []                           # gate off → no relational integration


# ── the integration itself (_integrate_relate_reciprocation) ──────────────────

class RelPendPool(RelPool):
    """RelPool (relationships + pending insert/dedup) + the by-id pending fetchrow the relate
    reciprocation reads, so the whole close-out runs against one fake."""
    def __init__(self):
        super().__init__()
        self.by_id: dict = {}

    async def fetchrow(self, sql, *a):
        if "symbol_pending_utterances" in sql:
            return self.by_id.get(a[0])
        return await super().fetchrow(sql, *a)


@pytest.fixture
def bridge_recip(monkeypatch, outreach_on):
    monkeypatch.setattr(cfg.settings, "concerns_enabled", True)
    monkeypatch.setattr(cfg.settings, "drives_relief_engine", True)
    monkeypatch.setattr(cfg.settings, "recall_agent_id", "", raising=False)
    b = SymbolBridge(make_mock_graph())
    b._agent_id = ""
    b._drives = DriveAccumulator()
    pool = RelPendPool()
    b._graph = SimpleNamespace(pool=pool, _embedder=None, vllm_backends=None, vllm_model=None)
    return b, pool


@pytest.mark.asyncio
async def test_integrate_warm_reply_closes_loop_discharges_and_stamps(bridge_recip):
    b, pool = bridge_recip
    b._drives.drives["social"].pressure = 1.0                 # so we can see the discharge land
    tid = await R.note_thread(pool, owner_agent="", person_ref="alice", summary="the interview")
    await b._refresh_relational_threads()
    assert any(c.target_kind == "relational_thread" for c in b._drives.concerns.all())
    pool.by_id[9] = {"speech_act": "relate",
                     "substance": {"thread_id": tid, "person_ref": "alice"}}

    await b._integrate_relate_reciprocation(pool, 9, outcome_strength=0.8)   # WARM reply

    assert not any(c.target_kind == "relational_thread" for c in b._drives.concerns.all())  # concern gone
    assert b._drives.drives["social"].pressure < 1.0          # (c) social drive relieved by the score
    rel = await R.get_relationship(pool, owner_agent="", person_ref="alice")
    assert rel.open_threads[0]["status"] == "addressed"       # (b) thread closed
    assert rel.last_reciprocated_at is not None                # (d) counted as reciprocation


@pytest.mark.asyncio
async def test_integrate_cold_reply_closes_thread_but_no_reciprocation(bridge_recip):
    """A curt/negative reply (answered but score 0): stop nudging (thread addressed + concern
    resolved), but relieve NOTHING and do NOT log it as healthy reciprocation (§4c + the C3 trap)."""
    b, pool = bridge_recip
    b._drives.drives["social"].pressure = 1.0
    tid = await R.note_thread(pool, owner_agent="", person_ref="alice", summary="the interview")
    await b._refresh_relational_threads()
    pool.by_id[9] = {"speech_act": "relate",
                     "substance": {"thread_id": tid, "person_ref": "alice"}}

    await b._integrate_relate_reciprocation(pool, 9, outcome_strength=0.0)   # COLD reply

    assert not any(c.target_kind == "relational_thread" for c in b._drives.concerns.all())  # concern gone
    assert b._drives.drives["social"].pressure == pytest.approx(1.0)   # NOT relieved (no warmth)
    rel = await R.get_relationship(pool, owner_agent="", person_ref="alice")
    assert rel.open_threads[0]["status"] == "addressed"        # thread still closed (stop nudging)
    assert rel.last_reciprocated_at is None                     # NOT counted as reciprocation


@pytest.mark.asyncio
async def test_integrate_relate_reciprocation_noop_for_non_relate(bridge_recip):
    b, pool = bridge_recip
    pool.by_id[3] = {"speech_act": "tell", "substance": {"thread_id": "t", "person_ref": "alice"}}
    await b._integrate_relate_reciprocation(pool, 3, outcome_strength=0.8)   # non-relate → no-op
    assert await R.get_relationship(pool, owner_agent="", person_ref="alice") is None


@pytest.mark.asyncio
async def test_projection_remints_nothing_after_reciprocation(bridge_recip):
    """After reciprocation resolves the thread, the next projection tick does NOT re-mint its
    concern (the thread is 'addressed', no longer open) — the loop converges."""
    b, pool = bridge_recip
    tid = await R.note_thread(pool, owner_agent="", person_ref="alice", summary="the interview")
    await b._refresh_relational_threads()
    pool.by_id[9] = {"speech_act": "relate",
                     "substance": {"thread_id": tid, "person_ref": "alice"}}
    await b._integrate_relate_reciprocation(pool, 9, outcome_strength=0.8)
    await b._refresh_relational_threads()              # next tick
    assert not any(c.target_kind == "relational_thread" for c in b._drives.concerns.all())
