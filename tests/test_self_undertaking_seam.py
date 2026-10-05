"""bridge.note_self_undertaking — the relational lane's missing bootstrap (design §13).

Every other way into that lane is update-only or keyed to an utterance the agent itself initiated,
so the only creator of a Relationship was a commitment extracted from conversation — which requires
having been ASKED for something with a deadline. On agent_m that produced zero rows across months
of real chat. note_thread creates the Relationship when absent, so a volunteered promise in
ordinary conversation is now enough to start knowing someone.
"""
import pytest
from unittest.mock import AsyncMock

from nmem_sym import config as sym_config
from nmem_sym import relationships
from nmem_sym.bridge import SymbolBridge
from tests.test_bridge import make_mock_graph

pytestmark = pytest.mark.asyncio


@pytest.fixture
def b(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "companion_mode", True)
    monkeypatch.setattr(sym_config.settings, "companion_self_undertaking_enabled", True)
    br = SymbolBridge(make_mock_graph())
    monkeypatch.setattr(br, "_agent_id", "agent_m")
    return br


async def _spy(monkeypatch):
    calls = []

    async def fake(pool, **kw):
        calls.append(kw)
        return kw.get("thread_id")
    monkeypatch.setattr(relationships, "note_thread", fake)
    return calls


async def test_records_a_thread_against_the_person(b, monkeypatch):
    calls = await _spy(monkeypatch)
    tid = await b.note_self_undertaking(
        person_ref="person:42", description="get back to Operator about the invoice format")
    assert tid and tid.startswith("undertook:")
    assert calls[0]["person_ref"] == "person:42"
    assert calls[0]["owner_agent"] == "agent_m"
    assert calls[0]["summary"] == "get back to Operator about the invoice format"


async def test_salience_sits_between_a_commitment_and_a_soft_matter(b, monkeypatch):
    """Arbitration is pure salience, so the ORDER is the contract: a formal commitment (~0.5) > a
    volunteered undertaking (explicit but undeadlined) > a soft 'thing that matters' (<=0.4)."""
    calls = await _spy(monkeypatch)
    await b.note_self_undertaking(person_ref="person:42", description="x")
    assert 0.4 < calls[0]["salience"] < 0.5


async def test_repeating_the_same_promise_refreshes_rather_than_stacks(b, monkeypatch):
    calls = await _spy(monkeypatch)
    await b.note_self_undertaking(person_ref="person:42", description="Get back to them")
    await b.note_self_undertaking(person_ref="person:42", description="get back to THEM")
    assert calls[0]["thread_id"] == calls[1]["thread_id"], "id must be case-insensitive per promise"


async def test_thread_id_namespace_cannot_collide_with_the_other_producers(b, monkeypatch):
    """P1 uses `commit:<id>`, P2 uses `matter:<hash>`. A shared namespace would let one producer's
    reconcile pass resolve another's threads away."""
    calls = await _spy(monkeypatch)
    await b.note_self_undertaking(person_ref="person:42", description="x")
    tid = calls[0]["thread_id"]
    assert tid.startswith("undertook:") and not tid.startswith(("commit:", "matter:"))


@pytest.mark.parametrize("flag", ["companion_mode", "companion_self_undertaking_enabled"])
async def test_either_flag_off_is_inert(b, monkeypatch, flag):
    calls = await _spy(monkeypatch)
    monkeypatch.setattr(sym_config.settings, flag, False)
    assert await b.note_self_undertaking(person_ref="person:42", description="x") is None
    assert calls == []


@pytest.mark.parametrize("person,desc", [("", "x"), ("person:42", ""), ("person:42", "   ")])
async def test_missing_args_are_a_no_op(b, monkeypatch, person, desc):
    calls = await _spy(monkeypatch)
    assert await b.note_self_undertaking(person_ref=person, description=desc) is None
    assert calls == []


async def test_a_persist_failure_never_raises_into_the_turn(b, monkeypatch):
    monkeypatch.setattr(relationships, "note_thread", AsyncMock(side_effect=RuntimeError("db")))
    assert await b.note_self_undertaking(person_ref="person:42", description="x") is None
