"""T051 — a drive discharge must settle the SPECIFIC concern the completed work was for, not
whatever happens to be top() at completion time.

Two real, confirmed sites:
  1. discharge_drive(goal_id=...) — the host goal-pursuit path knows the completed GOAL but not the
     concern; the concern is resolved from symbol_goals.source_ref->>'target_key' (Part A).
  2. _integrate_relate_reciprocation — resolves the matched relational_thread concern (a), then
     discharges `social`; without naming that concern the discharge would settle top()'s highest
     social concern — a DIFFERENT thread that stayed live after ours was popped (Part B).

DB-free: fake pool/drives; a real ConcernStore proves the targeting.
"""
from types import SimpleNamespace

import pytest

from nmem_sym import config as sym_config
from nmem_sym import relationships as rel_mod
from nmem_sym.bridge import SymbolBridge
from nmem_sym.concerns import ConcernStore, concern_key
from nmem_sym.drives import DriveAccumulator
from tests.test_bridge import make_mock_graph


# ── drives layer: diffuse discharge relieves the scalar, never a concern ──────

@pytest.mark.asyncio
async def test_diffuse_discharge_relieves_scalar_and_leaves_concern():
    acc = DriveAccumulator()
    acc.concerns.reinforce("integration", "region", {"region": "x"}, 1.0, "", 3.0)
    key = concern_key("integration", "region", {"region": "x"})
    acc.drives["integration"].pressure = 0.8
    before = acc.drives["integration"].pressure

    ok = await acc.discharge("integration", outcome_strength=1.0, diffuse=True)

    assert ok is True
    assert acc.drives["integration"].pressure < before   # diffuse (passive-drift) scalar relieved
    assert acc.concerns.get(key) is not None             # the concern is NOT selected/settled


@pytest.mark.asyncio
async def test_diffuse_never_selects_a_higher_pressure_concern():
    """diffuse=True must not fall through to top() even when a live concern exists."""
    acc = DriveAccumulator()
    acc.concerns.reinforce("integration", "region", {"region": "hot"}, 2.0, "", 3.0)
    key = concern_key("integration", "region", {"region": "hot"})
    p_before = acc.concerns.get(key).pressure
    await acc.discharge("integration", outcome_strength=1.0, diffuse=True)
    assert acc.concerns.get(key) is not None
    assert acc.concerns.get(key).pressure == pytest.approx(p_before)   # concern pressure untouched


# ── Part A: discharge_drive(goal_id=...) resolves target_key ──────────────────

class _FakeDrives:
    def __init__(self):
        self.calls = []

    async def discharge(self, name, outcome_strength=1.0, concern_key=None, diffuse=False):
        self.calls.append((name, outcome_strength, concern_key))
        return True


class _FakePool:
    def __init__(self, target_key):
        self.target_key, self.queries = target_key, []

    async def fetchval(self, sql, *args):
        self.queries.append((sql, args))
        return self.target_key


def _bridge(target_key):
    b = SymbolBridge(make_mock_graph())
    b._drives = _FakeDrives()
    b._graph = SimpleNamespace(pool=_FakePool(target_key))
    return b


@pytest.mark.asyncio
async def test_goal_id_resolves_concern_from_source_ref():
    b = _bridge("concern:social:thread:42")
    await b.discharge_drive("integration", 1.0, goal_id=42)
    assert b._drives.calls == [("integration", 1.0, "concern:social:thread:42")]
    assert b._graph.pool.queries and "source_ref->>'target_key'" in b._graph.pool.queries[0][0]


@pytest.mark.asyncio
async def test_explicit_concern_key_wins_no_lookup():
    b = _bridge("concern:should_not_be_used")
    await b.discharge_drive("integration", 1.0, concern_key="concern:explicit", goal_id=42)
    assert b._drives.calls[-1] == ("integration", 1.0, "concern:explicit")
    assert b._graph.pool.queries == []          # concern_key given → goal lookup short-circuited


@pytest.mark.asyncio
async def test_goal_without_target_key_falls_back_to_none():
    b = _bridge(None)                            # goal row has no source_ref.target_key
    await b.discharge_drive("integration", 1.0, goal_id=99)
    assert b._drives.calls[-1] == ("integration", 1.0, None)   # → drives.discharge uses top()


@pytest.mark.asyncio
async def test_no_goal_no_concern_is_legacy_top():
    b = _bridge("unused")
    await b.discharge_drive("integration", 1.0)
    assert b._drives.calls[-1] == ("integration", 1.0, None)
    assert b._graph.pool.queries == []          # no goal_id → no lookup


# ── Part B: relate reciprocation settles the matched thread, not top() ────────

class _RelPool:
    async def fetchrow(self, sql, *args):
        # the delivered relate row is for thread tA
        return {"speech_act": "relate", "substance": {"person_ref": "p1", "thread_id": "tA"}}


@pytest.mark.asyncio
async def test_relate_discharge_targets_matched_concern_not_top(monkeypatch):
    store = ConcernStore(floor=0.05, max_per_drive=50, decay_rate=0.1)
    # thread tA (ours, lower pressure) and tB (a DIFFERENT live thread, higher pressure → top())
    store.reinforce("social", "relational_thread", {"thread_id": "tA", "person_ref": "p1"},
                    0.5, "thread A", 3.0)
    store.reinforce("social", "relational_thread", {"thread_id": "tB", "person_ref": "p1"},
                    2.0, "thread B", 3.0)
    keyA = concern_key("social", "relational_thread", {"thread_id": "tA", "person_ref": "p1"})
    keyB = concern_key("social", "relational_thread", {"thread_id": "tB", "person_ref": "p1"})
    assert store.top("social").key == keyB      # precondition: tB would be the top() victim

    b = SymbolBridge(make_mock_graph())
    b._drives = SimpleNamespace(concerns=store)

    captured = {}
    async def fake_discharge(name, outcome_strength=1.0, concern_key=None, goal_id=None, diffuse=False):
        captured["args"] = (name, outcome_strength, concern_key, diffuse)
        return True
    monkeypatch.setattr(b, "discharge_drive", fake_discharge)

    # neutralise the relationship DB writes + the optional social-contract / attunement branches
    async def _ident(pool, *, owner_agent, ref):
        return ref
    async def _anoop(*a, **k):
        return None
    monkeypatch.setattr(rel_mod, "canonical_person_ref", _ident)
    monkeypatch.setattr(rel_mod, "resolve_thread", _anoop)
    monkeypatch.setattr(rel_mod, "get_relationship", _anoop)
    monkeypatch.setattr(rel_mod, "upsert_relationship", _anoop)
    monkeypatch.setattr(sym_config.settings, "drives_contract_social", False)
    monkeypatch.setattr(sym_config.settings, "companion_attunement_enabled", False)

    await b._integrate_relate_reciprocation(_RelPool(), utterance_id=1, outcome_strength=0.9)

    # (a) resolved OUR thread's concern; the discharge is DIFFUSE — no concern_key, so it can never
    # select top()'s (tB) and settle an unrelated still-open thread.
    assert captured["args"] == ("social", 0.9, None, True)
    assert store.get(keyA) is None              # (a) resolved ours
    assert store.get(keyB) is not None          # the higher-pressure sibling is untouched


@pytest.mark.asyncio
async def test_relate_discharge_is_diffuse_even_with_unrelated_live_concern(monkeypatch):
    """Even when our thread's concern is already gone but ANOTHER social thread is live, the warm
    discharge is diffuse — it must never select that unrelated concern (the T051 bug), and the
    unrelated thread stays open."""
    store = ConcernStore(floor=0.05, max_per_drive=50, decay_rate=0.1)
    store.reinforce("social", "relational_thread", {"thread_id": "tOTHER", "person_ref": "p1"},
                    1.0, "other", 3.0)
    keyOther = concern_key("social", "relational_thread", {"thread_id": "tOTHER", "person_ref": "p1"})

    b = SymbolBridge(make_mock_graph())
    b._drives = SimpleNamespace(concerns=store)

    captured = {}
    async def fake_discharge(name, outcome_strength=1.0, concern_key=None, goal_id=None, diffuse=False):
        captured["args"] = (name, outcome_strength, concern_key, diffuse)
        return True
    monkeypatch.setattr(b, "discharge_drive", fake_discharge)

    async def _ident(pool, *, owner_agent, ref):
        return ref
    async def _anoop(*a, **k):
        return None
    monkeypatch.setattr(rel_mod, "canonical_person_ref", _ident)
    monkeypatch.setattr(rel_mod, "resolve_thread", _anoop)
    monkeypatch.setattr(rel_mod, "get_relationship", _anoop)
    monkeypatch.setattr(rel_mod, "upsert_relationship", _anoop)
    monkeypatch.setattr(sym_config.settings, "drives_contract_social", False)
    monkeypatch.setattr(sym_config.settings, "companion_attunement_enabled", False)

    await b._integrate_relate_reciprocation(_RelPool(), utterance_id=1, outcome_strength=0.9)
    assert captured["args"] == ("social", 0.9, None, True)   # diffuse — never selects a concern
    assert store.get(keyOther) is not None                   # the unrelated thread stays open
