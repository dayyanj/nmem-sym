"""Relational self, Step 0 — the interaction-event contract.

Behavioural tests over a small in-memory fake pool that models the two guarantees
the schema encodes: idempotency on ``event_id`` and exactly-once consumption via
``consumed_at``. Default-off is a strict no-op. No real database is used.
"""
import pytest

from nmem_sym import config as cfg
from nmem_sym import interaction_events as ie
from nmem_sym.interaction_events import (
    COUNTERPART_TYPES,
    ROLES,
    InteractionEvent,
    events_for_pair,
    mark_consumed,
    record_interaction_event,
    unconsumed_events,
)


# ── A fake asyncpg pool that models symbol_interaction_events ──────────────

class FakePool:
    """Interprets just the statements this module issues, modelling the unique
    event_id and the consumed_at checkpoint so the tests exercise real contract
    behaviour rather than mock call-counting."""

    def __init__(self):
        self.rows: list[dict] = []
        self._seq = 0
        self._clock = 0

    async def execute(self, sql, *args):
        # _ensure_table's CREATE TABLE … — nothing to model.
        return None

    async def fetchval(self, sql, *args):
        if "INSERT INTO symbol_interaction_events" in sql:
            event_id = args[0]
            if any(r["event_id"] == event_id for r in self.rows):
                return None  # ON CONFLICT (event_id) DO NOTHING
            self._seq += 1
            self._clock += 1
            self.rows.append({
                "id": self._seq,
                "event_id": event_id,
                "owner_agent": args[1],
                "counterpart_ref": args[2],
                "counterpart_type": args[3],
                "counterpart_node_id": args[4],
                "role": args[5],
                "outcome": args[6],
                "domain": args[7],
                "valence": args[8],
                "weight": args[9],
                "occurred_at": self._clock,
                "source_kind": args[10],
                "source_ref": args[11],   # JSON string, as asyncpg returns jsonb
                "consumed_at": None,
                "metadata": args[12],     # JSON string
            })
            return self._seq
        raise AssertionError(f"unexpected fetchval SQL: {sql[:60]}")

    async def fetch(self, sql, *args):
        if "UPDATE symbol_interaction_events" in sql and "consumed_at = NOW()" in sql:
            ids = set(args[0])
            marked = []
            for r in self.rows:
                if r["event_id"] in ids and r["consumed_at"] is None:
                    r["consumed_at"] = self._clock + 1
                    marked.append({"event_id": r["event_id"]})
            return marked
        if "consumed_at IS NULL" in sql and "ORDER BY occurred_at ASC" in sql:
            owner, limit = args[0], args[1]
            rows = [r for r in self.rows
                    if r["owner_agent"] == owner and r["consumed_at"] is None]
            rows.sort(key=lambda r: r["occurred_at"])
            return rows[:limit]
        if "AND domain = $3" in sql:
            owner, cp, domain, limit = args
            rows = [r for r in self.rows if r["owner_agent"] == owner
                    and r["counterpart_ref"] == cp and r["domain"] == domain]
            rows.sort(key=lambda r: r["occurred_at"], reverse=True)
            return rows[:limit]
        if "counterpart_ref = $2" in sql:  # events_for_pair, no domain
            owner, cp, limit = args
            rows = [r for r in self.rows if r["owner_agent"] == owner
                    and r["counterpart_ref"] == cp]
            rows.sort(key=lambda r: r["occurred_at"], reverse=True)
            return rows[:limit]
        raise AssertionError(f"unexpected fetch SQL: {sql[:60]}")


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.setattr(ie, "_table_ready", False)


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setattr(cfg.settings, "relational_self_enabled", True)


# ── default-off is a strict no-op ─────────────────────────────────────────

@pytest.mark.asyncio
async def test_disabled_by_default_is_noop(monkeypatch):
    monkeypatch.setattr(cfg.settings, "relational_self_enabled", False)
    pool = FakePool()
    ok = await record_interaction_event(
        pool, event_id="episode:1", owner_agent="michelle",
        counterpart_ref="dj-ai", counterpart_type="agent", outcome="relied_on")
    assert ok is False
    assert pool.rows == []
    assert await unconsumed_events(pool, owner_agent="michelle") == []


# ── idempotency on event_id ───────────────────────────────────────────────

@pytest.mark.asyncio
async def test_record_is_idempotent_on_event_id(on):
    pool = FakePool()
    first = await record_interaction_event(
        pool, event_id="episode:42", owner_agent="michelle",
        counterpart_ref="dj-ai", counterpart_type="agent",
        role="beneficiary", outcome="relied_on", domain="reasoning", valence=0.8)
    dup = await record_interaction_event(
        pool, event_id="episode:42", owner_agent="michelle",
        counterpart_ref="dj-ai", counterpart_type="agent",
        role="beneficiary", outcome="relied_on", domain="reasoning", valence=0.8)
    assert first is True
    assert dup is False                       # re-emitting the same outcome is a no-op
    assert len(pool.rows) == 1                # exactly one durable row


@pytest.mark.asyncio
async def test_missing_keys_rejected(on):
    pool = FakePool()
    assert await record_interaction_event(
        pool, event_id="", owner_agent="m", counterpart_ref="x") is False
    assert await record_interaction_event(
        pool, event_id="e:1", owner_agent="m", counterpart_ref="") is False
    assert pool.rows == []


# ── generality: the counterpart is any world-entity, not just an agent ─────

@pytest.mark.asyncio
async def test_counterpart_can_be_a_tool_or_domain(on):
    pool = FakePool()
    await record_interaction_event(
        pool, event_id="episode:7", owner_agent="michelle",
        counterpart_ref="writer-27b", counterpart_type="tool",
        role="operator", outcome="failed", domain="content", valence=-0.6,
        source_kind="episode", source_ref={"episode_id": 7})
    await record_interaction_event(
        pool, event_id="episode:8", owner_agent="michelle",
        counterpart_ref="content-pipeline", counterpart_type="domain",
        role="actor", outcome="succeeded", domain="content", valence=0.4)
    evs = await unconsumed_events(pool, owner_agent="michelle")
    kinds = {e.counterpart_type for e in evs}
    assert kinds == {"tool", "domain"}
    tool_ev = next(e for e in evs if e.counterpart_type == "tool")
    assert isinstance(tool_ev, InteractionEvent)
    assert tool_ev.valence == -0.6
    assert tool_ev.source_ref == {"episode_id": 7}   # JSON round-trips from text


# ── the consolidator's scan + exactly-once consumption ────────────────────

@pytest.mark.asyncio
async def test_unconsumed_scan_is_owner_scoped_and_ordered(on):
    pool = FakePool()
    await record_interaction_event(pool, event_id="e:1", owner_agent="michelle",
                                   counterpart_ref="founder", outcome="approved")
    await record_interaction_event(pool, event_id="e:2", owner_agent="michelle",
                                   counterpart_ref="founder", outcome="corrected")
    await record_interaction_event(pool, event_id="e:3", owner_agent="dj-ai",
                                   counterpart_ref="founder", outcome="approved")
    evs = await unconsumed_events(pool, owner_agent="michelle")
    assert [e.event_id for e in evs] == ["e:1", "e:2"]   # oldest-first, scoped to owner


@pytest.mark.asyncio
async def test_mark_consumed_is_exactly_once(on):
    pool = FakePool()
    await record_interaction_event(pool, event_id="e:1", owner_agent="michelle",
                                   counterpart_ref="founder", outcome="approved")
    await record_interaction_event(pool, event_id="e:2", owner_agent="michelle",
                                   counterpart_ref="founder", outcome="corrected")

    first = await mark_consumed(pool, ["e:1", "e:2"])
    second = await mark_consumed(pool, ["e:1", "e:2"])   # re-run over same window
    assert first == 2
    assert second == 0                                   # frequency-independent
    assert await unconsumed_events(pool, owner_agent="michelle") == []


# ── per-relationship history ──────────────────────────────────────────────

@pytest.mark.asyncio
async def test_events_for_pair_scopes_by_counterpart_and_domain(on):
    pool = FakePool()
    await record_interaction_event(pool, event_id="e:1", owner_agent="michelle",
                                   counterpart_ref="founder", outcome="approved",
                                   domain="outreach")
    await record_interaction_event(pool, event_id="e:2", owner_agent="michelle",
                                   counterpart_ref="founder", outcome="corrected",
                                   domain="engineering")
    await record_interaction_event(pool, event_id="e:3", owner_agent="michelle",
                                   counterpart_ref="dj-ai", outcome="relied_on",
                                   domain="reasoning")

    all_founder = await events_for_pair(pool, owner_agent="michelle",
                                        counterpart_ref="founder")
    assert {e.event_id for e in all_founder} == {"e:1", "e:2"}   # not dj-ai

    outreach = await events_for_pair(pool, owner_agent="michelle",
                                     counterpart_ref="founder", domain="outreach")
    assert [e.event_id for e in outreach] == ["e:1"]             # domain-scoped


# ── the documented vocabularies exist (validation-in-review) ──────────────

def test_vocabularies_present():
    assert {"agent", "tool", "domain", "artifact", "concept"} <= COUNTERPART_TYPES
    assert {"actor", "beneficiary", "steward", "requestor"} <= ROLES


def test_insert_uses_on_conflict_do_nothing():
    # The idempotency guarantee lives in the INSERT clause + unique index, NOT in
    # the fake pool — so guard them structurally (codex step-1 review #5): dropping
    # either must fail a test rather than pass silently.
    assert "ON CONFLICT (event_id) DO NOTHING" in ie._INSERT_SQL
    assert "ux_interaction_events_event_id" in ie.INTERACTION_EVENTS_TABLE_SQL


@pytest.mark.asyncio
async def test_fresh_event_emits_viz(monkeypatch):
    # nmem-viz: a fresh interaction-event emits relational.event; a duplicate does not.
    from nmem_sym import viz_events
    monkeypatch.setattr(ie, "_table_ready", True)   # skip DDL on the tiny fake
    captured = []
    viz_events.viz_enable()
    handler = lambda et, d: captured.append((et, d))  # noqa: E731
    viz_events.viz_on(handler)

    class _P:
        def __init__(self): self.seen = set()
        async def fetchval(self, sql, *a):
            eid = a[0]
            if eid in self.seen:
                return None
            self.seen.add(eid)
            return 1
    try:
        await ie.insert_event(_P(), event_id="e:1", owner_agent="m",
                              counterpart_ref="symbol_node:10", counterpart_node_id=10,
                              role="engager", outcome="engaged", valence=0.7, weight=0.5,
                              source_kind="surfacing")
    finally:
        viz_events.viz_off(handler)
        viz_events.viz_disable()

    assert captured and captured[0][0] == "relational.event"
    assert captured[0][1]["counterpart_ref"] == "symbol_node:10"
    assert captured[0][1]["valence"] == 0.7
