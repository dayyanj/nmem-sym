"""Relational self, Step 1 — the obligation → interaction-event mapper (pure) +
the bridge adapter that drives it. No real database is used."""
import types
from datetime import datetime, timedelta, timezone

import pytest

from nmem_sym import config as cfg
from nmem_sym import interaction_events as ie
from nmem_sym.interaction_events import COUNTERPART_TYPES, ROLES
from nmem_sym.relational_producers import (
    goal_lead_verbs,
    is_ecological_counterpart,
    obligation_event_kwargs,
    record_engagement_from_ledger,
    surfacing_engagement_kwargs,
)

from tests.test_interaction_events import FakePool


# ── the pure mapper ───────────────────────────────────────────────────────

def test_fulfilled_ontime_is_positive():
    kw = obligation_event_kwargs(
        obligation_id=7, requester_id=1, requestor_name="founder",
        kind="fulfilled", late=False, owner_agent="agent_m",
        created_epoch=1000, deadline_epoch=2000)
    assert kw["event_id"] == "obligation:agent_m:7:1000:2000:fulfilled"
    assert kw["counterpart_ref"] == "requestor:1"        # keyed by STABLE id
    assert kw["metadata"] == {"name": "founder"}         # display name rides in metadata
    assert kw["counterpart_type"] in COUNTERPART_TYPES
    assert kw["role"] in ROLES and kw["role"] == "obligor"
    assert kw["outcome"] == "fulfilled"
    assert kw["owner_agent"] == "agent_m"
    assert kw["valence"] > 0
    assert kw["source_kind"] == "obligation"
    # instance turn_id DROPS kind so the whole lifecycle is ONE episode (§13.5):
    assert kw["source_ref"] == {"turn_id": "obligation:agent_m:7:1000:2000",
                                "obligation_id": 7, "requester_id": 1, "late": False}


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
        obligation_id=9, requester_id=2, requestor_name="agent_a", kind="missed")
    breached = obligation_event_kwargs(
        obligation_id=9, requester_id=2, requestor_name="agent_a", kind="breached")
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
                                owner_agent="agent_m")
    b = obligation_event_kwargs(obligation_id=1, requester_id=1,
                                requestor_name="founder", kind="fulfilled",
                                owner_agent="agent_a")
    assert a["event_id"] != b["event_id"]


def test_missing_requestor_name_still_keys_on_id():
    # Name-carry: no display name is fine — the belief keys on the stable id and the
    # (empty) name rides in metadata, to be filled by a later event that has one.
    kw = obligation_event_kwargs(
        obligation_id=1, requester_id=42, requestor_name="", kind="fulfilled")
    assert kw["counterpart_ref"] == "requestor:42"
    assert kw["metadata"] == {"name": ""}


def test_missing_requester_id_is_skipped():
    # A stable identity is required — without it the counterpart can't be keyed.
    assert obligation_event_kwargs(
        obligation_id=1, requester_id=None, requestor_name="founder", kind="fulfilled") is None
    assert obligation_event_kwargs(
        obligation_id=1, requester_id="", requestor_name="founder", kind="fulfilled") is None


def test_unknown_kind_is_skipped():
    assert obligation_event_kwargs(
        obligation_id=1, requester_id=1, requestor_name="x", kind="renegotiated") is None
    assert obligation_event_kwargs(
        obligation_id=1, requester_id=1, requestor_name="x", kind="abandoned") is None


# ── the bridge adapter (duck-typed self; real ledger + mapper + record path) ──

def _fake_self(ledger, pool, agent_id="agent_m"):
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
    assert row["counterpart_ref"] == f"requestor:{obl.requester_id}"   # keyed by stable id
    assert row["outcome"] == "fulfilled"
    assert row["owner_agent"] == "agent_m"
    assert row["event_id"].startswith(f"obligation:agent_m:{obl.id}:")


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
        owner_agent="agent_m", turn_id="t1", node_id=42, node_label="loyalty program",
        node_type="entity", outcome=0.8, weight=0.5, surface_kind="activation")
    assert kw["event_id"] == "engage:agent_m:t1:42"       # keyed by TURN, not ledger row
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

def _ledger_row(rid, node_ids, outcome, turn=None, agent="agent_m", kind="activation"):
    return {"id": rid, "agent_id": agent, "turn_id": turn or f"t{rid}",
            "surface_kind": kind, "node_ids": node_ids, "outcome": outcome,
            "surfaced_at": None, "relational_processed_at": None}


def _node(nid, label, ntype):
    return {"id": nid, "normalized_label": label, "node_type": ntype}


class _EngagePool:
    def __init__(self, ledger_rows, node_rows, goal_objectives=()):
        self.ledger_rows = ledger_rows
        self.node_rows = node_rows
        self.goal_objectives = list(goal_objectives)   # for goal_lead_verbs (attribution filter)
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
        if "FROM symbol_goals" in sql:
            return [{"objective": o} for o in self.goal_objectives]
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
             _node(12, "agent_a", "agent"), _node(13, "cov", "self_coverage")]  # 12,13 excluded
    pool = _EngagePool(ledger, nodes)
    stats = await record_engagement_from_ledger(pool)
    assert stats["events"] == 3
    assert set(pool.inserted) == {"engage:agent_m:t1:10",
                                  "engage:agent_m:t1:11",
                                  "engage:agent_m:t2:11"}
    assert all(v["role"] == "engager" and v["outcome"] == "engaged"
               for v in pool.inserted.values())
    # diffuse weight: row1 has 2 eligible -> 0.5; row2 has 1 -> 1.0
    assert pool.inserted["engage:agent_m:t1:10"]["weight"] == 0.5
    assert pool.inserted["engage:agent_m:t2:11"]["weight"] == 1.0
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


# ── attribution fix: ecological-counterpart eligibility (design §14.4) ─────────
# A durable ecological counterpart is a THING/being in the world, not the agent's own
# intention/task/self-reference. The task/goal nodes re-activate every turn a goal is
# worked and would otherwise masquerade as relationships (a self-reinforcing task-lock
# loop). Predicate is agent_agnostic: it self-calibrates from the agent's goal verbs.

_AGENT_M_GOALS = [
    "compile a structured inventory of operator james's articulated decisions",
    "identify and map the specific technical intersection between spwig and cocos",
    "cross-reference the deployment ip addresses and ci/cd runner egress",
    "map the specific technical architecture and interaction patterns",
]


@pytest.mark.asyncio
async def test_goal_lead_verbs_are_self_calibrated():
    # base-form leading verbs of the agent's OWN objectives (no hardcoded list)
    class _P:
        async def fetch(self, sql, *a):
            assert "FROM symbol_goals" in sql
            return [{"objective": o} for o in _AGENT_M_GOALS]
    verbs = await goal_lead_verbs(_P(), "agent_m")
    assert {"compile", "identify", "cross", "map"} <= verbs


def test_ecological_keeps_durable_entities():
    verbs = frozenset({"compile", "identify", "cross", "map"})
    for lbl, t in [("structured profile of operator james", "entity"),
                   ("spwig", "entity"),
                   ("operator james's core philosophical tenets", "concept"),
                   ("spwig's agpl codebase", "entity"),
                   ("public writings", "concept"),
                   ("identification of address matches", "concept")]:  # nominalized RESULT — kept
        assert is_ecological_counterpart(lbl, t, goal_lead_verbs=verbs), lbl


def test_ecological_drops_self_references():
    for lbl in ("goal #22", "pursuit of goal #11", "pursuit", "pursued goal #8"):
        assert not is_ecological_counterpart(lbl, "entity")


def test_ecological_drops_agent_task_verbs():
    verbs = frozenset({"compile", "identify", "cross", "map"})
    for lbl in ("compile a cross referenced dossier mapping the overlap",
                "map the spwig technical architecture",
                "mapping the overlap between cocos and spwig",     # gerund of an agent verb
                "cross referencing of officers directors"):
        assert not is_ecological_counterpart(lbl, "concept", goal_lead_verbs=verbs), lbl


def test_ecological_gerund_caught_only_when_agent_uses_that_verb():
    # An inflected task phrase is caught when its BASE verb is one the agent uses…
    assert not is_ecological_counterpart("extracting the tech stack", "concept",
                                         goal_lead_verbs=frozenset({"extract"}))
    # …but a lone '-ing' noun is NOT flagged (no verb match) — 'pricing'/'marketing'
    # end in -ing and are real entities (conservative: don't nuke bonds).
    assert is_ecological_counterpart("pricing", "entity", goal_lead_verbs=frozenset())
    assert is_ecological_counterpart("marketing strategy", "concept", goal_lead_verbs=frozenset())
    # 'matching' with no 'match' goal-verb stays a (borderline) kept counterpart.
    assert is_ecological_counterpart("matching business registration addresses",
                                     "entity", goal_lead_verbs=frozenset())


def test_ecological_drops_degenerate_generics():
    for lbl in ("agent", "goal", "task", "it", "  Agent "):   # whole-label, case/space-insensitive
        assert not is_ecological_counterpart(lbl, "entity", goal_lead_verbs=frozenset())


def test_ecological_keeps_labels_that_merely_start_with_a_generic():
    # codex: the degenerate guard is WHOLE-label — a real thing whose first token is a
    # generic must survive.
    for lbl in ("agent architecture", "task scheduler", "goal alignment framework",
                "it infrastructure"):
        assert is_ecological_counterpart(lbl, "concept", goal_lead_verbs=frozenset()), lbl


def test_ecological_wrong_type_is_never_counterpart():
    assert not is_ecological_counterpart("spwig", "agent")     # social, not ecological
    assert not is_ecological_counterpart("spwig", "self_coverage")


@pytest.mark.asyncio
async def test_batch_skips_task_nodes_and_reweights(_engage_on):
    # A turn touches one durable bond + two of the agent's own task nodes. Only the bond
    # becomes an event, and diffuse weight reflects the 1 eligible node (not 3).
    ledger = [_ledger_row(1, [10, 20, 21], 0.8)]
    nodes = [_node(10, "spwig", "entity"),
             _node(20, "map the spwig technical architecture", "concept"),
             _node(21, "mapping the overlap between cocos and spwig", "concept")]
    pool = _EngagePool(ledger, nodes, goal_objectives=_AGENT_M_GOALS)
    stats = await record_engagement_from_ledger(pool)
    assert stats["events"] == 1
    assert set(pool.inserted) == {"engage:agent_m:t1:10"}
    assert stats["task_skipped"] == 2
    assert pool.inserted["engage:agent_m:t1:10"]["weight"] == 1.0   # 1 eligible, not 1/3


# ── active actuator wiring: _apply_relational_attention (design §14.4) ─────────

@pytest.mark.asyncio
async def test_apply_relational_attention_focuses_in_active(monkeypatch):
    from types import SimpleNamespace
    from nmem_sym.bridge import SymbolBridge
    from nmem_sym import relational_surface as rs
    from nmem_sym.relational_surface import RelationalDirective

    nodes = [SimpleNamespace(id=1, activation=0.9),
             SimpleNamespace(id=2, activation=0.5),   # novel (rarely activated)
             SimpleNamespace(id=3, activation=0.2),   # relationship, gets the boost
             SimpleNamespace(id=4, activation=0.4)]

    class _Pool:
        async def fetch(self, sql, *a):
            # base = salience (matches the offline eval); novelty = low activation_count
            return [{"id": 1, "salience": 0.9, "activation_count": 50},
                    {"id": 2, "salience": 0.5, "activation_count": 0},    # novel
                    {"id": 3, "salience": 0.2, "activation_count": 40},   # relationship (boosted)
                    {"id": 4, "salience": 0.4, "activation_count": 30}]
    fake = SimpleNamespace(_graph=SimpleNamespace(pool=_Pool()), effective_owner=lambda: "m")

    monkeypatch.setattr(rs, "attend_params", lambda: (2, 1))
    async def _dir(*a, **k): return RelationalDirective(input_state="ok", attention_boost={3: 0.5})
    monkeypatch.setattr(rs, "situated_directive_for", _dir)

    monkeypatch.setattr(rs, "mode", lambda: "active")
    out = await SymbolBridge._apply_relational_attention(fake, nodes)
    ids = {int(n.id) for n in out}
    assert len(out) == 2 and 2 in ids          # focused to K=2; novel node 2 protected by quota

    # canary / off must NOT alter the surfaced set (byte-identical, same object)
    monkeypatch.setattr(rs, "mode", lambda: "canary")
    assert await SymbolBridge._apply_relational_attention(fake, nodes) is nodes


@pytest.mark.asyncio
async def test_apply_relational_attention_failopen(monkeypatch):
    from types import SimpleNamespace
    from nmem_sym.bridge import SymbolBridge
    from nmem_sym import relational_surface as rs

    nodes = [SimpleNamespace(id=i, activation=0.5) for i in range(5)]
    class _BoomPool:
        async def fetch(self, *a): raise RuntimeError("db down")
    fake = SimpleNamespace(_graph=SimpleNamespace(pool=_BoomPool()), effective_owner=lambda: "m")
    monkeypatch.setattr(rs, "mode", lambda: "active")
    monkeypatch.setattr(rs, "attend_params", lambda: (2, 1))
    # a failing read must return the original nodes, never break retrieval
    assert await SymbolBridge._apply_relational_attention(fake, nodes) is nodes


# ── trust / deference producer (design §15 #1) ────────────────────────────────

from nmem_sym.relational_producers import approval_event_kwargs  # noqa: E402


def test_approval_kinds_and_valence_ordered():
    ap = approval_event_kwargs(authority_id=1, authority_name="founder", kind="approved")
    co = approval_event_kwargs(authority_id=1, authority_name="founder", kind="corrected")
    ov = approval_event_kwargs(authority_id=1, authority_name="founder", kind="overridden")
    assert ap["valence"] > co["valence"] > 0 > ov["valence"]      # endorse > instruct > 0 > override
    assert ap["source_kind"] == "approval" and ap["role"] == "actor"
    assert ap["outcome"] == "approved"
    assert ap["counterpart_ref"] == "authority:1"                 # STABLE id key, not name
    assert ap["metadata"]["name"] == "founder"                    # display name kept separate
    assert ap["counterpart_type"] == "agent"


def test_approval_keys_by_id_not_name():
    # two authorities sharing a display name stay DISTINCT; one renamed stays the SAME belief
    a = approval_event_kwargs(authority_id=1, authority_name="Chris", kind="approved")
    b = approval_event_kwargs(authority_id=2, authority_name="Chris", kind="approved")
    assert a["counterpart_ref"] != b["counterpart_ref"]           # same name, different id → distinct
    renamed = approval_event_kwargs(authority_id=1, authority_name="Christopher", kind="approved")
    assert renamed["counterpart_ref"] == a["counterpart_ref"]     # renamed → same belief
    # a missing stable id is unusable (can't key a durable belief)
    assert approval_event_kwargs(authority_id="", authority_name="x", kind="approved") is None


def test_approval_person_counterpart():
    kw = approval_event_kwargs(authority_id=42, authority_name="", kind="approved",
                               counterpart_type="person")
    assert kw["counterpart_type"] == "person"
    assert kw["counterpart_ref"] == "authority:42"
    assert kw["metadata"]["name"] == ""


def test_approval_unknown_kind_skipped():
    assert approval_event_kwargs(authority_id=1, authority_name="x", kind="ignored") is None
    assert approval_event_kwargs(authority_id=1, authority_name="x", kind="deleted") is None


def test_approval_event_id_idempotent_and_disambiguated():
    a = approval_event_kwargs(authority_id=1, authority_name="f", kind="approved",
                              subject_ref="act9", owner_agent="m", decided_epoch=100)
    a2 = approval_event_kwargs(authority_id=1, authority_name="f", kind="approved",
                               subject_ref="act9", owner_agent="m", decided_epoch=100)
    assert a["event_id"] == a2["event_id"]                        # same decision → idempotent
    # approved → corrected on the SAME subject is a distinct event (progression kept)
    c = approval_event_kwargs(authority_id=1, authority_name="f", kind="corrected",
                              subject_ref="act9", owner_agent="m", decided_epoch=100)
    assert c["event_id"] != a["event_id"]
    # a different authority, or a different subject, never collides
    b = approval_event_kwargs(authority_id=2, authority_name="g", kind="approved",
                              subject_ref="act9", owner_agent="m", decided_epoch=100)
    assert b["event_id"] != a["event_id"]


def test_approval_maps_to_deference_relation():
    from nmem_sym.relational_consolidator import relation_for_source, SUPPORTED_SOURCE_KINDS
    assert relation_for_source("approval") == "self_defers_to"    # NOT self_engages
    assert relation_for_source("surfacing") == "self_engages"     # kept distinct
    assert "approval" in SUPPORTED_SOURCE_KINDS                   # so it gets claimed + consolidated


@pytest.mark.asyncio
async def test_bridge_records_approval(monkeypatch):
    monkeypatch.setattr(cfg.settings, "relational_self_enabled", True)
    monkeypatch.setattr(ie, "_table_ready", False)
    from nmem_sym.bridge import SymbolBridge
    pool = FakePool()
    ok = await SymbolBridge.record_approval_interaction(
        _fake_self(None, pool), authority_id=7, authority_name="founder",
        kind="corrected", subject_ref="draft-3", counterpart_type="person")
    assert ok is True and len(pool.rows) == 1
    row = pool.rows[0]
    assert row["counterpart_ref"] == "authority:7" and row["counterpart_type"] == "person"
    assert row["outcome"] == "corrected" and row["owner_agent"] == "agent_m"
    assert row["event_id"].startswith("approval:agent_m:7:draft-3:")


@pytest.mark.asyncio
async def test_bridge_approval_noop_when_disabled(monkeypatch):
    monkeypatch.setattr(cfg.settings, "relational_self_enabled", False)
    from nmem_sym.bridge import SymbolBridge
    pool = FakePool()
    ok = await SymbolBridge.record_approval_interaction(
        _fake_self(None, pool), authority_id=1, kind="approved")
    assert ok is False and pool.rows == []


# ── social producer (design §15 #2) → self_relates_to ─────────────────────────

from nmem_sym.relational_producers import social_event_kwargs  # noqa: E402


def test_social_keys_by_recipient_id_with_name_metadata():
    kw = social_event_kwargs(recipient_id="u7", recipient_name="Ada", utterance_id=42,
                             owner_agent="agent_m")
    assert kw["counterpart_ref"] == "recipient:u7"        # stable id, not name
    assert kw["metadata"]["name"] == "Ada"
    assert kw["counterpart_type"] == "person" and kw["role"] == "actor"
    assert kw["source_kind"] == "social" and kw["outcome"] == "reached"
    assert kw["valence"] > 0                              # contact is a warm act
    assert kw["event_id"] == "social:agent_m:u7:42"
    assert kw["source_ref"]["turn_id"] == "social:u7:42"  # per-delivery episode key


def test_social_requires_recipient_and_finite_valence():
    assert social_event_kwargs(recipient_id="", recipient_name="x", utterance_id=1) is None
    assert social_event_kwargs(recipient_id="u1", recipient_name="x", utterance_id=1,
                               valence=float("nan")) is None


@pytest.mark.asyncio
async def test_bridge_records_social_from_delivered(monkeypatch):
    monkeypatch.setattr(cfg.settings, "relational_self_enabled", True)
    monkeypatch.setattr(ie, "_table_ready", False)
    from nmem_sym.bridge import SymbolBridge
    from nmem_sym import recipients
    recipients.register_recipient(recipients.Recipient(id="u7", name="Ada"))
    pool = FakePool()
    delivered = [{"id": 101, "addressee": "u7"}, {"id": 102, "addressee": "u7"}]
    await SymbolBridge._record_social_interactions(_fake_self(None, pool), delivered)
    assert len(pool.rows) == 2
    assert {r["counterpart_ref"] for r in pool.rows} == {"recipient:u7"}
    assert pool.rows[0]["owner_agent"] == "agent_m" and pool.rows[0]["outcome"] == "reached"


# ── moltbook social producer (T124 step c) → self_relates_to ──────────────────

from nmem_sym.relational_producers import moltbook_event_kwargs  # noqa: E402


def test_moltbook_keys_by_handle_and_maps_to_relates_to():
    from nmem_sym.relational_consolidator import relation_for_source, SUPPORTED_SOURCE_KINDS
    kw = moltbook_event_kwargs(peer_name="scout42", kind="replied",
                               interaction_ref="post_9", owner_agent="agent_m")
    # the handle is moltbook's durable id → namespaced counterpart_ref (no id key)
    assert kw["counterpart_ref"] == "moltbook:scout42"
    assert kw["counterpart_type"] == "agent" and kw["role"] == "actor"
    assert kw["source_kind"] == "moltbook" and kw["outcome"] == "replied"
    assert kw["valence"] > 0                              # a reply is warm contact
    assert kw["metadata"] == {"name": "scout42", "platform": "moltbook"}
    assert kw["event_id"] == "moltbook:agent_m:scout42:post_9:replied"
    assert kw["source_ref"]["turn_id"] == "moltbook:scout42:post_9:replied"
    # the social axis: moltbook is a distinct transport for the SAME relation as 'social'
    assert relation_for_source("moltbook") == "self_relates_to"
    assert "moltbook" in SUPPORTED_SOURCE_KINDS


def test_moltbook_handle_case_folded_for_key_display_preserved():
    # mixed-case references of the same handle must NOT split into two bonds
    upper = moltbook_event_kwargs(peer_name="Scout42", kind="replied", interaction_ref="c1")
    lower = moltbook_event_kwargs(peer_name="scout42", kind="replied", interaction_ref="c1")
    assert upper["counterpart_ref"] == lower["counterpart_ref"] == "moltbook:scout42"
    assert upper["event_id"] == lower["event_id"]                # same belief + same event (idempotent)
    assert upper["metadata"]["name"] == "Scout42"               # original casing kept for display


def test_moltbook_hostile_kinds_cool_the_bond():
    for k in ("blocked", "reported", "hostile"):
        kw = moltbook_event_kwargs(peer_name="troll", kind=k, interaction_ref="e1")
        assert kw is not None and kw["valence"] < 0


def test_moltbook_requires_handle_and_known_or_scored_kind():
    # no handle → skip
    assert moltbook_event_kwargs(peer_name="", kind="replied") is None
    assert moltbook_event_kwargs(peer_name="  ", kind="replied") is None
    # unknown kind with NO explicit valence → skip (never guess)
    assert moltbook_event_kwargs(peer_name="a", kind="poked") is None
    # unknown kind WITH an explicit score → allowed, clamped
    kw = moltbook_event_kwargs(peer_name="a", kind="poked", valence=2.0)
    assert kw is not None and kw["valence"] == 1.0
    # non-finite valence → skip
    assert moltbook_event_kwargs(peer_name="a", kind="replied", valence=float("inf")) is None


def test_moltbook_distinct_interactions_are_distinct_episodes():
    a = moltbook_event_kwargs(peer_name="p", kind="replied", interaction_ref="c1")
    b = moltbook_event_kwargs(peer_name="p", kind="replied", interaction_ref="c2")
    # same peer, distinct interactions → distinct event ids AND distinct episode turn_ids
    assert a["event_id"] != b["event_id"]
    assert a["source_ref"]["turn_id"] != b["source_ref"]["turn_id"]
    # re-emitting the SAME interaction is idempotent (identical event id → ON CONFLICT drops)
    a2 = moltbook_event_kwargs(peer_name="p", kind="replied", interaction_ref="c1")
    assert a["event_id"] == a2["event_id"]


def test_moltbook_direction_recorded_and_defaults_inbound():
    # Direction rides in source_ref for the consolidator's reciprocity gate (T124 Sybil guard).
    inb = moltbook_event_kwargs(peer_name="p", kind="mentioned", interaction_ref="c1")
    assert inb["source_ref"]["direction"] == "inbound"     # default is the conservative inbound
    out = moltbook_event_kwargs(peer_name="p", kind="commented", interaction_ref="c2",
                                direction="outbound")
    assert out["source_ref"]["direction"] == "outbound"
    # an unrecognised value is treated as inbound (never credits reciprocation not asserted)
    junk = moltbook_event_kwargs(peer_name="p", kind="commented", interaction_ref="c3",
                                 direction="sideways")
    assert junk["source_ref"]["direction"] == "inbound"
    # direction does NOT change the event identity (one interaction has one direction)
    assert out["event_id"] == moltbook_event_kwargs(
        peer_name="p", kind="commented", interaction_ref="c2")["event_id"]


@pytest.mark.asyncio
async def test_bridge_records_moltbook_interaction(monkeypatch):
    # both gates on → a moltbook interaction is recorded as a self_relates_to social event
    monkeypatch.setattr(cfg.settings, "relational_self_enabled", True)
    monkeypatch.setattr(cfg.settings, "moltbook_relational_enabled", True)
    monkeypatch.setattr(ie, "_table_ready", False)
    from nmem_sym.bridge import SymbolBridge
    pool = FakePool()
    ok = await SymbolBridge.record_moltbook_interaction(
        _fake_self(None, pool), peer_name="Scout42", kind="replied", interaction_ref="post_9")
    assert ok is True
    assert len(pool.rows) == 1
    row = pool.rows[0]
    assert row["counterpart_ref"] == "moltbook:scout42"   # case-folded handle key
    assert row["source_kind"] == "moltbook" and row["outcome"] == "replied"
    assert row["owner_agent"] == "agent_m"


@pytest.mark.asyncio
async def test_bridge_moltbook_gated_off_by_subflag(monkeypatch):
    # relational master ON but the moltbook sub-gate OFF → no write, returns False (default posture)
    monkeypatch.setattr(cfg.settings, "relational_self_enabled", True)
    monkeypatch.setattr(cfg.settings, "moltbook_relational_enabled", False)
    monkeypatch.setattr(ie, "_table_ready", False)
    from nmem_sym.bridge import SymbolBridge
    pool = FakePool()
    ok = await SymbolBridge.record_moltbook_interaction(
        _fake_self(None, pool), peer_name="scout42", kind="replied", interaction_ref="p1")
    assert ok is False and pool.rows == []


@pytest.mark.asyncio
async def test_bridge_mint_moltbook_reply_gating(monkeypatch):
    # verify the bridge seam's DOUBLE-GATE (the mint mechanics are covered in test_pending_utterances):
    # both gates on → delegates to pending.mint_moltbook_reply; sub-gate off → never called, returns None.
    from nmem_sym import pending
    from nmem_sym.bridge import SymbolBridge
    calls = []

    async def fake_mint(pool, **kw):
        calls.append(kw)
        return 42
    monkeypatch.setattr(pending, "mint_moltbook_reply", fake_mint)
    monkeypatch.setattr(cfg.settings, "relational_self_enabled", True)
    monkeypatch.setattr(cfg.settings, "moltbook_relational_enabled", True)
    pool = FakePool()
    rid = await SymbolBridge.mint_moltbook_reply(
        _fake_self(None, pool), peer_name="scout", text="nice", post_id="p1")
    assert rid == 42 and len(calls) == 1 and calls[0]["post_id"] == "p1"
    monkeypatch.setattr(cfg.settings, "moltbook_relational_enabled", False)
    rid2 = await SymbolBridge.mint_moltbook_reply(
        _fake_self(None, pool), peer_name="scout", text="nice", post_id="p1")
    assert rid2 is None and len(calls) == 1     # not called when the sub-gate is off


@pytest.mark.asyncio
async def test_bridge_record_moltbook_response_credits_our_reply(monkeypatch):
    # A peer responded on a thread WE replied to → close our delivered reply's loop with a warm
    # score (credit binds to the response), then STAMP the interaction so a replay can't re-credit
    # (codex idempotency). A thread we never replied to → no-op (a cold contact).
    from nmem_sym import pending
    from nmem_sym.bridge import SymbolBridge
    monkeypatch.setattr(cfg.settings, "relational_self_enabled", True)
    monkeypatch.setattr(cfg.settings, "moltbook_relational_enabled", True)

    async def fake_find(pool, *, post_id, peer_name="", interaction_ref=""):
        # the lookup is peer- AND interaction-aware now (codex)
        return {"id": 7, "peer_name": peer_name} if post_id == "p1" else None
    marked: list = []
    async def fake_mark(pool, uid, iref):
        marked.append((uid, iref))
    monkeypatch.setattr(pending, "find_delivered_moltbook_reply", fake_find)
    monkeypatch.setattr(pending, "mark_moltbook_reply_response", fake_mark)

    captured: dict = {}
    async def fake_rcr(**kw):
        captured.update(kw)
        return True                                       # the row actually transitioned
    me = _fake_self(None, FakePool())
    me.record_comms_response = fake_rcr

    ok = await SymbolBridge.record_moltbook_response(me, post_id="p1", kind="replied",
                                                     peer_name="scout", interaction_ref="c9")
    assert ok is True
    assert captured["utterance_id"] == 7
    assert captured["source"] == "drive:social" and captured["action_type"] == "moltbook_reply"
    assert captured["answered"] is True
    assert 0.5 < captured["outcome_strength"] <= 1.0      # 'replied' (v=0.3) → warm score
    assert marked == [(7, "c9")]                          # crediting interaction stamped for idempotency

    # never replied on this thread → no delivered reply found → no-op, returns False, no close/stamp
    captured.clear(); marked.clear()
    ok2 = await SymbolBridge.record_moltbook_response(me, post_id="other", kind="replied")
    assert ok2 is False and captured == {} and marked == []


@pytest.mark.asyncio
async def test_bridge_record_moltbook_response_false_when_not_transitioned(monkeypatch):
    # codex success-contract: if the row was already closed (a raced/duplicate response),
    # record_comms_response returns False → the wrapper must report False and NOT stamp.
    from nmem_sym import pending
    from nmem_sym.bridge import SymbolBridge
    monkeypatch.setattr(cfg.settings, "relational_self_enabled", True)
    monkeypatch.setattr(cfg.settings, "moltbook_relational_enabled", True)

    async def fake_find(pool, *, post_id, peer_name="", interaction_ref=""):
        return {"id": 7, "peer_name": peer_name}
    marked = []
    async def fake_mark(pool, uid, iref): marked.append((uid, iref))
    monkeypatch.setattr(pending, "find_delivered_moltbook_reply", fake_find)
    monkeypatch.setattr(pending, "mark_moltbook_reply_response", fake_mark)
    me = _fake_self(None, FakePool())
    async def fake_rcr(**kw): return False                # nothing transitioned (already closed)
    me.record_comms_response = fake_rcr
    ok = await SymbolBridge.record_moltbook_response(me, post_id="p1", kind="replied")
    assert ok is False and marked == []                  # no success reported, no stamp


@pytest.mark.asyncio
async def test_bridge_record_moltbook_response_hostile_scores_cold(monkeypatch):
    # A negative/hostile "response" still closes the row (answered) but scores 0 — relieves nothing.
    from nmem_sym import pending
    from nmem_sym.bridge import SymbolBridge
    monkeypatch.setattr(cfg.settings, "relational_self_enabled", True)
    monkeypatch.setattr(cfg.settings, "moltbook_relational_enabled", True)

    async def fake_find(pool, *, post_id, peer_name="", interaction_ref=""):
        return {"id": 3, "peer_name": "troll"}
    async def fake_mark(pool, uid, iref): pass
    monkeypatch.setattr(pending, "find_delivered_moltbook_reply", fake_find)
    monkeypatch.setattr(pending, "mark_moltbook_reply_response", fake_mark)
    captured: dict = {}
    async def fake_rcr(**kw):
        captured.update(kw); return True
    me = _fake_self(None, FakePool())
    me.record_comms_response = fake_rcr
    ok = await SymbolBridge.record_moltbook_response(me, post_id="p1", kind="hostile")
    assert ok is True and captured["outcome_strength"] == 0.0 and captured["answered"] is True


@pytest.mark.asyncio
async def test_bridge_record_moltbook_response_gated_off(monkeypatch):
    # Sub-gate OFF → never looks up or closes anything (default posture).
    from nmem_sym import pending
    from nmem_sym.bridge import SymbolBridge
    monkeypatch.setattr(cfg.settings, "relational_self_enabled", True)
    monkeypatch.setattr(cfg.settings, "moltbook_relational_enabled", False)
    calls = []
    async def fake_find(pool, *, post_id, peer_name="", interaction_ref=""):
        calls.append(post_id); return {"id": 1, "peer_name": "x"}
    monkeypatch.setattr(pending, "find_delivered_moltbook_reply", fake_find)
    me = _fake_self(None, FakePool())
    async def fake_rcr(**kw): calls.append(kw); return True
    me.record_comms_response = fake_rcr
    ok = await SymbolBridge.record_moltbook_response(me, post_id="p1", kind="replied")
    assert ok is False and calls == []      # gated before any lookup/close


# ── conflict producer (design §15 #5) → self_conflicts_with (the NEGATIVE pole) ──

from nmem_sym.relational_producers import conflict_event_kwargs  # noqa: E402


def test_conflict_is_fraught_and_node_keyed():
    kw = conflict_event_kwargs(node_id=88, node_label="spwig pricing", node_type="concept",
                               owner_agent="agent_m", contradiction_ref="e123")
    assert kw["valence"] < 0                              # FRAUGHT — the negative pole
    assert kw["counterpart_ref"] == "symbol_node:88" and kw["counterpart_node_id"] == 88
    assert kw["source_kind"] == "conflict" and kw["outcome"] == "unresolved"
    assert kw["metadata"]["label"] == "spwig pricing"
    assert kw["event_id"] == "conflict:agent_m:88:e123"
    assert kw["source_ref"]["turn_id"] == "conflict:88:e123"   # per-contradiction episode


def test_conflict_requires_node():
    assert conflict_event_kwargs(node_id=None, owner_agent="m") is None


@pytest.mark.asyncio
async def test_bridge_records_conflict_only_when_unresolved(monkeypatch):
    monkeypatch.setattr(cfg.settings, "relational_self_enabled", True)
    monkeypatch.setattr(ie, "_table_ready", False)
    from nmem_sym.bridge import SymbolBridge

    class _RecPool(FakePool):
        async def fetchrow(self, sql, *a):
            if "FROM symbol_edges" in sql:
                return {"source_id": 88}
            if "FROM symbol_nodes" in sql:
                # `label`, not `normalized_label`: this value is DISPLAYED in the
                # interaction event. Self nodes now key on a structural identity,
                # so reading the normalized column here would have surfaced
                # "self:coverage:entity" to a person.
                return {"label": "Spwig pricing", "node_type": "concept"}
            return None
    pool = _RecPool()
    fake = _fake_self(None, pool)
    # decisive resolution (1.0) → NOT fraught (no event)
    await SymbolBridge._record_conflict_from_edge_pair(fake, pool, {"existing_edge_id": 5}, 1.0)
    assert pool.rows == []
    # accepted uncertainty (partial) → fraught event toward the contested node
    await SymbolBridge._record_conflict_from_edge_pair(fake, pool, {"existing_edge_id": 5}, 0.6)
    assert len(pool.rows) == 1 and pool.rows[0]["counterpart_ref"] == "symbol_node:88"
    assert pool.rows[0]["valence"] < 0


# ── peer-collaboration producer (design §15 #3) → self_collaborates_with ───────

from nmem_sym.relational_producers import delegation_event_kwargs  # noqa: E402


def test_delegation_kinds_valence_ordered_and_id_keyed():
    done = delegation_event_kwargs(peer_id="agent_a", peer_name="AGENT_A", kind="completed")
    fail = delegation_event_kwargs(peer_id="agent_a", peer_name="AGENT_A", kind="failed")
    assert done["valence"] > 0 > fail["valence"]
    assert done["counterpart_ref"] == "peer:agent_a"        # stable id, not name
    assert done["metadata"]["name"] == "AGENT_A"
    assert done["source_kind"] == "delegation" and done["role"] == "actor"
    assert done["outcome"] == "completed"


def test_delegation_unknown_kind_and_missing_peer_skipped():
    assert delegation_event_kwargs(peer_id="x", peer_name="x", kind="queued") is None
    assert delegation_event_kwargs(peer_id="", peer_name="x", kind="completed") is None


def test_delegation_distinct_task_refs_are_distinct_episodes():
    """T094 dedup-correctness: the per-hand-off task_ref (the unique task_id, passed by the runtime)
    must make each completed delegation a DISTINCT event_id + turn_id, so repeated real hand-offs to
    the same peer accumulate toward grounding. Passing the task TYPE instead (or a constant) would
    collapse them via ON CONFLICT (event_id) / the episode turn_id PK — the exact bug the review
    caught. Same task_ref → same keys (an at-least-once redelivery of ONE hand-off dedups)."""
    a = delegation_event_kwargs(peer_id="agent_a", peer_name="AGENT_A", kind="completed",
                                owner_agent="agent_m", task_ref="task-1")
    b = delegation_event_kwargs(peer_id="agent_a", peer_name="AGENT_A", kind="completed",
                                owner_agent="agent_m", task_ref="task-2")
    a_again = delegation_event_kwargs(peer_id="agent_a", peer_name="AGENT_A", kind="completed",
                                      owner_agent="agent_m", task_ref="task-1")
    # Distinct hand-offs → distinct dedup keys → distinct episodes.
    assert a["event_id"] != b["event_id"]
    assert a["source_ref"]["turn_id"] != b["source_ref"]["turn_id"]
    # Redelivery of the SAME hand-off → identical keys (idempotent, no double-count).
    assert a["event_id"] == a_again["event_id"]
    assert a["source_ref"]["turn_id"] == a_again["source_ref"]["turn_id"]


def test_delegation_maps_to_collaboration_relation():
    from nmem_sym.relational_consolidator import relation_for_source, SUPPORTED_SOURCE_KINDS
    assert relation_for_source("delegation") == "self_collaborates_with"
    assert "delegation" in SUPPORTED_SOURCE_KINDS


@pytest.mark.asyncio
async def test_bridge_records_delegation(monkeypatch):
    monkeypatch.setattr(cfg.settings, "relational_self_enabled", True)
    monkeypatch.setattr(ie, "_table_ready", False)
    from nmem_sym.bridge import SymbolBridge
    pool = FakePool()
    ok = await SymbolBridge.record_delegation_outcome(
        _fake_self(None, pool), peer_id="agent_a", peer_name="AGENT_A",
        kind="completed", task_ref="job7")
    assert ok is True and len(pool.rows) == 1
    row = pool.rows[0]
    assert row["counterpart_ref"] == "peer:agent_a" and row["outcome"] == "completed"
    assert row["owner_agent"] == "agent_m"
    assert row["event_id"].startswith("delegation:agent_m:agent_a:job7:")
