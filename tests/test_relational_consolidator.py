"""RelationalConsolidator (relational self, Step 2) — evidence → belief.

Pure-aggregation tests + a transactional consolidate test over an in-memory fake
that models the additive ON CONFLICT upsert, so the order/batch-insensitivity and
grounding thresholds are actually exercised. No real database.
"""
import json

import pytest

from nmem_sym import config as cfg
from nmem_sym import interaction_events as ie
from nmem_sym import relational_consolidator as rc
from nmem_sym.relational_consolidator import (
    aggregate_events, consolidate, relation_for_source, strength_of, valence_of,
)


def _ev(owner="michelle", ref="symbol_node:10", node_id=10, ntype="entity",
        source_kind="surfacing", turn="t1", valence=0.6, weight=0.5, occ=1, eid=None):
    return {"id": eid if eid is not None else abs(hash((ref, turn))) % 100000,
            "owner_agent": owner, "counterpart_ref": ref, "counterpart_node_id": node_id,
            "counterpart_type": ntype, "source_kind": source_kind, "domain": "",
            "valence": valence, "weight": weight, "occurred_at": occ,
            "source_ref": {"turn_id": turn}}


# ── derived quantities ────────────────────────────────────────────────────

def test_relation_mapping():
    assert relation_for_source("surfacing") == "self_engages"
    assert relation_for_source("obligation") == "self_accountable_to"
    assert relation_for_source("nope") is None


def test_strength_saturates_on_mass():
    assert strength_of(0.0, k_mass=2.0) == 0.0
    assert strength_of(1.0, k_mass=2.0) == 0.5
    assert strength_of(2.0, k_mass=2.0) == 1.0
    assert strength_of(9.9, k_mass=2.0) == 1.0            # capped


def test_valence_is_evidence_weighted_mean():
    assert valence_of(0.0, 0.0) == 0.0                    # no evidence
    assert valence_of(0.9, 1.5) == pytest.approx(0.6)


# ── pure aggregation ──────────────────────────────────────────────────────

def test_aggregate_groups_by_identity_key():
    evs = [_ev(ref="symbol_node:10", turn="t1", weight=0.5, valence=0.8),
           _ev(ref="symbol_node:10", turn="t2", weight=0.5, valence=0.4),
           _ev(ref="symbol_node:11", turn="t1", weight=1.0, valence=-0.5)]
    g = aggregate_events(evs)
    assert set(g) == {("michelle", "symbol_node:10", "self_engages", ""),
                      ("michelle", "symbol_node:11", "self_engages", "")}
    b10 = g[("michelle", "symbol_node:10", "self_engages", "")]
    assert b10.event_count == 2 and b10.episode_count == 2      # two distinct turns
    assert b10.evidence_mass == pytest.approx(1.0)              # 0.5 + 0.5
    assert b10.sum_weighted_valence == pytest.approx(0.6)       # .5*.8 + .5*.4
    assert valence_of(b10.sum_weighted_valence, b10.evidence_mass) == pytest.approx(0.6)


def test_aggregate_distinct_turns_not_event_count():
    # same node, same turn twice (shouldn't happen post-dedup, but be robust):
    evs = [_ev(turn="t1"), _ev(turn="t1"), _ev(turn="t2")]
    b = aggregate_events(evs)[("michelle", "symbol_node:10", "self_engages", "")]
    assert b.event_count == 3 and b.episode_count == 2         # 2 distinct turns


def test_aggregate_rejects_bad_values_without_empty_groups():
    # unsupported source, NaN/inf/negative weight, NaN valence → no group at all
    evs = [_ev(source_kind="bogus"),
           _ev(ref="symbol_node:12", weight=float("nan")),
           _ev(ref="symbol_node:13", weight=float("inf")),
           _ev(ref="symbol_node:14", weight=-0.5),
           _ev(ref="symbol_node:15", valence=float("nan"))]
    g = aggregate_events(evs)
    assert g == {}                                             # no poisoned/empty beliefs


def test_aggregate_survives_malformed_source_ref():
    # valid JSON that isn't an object, and a non-scalar turn_id, must not crash
    evs = [dict(_ev(ref="symbol_node:20"), source_ref="just text"),
           dict(_ev(ref="symbol_node:20", turn="t2"), source_ref="[1,2]"),
           dict(_ev(ref="symbol_node:21"), source_ref={"turn_id": []})]
    g = aggregate_events(evs)                                  # no exception
    b20 = g[("michelle", "symbol_node:20", "self_engages", "")]
    assert b20.event_count == 2 and b20.episode_count == 0     # unusable turn ids → 0 episodes


def test_aggregate_tracks_event_times():
    evs = [_ev(turn="t1", occ=5), _ev(turn="t2", occ=2), _ev(turn="t3", occ=9)]
    b = aggregate_events(evs)[("michelle", "symbol_node:10", "self_engages", "")]
    assert b.first_seen == 2 and b.last_reinforced == 9        # min/max event time


# ── the transactional consolidate (fake pool modelling the additive upsert) ──

class _Tx:
    async def __aenter__(self): return self
    async def __aexit__(self, *a): return False


class _FakeStore:
    """Shared belief + event state; both pool and conn operate on it."""
    def __init__(self, events):
        self.events = events                    # list of event dicts (+ 'consumed' flag)
        self.beliefs: dict[tuple, dict] = {}
        self.episodes: dict[tuple, set] = {}    # (owner,ref,rel,domain) -> {turn_id, ...}

    async def execute(self, sql, *a):
        if "INSERT INTO symbol_relational_edges" in sql:
            key = (a[0], a[1], a[2], a[3])
            ec, epc, mass, swv = a[6], a[7], a[8], a[9]
            E, M = a[13], a[14]
            outbound, require_recip = a[17], a[18]   # reciprocity gate ($18/$19)
            row = self.beliefs.get(key)
            if row is None:
                row = {"event_count": 0, "episode_count": 0, "evidence_mass": 0.0,
                       "sum_weighted_valence": 0.0, "outbound_events": 0,
                       "node_id": None, "type": None}
                self.beliefs[key] = row
            row["event_count"] += ec
            row["episode_count"] = epc          # ABSOLUTE (EXCLUDED.episode_count), not additive
            row["evidence_mass"] += mass
            row["sum_weighted_valence"] += swv
            row["outbound_events"] += outbound  # additive (like event_count)
            row["node_id"] = a[4] if a[4] is not None else row["node_id"]
            row["type"] = a[5] or row["type"]
            # Grounding uses EXCLUDED.episode_count (absolute) AND accumulated mass, PLUS the
            # reciprocity gate: a gated (moltbook) bond needs ≥1 accumulated outbound episode.
            row["status"] = ("grounded" if epc >= E and row["evidence_mass"] >= M
                             and (not require_recip or row["outbound_events"] >= 1)
                             else "speculative")
            return None
        if "UPDATE symbol_interaction_events SET consumed_at" in sql:
            ids = set(a[0])
            for e in self.events:
                if e["id"] in ids:
                    e["consumed"] = True
            return None
        return None  # DDL

    async def executemany(self, sql, rows):
        if "INSERT INTO symbol_relational_episodes" in sql:
            for (owner, ref, rel, domain, turn) in rows:
                self.episodes.setdefault((owner, ref, rel, domain), set()).add(turn)
            return None
        return None

    async def fetchval(self, sql, *a):
        if "count(*) FROM symbol_relational_episodes" in sql:
            return len(self.episodes.get((a[0], a[1], a[2], a[3]), set()))
        raise AssertionError(sql[:50])

    async def fetch(self, sql, *a):
        if "FROM symbol_interaction_events" in sql:
            kinds = set(a[0])
            avail = [e for e in self.events
                     if not e.get("consumed") and e["source_kind"] in kinds]
            avail.sort(key=lambda e: e["id"])
            return avail[:a[1]]
        raise AssertionError(sql[:50])


class _FakePool(_FakeStore):
    def acquire(self):
        store = self
        class _Acq:
            async def __aenter__(self): return store
            async def __aexit__(self, *a): return False
        return _Acq()

    def transaction(self):     # conn.transaction()
        return _Tx()


@pytest.fixture
def _con_on(monkeypatch):
    monkeypatch.setattr(cfg.settings, "relational_self_enabled", True)
    monkeypatch.setattr(rc, "_table_ready", False)
    monkeypatch.setattr(ie, "_table_ready", False)   # consolidate ensures both tables
    monkeypatch.setattr(rc, "_legacy_obl_migrated", False)   # re-run the one-shot legacy fixup
    monkeypatch.setattr(cfg.settings, "relational_ground_episodes", 3, raising=False)
    monkeypatch.setattr(cfg.settings, "relational_ground_mass", 0.5, raising=False)


@pytest.mark.asyncio
async def test_consolidate_folds_and_consumes(_con_on):
    events = [_ev(ref="symbol_node:10", turn=f"t{i}", weight=0.5, valence=0.6, eid=i)
              for i in range(3)]                       # 3 distinct turns, mass 1.5
    pool = _FakePool(events)
    stats = await consolidate(pool)
    assert stats["claimed"] == 3 and stats["beliefs"] == 1 and stats["consumed"] == 3
    b = pool.beliefs[("michelle", "symbol_node:10", "self_engages", "")]
    assert b["episode_count"] == 3 and b["evidence_mass"] == pytest.approx(1.5)
    assert b["status"] == "grounded"                   # 3 turns AND mass 1.5 >= 0.5
    assert all(e["consumed"] for e in events)


@pytest.mark.asyncio
async def test_consolidate_is_batch_insensitive(_con_on):
    # Same evidence, but consumed in two runs, must yield the same belief (additive).
    events = [_ev(ref="symbol_node:9", turn=f"t{i}", weight=0.5, valence=(0.8 if i % 2 else 0.4), eid=i)
              for i in range(4)]
    pool = _FakePool(events)
    await consolidate(pool, batch=2)                   # first half
    await consolidate(pool, batch=2)                   # second half
    b = pool.beliefs[("michelle", "symbol_node:9", "self_engages", "")]
    assert b["event_count"] == 4 and b["episode_count"] == 4
    assert b["evidence_mass"] == pytest.approx(2.0)
    # weighted-mean valence identical regardless of batching:
    assert valence_of(b["sum_weighted_valence"], b["evidence_mass"]) == pytest.approx(0.6)


@pytest.mark.asyncio
async def test_consolidate_same_instance_across_batches_counts_one_episode(_con_on):
    # An instance whose lifecycle emits several events across DIFFERENT batches (the
    # obligation case: imposed → missed → fulfilled) must count as ONE episode — the
    # episodes table dedups by turn_id cross-batch, so episode_count stays 1 even though
    # mass keeps accruing. (§13.5 — additive episode_count would falsely ground it.)
    events = [_ev(ref="symbol_node:8", turn="obl1", weight=0.5, valence=0.6, eid=i)
              for i in range(3)]                       # same instance, 3 events
    pool = _FakePool(events)
    await consolidate(pool, batch=1)                   # batch 1 of 3
    await consolidate(pool, batch=1)                   # batch 2 of 3
    await consolidate(pool, batch=1)                   # batch 3 of 3
    b = pool.beliefs[("michelle", "symbol_node:8", "self_engages", "")]
    assert b["event_count"] == 3                       # all evidence counted
    assert b["episode_count"] == 1                     # but ONE distinct occasion
    assert b["evidence_mass"] == pytest.approx(1.5)
    assert b["status"] == "speculative"                # 1 episode < 3 → not grounded


@pytest.mark.asyncio
async def test_consolidate_distinct_instances_across_batches_accumulate_episodes(_con_on):
    # Control: genuinely distinct instances across batches DO accumulate episodes.
    events = [_ev(ref="symbol_node:8", turn=f"obl{i}", weight=0.5, valence=0.6, eid=i)
              for i in range(3)]                       # 3 distinct instances
    pool = _FakePool(events)
    for _ in range(3):
        await consolidate(pool, batch=1)
    b = pool.beliefs[("michelle", "symbol_node:8", "self_engages", "")]
    assert b["episode_count"] == 3 and b["status"] == "grounded"


@pytest.mark.asyncio
async def test_consolidate_turnless_batch_preserves_episodes(_con_on):
    # A grounded belief that later gets a turnless (malformed turn_id) event must keep its
    # historical episode_count — the absolute count is read from the ledger, never derived
    # from a batch that happens to carry no usable turns (codex P2).
    events = [_ev(ref="symbol_node:6", turn=f"t{i}", weight=0.5, valence=0.6, eid=i)
              for i in range(3)]
    pool = _FakePool(events)
    await consolidate(pool)                             # grounds: 3 episodes, mass 1.5
    b = pool.beliefs[("michelle", "symbol_node:6", "self_engages", "")]
    assert b["episode_count"] == 3 and b["status"] == "grounded"
    # a later event for the same belief whose turn_id is unusable (non-scalar)
    pool.events.append(dict(_ev(ref="symbol_node:6", weight=0.5, valence=0.6, eid=99),
                            source_ref={"turn_id": []}))
    await consolidate(pool)
    assert b["episode_count"] == 3                      # NOT reset to 0
    assert b["status"] == "grounded"


@pytest.mark.asyncio
async def test_consolidate_rerun_after_consume_is_noop(_con_on):
    events = [_ev(turn=f"t{i}", eid=i) for i in range(3)]
    pool = _FakePool(events)
    first = await consolidate(pool)
    second = await consolidate(pool)
    assert first["consumed"] == 3
    assert second["claimed"] == 0 and second["beliefs"] == 0   # nothing left


@pytest.mark.asyncio
async def test_consolidate_below_threshold_is_speculative(_con_on):
    events = [_ev(ref="symbol_node:7", turn="t1", weight=0.2, valence=0.5, eid=1)]  # 1 turn, mass .2
    pool = _FakePool(events)
    await consolidate(pool)
    b = pool.beliefs[("michelle", "symbol_node:7", "self_engages", "")]
    assert b["status"] == "speculative"                # < 3 turns AND < 0.5 mass


# ── reciprocity gate (T124 Sybil/spam hardening) ─────────────────────────────

def _mb(peer="scout42", ref="p1", kind="mentioned", direction="inbound",
        weight=0.5, valence=0.3, occ=1, eid=None):
    """A moltbook interaction-event row (source_kind 'moltbook', self_relates_to), carrying its
    direction in source_ref the way relational_producers.moltbook_event_kwargs writes it."""
    key = peer.lower()
    turn = f"moltbook:{key}:{ref}:{kind}"
    return {"id": eid if eid is not None else abs(hash((peer, ref, kind))) % 100000,
            "owner_agent": "michelle", "counterpart_ref": f"moltbook:{key}",
            "counterpart_node_id": None, "counterpart_type": "agent", "source_kind": "moltbook",
            "domain": "", "valence": valence, "weight": weight, "occurred_at": occ,
            "metadata": {"name": peer, "platform": "moltbook"},
            "source_ref": {"platform": "moltbook", "peer_name": peer, "interaction_ref": ref,
                           "turn_id": turn, "direction": direction}}


def test_aggregate_counts_only_outbound_direction():
    # Direction is read from source_ref; only an explicit 'outbound' increments outbound_events.
    evs = [_mb(ref="p1", kind="mentioned", direction="inbound"),
           _mb(ref="p2", kind="followed", direction="inbound"),
           _mb(ref="p3", kind="commented", direction="outbound")]
    b = aggregate_events(evs)[("michelle", "moltbook:scout42", "self_relates_to", "")]
    assert b.event_count == 3 and b.outbound_events == 1
    # a missing direction (in-stack producers never set it) counts as inbound → 0 outbound
    plain = aggregate_events([_ev(ref="symbol_node:1", turn="t1")])
    assert plain[("michelle", "symbol_node:1", "self_engages", "")].outbound_events == 0


@pytest.mark.asyncio
async def test_moltbook_inbound_only_never_grounds(_con_on):
    # A Sybil mass-interacting: 3 DISTINCT inbound interactions clear the episode+mass gate, but
    # with zero self-initiated (outbound) evidence the bond MUST stay speculative — the reciprocity
    # gate is what stops reputation farming against the relational self.
    events = [_mb(ref=f"p{i}", kind="mentioned", direction="inbound", weight=0.5, eid=i)
              for i in range(3)]                          # 3 turns, mass 1.5 >= 0.5, but all inbound
    pool = _FakePool(events)
    await consolidate(pool)
    b = pool.beliefs[("michelle", "moltbook:scout42", "self_relates_to", "")]
    assert b["episode_count"] == 3 and b["evidence_mass"] == pytest.approx(1.5)
    assert b["outbound_events"] == 0
    assert b["status"] == "speculative"                   # inbound-only cannot ground


@pytest.mark.asyncio
async def test_moltbook_reciprocated_bond_grounds(_con_on):
    # Same peer, but ONE of the interactions is our own outbound reply → reciprocated → grounds.
    events = [_mb(ref="p0", kind="commented", direction="outbound", weight=0.5, eid=0),
              _mb(ref="p1", kind="mentioned", direction="inbound", weight=0.5, eid=1),
              _mb(ref="p2", kind="replied", direction="inbound", weight=0.5, eid=2)]
    pool = _FakePool(events)
    await consolidate(pool)
    b = pool.beliefs[("michelle", "moltbook:scout42", "self_relates_to", "")]
    assert b["episode_count"] == 3 and b["outbound_events"] == 1
    assert b["status"] == "grounded"                      # reciprocated + over threshold


@pytest.mark.asyncio
async def test_moltbook_reciprocation_survives_batches(_con_on):
    # The outbound episode can arrive in a LATER batch than the inbound ones (we reply after
    # observing). outbound_events is additive on the row, so the bond grounds once reciprocated.
    inbound = [_mb(ref=f"p{i}", kind="mentioned", direction="inbound", weight=0.5, eid=i)
               for i in range(3)]
    pool = _FakePool(inbound)
    await consolidate(pool)                               # first: inbound-only
    assert pool.beliefs[("michelle", "moltbook:scout42", "self_relates_to", "")]["status"] == "speculative"
    pool.events.append(_mb(ref="p9", kind="commented", direction="outbound", weight=0.5, eid=9))
    await consolidate(pool)                               # later: our reply lands
    b = pool.beliefs[("michelle", "moltbook:scout42", "self_relates_to", "")]
    assert b["outbound_events"] == 1 and b["status"] == "grounded"


@pytest.mark.asyncio
async def test_non_moltbook_bond_ungated_by_reciprocity(_con_on):
    # Regression: an in-stack source (social) has no direction and is NOT reciprocation-gated —
    # it must still ground purely on episode+mass, unchanged by this hardening.
    events = [{"id": i, "owner_agent": "michelle", "counterpart_ref": "recipient:u1",
               "counterpart_node_id": None, "counterpart_type": "person", "source_kind": "social",
               "domain": "", "valence": 0.3, "weight": 0.5, "occurred_at": 1,
               "source_ref": {"turn_id": f"social:u1:{i}"}} for i in range(3)]
    pool = _FakePool(events)
    await consolidate(pool)
    b = pool.beliefs[("michelle", "recipient:u1", "self_relates_to", "")]
    assert b["outbound_events"] == 0 and b["status"] == "grounded"


@pytest.mark.asyncio
async def test_consolidate_defers_obligations_when_normalization_fails(monkeypatch, _con_on):
    # If legacy normalization fails, obligation events must NOT be claimed this batch (a
    # retry can't repair a consumed un-migrated event), while other kinds still consolidate.
    monkeypatch.setattr(rc, "_legacy_obl_migrated", False)

    class _FailNorm(_FakePool):
        async def execute(self, sql, *a):
            if "UPDATE symbol_interaction_events e" in sql and "regexp_replace" in sql:
                raise RuntimeError("boom")
            return await super().execute(sql, *a)
    obl = {"id": 1, "owner_agent": "michelle", "counterpart_ref": "requestor:1",
           "counterpart_node_id": None, "counterpart_type": "agent", "source_kind": "obligation",
           "domain": "", "valence": 0.6, "weight": 1.0, "occurred_at": 1,
           "source_ref": {"turn_id": "obligation:michelle:1:0:0"}}
    soc = {"id": 2, "owner_agent": "michelle", "counterpart_ref": "recipient:u1",
           "counterpart_node_id": None, "counterpart_type": "person", "source_kind": "social",
           "domain": "", "valence": 0.3, "weight": 1.0, "occurred_at": 1,
           "source_ref": {"turn_id": "social:u1:1"}}
    pool = _FailNorm([obl, soc])
    await consolidate(pool)
    assert obl.get("consumed") is None                  # obligation deferred, not consumed
    assert soc.get("consumed") is True                  # other kinds still processed
    assert not any(k[2] == "self_accountable_to" for k in pool.beliefs)


@pytest.mark.asyncio
async def test_consolidate_ignores_unsupported_events(_con_on):
    events = [_ev(source_kind="bogus", eid=1)]          # not claimed (filtered by source_kind)
    pool = _FakePool(events)
    stats = await consolidate(pool)
    assert stats["claimed"] == 0 and events[0].get("consumed") is None  # left for a future consumer


@pytest.mark.asyncio
async def test_consolidate_noop_when_disabled(monkeypatch):
    monkeypatch.setattr(cfg.settings, "relational_self_enabled", False)
    pool = _FakePool([_ev(eid=1)])
    stats = await consolidate(pool)
    assert stats == {"claimed": 0, "beliefs": 0, "consumed": 0}


@pytest.mark.asyncio
async def test_belief_viz_event_shape(monkeypatch):
    # nmem-viz: _emit_belief_updates emits relational.belief with derived state.
    from nmem_sym import viz_events
    from nmem_sym.relational_consolidator import _emit_belief_updates
    captured = []
    viz_events.viz_enable()
    handler = lambda et, d: captured.append((et, d))  # noqa: E731
    viz_events.viz_on(handler)

    class _P:
        async def fetch(self, sql, *a):
            assert "FROM symbol_relational_edges" in sql
            return [{"owner_agent": "m", "counterpart_ref": "symbol_node:10",
                     "counterpart_node_id": 10, "counterpart_type": "entity",
                     "relation": "self_engages", "domain": "", "episode_count": 3,
                     "evidence_mass": 1.0, "sum_weighted_valence": 0.6,
                     "status": "grounded", "last_reinforced": None, "label": "loyalty"}]
    try:
        await _emit_belief_updates(_P(), [("m", "symbol_node:10", "self_engages", "")])
    finally:
        viz_events.viz_off(handler)
        viz_events.viz_disable()

    assert captured and captured[0][0] == "relational.belief"
    d = captured[0][1]
    assert d["strength"] == 0.5 and d["valence"] == pytest.approx(0.6)
    assert d["status"] == "grounded" and d["counterpart_node_id"] == 10
    assert d["label"] == "loyalty"


# ── attribution repair: sweep_non_ecological_edges (design §14.4) ──────────────

class _SweepPool:
    """Models the edge read (LEFT JOIN symbol_nodes), goal read, and the UPDATE."""
    def __init__(self, edges, goals=()):
        self.edges = edges          # [{id,label,node_type,valid_until}]
        self.goals = list(goals)
        self.expired: set = set()

    async def execute(self, sql, *a):
        if "UPDATE symbol_relational_edges SET valid_until" in sql:
            ids = set(a[0])
            n = 0
            for e in self.edges:
                if e["id"] in ids and e.get("valid_until") is None:
                    e["valid_until"] = "now"; self.expired.add(e["id"]); n += 1
            return f"UPDATE {n}"
        return None   # DDL

    async def fetch(self, sql, *a):
        if "FROM symbol_relational_edges" in sql:
            return [{"id": e["id"], "counterpart_ref": f"symbol_node:{e['id']}",
                     "counterpart_node_id": e["id"], "label": e["label"],
                     "node_type": e["node_type"]}
                    for e in self.edges if e.get("valid_until") is None]
        if "FROM symbol_goals" in sql:
            return [{"objective": o} for o in self.goals]
        raise AssertionError(sql[:50])


@pytest.mark.asyncio
async def test_sweep_expires_task_and_selfref_keeps_bonds(monkeypatch):
    monkeypatch.setattr(cfg.settings, "relational_self_enabled", True)
    monkeypatch.setattr(rc, "_table_ready", True)
    edges = [
        {"id": 1, "label": "structured profile of dayyan james", "node_type": "entity", "valid_until": None},
        {"id": 2, "label": "spwig", "node_type": "entity", "valid_until": None},
        {"id": 3, "label": "map the spwig technical architecture", "node_type": "concept", "valid_until": None},
        {"id": 4, "label": "goal #22", "node_type": "entity", "valid_until": None},
        {"id": 5, "label": "extracting the tech stack and api endpoints", "node_type": "concept", "valid_until": None},
        {"id": 6, "label": "agent", "node_type": "entity", "valid_until": None},
    ]
    pool = _SweepPool(edges, goals=["map the specific architecture", "extract the schema"])
    stats = await rc.sweep_non_ecological_edges(pool, owner_agent="michelle")
    assert stats["scanned"] == 6
    assert stats["expired"] == 4 and stats["kept"] == 2
    assert pool.expired == {3, 4, 5, 6}          # task-verb / self-ref / gerund-of-agent-verb / degenerate
    assert {1, 2} & pool.expired == set()        # durable bonds untouched


@pytest.mark.asyncio
async def test_sweep_dry_run_reports_without_writing(monkeypatch):
    monkeypatch.setattr(cfg.settings, "relational_self_enabled", True)
    monkeypatch.setattr(rc, "_table_ready", True)
    edges = [{"id": 1, "label": "spwig", "node_type": "entity", "valid_until": None},
             {"id": 2, "label": "goal #7", "node_type": "entity", "valid_until": None}]
    pool = _SweepPool(edges)
    stats = await rc.sweep_non_ecological_edges(pool, owner_agent="michelle", dry_run=True)
    assert stats["expired"] == 1 and stats["labels"] == ["goal #7"]
    assert pool.expired == set()                 # nothing written
    assert edges[1]["valid_until"] is None


@pytest.mark.asyncio
async def test_sweep_idempotent_and_owner_guard(monkeypatch):
    monkeypatch.setattr(cfg.settings, "relational_self_enabled", True)
    monkeypatch.setattr(rc, "_table_ready", True)
    edges = [{"id": 1, "label": "goal #1", "node_type": "entity", "valid_until": None}]
    pool = _SweepPool(edges)
    first = await rc.sweep_non_ecological_edges(pool, owner_agent="michelle")
    second = await rc.sweep_non_ecological_edges(pool, owner_agent="michelle")
    assert first["expired"] == 1 and second["expired"] == 0     # already expired → untouched
    assert await rc.sweep_non_ecological_edges(pool, owner_agent="") == {"scanned": 0, "expired": 0, "kept": 0}


# ── decay / expiry sweep (design §9.2/§13.6) ──────────────────────────────────

class _DecayPool:
    def __init__(self, ret): self.ret = ret; self.sql = None; self.args = None
    async def execute(self, *a): return None
    async def fetch(self, sql, *a):
        self.sql = sql; self.args = a
        return self.ret


@pytest.mark.asyncio
async def test_decay_disabled_is_noop(monkeypatch):
    monkeypatch.setattr(cfg.settings, "relational_decay_enabled", False)
    monkeypatch.setattr(rc, "_table_ready", True)
    pool = _DecayPool([])
    assert await rc.decay_relational_edges(pool) == {"decayed": 0, "demoted": 0, "expired": 0}
    assert pool.sql is None                         # gated off → no query at all


@pytest.mark.asyncio
async def test_decay_counts_demoted_and_expired(monkeypatch):
    monkeypatch.setattr(cfg.settings, "relational_decay_enabled", True)
    monkeypatch.setattr(rc, "_table_ready", True)
    ret = [
        {"old_status": "grounded", "new_status": "speculative", "valid_until": None},    # demoted
        {"old_status": "grounded", "new_status": "grounded", "valid_until": None},       # cooled only
        {"old_status": "speculative", "new_status": "speculative", "valid_until": "t"},  # expired
        {"old_status": "grounded", "new_status": "speculative", "valid_until": "t"},     # demoted+expired
    ]
    pool = _DecayPool(ret)
    stats = await rc.decay_relational_edges(pool, owner_agent="michelle")
    assert stats == {"decayed": 4, "demoted": 2, "expired": 2}
    assert "power(0.5" in pool.sql                  # half-life decay of the additive stats
    assert "owner_agent = $5" in pool.sql and pool.args[-1] == "michelle"


@pytest.mark.asyncio
async def test_decay_all_owners_when_none(monkeypatch):
    monkeypatch.setattr(cfg.settings, "relational_decay_enabled", True)
    monkeypatch.setattr(rc, "_table_ready", True)
    pool = _DecayPool([])
    await rc.decay_relational_edges(pool, owner_agent=None)
    assert "owner_agent =" not in pool.sql          # no owner filter → all owners, own clocks
    assert len(pool.args) == 4                       # half_life, ground_mass, floor, factor-threshold


# ── trust/deference consolidation: approval events → self_defers_to belief ─────

@pytest.mark.asyncio
async def test_consolidate_approval_grounds_deference(_con_on):
    from nmem_sym.relational_consolidator import valence_of

    def _ap(turn, valence, eid):
        return {"id": eid, "owner_agent": "michelle", "counterpart_ref": "founder",
                "counterpart_node_id": None, "counterpart_type": "person",
                "source_kind": "approval", "domain": "", "valence": valence,
                "weight": 1.0, "occurred_at": 1, "source_ref": {"turn_id": turn}}
    # three DISTINCT decisions from one authority (two approvals + one correction)
    events = [_ap("act1:100:approved", 0.5, 1),
              _ap("act2:200:corrected", 0.15, 2),
              _ap("act3:300:approved", 0.5, 3)]
    pool = _FakePool(events)
    stats = await consolidate(pool)
    assert stats["beliefs"] == 1
    b = pool.beliefs[("michelle", "founder", "self_defers_to", "")]   # NOT self_engages
    assert b["status"] == "grounded"                 # 3 episodes, mass 3.0 ≥ 0.5
    assert b["episode_count"] == 3
    assert valence_of(b["sum_weighted_valence"], b["evidence_mass"]) > 0   # net warm deference


@pytest.mark.asyncio
async def test_consolidate_engagement_and_approval_are_separate_beliefs(_con_on):
    # the same counterpart name via two source kinds must NOT merge — distinct relations.
    ev_engage = {"id": 10, "owner_agent": "michelle", "counterpart_ref": "symbol_node:5",
                 "counterpart_node_id": 5, "counterpart_type": "entity",
                 "source_kind": "surfacing", "domain": "", "valence": 0.6, "weight": 0.5,
                 "occurred_at": 1, "source_ref": {"turn_id": "t1"}}
    ev_approve = {"id": 11, "owner_agent": "michelle", "counterpart_ref": "founder",
                  "counterpart_node_id": None, "counterpart_type": "person",
                  "source_kind": "approval", "domain": "", "valence": 0.5, "weight": 1.0,
                  "occurred_at": 1, "source_ref": {"turn_id": "act1:1:approved"}}
    pool = _FakePool([ev_engage, ev_approve])
    await consolidate(pool)
    assert ("michelle", "symbol_node:5", "self_engages", "") in pool.beliefs
    assert ("michelle", "founder", "self_defers_to", "") in pool.beliefs


@pytest.mark.asyncio
async def test_consolidate_social_grounds_relates_to(_con_on):
    def _soc(rid, uid, eid):
        return {"id": eid, "owner_agent": "michelle", "counterpart_ref": f"recipient:{rid}",
                "counterpart_node_id": None, "counterpart_type": "person",
                "source_kind": "social", "domain": "", "valence": 0.3, "weight": 1.0,
                "occurred_at": 1, "source_ref": {"turn_id": f"social:{rid}:{uid}"}}
    events = [_soc("u7", 1, 1), _soc("u7", 2, 2), _soc("u7", 3, 3)]   # 3 deliveries to one recipient
    pool = _FakePool(events)
    await consolidate(pool)
    b = pool.beliefs[("michelle", "recipient:u7", "self_relates_to", "")]
    assert b["status"] == "grounded" and b["episode_count"] == 3     # a social bond formed


@pytest.mark.asyncio
async def test_consolidate_moltbook_grounds_relates_to(_con_on):
    # repeated distinct moltbook interactions with one peer agent → a grounded social bond,
    # keyed by the handle and mapped to self_relates_to (same relation as 'social'). Post-T124
    # Sybil hardening this needs reciprocation: at least one interaction is our OWN outbound
    # reply/comment (inbound-only can no longer ground — see the reciprocity-gate tests above).
    def _mb(ref, kind, eid, valence=0.3, direction="inbound"):
        return {"id": eid, "owner_agent": "michelle", "counterpart_ref": "moltbook:scout42",
                "counterpart_node_id": None, "counterpart_type": "agent",
                "source_kind": "moltbook", "domain": "", "valence": valence, "weight": 1.0,
                "occurred_at": 1, "metadata": {"name": "scout42", "platform": "moltbook"},
                "source_ref": {"turn_id": f"moltbook:scout42:{ref}:{kind}", "direction": direction}}
    events = [_mb("p1", "replied", 1), _mb("p2", "followed", 2, 0.35),
              _mb("p3", "commented", 3, direction="outbound")]     # our own reply → reciprocated
    pool = _FakePool(events)
    await consolidate(pool)
    b = pool.beliefs[("michelle", "moltbook:scout42", "self_relates_to", "")]
    assert b["status"] == "grounded" and b["episode_count"] == 3   # a platform social bond
    assert b["outbound_events"] == 1                               # reciprocated
    assert valence_of(b["sum_weighted_valence"], b["evidence_mass"]) > 0   # net warm


@pytest.mark.asyncio
async def test_consolidate_moltbook_and_social_same_relation_distinct_counterparts(_con_on):
    # a moltbook peer and an in-house recipient both derive self_relates_to but stay SEPARATE
    # beliefs (distinct counterpart_ref namespaces) — the transport doesn't merge identities.
    ev_mb = {"id": 20, "owner_agent": "michelle", "counterpart_ref": "moltbook:scout42",
             "counterpart_node_id": None, "counterpart_type": "agent", "source_kind": "moltbook",
             "domain": "", "valence": 0.3, "weight": 1.0, "occurred_at": 1,
             "source_ref": {"turn_id": "moltbook:scout42:p1:replied"}}
    ev_soc = {"id": 21, "owner_agent": "michelle", "counterpart_ref": "recipient:u7",
              "counterpart_node_id": None, "counterpart_type": "person", "source_kind": "social",
              "domain": "", "valence": 0.3, "weight": 1.0, "occurred_at": 1,
              "source_ref": {"turn_id": "social:u7:1"}}
    pool = _FakePool([ev_mb, ev_soc])
    await consolidate(pool)
    assert ("michelle", "moltbook:scout42", "self_relates_to", "") in pool.beliefs
    assert ("michelle", "recipient:u7", "self_relates_to", "") in pool.beliefs


@pytest.mark.asyncio
async def test_consolidate_conflict_grounds_fraught(_con_on):
    def _cf(ref, eid):
        return {"id": eid, "owner_agent": "michelle", "counterpart_ref": "symbol_node:88",
                "counterpart_node_id": 88, "counterpart_type": "concept",
                "source_kind": "conflict", "domain": "", "valence": -0.4, "weight": 1.0,
                "occurred_at": 1, "source_ref": {"turn_id": f"conflict:88:{ref}"}}
    # three DISTINCT unresolved contradictions about node 88 → a grounded FRAUGHT bond
    events = [_cf("e1", 1), _cf("e2", 2), _cf("e3", 3)]
    pool = _FakePool(events)
    await consolidate(pool)
    from nmem_sym.relational_consolidator import valence_of
    b = pool.beliefs[("michelle", "symbol_node:88", "self_conflicts_with", "")]
    assert b["status"] == "grounded" and b["episode_count"] == 3
    assert valence_of(b["sum_weighted_valence"], b["evidence_mass"]) < 0   # fraught, not warm


@pytest.mark.asyncio
async def test_consolidate_delegation_grounds_collaboration(_con_on):
    def _dg(task, kind, val, eid):
        return {"id": eid, "owner_agent": "michelle", "counterpart_ref": "peer:dj-ai",
                "counterpart_node_id": None, "counterpart_type": "agent",
                "source_kind": "delegation", "domain": "", "valence": val, "weight": 1.0,
                "occurred_at": 1, "source_ref": {"turn_id": f"delegation:dj-ai:{task}:{kind}"}}
    events = [_dg("j1", "completed", 0.5, 1), _dg("j2", "completed", 0.5, 2),
              _dg("j3", "failed", -0.3, 3)]      # mostly reliable → net-positive collaboration
    pool = _FakePool(events)
    await consolidate(pool)
    from nmem_sym.relational_consolidator import valence_of
    b = pool.beliefs[("michelle", "peer:dj-ai", "self_collaborates_with", "")]
    assert b["status"] == "grounded" and b["episode_count"] == 3
    assert valence_of(b["sum_weighted_valence"], b["evidence_mass"]) > 0


@pytest.mark.asyncio
async def test_consolidate_obligation_grounds_accountability(_con_on):
    # Three DISTINCT commitments to one requestor (kept) → grounded accountability bond.
    def _ob(oid, val, eid):
        return {"id": eid, "owner_agent": "michelle", "counterpart_ref": "requestor:1",
                "counterpart_node_id": None, "counterpart_type": "agent",
                "source_kind": "obligation", "domain": "", "valence": val, "weight": 1.0,
                "occurred_at": 1, "metadata": {"name": "founder"},
                "source_ref": {"turn_id": f"obligation:michelle:{oid}:0:0"}}
    events = [_ob(1, 0.6, 1), _ob(2, 0.6, 2), _ob(3, 0.6, 3)]
    pool = _FakePool(events)
    await consolidate(pool)
    from nmem_sym.relational_consolidator import valence_of
    b = pool.beliefs[("michelle", "requestor:1", "self_accountable_to", "")]
    assert b["status"] == "grounded" and b["episode_count"] == 3
    assert valence_of(b["sum_weighted_valence"], b["evidence_mass"]) > 0   # a reliably-kept bond


@pytest.mark.asyncio
async def test_consolidate_obligation_lifecycle_is_one_episode(_con_on):
    # ONE obligation's imposed→missed→fulfilled(late) lifecycle shares an instance turn_id,
    # so it grounds on ONE episode's worth even across batches — it must NOT reach the
    # 3-episode gate on its own (§13.5: the whole point of the instance-dedup fix).
    def _ob(kind, val, eid):
        return {"id": eid, "owner_agent": "michelle", "counterpart_ref": "requestor:2",
                "counterpart_node_id": None, "counterpart_type": "agent",
                "source_kind": "obligation", "domain": "", "valence": val, "weight": 1.0,
                "occurred_at": 1, "metadata": {"name": "dj-ai"},
                "source_ref": {"turn_id": "obligation:michelle:9:100:200"}}   # SAME instance
    events = [_ob("missed", -0.3, 1), _ob("fulfilled", 0.2, 2)]
    pool = _FakePool(events)
    await consolidate(pool, batch=1)                    # split across batches
    await consolidate(pool, batch=1)
    b = pool.beliefs[("michelle", "requestor:2", "self_accountable_to", "")]
    assert b["episode_count"] == 1                      # ONE occasion, not two
    assert b["status"] == "speculative"                 # 1 < 3 episodes → not grounded


# ── name-carry: display name flows from event metadata to the belief (§Tier3) ──

def test_aggregate_carries_display_name_from_metadata():
    base = {"id": 1, "owner_agent": "michelle", "counterpart_ref": "authority:7",
            "counterpart_node_id": None, "counterpart_type": "agent",
            "source_kind": "approval", "domain": "", "valence": 0.5, "weight": 1.0,
            "occurred_at": 1, "source_ref": {"turn_id": "d1"}}
    # dict metadata
    b = aggregate_events([dict(base, metadata={"name": "founder"})])[
        ("michelle", "authority:7", "self_defers_to", "")]
    assert b.display_name == "founder"
    # JSON-string metadata (asyncpg returns JSONB as text)
    b2 = aggregate_events([dict(base, id=2, metadata='{"name": "founder"}')])[
        ("michelle", "authority:7", "self_defers_to", "")]
    assert b2.display_name == "founder"
    # engagement's 'label' metadata key also works; no metadata → None
    b3 = aggregate_events([dict(base, id=3, counterpart_ref="symbol_node:5",
                                counterpart_node_id=5, source_kind="surfacing",
                                metadata={"label": "spwig"})])[
        ("michelle", "symbol_node:5", "self_engages", "")]
    assert b3.display_name == "spwig"
    b4 = aggregate_events([dict(base, id=4)])[("michelle", "authority:7", "self_defers_to", "")]
    assert b4.display_name is None


@pytest.mark.asyncio
async def test_strongest_edge_per_counterpart_guards(monkeypatch):
    """Guard paths of the agent_search F3 reader: disabled → []; empty refs → [] (never touches the DB)."""
    from nmem_sym.relational_consolidator import strongest_edge_per_counterpart

    class _NoPool:
        async def execute(self, *a, **k):
            raise AssertionError("must not touch the DB on a guard path")
        async def fetch(self, *a, **k):
            raise AssertionError("must not touch the DB on a guard path")

    monkeypatch.setattr(cfg.settings, "relational_self_enabled", False)
    assert await strongest_edge_per_counterpart(_NoPool(), owner_agent="m", counterpart_refs=["peer:a"]) == []
    monkeypatch.setattr(cfg.settings, "relational_self_enabled", True)
    assert await strongest_edge_per_counterpart(_NoPool(), owner_agent="m", counterpart_refs=[]) == []
