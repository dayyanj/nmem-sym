"""nmem-exchange discovery — the card builder (T130). Pure helpers tested directly; build_card
tested over fakes for planning.live_descriptors + relational_edges_for_owner (no real DB)."""
import pytest

from nmem_sym import exchange_directory as xd
from nmem_sym.exchange_directory import (
    build_card,
    capability_entry,
    is_advertisable,
    summarize_reputation,
)


# ── is_advertisable ──────────────────────────────────────────────────────────

def test_advertisable_default_policy():
    ok = {"name": "web_search", "availability": "available", "approval_required": False}
    assert is_advertisable(ok) is True
    # approval-required is NOT advertised by default (can't be autonomously delegated)
    appr = {"name": "wire_transfer", "availability": "available", "approval_required": True}
    assert is_advertisable(appr) is False
    assert is_advertisable(appr, include_approval_required=True) is True
    # unavailable / nameless are never advertised
    assert is_advertisable({"name": "x", "availability": "disabled"}) is False
    assert is_advertisable({"name": "  ", "availability": "available"}) is False
    assert is_advertisable("not a dict") is False


def test_capability_entry_hides_internals():
    d = {"name": "web_search", "authority": "read", "reversibility": "reversible",
         "approval_required": False, "action_schema": {"secret": 1}, "parameters": {"k": "v"}}
    e = capability_entry(d)
    assert e == {"name": "web_search", "authority": "read",
                 "reversibility": "reversible", "approval_required": False}
    assert "action_schema" not in e and "parameters" not in e   # internal wiring never leaks


# ── summarize_reputation ─────────────────────────────────────────────────────

def test_summarize_reputation_counts_social_counterparts_only():
    edges = [
        {"relation": "self_collaborates_with", "status": "grounded", "valence": 0.5, "counterpart_type": "agent"},
        {"relation": "self_collaborates_with", "status": "grounded", "valence": 0.3, "counterpart_type": "agent"},
        {"relation": "self_defers_to", "status": "grounded", "valence": 0.4, "counterpart_type": "person"},
        # a self_conflicts_with toward an AGENT is a genuine social dispute → counted
        {"relation": "self_conflicts_with", "status": "grounded", "valence": -0.4, "counterpart_type": "agent"},
        # ECOLOGICAL engagement (concept counterpart) → excluded by counterpart_type
        {"relation": "self_engages", "status": "grounded", "valence": 0.9, "counterpart_type": "concept"},
        # a node-keyed KNOWLEDGE contradiction shares the relation but is NOT social → excluded (codex)
        {"relation": "self_conflicts_with", "status": "grounded", "valence": -0.9, "counterpart_type": "concept"},
        {"relation": "self_collaborates_with", "status": "speculative", "valence": 0.8, "counterpart_type": "agent"},  # not grounded
    ]
    r = summarize_reputation(edges)
    assert r["grounded_relationships"] == 4          # 4 grounded SOCIAL (agent/person) edges only
    assert r["collaborations"] == 2 and r["deferences"] == 1 and r["disputes"] == 1
    # mean valence over the 4 social grounded edges: (0.5+0.3+0.4-0.4)/4 = 0.2 — the concept
    # contradiction's -0.9 does NOT drag it down
    assert r["mean_valence"] == pytest.approx(0.2)


def test_summarize_reputation_excludes_nonsocial_conflict():
    # A pile of knowledge contradictions about concepts must not manufacture "disputes" or sink valence.
    edges = [{"relation": "self_conflicts_with", "status": "grounded", "valence": -0.8,
              "counterpart_type": "concept"} for _ in range(5)]
    r = summarize_reputation(edges)
    assert r == {"grounded_relationships": 0, "collaborations": 0, "deferences": 0,
                 "accountabilities": 0, "disputes": 0, "mean_valence": 0.0}


def test_summarize_reputation_empty_is_zeros():
    r = summarize_reputation([])
    assert r["grounded_relationships"] == 0 and r["mean_valence"] == 0.0
    assert r["collaborations"] == 0 and r["disputes"] == 0


# ── build_card (fakes) ───────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_build_card_composes_filtered_caps_and_reputation(monkeypatch):
    async def fake_live(pool, agent_id):
        return [
            {"name": "web_search", "availability": "available", "approval_required": False,
             "authority": "read", "reversibility": "reversible", "action_schema": {"x": 1}},
            {"name": "send_payment", "availability": "available", "approval_required": True,
             "authority": "spend", "reversibility": "irreversible"},        # filtered (approval)
            {"name": "old_tool", "availability": "disabled", "approval_required": False},  # filtered
        ]
    async def fake_edges(pool, *, owner_agent, grounded_only=False, counterpart_types=None):
        assert grounded_only is True
        assert set(counterpart_types or ()) == {"agent", "person"}   # social filter applied pre-limit
        return [{"relation": "self_collaborates_with", "status": "grounded", "valence": 0.5,
                 "counterpart_type": "agent"}]
    monkeypatch.setattr("nmem_sym.planning.live_descriptors", fake_live)
    monkeypatch.setattr("nmem_sym.relational_consolidator.relational_edges_for_owner", fake_edges)

    card = await build_card(None, agent_id="agent_m", display_name="Agent_M",
                            issued_ts=1000.0, ttl_seconds=1800)
    assert card["v"] == xd.CARD_VERSION and card["agent_id"] == "agent_m"
    assert card["display_name"] == "Agent_M" and card["issued_ts"] == 1000.0
    names = [c["name"] for c in card["capabilities"]]
    assert names == ["web_search"]                 # only the advertisable one
    assert "action_schema" not in card["capabilities"][0]
    assert card["reputation"]["collaborations"] == 1
    assert card["ttl_seconds"] == 1800


@pytest.mark.asyncio
async def test_build_card_owner_scopes_reads_distinct_from_advertised_id(monkeypatch):
    """The card advertises the ROUTABLE id, but capabilities + reputation are read under ``owner`` —
    the cognition scope (e.g. '' for an isolated agent whose registry/edges live under NULL≡''). A
    route id != owner must NOT read the wrong (empty) scope (codex)."""
    seen: dict = {}

    async def fake_live(pool, agent_id):
        seen["caps_scope"] = agent_id
        return [{"name": "ask", "availability": "available", "approval_required": False}]

    async def fake_edges(pool, *, owner_agent, grounded_only=False, counterpart_types=None):
        seen["rep_scope"] = owner_agent
        return []

    monkeypatch.setattr("nmem_sym.planning.live_descriptors", fake_live)
    monkeypatch.setattr("nmem_sym.relational_consolidator.relational_edges_for_owner", fake_edges)
    card = await build_card(None, agent_id="agent_m-route", owner="")
    assert card["agent_id"] == "agent_m-route"           # advertised = routable id
    assert seen["caps_scope"] == "" and seen["rep_scope"] == ""   # both reads scoped to owner, not id
    assert [c["name"] for c in card["capabilities"]] == ["ask"]


@pytest.mark.asyncio
async def test_build_card_survives_read_failures(monkeypatch):
    async def boom_live(pool, agent_id):
        raise RuntimeError("db down")
    async def boom_edges(pool, *, owner_agent, grounded_only=False, counterpart_types=None):
        raise RuntimeError("db down")
    monkeypatch.setattr("nmem_sym.planning.live_descriptors", boom_live)
    monkeypatch.setattr("nmem_sym.relational_consolidator.relational_edges_for_owner", boom_edges)
    # never raises; degrades to empty capabilities + zeroed reputation
    card = await build_card(None, agent_id="a")
    assert card["capabilities"] == [] and card["reputation"]["grounded_relationships"] == 0
    assert card["agent_id"] == "a" and card["display_name"] == "a"   # display defaults to id


@pytest.mark.asyncio
async def test_build_card_opt_in_advertises_approval_required(monkeypatch):
    async def fake_live(pool, agent_id):
        return [{"name": "send_payment", "availability": "available", "approval_required": True,
                 "authority": "spend", "reversibility": "irreversible"}]
    async def fake_edges(pool, *, owner_agent, grounded_only=False, counterpart_types=None):
        return []
    monkeypatch.setattr("nmem_sym.planning.live_descriptors", fake_live)
    monkeypatch.setattr("nmem_sym.relational_consolidator.relational_edges_for_owner", fake_edges)
    card = await build_card(None, agent_id="a", include_approval_required=True)
    assert [c["name"] for c in card["capabilities"]] == ["send_payment"]
    assert card["capabilities"][0]["approval_required"] is True


# ── peer directory store (increment 2) ───────────────────────────────────────

import json as _json  # noqa: E402


class _DirPool:
    """In-memory fake modeling peer_directory upsert (newer-wins), list, prune."""
    def __init__(self):
        self.rows: dict = {}   # (owner, peer) -> stored row dict

    async def execute(self, sql, *a):
        if "CREATE TABLE" in sql:
            return None
        if "INSERT INTO peer_directory" in sql:
            owner, peer, name, caps, rep, cv, issued, ttl, recv = a
            new = {"owner_agent": owner, "peer_agent": peer, "display_name": name,
                   "capabilities": caps, "reputation": rep, "card_v": cv,
                   "issued_ts": issued, "ttl_seconds": ttl, "received_at": recv}
            key, old = (owner, peer), self.rows.get((owner, peer))
            if old is None or issued is None or old.get("issued_ts") is None \
                    or issued >= old["issued_ts"]:                 # newer-wins
                self.rows[key] = new
            return "INSERT 0 1"
        if "DELETE FROM peer_directory" in sql:
            owner, now = a
            before = len(self.rows)
            self.rows = {k: v for k, v in self.rows.items()
                         if not (k[0] == owner and now > v["received_at"] + v["ttl_seconds"])}
            return f"DELETE {before - len(self.rows)}"
        return None

    async def fetch(self, sql, *a):
        if "FROM peer_directory" in sql:
            owner, limit = a[0], a[1]
            # extra positional args, in the SQL's order: now (if fresh_only+now), then peer_agent (if set)
            extra = list(a[2:])
            now = extra.pop(0) if "received_at + ttl_seconds" in sql and extra else None
            peer = extra.pop(0) if "peer_agent = $" in sql and extra else None
            rows = [v for k, v in self.rows.items() if k[0] == owner]
            if now is not None:                       # freshness filter BEFORE limit (models SQL WHERE)
                rows = [r for r in rows if now <= r["received_at"] + r["ttl_seconds"]]
            if peer is not None:                      # targeted single-peer lookup
                rows = [r for r in rows if r["peer_agent"] == peer]
            rows.sort(key=lambda r: r["received_at"], reverse=True)
            return rows[:limit]
        return []


def _card(agent_id, caps=None, issued_ts=100.0, ttl=3600):
    return {"v": 1, "agent_id": agent_id, "display_name": agent_id.title(),
            "capabilities": caps if caps is not None else [{"name": "web_search"}],
            "reputation": {"collaborations": 1}, "issued_ts": issued_ts, "ttl_seconds": ttl}


def test_is_fresh_pure():
    assert xd.is_fresh(1000.0, 60, 1030.0) is True         # within ttl
    assert xd.is_fresh(1000.0, 60, 1061.0) is False        # expired
    assert xd.is_fresh(1000.0, 60, 1060.0) is True         # exactly at ttl edge
    assert xd.is_fresh(None, 60, 1030.0) is False          # garbage → stale (fail-closed)


def test_is_fresh_rejects_non_finite():
    # codex P3: inf/nan must NOT read fresh, and an infinite ttl must not raise
    assert xd.is_fresh(float("inf"), 60, 1001.0) is False
    assert xd.is_fresh(1000.0, float("inf"), 1001.0) is False
    assert xd.is_fresh(1000.0, 60, float("nan")) is False
    assert xd.is_fresh(1000.0, float("nan"), 1001.0) is False


def test_peer_recipient_from_card_projection():
    r = xd.peer_recipient_from_card(_card("agent_b", caps=[{"name": "web_search"}, {"name": "summarize"}]))
    assert r is not None and r.kind == "peer" and r.id == "agent_b"
    assert r.can_do == ["web_search", "summarize"] and r.present_now is True
    assert xd.peer_recipient_from_card({"capabilities": []}) is None   # no agent_id → None


@pytest.mark.asyncio
async def test_upsert_and_list_newer_wins(monkeypatch):
    monkeypatch.setattr(xd, "_dir_ready", False)
    pool = _DirPool()
    assert await xd.upsert_peer_card(pool, owner_agent="agent_m", card=_card("agent_b", issued_ts=100.0), received_at=1000.0) is True
    # a STALER card (lower issued_ts) must NOT overwrite
    await xd.upsert_peer_card(pool, owner_agent="agent_m", card=_card("agent_b", caps=[{"name": "STALE"}], issued_ts=50.0), received_at=1001.0)
    cards = await xd.list_peer_cards(pool, owner_agent="agent_m", now=1010.0)
    assert len(cards) == 1 and cards[0]["agent_id"] == "agent_b"
    assert cards[0]["capabilities"] == [{"name": "web_search"}]     # stale card rejected
    # a NEWER card overwrites
    await xd.upsert_peer_card(pool, owner_agent="agent_m", card=_card("agent_b", caps=[{"name": "fresh"}], issued_ts=200.0), received_at=1002.0)
    cards = await xd.list_peer_cards(pool, owner_agent="agent_m", now=1010.0)
    assert cards[0]["capabilities"] == [{"name": "fresh"}]


@pytest.mark.asyncio
async def test_upsert_rejects_self_and_missing_id(monkeypatch):
    monkeypatch.setattr(xd, "_dir_ready", False)
    pool = _DirPool()
    assert await xd.upsert_peer_card(pool, owner_agent="agent_m", card=_card("agent_m"), received_at=1.0) is False  # self
    assert await xd.upsert_peer_card(pool, owner_agent="agent_m", card={"capabilities": []}, received_at=1.0) is False  # no id
    assert await xd.list_peer_cards(pool, owner_agent="agent_m", now=1.0) == []


@pytest.mark.asyncio
async def test_list_filters_stale_and_prune_deletes(monkeypatch):
    monkeypatch.setattr(xd, "_dir_ready", False)
    pool = _DirPool()
    await xd.upsert_peer_card(pool, owner_agent="m", card=_card("fresh_peer", ttl=100), received_at=1000.0)
    await xd.upsert_peer_card(pool, owner_agent="m", card=_card("stale_peer", ttl=10), received_at=1000.0)
    # at now=1050: fresh_peer (ttl 100) is fresh; stale_peer (ttl 10) expired
    fresh = await xd.list_peer_cards(pool, owner_agent="m", now=1050.0, fresh_only=True)
    assert {c["agent_id"] for c in fresh} == {"fresh_peer"}
    # fresh_only=False (or no now) returns both
    allc = await xd.list_peer_cards(pool, owner_agent="m", now=None)
    assert {c["agent_id"] for c in allc} == {"fresh_peer", "stale_peer"}
    # prune deletes the expired row
    deleted = await xd.prune_stale_peers(pool, owner_agent="m", now=1050.0)
    assert deleted == 1
    assert {c["agent_id"] for c in await xd.list_peer_cards(pool, owner_agent="m", now=None)} == {"fresh_peer"}


@pytest.mark.asyncio
async def test_upsert_preserves_zero_ttl(monkeypatch):
    monkeypatch.setattr(xd, "_dir_ready", False)
    pool = _DirPool()
    await xd.upsert_peer_card(pool, owner_agent="m", card=_card("ephemeral", ttl=0), received_at=1000.0)
    # ttl=0 is expire-on-receipt: fresh only AT received_at, and NOT defaulted to 3600
    assert [c["agent_id"] for c in await xd.list_peer_cards(pool, owner_agent="m", now=1000.0)] == ["ephemeral"]
    assert await xd.list_peer_cards(pool, owner_agent="m", now=2000.0) == []      # gone (would linger if 3600)


@pytest.mark.asyncio
async def test_upsert_rejects_non_finite_received_at(monkeypatch):
    monkeypatch.setattr(xd, "_dir_ready", False)
    pool = _DirPool()
    assert await xd.upsert_peer_card(pool, owner_agent="m", card=_card("x"), received_at=float("inf")) is False
    assert await xd.list_peer_cards(pool, owner_agent="m", now=None) == []       # never stored


@pytest.mark.asyncio
async def test_list_filters_freshness_before_limit(monkeypatch):
    # codex: a newer-but-EXPIRED short-TTL card must not consume the limit window and hide an older FRESH one.
    monkeypatch.setattr(xd, "_dir_ready", False)
    pool = _DirPool()
    await xd.upsert_peer_card(pool, owner_agent="m", card=_card("old_fresh", ttl=10_000), received_at=1000.0)
    await xd.upsert_peer_card(pool, owner_agent="m", card=_card("new_expired", ttl=10), received_at=2000.0)
    # at now=2050 new_expired (ttl 10) is dead; old_fresh (ttl 10000) alive. limit=1 must still find it.
    got = await xd.list_peer_cards(pool, owner_agent="m", now=2050.0, limit=1)
    assert [c["agent_id"] for c in got] == ["old_fresh"]


@pytest.mark.asyncio
async def test_sync_registers_fresh_and_retracts_expired(monkeypatch):
    from nmem_sym import recipients
    monkeypatch.setattr(xd, "_dir_ready", False)
    xd._owner_projections.pop("m", None)
    recipients.clear_recipients()
    pool = _DirPool()
    await xd.upsert_peer_card(pool, owner_agent="m", card=_card("agent_b", caps=[{"name": "web_search"}], ttl=100), received_at=1000.0)
    await xd.upsert_peer_card(pool, owner_agent="m", card=_card("agent_t", caps=[{"name": "summarize"}], ttl=10), received_at=1000.0)
    n = await xd.sync_peer_recipients(pool, owner_agent="m", now=1050.0)   # agent_t already expired
    assert n == 1
    peers = {r.id: r for r in recipients.get_recipients()}
    assert set(peers) == {"agent_b"} and peers["agent_b"].kind == "peer" and peers["agent_b"].can_do == ["web_search"]
    # later: agent_b's card also expires → next sync RETRACTS it (no lingering dead routing target)
    n2 = await xd.sync_peer_recipients(pool, owner_agent="m", now=1200.0)
    assert n2 == 0 and recipients.get_recipients() == []
    recipients.clear_recipients()


@pytest.mark.asyncio
async def test_sync_skips_malformed_card_and_keeps_healthy(monkeypatch):
    # a card with a non-list `capabilities` must be skipped inside the per-card boundary, not abort the sync
    from nmem_sym import recipients
    monkeypatch.setattr(xd, "_dir_ready", False)
    xd._owner_projections.pop("m", None)
    recipients.clear_recipients()
    pool = _DirPool()
    await xd.upsert_peer_card(pool, owner_agent="m", card={"agent_id": "bad", "capabilities": 42,
                                                           "issued_ts": 1.0, "ttl_seconds": 100}, received_at=1000.0)
    await xd.upsert_peer_card(pool, owner_agent="m", card=_card("good", caps=[{"name": "ok"}], ttl=100), received_at=1000.0)
    n = await xd.sync_peer_recipients(pool, owner_agent="m", now=1010.0)
    ids = {r.id for r in recipients.get_recipients()}
    # 'bad' has capabilities=42; the projection tolerates it (skips caps) → registered with empty can_do.
    # The key property: the sync did NOT crash and 'good' IS registered.
    assert "good" in ids and n >= 1
    recipients.clear_recipients()


@pytest.mark.asyncio
async def test_retract_owner_projections_unregisters_only_directory_ids(monkeypatch):
    """retract_owner_projections drops every directory peer for an owner (current-gen teardown),
    leaving host-registered recipients and other owners untouched (codex)."""
    from nmem_sym import recipients
    monkeypatch.setattr(xd, "_dir_ready", False)
    xd._owner_projections.pop("m", None)
    recipients.clear_recipients()
    pool = _DirPool()
    await xd.upsert_peer_card(pool, owner_agent="m", card=_card("agent_b", caps=[{"name": "x"}], ttl=100), received_at=1000.0)
    await xd.sync_peer_recipients(pool, owner_agent="m", now=1010.0)
    # a host-registered (non-directory) recipient must survive teardown
    recipients.register_recipient(recipients.Recipient(id="host_tool", name="host", kind="tool", can_do=["y"]))
    assert {r.id for r in recipients.get_recipients()} == {"agent_b", "host_tool"}

    removed = xd.retract_owner_projections("m")
    assert removed == 1
    assert {r.id for r in recipients.get_recipients()} == {"host_tool"}   # only the directory peer retracted
    assert "m" not in xd._owner_projections                               # forgotten
    recipients.clear_recipients()


@pytest.mark.asyncio
async def test_sync_active_guard_skips_all_mutation_when_inactive(monkeypatch):
    """If ``active()`` is False after the DB read (service superseded/stopping mid-read), sync mutates
    NOTHING — no registration, no owner-projection entry (codex R3/R6)."""
    from nmem_sym import recipients
    monkeypatch.setattr(xd, "_dir_ready", False)
    xd._owner_projections.pop("m", None)
    recipients.clear_recipients()
    pool = _DirPool()
    await xd.upsert_peer_card(pool, owner_agent="m", card=_card("agent_b", caps=[{"name": "x"}], ttl=100), received_at=1000.0)
    n = await xd.sync_peer_recipients(pool, owner_agent="m", now=1010.0, active=lambda: False)
    assert n == 0 and recipients.get_recipients() == [] and "m" not in xd._owner_projections
    recipients.clear_recipients()


@pytest.mark.asyncio
async def test_owner_projections_survive_generation_handoff(monkeypatch):
    """Projections are OWNER-scoped, so a replacement generation INHERITS what an earlier one
    registered — nothing is stranded across a handoff (codex R8). The superseded generation's sync is
    active-gated off (mutates nothing); the replacement keeps managing the shared owner map and can
    retract the inherited peer in full at its own teardown."""
    from nmem_sym import recipients
    monkeypatch.setattr(xd, "_dir_ready", False)
    xd._owner_projections.pop("m", None)
    xd._owner_generation.clear()
    recipients.clear_recipients()
    pool = _DirPool()
    await xd.upsert_peer_card(pool, owner_agent="m", card=_card("agent_b", caps=[{"name": "x"}], ttl=100), received_at=1000.0)
    old_gen, new_gen = object(), object()

    xd.claim_owner_generation("m", old_gen)
    await xd.sync_peer_recipients(pool, owner_agent="m", now=1010.0,
                                  active=lambda: xd.is_current_generation("m", old_gen))
    assert set(xd._owner_projections["m"]) == {"agent_b"}

    xd.claim_owner_generation("m", new_gen)              # replacement supersedes old
    # old's late refresh: superseded → active False → mutates nothing
    n = await xd.sync_peer_recipients(pool, owner_agent="m", now=1010.0,
                                      active=lambda: xd.is_current_generation("m", old_gen))
    assert n == 0
    # replacement INHERITS the owner-scoped projection and retracts it fully at its (current) teardown
    assert set(xd._owner_projections["m"]) == {"agent_b"}
    assert xd.retract_owner_projections("m") == 1
    assert recipients.get_recipients() == [] and "m" not in xd._owner_projections
    recipients.clear_recipients()
    xd._owner_generation.clear()


def test_card_capability_names_and_matching():
    card = {"capabilities": [{"name": "Web_Search"}, {"name": "web_search"}, {"name": "  "},
                             "not-a-dict", {"name": "summarize"}]}
    assert xd.card_capability_names(card) == ["web_search", "summarize"]   # lowercased, de-duped, filtered
    assert xd.card_matches_capability(card, "search")        # substring: query in name
    assert xd.card_matches_capability(card, "web_search_v2")  # substring: name in query
    assert xd.card_matches_capability(card, "SUMMARIZE")      # case-insensitive
    assert xd.card_matches_capability(card, "")               # empty query matches all
    assert not xd.card_matches_capability(card, "paint")
    assert xd.card_capability_names({"capabilities": 42}) == []   # tolerant of malformed


def test_reputation_score_is_grounded_count():
    assert xd.reputation_score({"grounded_relationships": 7}) == 7
    assert xd.reputation_score({"grounded_relationships": -3}) == 0   # clamped ≥0
    assert xd.reputation_score({}) == 0
    assert xd.reputation_score("garbage") == 0


def test_rank_peer_matches_own_experience_outranks_self_report():
    cards = [
        {"agent_id": "agent_b", "capabilities": [{"name": "web_search"}],
         "reputation": {"grounded_relationships": 5, "mean_valence": 0.4}},
        {"agent_id": "agent_t", "capabilities": [{"name": "web_search"}, {"name": "summarize"}],
         "reputation": {"grounded_relationships": 9, "mean_valence": 0.1}},   # glossier self-report
        {"agent_id": "quinn", "capabilities": [{"name": "paint"}],
         "reputation": {"grounded_relationships": 20, "mean_valence": 0.9}},   # wrong capability
    ]
    # searcher has POSITIVE first-hand experience with agent_b
    own = {"agent_b": {"valence": 0.8, "relation": "self_collaborates_with"}}
    out = xd.rank_peer_matches(cards, capability="web_search", own_edges=own)
    assert [m["agent_id"] for m in out] == ["agent_b", "agent_t"]   # quinn filtered; agent_b first (own edge)
    assert out[0]["own_edge"]["valence"] == 0.8 and out[1]["own_edge"] is None


def test_rank_peer_matches_disputed_own_edge_sinks_below_unknown():
    cards = [
        {"agent_id": "shady", "capabilities": [{"name": "x"}],
         "reputation": {"grounded_relationships": 50, "mean_valence": 0.9}},   # great self-report
        {"agent_id": "stranger", "capabilities": [{"name": "x"}],
         "reputation": {"grounded_relationships": 1, "mean_valence": 0.0}},
    ]
    own = {"shady": {"valence": -0.7, "relation": "self_conflicts_with"}}      # we've clashed with shady
    out = xd.rank_peer_matches(cards, capability="x", own_edges=own)
    assert [m["agent_id"] for m in out] == ["stranger", "shady"]   # disputed sinks below unknown


def test_rank_peer_matches_min_reputation_filters():
    cards = [
        {"agent_id": "a", "capabilities": [{"name": "x"}], "reputation": {"grounded_relationships": 2}},
        {"agent_id": "b", "capabilities": [{"name": "x"}], "reputation": {"grounded_relationships": 8}},
    ]
    out = xd.rank_peer_matches(cards, capability="x", min_reputation=5)
    assert [m["agent_id"] for m in out] == ["b"]   # 'a' below threshold


def test_rank_peer_matches_tolerant_of_garbage():
    out = xd.rank_peer_matches([None, "nope", {"agent_id": "ok", "capabilities": [{"name": "x"}],
                                               "reputation": "bad"}], capability="x")
    assert [m["agent_id"] for m in out] == ["ok"] and out[0]["reputation_score"] == 0


def test_rank_peer_matches_finite_safe_against_hostile_valence():
    """A peer-controlled non-finite/overflowing valence must not crash ranking nor corrupt ordering."""
    cards = [
        {"agent_id": "inf", "capabilities": [{"name": "x"}],
         "reputation": {"grounded_relationships": 1, "mean_valence": 1e400}},   # JSON inf
        {"agent_id": "nan", "capabilities": [{"name": "x"}],
         "reputation": {"grounded_relationships": 1, "mean_valence": "NaN"}},
        {"agent_id": "good", "capabilities": [{"name": "x"}],
         "reputation": {"grounded_relationships": 1, "mean_valence": 0.5}},
    ]
    out = xd.rank_peer_matches(cards, capability="x")     # must not raise
    # non-finite means coerced to 0.0; 'good' (0.5) ranks first, the other two follow (0.0, stable)
    assert out[0]["agent_id"] == "good" and {m["agent_id"] for m in out} == {"good", "inf", "nan"}


@pytest.mark.asyncio
async def test_list_peer_cards_targeted_and_strict(monkeypatch):
    from nmem_sym import recipients  # noqa: F401  (ensure import path parity)
    monkeypatch.setattr(xd, "_dir_ready", False)
    xd._owner_projections.pop("m", None)
    pool = _DirPool()
    await xd.upsert_peer_card(pool, owner_agent="m", card=_card("agent_b", caps=[{"name": "x"}], ttl=100), received_at=1000.0)
    await xd.upsert_peer_card(pool, owner_agent="m", card=_card("agent_t", caps=[{"name": "y"}], ttl=100), received_at=1000.0)
    # targeted: only the requested peer
    got = await xd.list_peer_cards(pool, owner_agent="m", now=1010.0, peer_agent="agent_b")
    assert [c["agent_id"] for c in got] == ["agent_b"]
    got_none = await xd.list_peer_cards(pool, owner_agent="m", now=1010.0, peer_agent="ghost")
    assert got_none == []


@pytest.mark.asyncio
async def test_list_peer_cards_strict_raises_on_db_error(monkeypatch):
    class _BoomPool:
        async def execute(self, *a, **k):
            return "OK"
        async def fetch(self, *a, **k):
            raise RuntimeError("db down")
    monkeypatch.setattr(xd, "_dir_ready", True)          # skip ensure; force the fetch path to raise
    with pytest.raises(RuntimeError):
        await xd.list_peer_cards(_BoomPool(), owner_agent="m", now=1.0, strict=True)
    # non-strict swallows → []
    assert await xd.list_peer_cards(_BoomPool(), owner_agent="m", now=1.0) == []


@pytest.mark.asyncio
async def test_list_peer_cards_provision_false_runs_no_ddl(monkeypatch):
    """A READ-ONLY caller passes provision=False → the lazy table initializer (DDL) never runs (codex)."""
    class _NoDDLPool:
        def __init__(self):
            self.executed = []
        async def execute(self, *a, **k):
            self.executed.append(a)
            return "OK"
        async def fetch(self, *a, **k):
            return []
    monkeypatch.setattr(xd, "_dir_ready", False)   # ensure WOULD run if provision weren't False
    pool = _NoDDLPool()
    await xd.list_peer_cards(pool, owner_agent="m", now=1.0, provision=False)
    assert pool.executed == []                     # no CREATE TABLE / ALTER / etc.


@pytest.mark.asyncio
async def test_build_card_reputation_owner_distinct_from_capability_owner(monkeypatch):
    """Capabilities and reputation are read under DIFFERENT owners (capability_registry vs relational
    edges); build_card must honour a separate reputation_owner (codex — else reputation is empty on an
    isolated agent whose edges live under 'default')."""
    seen: dict = {}

    async def fake_live(pool, agent_id):
        seen["caps"] = agent_id
        return []

    async def fake_edges(pool, *, owner_agent, grounded_only=False, counterpart_types=None):
        seen["rep"] = owner_agent
        return []

    monkeypatch.setattr("nmem_sym.planning.live_descriptors", fake_live)
    monkeypatch.setattr("nmem_sym.relational_consolidator.relational_edges_for_owner", fake_edges)
    await build_card(None, agent_id="route", owner="", reputation_owner="default")
    assert seen["caps"] == "" and seen["rep"] == "default"


def test_generation_fns_last_claim_wins_and_release_only_if_current():
    """Generation primitives: last claim wins; release clears only when still current."""
    xd._owner_generation.clear()
    a, b = object(), object()
    xd.claim_owner_generation("m", a)
    assert xd.is_current_generation("m", a)
    xd.claim_owner_generation("m", b)                    # supersedes a
    assert xd.is_current_generation("m", b) and not xd.is_current_generation("m", a)
    xd.release_owner_generation("m", a)                  # no-op (a not current)
    assert xd.is_current_generation("m", b)
    xd.release_owner_generation("m", b)                  # releases
    assert not xd.is_current_generation("m", b)
    xd._owner_generation.clear()
