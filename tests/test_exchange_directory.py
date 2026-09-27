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

    card = await build_card(None, agent_id="michelle", display_name="Michelle",
                            issued_ts=1000.0, ttl_seconds=1800)
    assert card["v"] == xd.CARD_VERSION and card["agent_id"] == "michelle"
    assert card["display_name"] == "Michelle" and card["issued_ts"] == 1000.0
    names = [c["name"] for c in card["capabilities"]]
    assert names == ["web_search"]                 # only the advertisable one
    assert "action_schema" not in card["capabilities"][0]
    assert card["reputation"]["collaborations"] == 1
    assert card["ttl_seconds"] == 1800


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
