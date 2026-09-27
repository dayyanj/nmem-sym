"""
T128 slice 1 — goal lineage: an autonomously-minted drive_intent goal gets a PARENT
(the durable quest root for its topic) instead of spawning as yet another rootless
top-level goal.

Live root-cause (michelle 2026-09-27): 100% of drive_intent goals are parentless
(1357/1357) and one helper action ('recursive grep for DJ-AI') was minted 200x as a
rootless drive_intent vs ONCE as a properly-parented workaround. The existing
goal_reinforce_similarity gate only merges within ONE (drive,action); the lineage
lookup is deliberately CROSS-drive so every drive re-pressurizing one topic groups
under a single quest root.

Default OFF → byte-identical (no lookup, no parent, no marking).
"""
import pytest
from unittest.mock import AsyncMock, MagicMock

import nmem_sym.goals as goals
from nmem_sym import config as sym_config
from nmem_sym.bridge import SymbolBridge
from nmem_sym.drives import Intent

from tests.test_bridge import make_mock_graph


def _topic_intent(activation="locate the DJ-AI persona config", drive="recall",
                  action="recall"):
    """A targeted intent whose target is a REINFORCE_TOPIC_KIND (carries a target_emb
    anchor) — the only kind eligible for lineage."""
    return Intent(
        drive_name=drive, action=action, pressure=1.2,
        context={"reason": activation,
                 "target": {"key": f"{drive}:curiosity_signal:id={activation[:6]}",
                            "kind": "curiosity_signal",
                            "activation": activation}},
    )


def _mock_embedder(vec):
    e = MagicMock()
    e.embed = MagicMock(return_value=list(vec))
    return e


# ── create_goal_from_intent: parent_id + quest_root pass-through ──────────────────

@pytest.mark.asyncio
async def test_create_goal_from_intent_passes_parent_id(monkeypatch):
    cg = AsyncMock(return_value=7)
    monkeypatch.setattr(goals, "create_goal", cg)
    await goals.create_goal_from_intent(
        MagicMock(), _mock_embedder([1.0, 0.0]), _topic_intent(), parent_id=99)
    assert cg.await_args.kwargs["parent_id"] == 99
    # a child mint is NOT stamped as a quest root
    assert "is_quest_root" not in cg.await_args.kwargs["source_ref"]


@pytest.mark.asyncio
async def test_create_goal_from_intent_marks_quest_root(monkeypatch):
    cg = AsyncMock(return_value=8)
    monkeypatch.setattr(goals, "create_goal", cg)
    await goals.create_goal_from_intent(
        MagicMock(), _mock_embedder([1.0, 0.0]), _topic_intent(), quest_root=True)
    assert cg.await_args.kwargs["source_ref"]["is_quest_root"] is True
    assert cg.await_args.kwargs["parent_id"] is None


@pytest.mark.asyncio
async def test_create_goal_from_intent_default_is_rootless_unmarked(monkeypatch):
    """Byte-identical default: no parent, no root marker (today's behaviour)."""
    cg = AsyncMock(return_value=9)
    monkeypatch.setattr(goals, "create_goal", cg)
    await goals.create_goal_from_intent(
        MagicMock(), _mock_embedder([1.0, 0.0]), _topic_intent())
    assert cg.await_args.kwargs["parent_id"] is None
    assert "is_quest_root" not in cg.await_args.kwargs["source_ref"]


# ── _resolve_quest_root: cross-drive topic match + preference order ───────────────

@pytest.mark.asyncio
async def test_resolve_quest_root_matches_topic_over_threshold(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "goal_lineage_similarity", 0.85)
    b = SymbolBridge(make_mock_graph())
    b._graph._embedder = _mock_embedder([1.0, 0.0])
    # one on-topic root ([1,0], sim 1.0) and one off-topic ([0,1], sim 0.0)
    b._graph.pool.fetch = AsyncMock(return_value=[
        {"id": 10, "te": [1.0, 0.0], "is_root": False},
        {"id": 11, "te": [0.0, 1.0], "is_root": False},
    ])
    rid = await b._resolve_quest_root(
        b._graph.pool, owner="michelle", desc="x", drive="recall", action="recall")
    assert rid == 10


@pytest.mark.asyncio
async def test_resolve_quest_root_prefers_marked_root(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "goal_lineage_similarity", 0.85)
    b = SymbolBridge(make_mock_graph())
    b._graph._embedder = _mock_embedder([1.0, 0.0])
    # both on-topic; the marked root (higher id) beats the unmarked older one
    b._graph.pool.fetch = AsyncMock(return_value=[
        {"id": 3, "te": [1.0, 0.0], "is_root": False},
        {"id": 20, "te": [1.0, 0.0], "is_root": True},
    ])
    rid = await b._resolve_quest_root(
        b._graph.pool, owner="michelle", desc="x", drive="novelty", action="explore")
    assert rid == 20


@pytest.mark.asyncio
async def test_resolve_quest_root_prefers_oldest_when_unmarked(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "goal_lineage_similarity", 0.85)
    b = SymbolBridge(make_mock_graph())
    b._graph._embedder = _mock_embedder([1.0, 0.0])
    b._graph.pool.fetch = AsyncMock(return_value=[
        {"id": 7, "te": [1.0, 0.0], "is_root": False},
        {"id": 3, "te": [1.0, 0.0], "is_root": False},
    ])
    rid = await b._resolve_quest_root(
        b._graph.pool, owner="michelle", desc="x", drive="recall", action="recall")
    assert rid == 3


@pytest.mark.asyncio
async def test_resolve_quest_root_none_below_threshold(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "goal_lineage_similarity", 0.85)
    b = SymbolBridge(make_mock_graph())
    b._graph._embedder = _mock_embedder([1.0, 0.0])
    b._graph.pool.fetch = AsyncMock(return_value=[
        {"id": 5, "te": [0.0, 1.0], "is_root": False},  # orthogonal → sim 0
    ])
    rid = await b._resolve_quest_root(
        b._graph.pool, owner="michelle", desc="x", drive="recall", action="recall")
    assert rid is None


@pytest.mark.asyncio
async def test_resolve_quest_root_disabled_at_threshold_one(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "goal_lineage_similarity", 1.0)
    b = SymbolBridge(make_mock_graph())
    b._graph.pool.fetch = AsyncMock(return_value=[
        {"id": 5, "te": [1.0, 0.0], "is_root": True},
    ])
    rid = await b._resolve_quest_root(
        b._graph.pool, owner="michelle", desc="x", drive="recall", action="recall")
    assert rid is None  # >=1.0 disables root-matching; no fetch even needed


# ── producer wiring: lineage OFF (byte-identical) vs ON ───────────────────────────

def _producer_bridge(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "drives_create_goals", True)
    monkeypatch.setattr(sym_config.settings, "goals_enabled", True)
    monkeypatch.setattr(sym_config.settings, "drives_goal_llm_enrich", False)
    monkeypatch.setattr(sym_config.settings, "capability_giveup_enabled", False)
    b = SymbolBridge(make_mock_graph())
    b._graph._embedder = _mock_embedder([1.0, 0.0])
    b._graph.pool.fetchval = AsyncMock(return_value=None)  # no exact target_key dup
    b._graph.pool.fetch = AsyncMock(return_value=[])        # no semantic-reinforce candidates
    return b


@pytest.mark.asyncio
async def test_producer_lineage_off_is_rootless(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "goal_lineage_enabled", False)
    b = _producer_bridge(monkeypatch)
    cgfi = AsyncMock(return_value=1)
    monkeypatch.setattr(goals, "create_goal_from_intent", cgfi)
    # even if a root existed it must not be consulted when the flag is off
    b._resolve_quest_root = AsyncMock(return_value=999)
    await b._maybe_create_goal_from_intent(_topic_intent())
    cgfi.assert_awaited_once()
    assert cgfi.await_args.kwargs["parent_id"] is None
    assert cgfi.await_args.kwargs["quest_root"] is False
    b._resolve_quest_root.assert_not_awaited()


@pytest.mark.asyncio
async def test_producer_lineage_on_attaches_to_root(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "goal_lineage_enabled", True)
    b = _producer_bridge(monkeypatch)
    cgfi = AsyncMock(return_value=1)
    monkeypatch.setattr(goals, "create_goal_from_intent", cgfi)
    b._resolve_quest_root = AsyncMock(return_value=42)
    await b._maybe_create_goal_from_intent(_topic_intent())
    assert cgfi.await_args.kwargs["parent_id"] == 42
    assert cgfi.await_args.kwargs["quest_root"] is False
    # the chosen root is marked (idempotent UPDATE)
    assert b._graph.pool.execute.await_count == 1


@pytest.mark.asyncio
async def test_producer_lineage_on_becomes_root_when_none(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "goal_lineage_enabled", True)
    b = _producer_bridge(monkeypatch)
    cgfi = AsyncMock(return_value=1)
    monkeypatch.setattr(goals, "create_goal_from_intent", cgfi)
    b._resolve_quest_root = AsyncMock(return_value=None)
    await b._maybe_create_goal_from_intent(_topic_intent())
    assert cgfi.await_args.kwargs["parent_id"] is None
    assert cgfi.await_args.kwargs["quest_root"] is True


@pytest.mark.asyncio
async def test_producer_lineage_failopen_on_resolve_error(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "goal_lineage_enabled", True)
    b = _producer_bridge(monkeypatch)
    cgfi = AsyncMock(return_value=1)
    monkeypatch.setattr(goals, "create_goal_from_intent", cgfi)
    b._resolve_quest_root = AsyncMock(side_effect=RuntimeError("db down"))
    await b._maybe_create_goal_from_intent(_topic_intent())
    # never blocks creation — falls back to a rootless mint (today's behaviour)
    cgfi.assert_awaited_once()
    assert cgfi.await_args.kwargs["parent_id"] is None
    assert cgfi.await_args.kwargs["quest_root"] is False


# ── update_goal_progress: a quest root is NOT auto-resolved by its children (P1) ──

@pytest.mark.asyncio
async def test_quest_root_not_autoresolved_by_children(monkeypatch):
    """Codex T128 P1: a durable quest root must not be completed/failed by child rollup —
    one topically-related helper succeeding can't mark the standing intent achieved."""
    monkeypatch.setattr(sym_config.settings, "goal_lineage_enabled", True)
    rg = AsyncMock()
    monkeypatch.setattr(goals, "resolve_goal", rg)
    pool = MagicMock()
    pool.fetch = AsyncMock(return_value=[{"status": "achieved"}])   # all children achieved
    pool.execute = AsyncMock()
    pool.fetchrow = AsyncMock(return_value={"is_quest_root": True, "frame": None,
                                            "source_type": "drive_intent"})   # goal IS a quest root
    progress = await goals.update_goal_progress(pool, 42, owner_agent="alice")
    assert progress == 1.0            # progress still recorded
    rg.assert_not_awaited()           # ...but the standing intent is NOT resolved


@pytest.mark.asyncio
async def test_quest_root_guard_fails_closed(monkeypatch):
    """Codex T128 re-review P2: if the guard query errors we CANNOT confirm this isn't a
    quest root — fail CLOSED (skip rollup) rather than risk auto-resolving a standing intent."""
    monkeypatch.setattr(sym_config.settings, "goal_lineage_enabled", True)
    rg = AsyncMock()
    monkeypatch.setattr(goals, "resolve_goal", rg)
    pool = MagicMock()
    pool.fetch = AsyncMock(return_value=[{"status": "achieved"}])
    pool.execute = AsyncMock()
    pool.fetchrow = AsyncMock(side_effect=RuntimeError("db blip"))
    progress = await goals.update_goal_progress(pool, 42, owner_agent="alice")
    assert progress == 1.0
    rg.assert_not_awaited()           # no rollup on an unverifiable goal


@pytest.mark.asyncio
async def test_producer_mark_failure_falls_back_to_rootless(monkeypatch):
    """Codex T128 re-review P2: the quest-root marker is load-bearing (it gates rollup
    protection), so a failed MARK must NOT attach to an unprotected parent — fall back
    to a rootless mint (today's behaviour)."""
    monkeypatch.setattr(sym_config.settings, "goal_lineage_enabled", True)
    b = _producer_bridge(monkeypatch)
    cgfi = AsyncMock(return_value=1)
    monkeypatch.setattr(goals, "create_goal_from_intent", cgfi)
    b._resolve_quest_root = AsyncMock(return_value=42)
    b._graph.pool.execute = AsyncMock(side_effect=RuntimeError("mark failed"))
    await b._maybe_create_goal_from_intent(_topic_intent())
    assert cgfi.await_args.kwargs["parent_id"] is None
    assert cgfi.await_args.kwargs["quest_root"] is False


@pytest.mark.asyncio
async def test_non_quest_root_still_autoresolves(monkeypatch):
    """Byte-identical rollup for ordinary (non-root) parents even with the flag on."""
    monkeypatch.setattr(sym_config.settings, "goal_lineage_enabled", True)
    rg = AsyncMock()
    monkeypatch.setattr(goals, "resolve_goal", rg)
    pool = MagicMock()
    pool.fetch = AsyncMock(return_value=[{"status": "achieved"}])
    pool.execute = AsyncMock()
    pool.fetchrow = AsyncMock(return_value={"is_quest_root": False, "frame": None,
                                            "source_type": "drive_intent"})   # NOT a quest root
    await goals.update_goal_progress(pool, 7, owner_agent="alice")
    rg.assert_awaited_once()
    assert rg.await_args.args[2] == "achieved"


@pytest.mark.asyncio
async def test_producer_lineage_skipped_for_non_topic_kind(monkeypatch):
    """A non-topic (identity-bound) intent carries no target_emb anchor → no lineage,
    mints as today even when the flag is on."""
    monkeypatch.setattr(sym_config.settings, "goal_lineage_enabled", True)
    b = _producer_bridge(monkeypatch)
    cgfi = AsyncMock(return_value=1)
    monkeypatch.setattr(goals, "create_goal_from_intent", cgfi)
    b._resolve_quest_root = AsyncMock(return_value=42)
    intent = Intent(
        drive_name="coherence", action="dreamstate", pressure=1.0,
        context={"reason": "resolve", "target": {"key": "coherence:hypothesis:1",
                                                  "kind": "prediction", "activation": "h1"}})
    await b._maybe_create_goal_from_intent(intent)
    b._resolve_quest_root.assert_not_awaited()
    assert cgfi.await_args.kwargs["parent_id"] is None
    assert cgfi.await_args.kwargs["quest_root"] is False
