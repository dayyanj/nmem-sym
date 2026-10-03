"""On-path smoke tests for the four T13x surfacing flags — prediction_injection,
wake_subgraph_diff (both in continuity_inputs), and trajectory_seeded_activation,
path_context_enabled (both in augment_search).

Each flag is default-OFF; these prove the flag GATES its behaviour (on → surfaced,
off → byte-identical / key absent) so the surfacing layer carries on-path coverage for
graduation. Mock-graph house style (no live Postgres) — mirrors test_continuity_inputs /
test_bridge::TestBridgeSearch.
"""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from nmem_sym import config as sym_config
from nmem_sym.bridge import SymbolBridge

pytestmark = pytest.mark.asyncio


def _mock_graph():
    g = AsyncMock()
    g.activate = AsyncMock(return_value=MagicMock(activated_nodes=[], total_nodes=0, elapsed_ms=1.0))
    g.format_context = MagicMock(return_value="")
    g.pool = AsyncMock()
    g.pool.fetch = AsyncMock(return_value=[])
    g.pool.fetchrow = AsyncMock(return_value=None)
    g.pool.fetchval = AsyncMock(return_value=None)
    return g


def _fake_drives(drive="coherence", concern="two sources disagree on the date"):
    drives = MagicMock()
    drives.dominant_drive.return_value = (drive, 0.73)
    concerns = MagicMock()
    concerns.snapshot.return_value = {drive: [{"description": concern}]}
    drives.concerns = concerns
    return drives


def _patch_continuity_deps(monkeypatch):
    import nmem_sym.capability as cap_mod
    import nmem_sym.goals as goals_mod
    monkeypatch.setattr(goals_mod, "get_actionable_goals", AsyncMock(return_value=[]))
    monkeypatch.setattr(cap_mod, "format_capability_context", AsyncMock(return_value=""))


def _continuity_bridge(graph):
    b = SymbolBridge(graph, agent_id="agent_b")
    b._drives = _fake_drives()
    b._emotion = None
    return b


# ── prediction_injection (continuity_inputs) ─────────────────────────────────

_PRED_OPEN = [{"action_description": "call tool foo", "outcome_label": "succeeds", "confidence": 0.82}]
_PRED_RESOLVED = [{"action_description": "fetch bar", "outcome_label": "returns data",
                   "status": "refuted", "resolved_outcome": "blocked: no token"}]


def _prediction_fetch():
    async def fetch(query, *args, **kw):
        q = " ".join(query.split())
        if "FROM symbol_predictions" in q and "status = 'pending'" in q:
            return _PRED_OPEN
        if "FROM symbol_predictions" in q and "status IN ('confirmed', 'refuted')" in q:
            return _PRED_RESOLVED
        return []
    return fetch


async def test_prediction_injection_on_surfaces_open_and_resolved(monkeypatch):
    _patch_continuity_deps(monkeypatch)
    monkeypatch.setattr(sym_config.settings, "prediction_injection", True)
    g = _mock_graph()
    g.pool.fetch = AsyncMock(side_effect=_prediction_fetch())
    out = await _continuity_bridge(g).continuity_inputs()
    assert out["open_predictions"] == [
        {"action": "call tool foo", "outcome": "succeeds", "confidence": 0.82}]
    assert out["resolved_predictions"][0]["verdict"] == "refuted"
    assert out["resolved_predictions"][0]["why"] == "blocked: no token"


async def test_prediction_injection_off_omits_keys(monkeypatch):
    _patch_continuity_deps(monkeypatch)
    monkeypatch.setattr(sym_config.settings, "prediction_injection", False)
    g = _mock_graph()
    g.pool.fetch = AsyncMock(side_effect=_prediction_fetch())
    out = await _continuity_bridge(g).continuity_inputs()
    assert "open_predictions" not in out
    assert "resolved_predictions" not in out


# ── wake_subgraph_diff (continuity_inputs) ───────────────────────────────────

def _diff_fetchrow():
    async def fetchrow(query, *args, **kw):
        q = " ".join(query.split())
        if "new_edges" in q and "new_nodes" in q:
            return {"new_edges": 2, "new_nodes": 1}
        return None
    return fetchrow


def _diff_fetch():
    async def fetch(query, *args, **kw):
        q = " ".join(query.split())
        if "e.edge_type = ANY" in q:                       # the examples query
            return [{"src": "A", "edge_type": "causes", "tgt": "B"}]
        return []
    return fetch


async def test_wake_subgraph_diff_on_surfaces_delta(monkeypatch):
    _patch_continuity_deps(monkeypatch)
    monkeypatch.setattr(sym_config.settings, "wake_subgraph_diff", True)
    g = _mock_graph()
    g.pool.fetchrow = AsyncMock(side_effect=_diff_fetchrow())
    g.pool.fetch = AsyncMock(side_effect=_diff_fetch())
    out = await _continuity_bridge(g).continuity_inputs()
    assert out["subgraph_diff"]["new_edges"] == 2
    assert out["subgraph_diff"]["new_nodes"] == 1
    assert out["subgraph_diff"]["examples"][0]["type"] == "causes"


async def test_wake_subgraph_diff_off_omits_key(monkeypatch):
    _patch_continuity_deps(monkeypatch)
    monkeypatch.setattr(sym_config.settings, "wake_subgraph_diff", False)
    g = _mock_graph()
    g.pool.fetchrow = AsyncMock(side_effect=_diff_fetchrow())
    g.pool.fetch = AsyncMock(side_effect=_diff_fetch())
    out = await _continuity_bridge(g).continuity_inputs()
    assert "subgraph_diff" not in out


# ── trajectory_seeded_activation (augment_search) ────────────────────────────
# activate returns no activated_nodes → augment_search returns "" right AFTER calling
# activate, so the gate (computed before activate) is still exercised without the
# downstream surfacing machinery.

async def test_trajectory_seeded_activation_on_passes_seeds(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "trajectory_seeded_activation", True)
    g = _mock_graph()
    b = SymbolBridge(g)
    b._trajectory_seed_ids = AsyncMock(return_value=[7, 8])
    await b.augment_search("q")
    b._trajectory_seed_ids.assert_awaited_once()
    assert g.activate.await_args.kwargs.get("extra_seed_ids") == [7, 8]


async def test_trajectory_seeded_activation_off_no_seeds(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "trajectory_seeded_activation", False)
    g = _mock_graph()
    b = SymbolBridge(g)
    b._trajectory_seed_ids = AsyncMock(return_value=[7, 8])
    await b.augment_search("q")
    b._trajectory_seed_ids.assert_not_awaited()
    assert g.activate.await_args.kwargs.get("extra_seed_ids") is None


# ── path_context_enabled (augment_search) ────────────────────────────────────
# render_reasoning_paths is pure; patch it to a sentinel and assert the flag gates whether
# augment_search invokes it + appends its output to the context.

async def test_path_context_enabled_on_appends_paths(monkeypatch):
    import nmem_sym.activation as activation_mod
    monkeypatch.setattr(sym_config.settings, "path_context_enabled", True)
    monkeypatch.setattr(activation_mod, "render_reasoning_paths",
                        MagicMock(return_value="PATHS: A --causes--> B"))
    g = _mock_graph()
    g.activate = AsyncMock(return_value=MagicMock(activated_nodes=[MagicMock()], total_nodes=1))
    g.format_context = MagicMock(return_value="[Symbols]\n- A")
    result = await SymbolBridge(g).augment_search("q")
    assert "PATHS: A --causes--> B" in result


async def test_path_context_disabled_no_paths(monkeypatch):
    import nmem_sym.activation as activation_mod
    monkeypatch.setattr(sym_config.settings, "path_context_enabled", False)
    render = MagicMock(return_value="PATHS: A --causes--> B")
    monkeypatch.setattr(activation_mod, "render_reasoning_paths", render)
    g = _mock_graph()
    g.activate = AsyncMock(return_value=MagicMock(activated_nodes=[MagicMock()], total_nodes=1))
    g.format_context = MagicMock(return_value="[Symbols]\n- A")
    result = await SymbolBridge(g).augment_search("q")
    render.assert_not_called()
    assert "PATHS" not in result
