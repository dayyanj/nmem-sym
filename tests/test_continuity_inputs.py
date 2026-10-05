"""Tests for SymbolBridge.continuity_inputs() — the read-only continuity seam.

Mock-graph house style (no live Postgres): the goal/capability reads are patched
at their source modules (continuity_inputs imports them at call time), and drives
are a fake object, so this exercises the composition + owner-scoping + fail-open
contract without the heavy stack.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from nmem_sym.bridge import SymbolBridge


def make_mock_graph():
    graph = AsyncMock()
    graph.pool = AsyncMock()
    return graph


def _fake_drives(drive="coherence", concern="two sources disagree on the release date"):
    drives = MagicMock()
    drives.dominant_drive.return_value = (drive, 0.73)
    concerns = MagicMock()
    snap = {drive: [{"description": concern}]} if concern else {}
    concerns.snapshot.return_value = snap
    drives.concerns = concerns
    return drives


def _fake_multi_drives(dominant="novelty", dom_total=1.8):
    """A drives fake whose state() reports several drives so the prose can surface
    SECONDARY pressures (those over their own threshold), not just the dominant one."""
    drives = MagicMock()
    drives.dominant_drive.return_value = (dominant, dom_total)
    drives.state.return_value = {
        "novelty": {"total": 1.8, "threshold": 1.0},
        "uncertainty": {"total": 1.4, "threshold": 1.0},     # over threshold → secondary
        "coherence": {"total": 0.3, "threshold": 1.0},       # under threshold → omitted
        "_concerns": {"ignored": "underscore keys skipped"},
    }
    concerns = MagicMock()
    concerns.snapshot.return_value = {
        "novelty": [{"description": "a new API surface is unexplored"}],
        "uncertainty": [{"description": "unsure which schema is canonical"}],
    }
    drives.concerns = concerns
    return drives


@pytest.mark.asyncio
async def test_drive_prose_surfaces_secondary_pressures_over_threshold(monkeypatch):
    import nmem_sym.capability as cap_mod
    import nmem_sym.goals as goals_mod
    monkeypatch.setattr(goals_mod, "get_actionable_goals", AsyncMock(return_value=[]))
    monkeypatch.setattr(cap_mod, "format_capability_context", AsyncMock(return_value=""))

    b = SymbolBridge(make_mock_graph(), agent_id="agent_b")
    b._drives = _fake_multi_drives()
    b._emotion = None

    out = await b.continuity_inputs()
    prose = out["drive_state_prose"]
    # Dominant drive + its bound concern lead the readout.
    assert "a drive toward novelty is pulling attention" in prose
    assert "a new API surface is unexplored" in prose
    # A secondary drive over its own threshold also surfaces (multi-pressure picture)...
    assert "uncertainty is also high" in prose
    assert "unsure which schema is canonical" in prose
    # ...but a drive UNDER threshold does not, and no raw scalars ever appear.
    assert "coherence" not in prose
    assert "1.8" not in prose and "1.4" not in prose


@pytest.mark.asyncio
async def test_continuity_inputs_composes_owner_scoped(monkeypatch):
    import nmem_sym.capability as cap_mod
    import nmem_sym.goals as goals_mod

    seen = {}

    async def fake_goals(pool, *, limit=5, owner_agent=None, **kw):
        seen["goals_owner"] = owner_agent
        return [MagicMock(objective="ship the continuity seam"),
                MagicMock(objective="close the drift loop")]

    async def fake_cap(pool, *, agent_id="", **kw):
        seen["cap_agent"] = agent_id
        return "## Self-assessment\n✅ strong at synthesis: 80% over 12"

    monkeypatch.setattr(goals_mod, "get_actionable_goals", fake_goals)
    monkeypatch.setattr(cap_mod, "format_capability_context", fake_cap)

    b = SymbolBridge(make_mock_graph(), agent_id="agent_b")
    b._drives = _fake_drives()
    b._emotion = MagicMock()
    b._emotion.current_emotion.as_dict.return_value = {"category": "curious"}

    out = await b.continuity_inputs()

    # Goals are owner-scoped (their write path is owner-scoped too).
    assert seen["goals_owner"] == "agent_b"
    # Capability is read SCOPED to this agent (§23.6): the coarse WRITE path is now owner-scoped,
    # so the read must be too — read/write scope must agree, else a scoped read finds nothing.
    assert seen["cap_agent"] == "agent_b"
    assert out["active_goals"] == ["ship the continuity seam", "close the drift loop"]
    assert "strong at synthesis" in out["self_model_summary"]
    # drive prose: name + bound concern + emotion, NEVER the raw scalar
    assert "coherence" in out["drive_state_prose"]
    assert "two sources disagree" in out["drive_state_prose"]
    assert "curious" in out["drive_state_prose"]
    assert "0.73" not in out["drive_state_prose"]


@pytest.mark.asyncio
async def test_drive_prose_none_when_drives_disabled(monkeypatch):
    import nmem_sym.capability as cap_mod
    import nmem_sym.goals as goals_mod
    monkeypatch.setattr(goals_mod, "get_actionable_goals", AsyncMock(return_value=[]))
    monkeypatch.setattr(cap_mod, "format_capability_context", AsyncMock(return_value=""))

    b = SymbolBridge(make_mock_graph(), agent_id="agent_b")
    b._drives = None  # drives subsystem off

    out = await b.continuity_inputs()
    assert out["drive_state_prose"] is None
    assert out["self_model_summary"] is None  # empty capability → None
    assert out["active_goals"] == []


@pytest.mark.asyncio
async def test_drive_prose_degrades_without_concerns(monkeypatch):
    import nmem_sym.capability as cap_mod
    import nmem_sym.goals as goals_mod
    monkeypatch.setattr(goals_mod, "get_actionable_goals", AsyncMock(return_value=[]))
    monkeypatch.setattr(cap_mod, "format_capability_context", AsyncMock(return_value=""))

    b = SymbolBridge(make_mock_graph(), agent_id="agent_b")
    b._drives = _fake_drives(concern=None)  # no bound concern
    b._emotion = None

    out = await b.continuity_inputs()
    # bare-drive-name prose, still no numbers
    assert out["drive_state_prose"] == "a drive toward coherence is currently dominant"


@pytest.mark.asyncio
async def test_continuity_inputs_is_fail_open(monkeypatch):
    import nmem_sym.goals as goals_mod

    async def boom(*a, **k):
        raise RuntimeError("goals table unavailable")
    monkeypatch.setattr(goals_mod, "get_actionable_goals", boom)

    b = SymbolBridge(make_mock_graph(), agent_id="agent_b")
    b._drives = None
    # Must not raise; the failed lane degrades to [].
    out = await b.continuity_inputs()
    assert out["active_goals"] == []
    assert out["self_observations"] == []               # KI-3 boot lane also degrades to [] (64ad6d9)
    # Graduated default-on 2026-10-03: the wake block now also carries, by default, the
    # prediction loop (open/resolved/learning_predictions), the subgraph diff, and the Chronos
    # TEMPORAL SELF block — all empty/degraded here (the reads are fail-open).
    assert set(out) == {"self_model_summary", "drive_state_prose", "active_goals",
                        "relational_self_prose", "relational_self_role", "self_observations",
                        "open_predictions", "resolved_predictions", "learning_predictions",
                        "subgraph_diff", "temporal_self"}


@pytest.mark.asyncio
async def test_unscoped_bridge_reads_unscoped(monkeypatch):
    import nmem_sym.capability as cap_mod
    import nmem_sym.goals as goals_mod
    seen = {}

    async def fake_goals(pool, *, limit=5, owner_agent=None, **kw):
        seen["owner"] = owner_agent
        return []
    monkeypatch.setattr(goals_mod, "get_actionable_goals", fake_goals)
    monkeypatch.setattr(cap_mod, "format_capability_context", AsyncMock(return_value=""))

    b = SymbolBridge(make_mock_graph())  # no agent_id → isolated
    b._drives = None
    await b.continuity_inputs()
    # New contract: continuity reads under the canonical effective_owner (agency id, else
    # recall_agent_id), NOT the old unscoped '' — that workaround hid reckoning credit
    # written under recall_agent_id. For a bare bridge this is recall_agent_id's default.
    assert seen["owner"] == b.effective_owner()
