"""Phase-3 slice 3.3: record_action_outcome's two legacy competence branches are SUPPRESSED when
the competence_axis flag is on (the record_competence_evidence seam owns coarse+scoped then), and run
UNCHANGED when off. This is the flag-off byte-identical proof for the migration's suppression half —
without a DB (the legacy writers are spied; episode write is fail-open over a mock pool)."""
from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from nmem_sym import config
from nmem_sym.bridge import SymbolBridge

pytestmark = pytest.mark.asyncio


def _graph():
    g = AsyncMock()
    g.pool = AsyncMock()
    g.pool.fetchval = AsyncMock(return_value=None)
    return g


async def _call(bridge):
    # a verified success with a scope → BOTH legacy branches are eligible (coarse + scoped)
    await bridge.record_action_outcome(
        proposal_id="p1", status="success", action_type="pursue_knowledge", source="drive:x",
        goal_id=7, outcome_status="success", utility={"task_success": 1.0}, scope_node_id=55)


async def _spied(flag: bool, monkeypatch):
    monkeypatch.setattr(config.settings, "competence_axis", flag)
    monkeypatch.setattr(config.settings, "self_capability_enabled", True)
    monkeypatch.setattr(config.settings, "metacog_scoped_competence_enabled", True)
    bridge = SymbolBridge(_graph())
    bridge._record_capability_from_outcome = AsyncMock()
    bridge._record_scoped_capability_from_outcome = AsyncMock(return_value=True)
    await _call(bridge)
    return bridge


async def test_legacy_branches_run_when_flag_off(monkeypatch):
    bridge = await _spied(False, monkeypatch)
    bridge._record_capability_from_outcome.assert_awaited_once()      # coarse legacy writer ran
    bridge._record_scoped_capability_from_outcome.assert_awaited_once()  # scoped legacy writer ran


async def test_legacy_branches_suppressed_when_flag_on(monkeypatch):
    bridge = await _spied(True, monkeypatch)
    bridge._record_capability_from_outcome.assert_not_awaited()       # seam owns coarse now
    bridge._record_scoped_capability_from_outcome.assert_not_awaited()  # seam owns scoped now
