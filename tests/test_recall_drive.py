"""
Recall drive — nmem-sym's amplification of nmem's autonomous retrieve.

When enabled, a conservative 'recall' drive competes in the meta-arbiter and, on
firing, reaches back into the connected nmem via request_surface(). Retrieval
lives in nmem; nmem-sym only decides when to ask. Covers: opt-in drive
construction, the action map, and _do_recall's deferred-relief semantics.
"""
import pytest
from unittest.mock import AsyncMock

from nmem_sym import config as sym_config
from nmem_sym.drives import DriveAccumulator, DRIVE_ACTIONS
from nmem_sym.bridge import SymbolBridge

from tests.test_bridge import make_mock_graph


def test_action_map_has_recall():
    assert DRIVE_ACTIONS.get("recall") == "recall"


def test_recall_drive_absent_by_default(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "recall_drive_enabled", False)
    acc = DriveAccumulator()
    assert "recall" not in acc.drives


def test_recall_drive_present_when_enabled(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "recall_drive_enabled", True)
    acc = DriveAccumulator()
    assert "recall" in acc.drives
    # conservative: high threshold so it never dominates intrinsic drives
    assert acc.drives["recall"].params.threshold >= 0.85


def _bridge_with_memory(request_surface_ret):
    bridge = SymbolBridge(make_mock_graph())
    mem = AsyncMock()
    mem.request_surface = AsyncMock(return_value=request_surface_ret)
    # hasattr(mem, "request_surface") is True on an AsyncMock, which is what we want
    bridge._memory = mem
    return bridge, mem


@pytest.mark.asyncio
async def test_do_recall_offers_and_returns(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "recall_agent_id", "default")
    bridge, mem = _bridge_with_memory(True)
    # should NOT raise when something was surfaced
    await bridge._do_recall({"description": "stripe refund reconciliation"})
    mem.request_surface.assert_awaited_once()
    args, kwargs = mem.request_surface.await_args
    assert args[0] == "stripe refund reconciliation"
    assert args[1] == "default"


@pytest.mark.asyncio
async def test_do_recall_defers_relief_when_nothing_surfaced():
    bridge, mem = _bridge_with_memory(False)
    with pytest.raises(RuntimeError, match="nothing surfaced"):
        await bridge._do_recall({"description": "unseen topic"})


@pytest.mark.asyncio
async def test_do_recall_raises_without_memory():
    bridge = SymbolBridge(make_mock_graph())
    bridge._memory = None
    with pytest.raises(RuntimeError, match="no memory attached"):
        await bridge._do_recall({"description": "x"})


@pytest.mark.asyncio
async def test_do_recall_raises_without_query():
    bridge, mem = _bridge_with_memory(True)
    with pytest.raises(RuntimeError, match="no query"):
        await bridge._do_recall({})
    mem.request_surface.assert_not_awaited()
