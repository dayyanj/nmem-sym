"""
A3 — surface intents / drive-state to the host.

The drive system already emits viz telemetry and its arbiter fires intents, but
those intents were dropped by the MCP tick loop and the drive pressures were not
exposed on any agent-facing surface. A3 adds:
  - bridge.dominant_drive() / peek_ready() — read-only introspection
  - bridge.on_drive_intent(handler) — a clean public channel for a host executor to
    RECEIVE fired intents (the Slice-C seam)
  - the memory_drive_state MCP tool — read-only landscape for agents
All degrade gracefully when the drive system is disabled.
"""
import json

import pytest
from unittest.mock import MagicMock

from nmem_sym import config as sym_config
from nmem_sym import mcp_tools
from nmem_sym.drives import DriveAccumulator
from nmem_sym.bridge import SymbolBridge

from tests.test_bridge import make_mock_graph


# ── Bridge public wrappers ───────────────────────────────────────

def test_bridge_drive_methods_none_without_drives():
    b = SymbolBridge(make_mock_graph())
    assert b._drives is None
    assert b.dominant_drive() is None
    assert b.peek_ready() is None
    assert b.drive_state() == {}
    b.on_drive_intent(lambda _i: None)     # no-op, must not raise


def test_bridge_dominant_and_peek_delegate():
    b = SymbolBridge(make_mock_graph())
    b._drives = DriveAccumulator()
    b._drives.drives["coherence"].pressure = 2.0
    name, total = b.dominant_drive()
    assert name == "coherence"
    # Phase-1 Coherence: coherence now carries an arbitration setpoint (drives-feed-discharge-map
    # §5 / config.coherence_setpoint), so dominant_drive — which reports the ARBITRATION total via
    # `_total_pressure` (as it already did for novelty) — caps coherence's 2.0 at the setpoint.
    assert total == pytest.approx(sym_config.settings.coherence_setpoint)
    ready = b.peek_ready()
    assert ready is not None and ready[0] == "coherence"


@pytest.mark.asyncio
async def test_bridge_on_drive_intent_receives_fired_intent():
    """A host handler registered via on_drive_intent receives the arbiter's fired
    intent — the intent is no longer dropped."""
    b = SymbolBridge(make_mock_graph())
    b._drives = DriveAccumulator()
    b._drives.drives["coherence"].pressure = 2.0
    received = []

    async def host(intent):
        received.append(intent)

    b.on_drive_intent(host)
    await b._drives.tick(dt=0.0)
    assert len(received) == 1
    assert received[0].drive_name == "coherence"


# ── memory_drive_state MCP tool ──────────────────────────────────

@pytest.mark.asyncio
async def test_drive_state_tool_not_wired():
    state = MagicMock(enabled=False, bridge=None, graph=None)
    out = json.loads(await mcp_tools._memory_drive_state(state))
    assert out["reason"] == "nmem-sym not wired"
    assert out["drives"] == {}


@pytest.mark.asyncio
async def test_drive_state_tool_drives_disabled():
    state = MagicMock(enabled=True)
    state.bridge = MagicMock()
    state.bridge.drive_state.return_value = {}      # drives off → empty
    out = json.loads(await mcp_tools._memory_drive_state(state))
    assert out["reason"] == "drives disabled"


@pytest.mark.asyncio
async def test_drive_state_tool_returns_landscape():
    state = MagicMock(enabled=True)
    state.bridge = MagicMock()
    state.bridge.drive_state.return_value = {"coherence": {"pressure": 1.2}}
    state.bridge.dominant_drive.return_value = ("coherence", 1.2)
    state.bridge.peek_ready.return_value = ("novelty", 0.9)
    out = json.loads(await mcp_tools._memory_drive_state(state))
    assert out["drives"] == {"coherence": {"pressure": 1.2}}
    assert out["dominant"] == {"drive": "coherence", "pressure": 1.2}
    assert out["ready"] == {"drive": "novelty", "pressure": 0.9}


@pytest.mark.asyncio
async def test_drive_state_tool_handles_no_ready():
    state = MagicMock(enabled=True)
    state.bridge = MagicMock()
    state.bridge.drive_state.return_value = {"coherence": {"pressure": 0.1}}
    state.bridge.dominant_drive.return_value = ("coherence", 0.1)
    state.bridge.peek_ready.return_value = None      # nothing over threshold
    out = json.loads(await mcp_tools._memory_drive_state(state))
    assert out["ready"] is None
