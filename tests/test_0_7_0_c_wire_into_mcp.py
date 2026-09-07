"""
Acceptance tests for 0.7.0 Stage C — MCP integration module.

Stage C's contract from docs/0.7.0-implementation-plan.md:

  1. wire_into_mcp NEVER raises. Every failure returns a WiredState
     with enabled=False and a disabled_reason string — the MCP server
     lifespan continues without symbolic tools.

  2. Graceful degradation on:
       - NMEM_SYMBOLIC_ENABLED not set
       - nmem's DatabaseManager.url unavailable (older nmem)
       - SymbolGraph construction failure
       - SymbolGraph.connect() failure
       - SymbolBridge wiring failure
       - MCP tool registration failure (autonomous wiring still intact)

  3. DSN derivation:
       - NMEM_SYM_DB_DSN env var wins over derived
       - Otherwise strips +asyncpg from memory._db.url

  4. WiredState.close():
       - Cancels the drive tick task cleanly
       - Closes the graph pool
       - Never raises, even if graph.close() itself errors

  5. Drive tick loop:
       - Runs at NMEM_SYM_TICK_INTERVAL cadence (default 1.0s)
       - Per-tick exceptions logged but don't kill the loop
       - asyncio.CancelledError propagates for clean shutdown
"""
import asyncio
import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from nmem_sym import config
from nmem_sym.mcp_integration import (
    WiredState,
    _derive_asyncpg_dsn,
    _drive_tick_loop,
    _mask_dsn,
    wire_into_mcp,
)


# ──────────────────────────────────────────────────────────────
# Stage C.1 — DSN derivation
# ──────────────────────────────────────────────────────────────


class TestDsnDerivation:

    def test_env_override_wins(self, monkeypatch):
        monkeypatch.setenv("NMEM_SYM_DB_DSN", "postgresql://custom/host")
        memory = MagicMock()
        memory._db.url = "postgresql+asyncpg://ignore/this"
        assert _derive_asyncpg_dsn(memory) == "postgresql://custom/host"

    def test_derives_from_memory_url(self, monkeypatch):
        monkeypatch.delenv("NMEM_SYM_DB_DSN", raising=False)
        memory = MagicMock()
        memory._db.url = "postgresql+asyncpg://user:pass@host/db"
        assert _derive_asyncpg_dsn(memory) == "postgresql://user:pass@host/db"

    def test_missing_url_property_returns_none(self, monkeypatch):
        """Older nmem versions don't have DatabaseManager.url public.
        Return None so the caller can log a helpful message."""
        monkeypatch.delenv("NMEM_SYM_DB_DSN", raising=False)
        memory = MagicMock()
        # Simulate a memory whose _db has no url attribute
        del memory._db.url
        # spec=[] prevents autospec creating url
        memory._db = MagicMock(spec=[])
        assert _derive_asyncpg_dsn(memory) is None

    def test_non_asyncpg_url_passes_through(self, monkeypatch):
        """SQLite doesn't have +asyncpg; the strip should be a no-op."""
        monkeypatch.delenv("NMEM_SYM_DB_DSN", raising=False)
        memory = MagicMock()
        memory._db.url = "sqlite+aiosqlite:///:memory:"
        assert _derive_asyncpg_dsn(memory) == "sqlite+aiosqlite:///:memory:"

    def test_empty_url_returns_none(self, monkeypatch):
        monkeypatch.delenv("NMEM_SYM_DB_DSN", raising=False)
        memory = MagicMock()
        memory._db.url = ""
        assert _derive_asyncpg_dsn(memory) is None


# ──────────────────────────────────────────────────────────────
# Stage C.2 — DSN masking (log-safe)
# ──────────────────────────────────────────────────────────────


class TestDsnMasking:

    def test_masks_password(self):
        masked = _mask_dsn("postgresql://user:secret@host/db")
        assert "secret" not in masked
        assert "user:***" in masked
        assert "host/db" in masked

    def test_no_password_pass_through(self):
        masked = _mask_dsn("postgresql://host/db")
        # No @ sign → pass through
        assert masked == "postgresql://host/db"

    def test_malformed_pass_through(self):
        assert _mask_dsn("not a url") == "not a url"


# ──────────────────────────────────────────────────────────────
# Stage C.3 — wire_into_mcp graceful degradation
# ──────────────────────────────────────────────────────────────


class TestWireIntoMcpDegradation:

    @pytest.mark.asyncio
    async def test_disabled_when_flag_off(self, monkeypatch):
        """No NMEM_SYMBOLIC_ENABLED → returns disabled state without
        touching anything."""
        monkeypatch.delenv("NMEM_SYMBOLIC_ENABLED", raising=False)
        state = await wire_into_mcp(MagicMock(), MagicMock())
        assert state.enabled is False
        assert "NMEM_SYMBOLIC_ENABLED" in state.disabled_reason
        assert state.graph is None
        assert state.bridge is None
        assert state.drive_task is None

    @pytest.mark.asyncio
    async def test_disabled_when_dsn_unavailable(self, monkeypatch):
        """Older nmem without DatabaseManager.url → disabled with a
        clear reason."""
        monkeypatch.setenv("NMEM_SYMBOLIC_ENABLED", "1")
        monkeypatch.delenv("NMEM_SYM_DB_DSN", raising=False)
        memory = MagicMock()
        memory._db = MagicMock(spec=[])
        state = await wire_into_mcp(MagicMock(), memory)
        assert state.enabled is False
        assert "DSN" in state.disabled_reason or "DB_DSN" in state.disabled_reason

    @pytest.mark.asyncio
    async def test_graph_construction_failure_returns_disabled(self, monkeypatch):
        monkeypatch.setenv("NMEM_SYMBOLIC_ENABLED", "1")
        memory = MagicMock()
        memory._db.url = "postgresql+asyncpg://x"

        with patch("nmem_sym.SymbolGraph", side_effect=RuntimeError("construct fail")):
            state = await wire_into_mcp(MagicMock(), memory)
        assert state.enabled is False
        assert "SymbolGraph construction" in state.disabled_reason

    @pytest.mark.asyncio
    async def test_graph_connect_failure_closes_graph(self, monkeypatch):
        """SymbolGraph.connect() fail → graph.close() attempted, state
        returned disabled."""
        monkeypatch.setenv("NMEM_SYMBOLIC_ENABLED", "1")
        memory = MagicMock()
        memory._db.url = "postgresql+asyncpg://x"

        fake_graph = MagicMock()
        fake_graph.connect = AsyncMock(side_effect=RuntimeError("connect fail"))
        fake_graph.close = AsyncMock()

        with patch("nmem_sym.SymbolGraph", return_value=fake_graph):
            state = await wire_into_mcp(MagicMock(), memory)

        assert state.enabled is False
        assert "connect" in state.disabled_reason.lower()
        # Graph.close was called on the partially-constructed graph
        fake_graph.close.assert_awaited()

    @pytest.mark.asyncio
    async def test_bridge_failure_closes_graph(self, monkeypatch):
        """SymbolBridge wiring fail → graph.close() attempted, disabled
        state."""
        monkeypatch.setenv("NMEM_SYMBOLIC_ENABLED", "1")
        memory = MagicMock()
        memory._db.url = "postgresql+asyncpg://x"

        fake_graph = MagicMock()
        fake_graph.connect = AsyncMock()
        fake_graph.close = AsyncMock()

        with patch("nmem_sym.SymbolGraph", return_value=fake_graph), \
             patch("nmem_sym.bridge.SymbolBridge",
                   side_effect=RuntimeError("bridge fail")):
            state = await wire_into_mcp(MagicMock(), memory)

        assert state.enabled is False
        assert "SymbolBridge" in state.disabled_reason
        fake_graph.close.assert_awaited()

    @pytest.mark.asyncio
    async def test_invalid_tick_interval_env_defaults_to_1s(self, monkeypatch):
        """Codex P2 regression (0.7.0 Stage C). NMEM_SYM_TICK_INTERVAL
        set to a non-float value must NOT escape the wire_into_mcp
        no-raise contract. Log a warning and fall back to 1.0s so
        drives still tick."""
        monkeypatch.setenv("NMEM_SYMBOLIC_ENABLED", "1")
        monkeypatch.setenv("NMEM_SYM_TICK_INTERVAL", "definitely-not-a-float")
        monkeypatch.setattr(config.settings, "drives_enabled", True)
        memory = MagicMock()
        memory._db.url = "postgresql+asyncpg://x"

        fake_graph = MagicMock()
        fake_graph.connect = AsyncMock()
        fake_graph.close = AsyncMock()
        fake_bridge = MagicMock()
        fake_bridge.connect = MagicMock()
        fake_bridge.initialize_plugins = AsyncMock()
        fake_bridge.tick_drives = AsyncMock()

        with patch("nmem_sym.SymbolGraph", return_value=fake_graph), \
             patch("nmem_sym.bridge.SymbolBridge", return_value=fake_bridge):
            # Must not raise despite the malformed env var
            state = await wire_into_mcp(MagicMock(), memory)

        # Wiring succeeded — drive task was created with the
        # 1.0-second fallback
        assert state.enabled is True
        assert state.drive_task is not None
        # Clean up
        await state.close()

    @pytest.mark.asyncio
    async def test_tool_registration_failure_still_returns_enabled(self, monkeypatch):
        """Tool registration failure shouldn't kill autonomous wiring.
        The MCP server just doesn't expose the symbolic tools; the
        drive ticker + hooks continue."""
        monkeypatch.setenv("NMEM_SYMBOLIC_ENABLED", "1")
        monkeypatch.setattr(config.settings, "drives_enabled", False)  # skip ticker
        memory = MagicMock()
        memory._db.url = "postgresql+asyncpg://x"

        fake_graph = MagicMock()
        fake_graph.connect = AsyncMock()
        fake_graph.close = AsyncMock()
        fake_bridge = MagicMock()
        fake_bridge.connect = MagicMock()
        fake_bridge.initialize_plugins = AsyncMock()

        # Mock the SymbolBridge constructor
        with patch("nmem_sym.SymbolGraph", return_value=fake_graph), \
             patch("nmem_sym.bridge.SymbolBridge", return_value=fake_bridge):
            # Simulate mcp_tools raising
            def bad_register(mcp, state):
                raise RuntimeError("registration exploded")
            fake_tools_mod = MagicMock()
            fake_tools_mod.register = bad_register
            with patch.dict(
                "sys.modules", {"nmem_sym.mcp_tools": fake_tools_mod},
            ):
                state = await wire_into_mcp(MagicMock(), memory)

        # Wiring succeeded even though tool registration failed
        assert state.enabled is True
        assert state.tools_registered == []


# ──────────────────────────────────────────────────────────────
# Stage C.4 — WiredState.close()
# ──────────────────────────────────────────────────────────────


class TestWiredStateClose:

    @pytest.mark.asyncio
    async def test_close_disabled_state_no_op(self):
        state = WiredState(enabled=False)
        # No graph, no drive_task → close is a no-op
        await state.close()

    @pytest.mark.asyncio
    async def test_close_cancels_drive_task(self):
        """The drive tick loop must be cancelled on close so the MCP
        process doesn't leak a background task."""
        graph = MagicMock()
        graph.close = AsyncMock()

        # Real asyncio task that would loop forever
        stop_event = asyncio.Event()

        async def looping_task():
            try:
                await stop_event.wait()
            except asyncio.CancelledError:
                raise

        task = asyncio.create_task(looping_task())
        state = WiredState(enabled=True, graph=graph, drive_task=task)

        await state.close()
        assert task.cancelled() or task.done()
        graph.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_close_swallows_graph_error(self):
        """Cleanup must not itself become a new failure mode. If
        graph.close() raises, close() logs and continues."""
        graph = MagicMock()
        graph.close = AsyncMock(side_effect=RuntimeError("graph explode"))
        state = WiredState(enabled=True, graph=graph)
        # Must not raise
        await state.close()


# ──────────────────────────────────────────────────────────────
# Stage C.5 — Drive tick loop error handling
# ──────────────────────────────────────────────────────────────


class TestDriveTickLoop:

    @pytest.mark.asyncio
    async def test_single_tick_failure_does_not_stop_loop(self):
        """One tick raising doesn't kill the whole drive system for
        the remainder of the MCP process's life."""
        bridge = MagicMock()
        call_count = {"n": 0}

        async def flaky_tick(dt):
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise RuntimeError("first tick failed")
            if call_count["n"] >= 3:
                # Stop the test after we've verified recovery
                raise asyncio.CancelledError()
            # Successful tick

        bridge.tick_drives = flaky_tick

        with pytest.raises(asyncio.CancelledError):
            await _drive_tick_loop(bridge, interval=0.01)

        # The loop kept going after the first tick's failure
        assert call_count["n"] >= 3

    @pytest.mark.asyncio
    async def test_cancellation_propagates(self):
        """asyncio.CancelledError from tick_drives must propagate so
        the caller (WiredState.close) can clean up."""
        bridge = MagicMock()
        bridge.tick_drives = AsyncMock(side_effect=asyncio.CancelledError())
        with pytest.raises(asyncio.CancelledError):
            await _drive_tick_loop(bridge, interval=0.01)
