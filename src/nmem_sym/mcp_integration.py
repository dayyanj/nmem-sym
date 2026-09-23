"""
0.7.0 Stage C — MCP integration for nmem-sym.

Wires a SymbolGraph + SymbolBridge into an nmem MCP server's lifespan
so LLMs and agents can interface with the symbolic cognition layer
via MCP tool calls without any programmatic setup.

Usage from nmem's MCP server lifespan (Stage E):

    @asynccontextmanager
    async def lifespan(server):
        mem = MemorySystem(...)
        await mem.initialize()
        ...
        sym_state = None
        if os.environ.get("NMEM_SYMBOLIC_ENABLED", "0") == "1":
            try:
                from nmem_sym.mcp_integration import wire_into_mcp
                sym_state = await wire_into_mcp(server, mem)
            except ImportError:
                logger.info("nmem-sym not installed")
            except Exception:
                logger.exception("nmem-sym wiring failed")
        try:
            yield {"mem": mem, "sym": sym_state}
        finally:
            if sym_state is not None:
                await sym_state.close()
            await mem.close()

Design principles:

  1. Never raises. Any failure returns a disabled WiredState — the
     MCP server continues without symbolic tools. Silent failure is
     a feature here, not a bug: nmem must not become uninstallable
     because of a nmem-sym problem.

  2. Two-pool DB architecture. nmem-sym runs its own asyncpg pool
     alongside nmem's SQLAlchemy engine. DSN derived from
     memory._db.url (which the nmem v0.7.0 Stage A commit exposes
     publicly) by stripping the +asyncpg driver segment. Explicit
     NMEM_SYM_DB_DSN overrides the derived value for deployments
     splitting symbol tables to a different DB.

  3. Env-driven config. No arguments to wire_into_mcp are required
     except the memory instance; every knob is env-var overridable
     per the 0.7.0 plan.

  4. Graceful degradation on missing dependencies. If drives aren't
     enabled, the ticker task isn't started. If vLLM backends aren't
     configured, the LLM-driven shapes stay dormant but the storage
     path still works.
"""
from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass, field
from typing import Any

from nmem_sym import config

log = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────
# WiredState — return type + cleanup handle
# ──────────────────────────────────────────────────────────────


@dataclass
class WiredState:
    """State returned by wire_into_mcp. The MCP lifespan's finally:
    block calls .close() on this to shut down cleanly.

    When wiring fails or is disabled, `enabled=False` and the graph /
    bridge / drive_task fields are None. Consumers checking
    `state.enabled` before touching graph/bridge get a clean split.
    """

    enabled: bool
    graph: Any = None   # SymbolGraph — Any to avoid the circular import
    bridge: Any = None  # SymbolBridge
    drive_task: asyncio.Task | None = None
    tools_registered: list[str] = field(default_factory=list)
    disabled_reason: str = ""

    async def close(self) -> None:
        """Cancel the drive tick loop, close the graph pool. Never
        raises — cleanup must not itself become a new failure mode
        for the MCP lifespan."""
        if self.drive_task is not None:
            self.drive_task.cancel()
            try:
                await self.drive_task
            except (asyncio.CancelledError, Exception):
                pass
        if self.graph is not None:
            try:
                await self.graph.close()
            except Exception:
                log.debug("SymbolGraph.close raised on teardown", exc_info=True)


# ──────────────────────────────────────────────────────────────
# DSN derivation from nmem's SQLAlchemy URL
# ──────────────────────────────────────────────────────────────


def _derive_asyncpg_dsn(memory: Any) -> str | None:
    """Derive a raw asyncpg DSN from nmem's SQLAlchemy database URL.

    Uses nmem v0.7.0 Stage A's public DatabaseManager.url property.
    Strips the `+asyncpg` driver segment so the URL is parseable by
    the raw asyncpg pool.

    Returns None when the URL can't be derived (older nmem without
    the public property, or an unexpected shape). Callers should treat
    None as "provide NMEM_SYM_DB_DSN explicitly".
    """
    override = os.environ.get("NMEM_SYM_DB_DSN")
    if override:
        return override

    try:
        # nmem v0.7.0+: public DatabaseManager.url property
        nmem_url: str = memory._db.url
    except AttributeError:
        log.warning(
            "nmem-sym MCP integration: memory._db.url unavailable — "
            "your nmem version predates the DatabaseManager.url public "
            "property. Set NMEM_SYM_DB_DSN explicitly."
        )
        return None

    if not isinstance(nmem_url, str) or not nmem_url:
        return None

    # SQLAlchemy uses postgresql+asyncpg://... — asyncpg wants plain
    # postgresql://... Same +asyncpg strip that the plan documents.
    dsn = nmem_url.replace("+asyncpg", "")
    return dsn


# ──────────────────────────────────────────────────────────────
# Wiring — the public entrypoint
# ──────────────────────────────────────────────────────────────


async def wire_into_mcp(
    mcp_server: Any,
    memory: Any,
    *,
    domain: str | None = None,
    tick_interval: float | None = None,
) -> WiredState:
    """Wire nmem-sym's SymbolGraph + SymbolBridge into an MCP server.

    Args:
        mcp_server: An `mcp.server.fastmcp.FastMCP` instance. Passed
            to `nmem_sym.mcp_tools.register()` for tool registration.
        memory: The nmem `MemorySystem` instance from the MCP lifespan.
        domain: Optional per-deployment domain hint. Falls back to
            `NMEM_SYM_DOMAIN` env var.
        tick_interval: Drive tick loop period in seconds. Falls back
            to `NMEM_SYM_TICK_INTERVAL` env var (default 1.0). Only
            used when drives are enabled.

    Returns:
        A WiredState describing what got wired up. On any failure,
        returns `WiredState(enabled=False, disabled_reason="...")` so
        the caller can log the reason and continue. NEVER raises.
    """
    # Env-gated master switch. The MCP lifespan already checks this
    # before calling into us, but this defensive re-check makes the
    # function safe to invoke directly from tests.
    if os.environ.get("NMEM_SYMBOLIC_ENABLED", "0") != "1":
        return WiredState(enabled=False, disabled_reason="NMEM_SYMBOLIC_ENABLED not set")

    # Step 1: derive DSN
    dsn = _derive_asyncpg_dsn(memory)
    if not dsn:
        return WiredState(
            enabled=False,
            disabled_reason=(
                "Could not derive nmem-sym DSN. Set NMEM_SYM_DB_DSN "
                "explicitly, or upgrade nmem to a version exposing "
                "DatabaseManager.url."
            ),
        )

    # Step 2: construct SymbolGraph
    try:
        from nmem_sym import SymbolGraph
        resolved_domain = domain or os.environ.get("NMEM_SYM_DOMAIN")
        vllm_backends_env = os.environ.get("NMEM_SYM_VLLM_BACKEND")
        vllm_backends = (
            [b.strip() for b in vllm_backends_env.split(",") if b.strip()]
            if vllm_backends_env else None
        )
        vllm_model = os.environ.get("NMEM_SYM_VLLM_MODEL")
        graph = SymbolGraph(
            db_dsn=dsn,
            domain=resolved_domain,
            vllm_backends=vllm_backends,
            vllm_model=vllm_model,
        )
    except Exception as e:
        log.exception("SymbolGraph construction failed")
        return WiredState(
            enabled=False,
            disabled_reason=f"SymbolGraph construction failed: {e}",
        )

    # Step 3: connect (runs migrations 001-010, loads canonical types)
    try:
        await graph.connect()
    except Exception as e:
        log.exception("SymbolGraph.connect() failed")
        # Close the (partially-constructed) graph if we can
        try:
            await graph.close()
        except Exception:
            pass
        return WiredState(
            enabled=False,
            disabled_reason=f"SymbolGraph.connect failed: {e}",
        )

    # Step 4: construct + connect the bridge
    try:
        from nmem_sym.bridge import SymbolBridge, BridgeConfig
        bridge = SymbolBridge(graph, config=BridgeConfig(
            extract_on_ltm_saved=True,       # extraction on ltm.saved
            cluster_on_full_cycle=True,      # relies on Stage A start_consolidation
            dreamstate_on_nightly=True,      # relies on Stage A start_consolidation
            emit_curiosity_for_hypotheses=True,
            search_augmentation=True,        # used by memory_augment tool
        ))
        bridge.connect(memory)
        await bridge.initialize_plugins()
    except Exception as e:
        log.exception("SymbolBridge wiring failed")
        try:
            await graph.close()
        except Exception:
            pass
        return WiredState(
            enabled=False,
            disabled_reason=f"SymbolBridge wiring failed: {e}",
        )

    # Step 4b: prediction grounding (T100). initialize_plugins() auto-wires the plugins in
    # SymbolBridge._PLUGIN_REGISTRY — INCLUDING GoalPlugin, whose dreamstate hook already drives
    # goal-lifecycle here — but NOT PredictionPlugin (it needs a PredictionConfig, so it isn't in
    # the bare `plugin_cls(graph)` registry). AgentRuntime wires it explicitly via _wire_prediction,
    # so a bare MCP deploy silently lost prediction grounding while the AgentRuntime host had it.
    # Wire it here too: the MCP server starts the consolidation loop (server.py, NMEM_START_
    # CONSOLIDATION default-on), so this registered dreamstate hook fires on the same nightly cycle.
    # Fail-open — a grounding-wiring failure must not take down the MCP wiring (mirrors the contract).
    prediction_on = False
    if config.settings.prediction_enabled:
        try:
            from nmem_sym import PredictionConfig, PredictionPlugin
            pred = PredictionPlugin(graph=graph, config=PredictionConfig(
                llm_reasoning_enabled=config.settings.prediction_llm_reasoning_enabled,
                grounding_llm_enabled=config.settings.prediction_grounding_llm_enabled,
                llm_reasoning_timeout_ms=config.settings.prediction_llm_reasoning_timeout_ms,
                min_confidence_to_store=config.settings.prediction_min_confidence_to_store,
            ))
            await pred.setup()                 # idempotent CREATE TABLE IF NOT EXISTS (symbol_predictions)
            pred.register_dreamstate(bridge)
            prediction_on = True
            log.info("nmem-sym MCP: PredictionPlugin wired into dreamstate")
        except Exception:
            log.warning(
                "nmem-sym MCP: PredictionPlugin init failed (non-fatal); "
                "predictions will not be grounded on this deploy",
                exc_info=True,
            )

    # Step 5: drive tick loop (only when drives are enabled)
    drive_task: asyncio.Task | None = None
    if config.settings.drives_enabled:
        # Codex P2 (0.7.0 Stage C): defensively parse the interval so
        # a bad env value can't escape the wire_into_mcp no-raise
        # contract. On parse failure we log and fall back to 1.0s;
        # drives still tick, they just don't respect the malformed
        # setting.
        try:
            interval = (
                tick_interval if tick_interval is not None
                else float(os.environ.get("NMEM_SYM_TICK_INTERVAL", "1.0"))
            )
            if interval <= 0:
                raise ValueError(f"tick_interval must be > 0, got {interval}")
        except (ValueError, TypeError) as e:
            log.warning(
                "Invalid NMEM_SYM_TICK_INTERVAL (%s) — falling back to 1.0s",
                e,
            )
            interval = 1.0
        drive_task = asyncio.create_task(
            _drive_tick_loop(bridge, interval),
            name="nmem-sym-drives",
        )

    # Step 6: register MCP tools
    tools_registered: list[str] = []
    state = WiredState(
        enabled=True,
        graph=graph,
        bridge=bridge,
        drive_task=drive_task,
        tools_registered=tools_registered,
    )
    try:
        from nmem_sym.mcp_tools import register as register_mcp_tools
        tools_registered.extend(register_mcp_tools(mcp_server, state))
    except ImportError:
        log.info(
            "nmem_sym.mcp_tools not available — skipping tool registration. "
            "(Autonomous ticking + hooks still work.)"
        )
    except Exception:
        # Tool registration failure doesn't take down the autonomous
        # subsystems — the MCP server just doesn't expose the tools.
        log.exception("MCP tool registration failed; autonomous wiring intact")

    log.info(
        "nmem-sym MCP wiring complete: %d tools registered, drives=%s, prediction=%s, dsn=%s",
        len(tools_registered),
        "yes" if drive_task else "no",
        "yes" if prediction_on else "no",
        _mask_dsn(dsn),
    )
    # T100: name what an MCP-only deploy does NOT get, so the reduced loop set is never silent.
    # Dreamstate-driven cognition (clustering, curiosity, goal-lifecycle, prediction grounding) runs
    # via the MCP server's consolidation loop. The loops below need an AgentRuntime host to supply a
    # dependency the MCP server has no equivalent for, so they legitimately stay off here:
    #   pursuit           — needs host hands (build_executor) + a proposal builder
    #   comms             — needs a host ChannelSink to deliver on
    #   continuity/metacog provider — populate/feed mem.wake() + a host lever nothing here consumes
    log.info(
        "nmem-sym MCP wiring: pursuit / comms / continuity+metacog providers are NOT wired "
        "(they require an AgentRuntime host); dreamstate cognition + prediction grounding are active"
    )
    return state


async def _drive_tick_loop(bridge: Any, interval: float) -> None:
    """1-second (default) drive tick loop.

    Cancellation-vs-error distinction:
      - asyncio.CancelledError propagates immediately (lifespan
        shutdown asked us to stop)
      - Everything else is logged at debug level and the loop
        continues. A one-off tick failure shouldn't kill the whole
        drive system for the remainder of the MCP process's life.
    """
    acc = getattr(bridge, "_drives", None)
    # Event-wake works WITH obligations now: _run_meta_arbiter is event-aware (settles
    # pressure lazily + tick(0.0)), and min_maintenance_interval caps the sleep at the
    # obligation-check cadence so the ledger still ticks for deadlines/breaches.
    event_mode = config.settings.drives_wake_mode == "event" and acc is not None
    # In event mode, still wake often enough to service the time-based maintenance that
    # tick_drives also runs (temporal awareness, curiosity mirroring, concern persistence)
    # — else a quiet period could delay those by minutes. The bridge reports the shortest
    # such cadence; sleeping longer than it would starve that maintenance.
    event_cap = (bridge.min_maintenance_interval()
                 if hasattr(bridge, "min_maintenance_interval") else 300.0)
    while True:
        try:
            await bridge.tick_drives(dt=interval)   # event mode: lazy settle + arbiter
        except asyncio.CancelledError:
            raise
        except Exception:
            log.debug("bridge.tick_drives raised", exc_info=True)
        try:
            if event_mode:
                # Sleep until the next projected threshold-crossing or a pressure event —
                # need-driven, not a fixed cadence; capped so bundled maintenance is serviced.
                await acc.wait_next(max_sleep=event_cap)
            else:
                await asyncio.sleep(interval)
        except asyncio.CancelledError:
            raise


def _mask_dsn(dsn: str) -> str:
    """Mask password in a DSN for log output. Best-effort — malformed
    URLs pass through unchanged."""
    if "@" not in dsn or "://" not in dsn:
        return dsn
    scheme, rest = dsn.split("://", 1)
    if "@" in rest:
        cred, host = rest.split("@", 1)
        if ":" in cred:
            user, _pw = cred.split(":", 1)
            return f"{scheme}://{user}:***@{host}"
    return dsn
