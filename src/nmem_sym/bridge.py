"""
SymbolBridge — Adapter between nmem (MemorySystem) and nmem-sym (SymbolGraph).

The ONLY coupling point between the two systems. Both work independently without it.
Lives entirely in nmem-sym's codebase. No nmem code changes required.

Safety properties:
- No import-time coupling: nmem imported only in TYPE_CHECKING
- Duck-typing: accepts any object with .on(), .consolidation, .cognitive
- Double error boundary: _safe() wraps everything, nmem also catches handler errors
- Fail-open: augment_search() returns empty string on any failure
- All behaviors individually toggleable via BridgeConfig

Usage:
    graph = SymbolGraph(db_dsn="...", domain="healthcare")
    await graph.connect()

    bridge = SymbolBridge(graph)
    bridge.connect(mem)  # registers hooks into nmem's lifecycle

    # Manual search augmentation
    context = await bridge.augment_search("treatment protocol")
"""
from __future__ import annotations

import logging
from nmem_sym.viz_events import viz_emit
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from nmem_sym.api import SymbolGraph

log = logging.getLogger(__name__)


@dataclass
class BridgeConfig:
    """All bridge behaviors individually toggleable."""
    extract_on_ltm_saved: bool = False
    cluster_on_full_cycle: bool = True
    dreamstate_on_nightly: bool = True
    emit_curiosity_for_hypotheses: bool = True
    curiosity_min_confidence: float = 0.3
    search_augmentation: bool = True
    search_max_symbols: int = 8
    search_min_activation: float = 0.10


@dataclass
class BridgeStats:
    """Observability counters for bridge operations."""
    extractions_triggered: int = 0
    extractions_completed: int = 0
    clusters_run: int = 0
    dreamstate_runs: int = 0
    curiosity_signals_emitted: int = 0
    search_augmentations: int = 0
    predictions_explored: int = 0
    predictions_grounded: int = 0
    errors: int = 0


class SymbolBridge:
    """Adapter between nmem (MemorySystem) and nmem-sym (SymbolGraph).

    Opt-in coupling point. Neither system depends on this bridge.
    All operations are crash-safe — bridge failures never propagate to nmem.
    """

    def __init__(
        self,
        graph: SymbolGraph,
        config: BridgeConfig | None = None,
    ):
        self._graph = graph
        self._config = config or BridgeConfig()
        self._memory: Any = None
        self._connected = False
        self._stats = BridgeStats()
        self._post_dreamstate_hooks: list[tuple[str, Any, str | None]] = []

    @property
    def stats(self) -> BridgeStats:
        return self._stats

    def connect(self, memory: Any) -> None:
        """Wire event handlers and consolidation hooks into nmem.

        This is the ONLY method that touches nmem's registration APIs.
        Called once at application startup.

        Args:
            memory: A MemorySystem instance (duck-typed, not type-checked).

        Raises:
            TypeError: If memory doesn't have the expected interface.
        """
        if not hasattr(memory, 'on'):
            raise TypeError("memory must have an .on() method (expected MemorySystem)")
        if not hasattr(memory, 'consolidation'):
            raise TypeError("memory must have a .consolidation property")

        self._memory = memory

        # Register event handlers
        if self._config.extract_on_ltm_saved:
            @memory.on("ltm.saved")
            async def _on_ltm_saved(data: dict) -> None:
                await self._safe("extract", self._handle_ltm_saved(data))

        # Register consolidation hooks
        if self._config.cluster_on_full_cycle:
            memory.consolidation.register_full_cycle_step(
                "symbol_clustering",
                self._handle_full_cycle,
            )

        if self._config.dreamstate_on_nightly:
            memory.consolidation.register_nightly_step(
                "symbol_dreamstate",
                self._handle_nightly,
            )

        self._connected = True
        log.info(
            "SymbolBridge connected (extract=%s, cluster=%s, dreamstate=%s, curiosity=%s)",
            self._config.extract_on_ltm_saved,
            self._config.cluster_on_full_cycle,
            self._config.dreamstate_on_nightly,
            self._config.emit_curiosity_for_hypotheses,
        )

    # ── Plugin hooks ─────────────────────────────────────────

    def register_post_dreamstate(
        self, name: str, fn, *, depends_on: str | None = None,
    ) -> None:
        """Register a coroutine to run after each dreamstate cycle.

        Used by optional plugins (e.g., PredictionPlugin) to hook into
        the nightly dreamstate cycle without modifying core code.
        Each hook is wrapped in _safe() — failures are isolated.

        Args:
            depends_on: Name of a hook that must run before this one.
                        Enables sequential chaining for coupled hooks
                        (e.g., grounding must complete before exploration).
        """
        self._post_dreamstate_hooks.append((name, fn, depends_on))
        dep_info = f" (depends_on={depends_on})" if depends_on else ""
        log.info("Bridge: registered post-dreamstate hook '%s'%s", name, dep_info)

    # ── Error isolation ─────────────────────────────────────

    async def _safe(self, name: str, coro) -> None:
        """Run a coroutine with crash isolation. Never raises."""
        try:
            await coro
        except Exception:
            self._stats.errors += 1
            log.warning("SymbolBridge.%s failed", name, exc_info=True)

    # ── Event handlers ──────────────────────────────────────

    async def _handle_ltm_saved(self, data: dict) -> None:
        """Extract triples for a newly saved LTM entry."""
        entry_id = data.get("id")
        if entry_id is None:
            return

        self._stats.extractions_triggered += 1
        await self._graph.extract(entry_ids=[entry_id])
        self._stats.extractions_completed += 1
        await viz_emit('extraction.triple', {
            'source_id': entry_id, 'target_id': 0, 'edge_id': 0,
            'source_label': f'LTM#{entry_id}', 'edge_type': 'extracted_from',
            'target_label': '',
        })
        log.debug("Bridge: extracted triples for LTM entry %d", entry_id)

    # ── Consolidation hooks ─────────────────────────────────

    async def _handle_full_cycle(self) -> None:
        """Run entity resolution clustering during consolidation."""
        await self._safe("cluster", self._do_cluster())

    async def _do_cluster(self) -> None:
        self._stats.clusters_run += 1
        # Pass last consolidation time for incremental clustering —
        # only compare new nodes vs existing, not all-pairs.
        since = None
        if self._memory is not None:
            since = getattr(self._memory.consolidation, '_last_full_cycle', None)
        await self._graph.cluster(since=since)
        log.debug("Bridge: clustering completed")

    async def _handle_nightly(self) -> None:
        """Run dreamstate and emit curiosity signals for hypotheses."""
        await self._safe("dreamstate", self._do_dreamstate())

    async def _do_dreamstate(self) -> None:
        self._stats.dreamstate_runs += 1
        stats = await self._graph.dreamstate_once()
        log.info(
            "Bridge dreamstate: %d hypotheses, %d holes bridged, %d hebbian, %.1fs",
            stats.hypotheses_stored, stats.holes_bridged,
            stats.hebbian_shortcuts_created, stats.duration_seconds,
        )

        if stats.hypotheses_stored > 0 and self._config.emit_curiosity_for_hypotheses:
            await self._emit_hypothesis_curiosity()

        # Run post-dreamstate plugin hooks (prediction, etc.)
        # Topological sort: hooks with depends_on run after their dependency
        executed: set[str] = set()
        remaining = list(self._post_dreamstate_hooks)
        max_passes = len(remaining) + 1  # guard against cycles
        for _ in range(max_passes):
            if not remaining:
                break
            still_waiting = []
            for name, hook, dep in remaining:
                if dep is None or dep in executed:
                    await self._safe(f"post_dreamstate_{name}", hook())
                    executed.add(name)
                else:
                    still_waiting.append((name, hook, dep))
            if len(still_waiting) == len(remaining):
                # No progress — run remaining hooks anyway (broken dep)
                for name, hook, dep in still_waiting:
                    log.warning("Bridge: hook '%s' has unmet dependency '%s', running anyway",
                                name, dep)
                    await self._safe(f"post_dreamstate_{name}", hook())
                break
            remaining = still_waiting

    async def _emit_hypothesis_curiosity(self) -> None:
        """Read recent hypotheses and emit curiosity signals back to nmem."""
        if not self._memory or not hasattr(self._memory, 'cognitive'):
            return

        pool = self._graph.pool
        rows = await pool.fetch(
            """
            SELECT id, description, novelty_score, plausibility, confidence
            FROM symbol_hypotheses
            WHERE status = 'speculative'
              AND created_at >= NOW() - INTERVAL '1 hour'
            ORDER BY confidence DESC
            LIMIT 5
            """,
        )

        for row in rows:
            if row["confidence"] < self._config.curiosity_min_confidence:
                continue
            try:
                await self._memory.cognitive.emit_curiosity(
                    source_agent="nmem-sym",
                    trigger_type="graph_hypothesis",
                    summary=row["description"],
                    novelty_score=row["novelty_score"],
                    uncertainty_score=1.0 - (row["plausibility"] or 0),
                    conflict_score=0.0,
                    business_impact=0.5,
                )
                self._stats.curiosity_signals_emitted += 1
                await viz_emit('bridge.curiosity', {
                    'hypothesis_id': row['id'],
                    'description': row['description'],
                    'novelty_score': float(row['novelty_score'] or 0),
                })
                log.debug("Bridge: emitted curiosity for hypothesis #%d", row["id"])
            except Exception:
                log.warning("Bridge: failed to emit curiosity for hypothesis #%d",
                            row["id"], exc_info=True)

    # ── Search augmentation (manual, not automatic) ─────────

    async def augment_search(self, query: str) -> str:
        """Activate the symbol graph and return context string.

        Callers append this to their prompt alongside nmem results.
        Returns empty string if augmentation is disabled or fails.

        When hypotheses exist whose path nodes overlap with the activated
        subgraph, the most plausible ones are appended. This surfaces
        speculative graph inferences (e.g. "X may relate to Y via ...")
        alongside the activated factual context.
        """
        if not self._config.search_augmentation:
            return ""

        try:
            result = await self._graph.activate(query)
            if not result.activated_nodes:
                return ""

            context = self._graph.format_context(
                result,
                min_activation=self._config.search_min_activation,
                max_symbols=self._config.search_max_symbols,
            )

            # ── C1: surface hypotheses overlapping activated nodes ──
            hypothesis_context = await self._surface_hypotheses(result.activated_nodes)
            if hypothesis_context:
                context = f"{context}\n\n{hypothesis_context}" if context else hypothesis_context

            self._stats.search_augmentations += 1
            return context
        except Exception:
            log.warning("Bridge: search augmentation failed", exc_info=True)
            return ""

    async def _surface_hypotheses(self, activated_nodes) -> str:
        """Return top hypotheses whose path_nodes overlap activated subgraph.

        Picks up to 5 hypotheses ranked by confidence × path-overlap ratio.
        Returns empty string if nothing relevant.
        """
        if not activated_nodes:
            return ""
        node_ids = [n.id for n in activated_nodes]
        if not node_ids:
            return ""

        pool = self._graph.pool
        try:
            rows = await pool.fetch(
                """
                WITH scored AS (
                    SELECT
                        id, description, plausibility, confidence, novelty_score,
                        status, path_nodes,
                        (
                            SELECT COUNT(*)::float / GREATEST(jsonb_array_length(path_nodes), 1)
                            FROM jsonb_array_elements_text(path_nodes) elem
                            WHERE elem::bigint = ANY($1::bigint[])
                        ) AS overlap_ratio
                    FROM symbol_hypotheses
                    WHERE status IN ('speculative', 'grounded')
                      AND jsonb_array_length(path_nodes) > 0
                )
                SELECT id, description, plausibility, confidence, status, overlap_ratio
                FROM scored
                WHERE overlap_ratio > 0
                ORDER BY confidence * overlap_ratio DESC, plausibility DESC
                LIMIT 5
                """,
                node_ids,
            )
        except Exception as e:
            log.debug("Hypothesis surfacing failed: %s", e)
            return ""

        if not rows:
            return ""

        lines = ["=== Graph Hypotheses (speculative) ==="]
        for r in rows:
            tag = "grounded" if r["status"] == "grounded" else "speculative"
            plaus = f"{r['plausibility']:.2f}" if r["plausibility"] else "—"
            lines.append(
                f"• [{tag}, plausibility={plaus}] {r['description']}"
            )
        return "\n".join(lines)
