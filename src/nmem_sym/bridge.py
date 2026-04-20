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
from nmem_sym import config
from nmem_sym.viz_events import viz_emit
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from nmem_sym.api import SymbolGraph
    from nmem_sym.drives import DriveAccumulator, Intent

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
        self._drives: DriveAccumulator | None = None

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

        # Initialize drive system if enabled
        if config.DRIVES_ENABLED:
            from nmem_sym.drives import DriveAccumulator
            self._drives = DriveAccumulator()
            self._drives.on_intent(self._handle_drive_intent)
            log.info("Drive system enabled — scheduled triggers will be supplemented by drive pressure")

        log.info(
            "SymbolBridge connected (extract=%s, cluster=%s, dreamstate=%s, curiosity=%s, drives=%s)",
            self._config.extract_on_ltm_saved,
            self._config.cluster_on_full_cycle,
            self._config.dreamstate_on_nightly,
            self._config.emit_curiosity_for_hypotheses,
            config.DRIVES_ENABLED,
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

    # ── Drive system ──────────────────────────────────────────

    def feed_event(self, event: dict):
        """Feed an event to the drive accumulator (if enabled).

        Call this for every event flowing through the system.
        The accumulator adjusts internal pressure based on the event type.
        """
        if self._drives:
            self._drives.on_event(event)

    async def tick_drives(self, dt: float) -> list:
        """Advance drives by dt seconds. Returns any intents that fired.

        Call this periodically from your main loop or consolidation cycle.
        """
        if self._drives:
            return await self._drives.tick(dt)
        return []

    def inject_pressure(self, drive_name: str, amount: float, reason: str = ""):
        """Inject external pressure into a drive (e.g., from a human operator).

        This is how you direct the system's attention without commanding it.
        The system weighs the injected pressure against its internal state
        and acts when the combined pressure is highest.

        Examples:
            bridge.inject_pressure('competence', 0.8, "investigate medication interactions")
            bridge.inject_pressure('coherence', 0.5, "too many contradictions in patient data")
            bridge.inject_pressure('novelty', 1.0, "explore new treatment protocols")
        """
        if self._drives:
            self._drives.inject_pressure(drive_name, amount, reason)
        else:
            log.warning("Drives not enabled — set NMEM_SYM_DRIVES_ENABLED=1")

    def drive_state(self) -> dict:
        """Return current drive pressures for inspection."""
        if self._drives:
            return self._drives.state()
        return {}

    async def _handle_drive_intent(self, intent) -> None:
        """Execute an intent emitted by the drive system.

        This is where drive pressure becomes action. Each intent type
        maps to an existing system capability.
        """
        action = intent.action
        log.info("Executing drive intent: %s (from drive '%s', pressure=%.3f)",
                action, intent.drive_name, intent.pressure)

        if action == 'dreamstate':
            await self._safe("drive_dreamstate", self._do_dreamstate())

        elif action == 'explore':
            # Run activation with exploration params on underexplored regions
            await self._safe("drive_explore", self._do_exploration())

        elif action == 'verify':
            # Ground speculative hypotheses via rechallenge
            await self._safe("drive_verify", self._do_verification())

        elif action == 'extract':
            # Extract triples from unprocessed LTM entries
            await self._safe("drive_extract", self._do_extraction())

        elif action == 'ground_sensory':
            # Trigger sensory cluster grounding
            await self._safe("drive_ground", self._do_sensory_grounding())

        else:
            log.warning("Unknown drive action: %s", action)

    async def _do_exploration(self) -> None:
        """Drive-triggered exploration of underactivated graph regions."""
        pool = self._graph.pool
        # Find least-activated nodes with edges (not orphans)
        rows = await pool.fetch("""
            SELECT id, label FROM symbol_nodes
            WHERE NOT archived AND activation_count <= 2
            ORDER BY activation_count ASC, RANDOM()
            LIMIT 3
        """)
        for row in rows:
            log.debug("Drive explore: activating underexplored '%s'", row['label'])
            await self._graph.activate(row['label'])
        log.info("Drive exploration: activated %d underexplored nodes", len(rows))

    async def _do_verification(self) -> None:
        """Drive-triggered verification of speculative hypotheses."""
        pool = self._graph.pool
        count = await pool.fetchval("""
            SELECT count(*) FROM symbol_hypotheses
            WHERE status = 'speculative'
              AND confidence < 0.5
        """)
        if count > 0:
            log.info("Drive verify: %d low-confidence hypotheses need attention", count)
            # Run dreamstate which includes hypothesis evaluation
            await self._do_dreamstate()

    async def _do_extraction(self) -> None:
        """Drive-triggered extraction from unprocessed LTM entries."""
        await self._graph.extract(limit=20)
        log.info("Drive extract: processed up to 20 LTM entries")

    async def _do_sensory_grounding(self) -> None:
        """Drive-triggered sensory cluster grounding."""
        # This is a no-op if sensory DB isn't configured
        log.info("Drive ground_sensory: would trigger sensory grounding (external system)")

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
        self.feed_event({'type': 'ltm.saved', 'data': data})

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

            # ── C2: surface structural patterns (schemas) ──
            if config.SCHEMAS_ENABLED:
                schema_context = await self._surface_schemas(result.activated_nodes)
                if schema_context:
                    context = f"{context}\n\n{schema_context}" if context else schema_context

            # ── C3: surface analogies ──
            if config.ANALOGY_ENABLED:
                analogy_context = await self._surface_analogies(result.activated_nodes)
                if analogy_context:
                    context = f"{context}\n\n{analogy_context}" if context else analogy_context

            self._stats.search_augmentations += 1
            return context
        except Exception:
            log.warning("Bridge: search augmentation failed", exc_info=True)
            return ""

    async def _surface_schemas(self, activated_nodes) -> str:
        """Return schemas whose edge patterns appear in the activated subgraph."""
        if not activated_nodes:
            return ""

        try:
            from nmem_sym.schema_induction import get_active_schemas
            pool = self._graph.pool
            schemas = await get_active_schemas(pool)

            if not schemas:
                return ""

            # Check which schemas have instances overlapping the activated nodes
            activated_ids = {n.id for n in activated_nodes}
            relevant = []

            for schema in schemas:
                for inst in schema.get('instance_ids', [])[:20]:
                    inst_nodes = set(inst.get('path_nodes', []))
                    if inst_nodes & activated_ids:
                        relevant.append(schema)
                        break

            if not relevant:
                return ""

            lines = ["=== Structural Patterns ==="]
            for s in relevant[:5]:
                pattern_str = "→".join(s['edge_pattern'])
                lines.append(
                    f"• [Schema: {pattern_str} ({s['instance_count']} instances, "
                    f"confidence={s['confidence']:.2f})]"
                )
            return "\n".join(lines)

        except Exception as e:
            log.debug("Schema surfacing failed: %s", e)
            return ""

    async def _surface_analogies(self, activated_nodes) -> str:
        """Return analogies where source or target overlaps activated subgraph."""
        if not activated_nodes:
            return ""

        try:
            from nmem_sym.analogy import get_analogies_for_nodes
            pool = self._graph.pool
            node_ids = [n.id for n in activated_nodes]
            analogies = await get_analogies_for_nodes(pool, node_ids)

            if not analogies:
                return ""

            # Resolve labels for readable output
            all_node_ids = set()
            for a in analogies:
                all_node_ids.update(a['source_nodes'])
                all_node_ids.update(a['target_nodes'])

            rows = await pool.fetch(
                "SELECT id, label FROM symbol_nodes WHERE id = ANY($1::bigint[])",
                list(all_node_ids),
            )
            labels = {r['id']: r['label'] for r in rows}

            lines = ["=== Analogies ==="]
            for a in analogies[:5]:
                src = "→".join(labels.get(nid, '?') for nid in a['source_nodes'][:3])
                tgt = "→".join(labels.get(nid, '?') for nid in a['target_nodes'][:3])
                lines.append(f"• [Analogy: {src} ~ {tgt} (score={a['overall_score']:.2f})]")
            return "\n".join(lines)

        except Exception as e:
            log.debug("Analogy surfacing failed: %s", e)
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
