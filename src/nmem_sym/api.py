"""
Public API for nmem-sym.

SymbolGraph is the single entry point for library consumers.
"""
import asyncio
import json
import logging
import random
from dataclasses import asdict
from datetime import datetime
from typing import TYPE_CHECKING

import asyncpg

if TYPE_CHECKING:  # pragma: no cover — typing only; nmem may be absent at runtime
    from nmem.providers.embedding.base import EmbeddingProvider

from nmem_sym import config
from nmem_sym.activation import (
    ActivatedNode,
    ActivationResult,
    format_result,
    format_symbol_context,
    spread_activation,
)
from nmem_sym.self_model_types import TraceCollector

log = logging.getLogger(__name__)
from nmem_sym.cluster import run_clustering
from nmem_sym.dreamstate import DreamstateScheduler, DreamstateStats
from nmem_sym.extract import run_extraction
from nmem_sym.graph import graph_stats
from nmem_sym.hypothesis import (
    HypothesisCandidate,
    generate_hypotheses as _generate_hypotheses,
    update_hypothesis_status as _update_hypothesis_status,
    hypothesis_stats as _hypothesis_stats,
)
from nmem_sym.plasticity import (
    run_hebbian_pass,
    plasticity_stats as _plasticity_stats,
)


def memory_agent_id() -> str:
    """The identity nmem-sym presents to **nmem's memory** when it writes there.

    nmem-sym is an inference layer over ONE agent's mind, not a separate correspondent. Writing
    under a literal ``"nmem-sym"`` made every journal entry, curiosity signal and LTM row it
    produced look like a second party — which matters concretely in two places:

    * ``nmem.conflicts`` detects contradictions ACROSS agents, so an agent disagreeing with its own
      symbolic layer registered as two parties in dispute.
    * ``nmem_agent_trust`` is keyed by agent_id, so on a hive EVERY agent's symbolic layer would
      share one trust record and one agent's bad inferences would move another's reputation.

    The "this was machine-inferred" provenance those writes need is already carried three other
    ways — ``grounding="inferred"``, ``record_type="judgment"`` and the ``source:`` tag — so the
    agent name does not need to carry it, and a compound identity (``michelle:sym``) would not help:
    it would still be a second party to conflict detection and to trust.

    Falls back to the old literal ONLY for a truly anonymous agent — which is RARE in practice,
    because ``recall_agent_id`` itself defaults to ``"default"``. So in the common case this
    resolves to the agent's own recall identity, the SAME key its goals, concerns and capability
    rows already use; the fallback exists so an explicitly-blanked identity does not produce an
    empty agent_id, which would be worse than a generic one. The bridge prefers its own
    ``effective_owner()``, which additionally knows a hive agency id; the two agree for an isolated
    agent, which is what ``recall_agent_id`` identifies.
    """
    return getattr(config.settings, "recall_agent_id", "") or "nmem-sym"


class SymbolGraph:
    """Typed knowledge graph with spreading activation.

    Usage::

        async with SymbolGraph(db_dsn="postgresql://...", domain="e-commerce") as g:
            await g.extract(limit=100)
            await g.cluster()
            result = await g.activate("product return policy")
            context = g.format_context(result)
    """

    def __init__(
        self,
        db_dsn: str | None = None,
        edge_types: set[str] | None = None,
        domain: str | None = None,
        vllm_backends: list[str] | None = None,
        vllm_model: str | None = None,
        embed_model: str | None = None,
        embedder: "EmbeddingProvider | None" = None,
    ):
        self.db_dsn = db_dsn or config.settings.db_dsn
        if not self.db_dsn:
            raise ValueError("db_dsn required — set NMEM_SYM_DB_DSN or pass explicitly")

        self.edge_types: set[str] = (edge_types or set()) | config.DEFAULT_EDGE_TYPES
        self.domain = domain
        self.vllm_backends = vllm_backends or config.settings.vllm_backends
        self.vllm_model = vllm_model or config.settings.vllm_model
        self.embed_model_name = embed_model or config.settings.embed_model

        self._pool: asyncpg.Pool | None = None
        # Embedding seam: an injected nmem-core EmbeddingProvider (shared model
        # instance) when available, else built lazily in connect(). See
        # docs/proposals/nmem-sym-embedding-seam-unification.md.
        self._embedder: "EmbeddingProvider | None" = embedder
        self._dreamstate: DreamstateScheduler | None = None

    async def connect(self):
        """Initialize connection pool, run migrations, and load embedding model."""
        # Resolve + validate the embedding provider BEFORE opening the DB pool.
        # A mis-configured embedder then fails fast without leaking a pool —
        # __aexit__ is not called if __aenter__/connect() raises. We probe a REAL
        # embedding rather than trusting `.dimensions`: nmem's provider loads
        # lazily and reports a 384 placeholder until first use, so a 768-d model
        # would otherwise slip past the guard. The probe also warms the model.
        if self._embedder is None:
            self._embedder = self._build_default_provider()
        probe = await asyncio.to_thread(self._embedder.embed, "dimension probe")
        if len(probe) != config.EMBED_DIMENSIONS:
            raise ValueError(
                f"Embedder produces {len(probe)}-d vectors, expected "
                f"{config.EMBED_DIMENSIONS} (symbol_* vector({config.EMBED_DIMENSIONS}) columns)"
            )

        # Bounded pool: asyncpg defaults to min=max=10, which (across nmem-sym's
        # main pool + the per-run extraction pool + nmem/immune pools, on two
        # services sharing one Postgres) oversubscribed max_connections. This
        # long-lived graph pool needs only a handful of connections.
        self._pool = await asyncpg.create_pool(
            self.db_dsn, min_size=2, max_size=5,
        )

        # Run database migrations
        await self._run_migrations()

        # Merge any per-domain promoted edge types from the canonical table.
        # Snapshot at connect time — long-running processes need to reconnect
        # to see newly-promoted labels. See .dev-notes/triple-extractor-findings.md
        # and migration 006_edge_type_proposals.sql.
        await self._load_canonical_edge_types()

    def _build_default_provider(self) -> "EmbeddingProvider":
        """Build an embedding provider when none was injected — delegates to the
        shared seam (nmem core's provider, else a local adapter)."""
        from nmem_sym.embedding import default_embedder
        return default_embedder(self.embed_model_name)

    async def _load_canonical_edge_types(self):
        """Merge promoted edge labels for self.domain into self.edge_types.

        No-op when self.domain is None — callers without a domain don't get
        DB-driven augmentation (avoids surprising existing standalone users).
        Also tolerates the canonical-types table not existing yet (older DBs
        that haven't applied migration 006).
        """
        if self.domain is None:
            return
        try:
            rows = await self._pool.fetch(
                "SELECT label FROM symbol_canonical_edge_types WHERE domain = $1",
                self.domain,
            )
        except Exception:
            return
        for row in rows:
            self.edge_types.add(row["label"])

    async def _run_migrations(self):
        """Apply pending database migrations for nmem-sym."""
        from pathlib import Path
        try:
            from nmem.migrate import MigrationRunner
        except ImportError:
            # nmem.migrate not available — skip (standalone usage without nmem)
            return

        migrations_dir = Path(__file__).parent / "migrations"
        if not migrations_dir.is_dir():
            return

        runner = MigrationRunner(
            project="nmem-sym",
            migrations_dir=migrations_dir,
            pool=self._pool,
        )

        # Bootstrap: detect existing tables from pre-migration installs
        from nmem_sym.migrate_bootstrap import bootstrap_existing
        await bootstrap_existing(runner)

        # Apply any pending migrations
        await runner.run()

        # Re-key self-model nodes onto their structural identity. MUST run after
        # migrations and before any self-model cycle: the new writer keys on
        # `self:<kind>:<subject>`, so meeting an un-keyed graph would mint a
        # duplicate of every assessment rather than deepening it. Idempotent, so
        # this is a no-op on every startup after the first.
        try:
            from nmem_sym.self_model import backfill_structural_identity
            await backfill_structural_identity(self._pool)
        except Exception as e:  # noqa: BLE001 — never block startup on hygiene
            import logging
            logging.getLogger(__name__).warning(
                "self-model identity back-fill skipped: %s", e)

    async def close(self):
        """Close the connection pool and any sensory context connections."""
        if self._pool:
            await self._pool.close()
            self._pool = None
        if config.settings.sensory_context_enabled:
            from nmem_sym.sensory_context import close as close_sensory
            await close_sensory()

    async def __aenter__(self):
        await self.connect()
        return self

    async def __aexit__(self, *exc):
        await self.close()

    @property
    def pool(self) -> asyncpg.Pool:
        if not self._pool:
            raise RuntimeError("Not connected — call connect() or use as async context manager")
        return self._pool

    @property
    def embedder(self) -> "EmbeddingProvider":
        if not self._embedder:
            raise RuntimeError("Not connected — call connect() or use as async context manager")
        return self._embedder

    async def aembed(self, text: str) -> list[float]:
        """Async single embed. Offloads the sync provider to a worker thread so
        CPU-bound encoding never blocks the event loop (nmem's provider is
        sync-by-protocol and wrapped in to_thread at the call boundary)."""
        return await asyncio.to_thread(self.embedder.embed, text)

    async def aembed_batch(self, texts: list[str]) -> list[list[float]]:
        """Async batch embed — offloaded to a worker thread (see aembed)."""
        return await asyncio.to_thread(self.embedder.embed_batch, texts)

    # ── Core operations ─────────────────────────────────────

    async def extract(
        self,
        limit: int = 10,
        entry_ids: list[int] | None = None,
        source_table: str = "nmem_long_term_memory",
    ):
        """Extract triples from memory entries into the graph."""
        await run_extraction(
            db_dsn=self.db_dsn,
            limit=limit,
            entry_ids=entry_ids,
            edge_types=self.edge_types,
            domain=self.domain,
            backends=self.vllm_backends,
            model=self.vllm_model,
            source_table=source_table,
            embedder=self.embedder,  # reuse the graph's provider (one model/process)
        )

    async def activate(self, query: str, *, directive=None, params=None,
                       emotion=None, extra_seed_ids=None) -> ActivationResult:
        """Run spreading activation for a query.

        When `config.settings.trace_persist_enabled` is true and the call is sampled
        in via `config.settings.trace_sample_rate`, attaches a TraceCollector observer
        and fire-and-forget inserts the resulting trace into
        activation_traces. Procedural memory, interoception, and the
        self-model all read from that table; without persistence they
        silently produce no output.

        Metacognitive control (Level 4): pass a `metacog.ControlDirective` as
        `directive` to let self-state gate retrieval depth/threshold. It is applied
        ONLY when `NMEM_SYM_METACOG_ENABLED` and `NMEM_SYM_METACOG_ACTIVATION_MODE`
        is `active`; in `canary` mode the params that *would* be used are logged but
        not applied; `off` (the default) is byte-identical to a plain call. Explicit
        `params` always win and bypass the gate. The derived params are bounded and
        constructed fresh per call — no shared mutable state (see metacog.py). The
        whole gate is fail-open: any error falls back to the un-gated call.
        """
        emb = self.embedder.embed(query)
        # Explicit params bypass BOTH gates (unchanged contract). Otherwise: metacog directive gate
        # first, then the affect broaden on top (T003/T004/T086).
        if params is None:
            params = self._metacog_activation_params(directive, None)
            params = self._emotion_activation_params(emotion, params)
        collector: TraceCollector | None = None
        if config.settings.trace_persist_enabled and random.random() < config.settings.trace_sample_rate:
            collector = TraceCollector(query=query)
        result = await spread_activation(self.pool, emb, query, params=params,
                                         observer=collector, extra_seed_ids=extra_seed_ids)
        if collector is not None:
            asyncio.create_task(self._persist_activation_trace(collector, result))
        return result

    def _metacog_activation_params(self, directive, params):
        """Resolve the ActivationParams for an activate() call under the metacog
        activation gate. Returns `params` unchanged when an explicit params was
        given, or when the gate is off / no directive / any error (fail-open) — so
        the default path is untouched. In `canary` it logs but returns None; in
        `active` it returns the bounded derived params."""
        if params is not None or directive is None:
            return params
        try:
            from nmem_sym import metacog
            mode = metacog.activation_mode()
            if mode == "off":
                return None
            gated = metacog.activation_params_for(directive)
            if mode == "canary":
                log.info(
                    "[metacog canary] activation gate would apply: hops %d→%d "
                    "threshold_scale ×%.3f timeout %d→%dms (deliberation=%.2f, "
                    "decision_confidence=%.2f, input_state=%s)",
                    metacog.QUERY_PARAMS.max_hops, gated.max_hops,
                    gated.threshold_scale,
                    metacog.QUERY_PARAMS.timeout_ms, gated.timeout_ms,
                    directive.deliberation, directive.decision_confidence,
                    directive.input_state.value,
                )
                return None
            return gated  # mode == "active"
        except Exception as e:  # noqa: BLE001
            log.debug("metacog activation gate failed (fail-open to un-gated): %s", e)
            return None

    def _emotion_activation_params(self, emotion, params):
        """Apply the affect broaden on top of the (metacog-derived or default) params (T003/T004/
        T086). Returns `params` unchanged when there's no emotion, the emotion gate is off/canary,
        the affect asks for nothing, or on any error (fail-open). In `active` it returns a fresh,
        BOUNDED broaden of the base — the retrieval consumer the regulation params never had."""
        if emotion is None:
            return params
        try:
            from nmem_sym import metacog
            mode = metacog.emotion_activation_mode()
            if mode == "off":
                return params
            base = params if params is not None else metacog.QUERY_PARAMS
            broadened = metacog.emotion_activation_params(emotion, base=base)
            if broadened is None:
                return params           # neutral/narrowing affect → no change
            if mode == "canary":
                log.info(
                    "[emotion canary] activation would broaden: hops %d→%d threshold %.3f→%.3f "
                    "(category=%s intensity=%.2f tendency=%s)",
                    base.max_hops, broadened.max_hops, base.threshold_scale,
                    broadened.threshold_scale, getattr(emotion, "category", "?"),
                    getattr(emotion, "intensity", 0.0), getattr(emotion, "action_tendency", "?"))
                return params
            return broadened            # mode == "active"
        except Exception as e:  # noqa: BLE001
            log.debug("emotion activation gate failed (fail-open to un-gated): %s", e)
            return params

    async def _persist_activation_trace(
        self,
        collector: TraceCollector,
        result: ActivationResult,
    ) -> None:
        """Serialize a TraceCollector's trace and insert into activation_traces.

        Fire-and-forget. Failures are logged at debug level and swallowed —
        a trace insert is observability, not load-bearing for the query.
        """
        try:
            collector.compute_path_diversity()
            trace = collector.trace
            trace_json = json.dumps(asdict(trace), default=str)
            await self.pool.execute(
                """
                INSERT INTO activation_traces
                    (query_text, trace_data, path_diversity, dead_end_count,
                     hops_reached, total_nodes)
                VALUES ($1, $2::jsonb, $3, $4, $5, $6)
                """,
                trace.query,
                trace_json,
                float(trace.path_diversity),
                len(trace.dead_ends),
                int(result.hops_reached),
                int(result.total_nodes),
            )
        except Exception as e:
            log.debug("activation_traces insert failed: %s", e)

    def format_context(
        self,
        result: ActivationResult,
        min_activation: float = 0.10,
        max_symbols: int = 8,
    ) -> str:
        """Format activation result as LLM context string.

        When sensory context injection is enabled (NMEM_SYM_SENSORY_CONTEXT=1),
        enriches activated nodes with sensory descriptions from nmem-sym-sensor.
        """
        base = format_symbol_context(result, min_activation=min_activation, max_symbols=max_symbols)

        if not config.settings.sensory_context_enabled or not base:
            return base

        # Inject sensory context asynchronously — but format_context is sync.
        # Use the cached results from activate() if available, otherwise skip.
        # The sensory enrichment is best done via enrich_with_sensory() async method.
        return base

    async def enrich_with_sensory(self, context: str, result: ActivationResult) -> str:
        """Enrich a formatted context string with sensory descriptions.

        Call this after format_context() when sensory context injection is enabled.
        Appends sensory descriptions for any activated nodes that have
        grounded sensory clusters.

        This is opt-in and non-blocking — if the sensory DB is unavailable,
        the original context is returned unchanged.
        """
        if not config.settings.sensory_context_enabled:
            return context

        from nmem_sym.sensory_context import get_sensory_context

        sensory_parts = []
        for node in result.activated_nodes[:8]:
            desc = await get_sensory_context(node.id)
            if desc:
                sensory_parts.append(desc)

        if not sensory_parts:
            return context

        return context + "\n\n[Sensory Context]\n" + "\n".join(sensory_parts)

    def format_debug(self, result: ActivationResult) -> str:
        """Pretty-print activation result for diagnostics (hypnosis mode)."""
        return format_result(result)

    async def cluster(self, dry_run: bool = False, since: datetime | None = None):
        """Run entity resolution clustering on the graph.

        Args:
            dry_run: If True, log merges but don't apply.
            since: If set, only compare node pairs where at least one
                node was created after this timestamp (incremental mode).
        """
        await run_clustering(
            merge_threshold=config.MERGE_THRESHOLD,
            alias_threshold=config.ALIAS_THRESHOLD,
            dry_run=dry_run,
            db_dsn=self.db_dsn,
            since=since,
        )

    async def stats(self) -> dict:
        """Return current graph statistics."""
        return await graph_stats(self.pool)

    # ── Plasticity ──────────────────────────────────────────
    # T082: report_useful()/report_unused() were REMOVED (2026-09-27). They applied LTP/LTD to a
    # result's traversed edges on an explicit host "was/wasn't useful" flag, but had zero callers in
    # any repo and were superseded by the surfacing-credit path: the per-turn participation ledger +
    # echo-back attribution (which surfaced nodes the answer actually USED) + the resolved outcome feed
    # plasticity.credit_surfacing (T048/T049), which does outcome-grounded LTP/LTD on the surfaced
    # edges each dreamstate cycle. Wiring the old hooks would double-credit what credit_surfacing owns.

    async def run_hebbian(self) -> int:
        """Detect and create Hebbian shortcut edges. Returns count created."""
        return await run_hebbian_pass(self.pool)

    async def plasticity_stats(self) -> dict:
        """Return plasticity metrics: myelinated edges, avg LTP/LTD, Hebbian shortcuts."""
        return await _plasticity_stats(self.pool)

    # ── Hypothesis generation ───────────────────────────────

    async def generate_hypotheses(
        self,
        result: ActivationResult,
        use_llm: bool = True,
    ) -> list[HypothesisCandidate]:
        """Generate hypotheses from activation result via cascade filtering.

        Set use_llm=False to skip plausibility scoring (faster, novelty-only).
        """
        client = None
        backend = None
        model = None
        if use_llm and self.vllm_backends:
            import httpx
            client = httpx.AsyncClient()
            backend = self.vllm_backends[0]
            model = self.vllm_model
        try:
            return await _generate_hypotheses(
                self.pool, result,
                client=client, backend_url=backend, model=model,
            )
        finally:
            if client:
                await client.aclose()

    async def update_hypothesis(self, hypothesis_id: int, status: str, grounded_by: list[int] | None = None):
        """Transition hypothesis: speculative → grounded | disputed | archived."""
        await _update_hypothesis_status(self.pool, hypothesis_id, status, grounded_by)

    async def hypothesize(
        self,
        question: str,
        *,
        shapes: list[str] | None = None,
        max_per_shape: int = 3,
        store: bool = True,
    ) -> list[HypothesisCandidate]:
        """0.6.0 Stage E — Generate hypotheses targeted to answer a
        specific question.

        Unlike the autonomous dreamstate cascade, this is the question-
        driven entry point: callers (user-facing tools, the bridge's
        host application) pass a specific question and get hypotheses
        tailored to it. The question text seeds activation; the
        requested shapes run against the activated subgraph; surviving
        candidates are scored and (by default) stored with the question
        recorded as seed_query.

        Args:
            question: Natural-language question (e.g. "why does
                metformin reduce hepatic glucose?"). Embedded and used
                to seed causal-filtered activation.
            shapes: List of hypothesis types to generate. Defaults to
                ['path_bridge', 'abductive']. 'mechanistic',
                'counterfactual', 'exception', 'analogical_completion'
                are also accepted.
            max_per_shape: Cap per shape on number of candidates.
            store: If True (default), persist the candidates to
                symbol_hypotheses with seed_query=question so they
                participate in the closed loop. If False, return
                without storing — useful for one-shot reasoning that
                shouldn't pollute the table.

        Returns the candidate list (stored or unstored). When stored,
        the bridge picks them up on its next dreamstate cycle and
        writes journal entries tagged source='question_seeded' so
        nmem's tiering governs their lifespan per the Q4 user lock.
        """
        if not question:
            return []
        active_shapes = list(shapes) if shapes else ["path_bridge", "abductive"]

        # Run activation once — shared across shapes.
        result = await self.activate(question)
        if not result.activated_nodes:
            return []

        all_candidates: list[HypothesisCandidate] = []
        backend = self.vllm_backends[0] if self.vllm_backends else None
        model = self.vllm_model

        # Codex P2 (0.6.0 final): the generators take `store` and
        # `max_results` so the max_per_shape cap is honored BEFORE the
        # rows are persisted (not after the slice), and store=False
        # passed through to the underlying calls so the dry-run path
        # actually does what it says.
        if backend and model:
            import httpx
            async with httpx.AsyncClient(
                limits=httpx.Limits(max_connections=4, max_keepalive_connections=4),
            ) as client:
                if "path_bridge" in active_shapes:
                    pb = await _generate_hypotheses(
                        self.pool, result,
                        client=client, backend_url=backend, model=model,
                        domain=self.domain,
                        store=False, max_results=max_per_shape,
                    )
                    for c in pb:
                        c.seed_query = question
                    all_candidates.extend(pb)

                if "abductive" in active_shapes:
                    from nmem_sym.hypothesis import generate_abductive_hypotheses
                    observation = {
                        "kind": "user_question",
                        "description": question,
                    }
                    # B-ii: store=False → FOREGROUND, on-demand (a human-paced question), persists
                    # NOTHING to the shared graph → NOT keeper-gated (design §21 ruling). If this is
                    # ever flipped to store, it MUST move behind the keeper gate (the autonomous
                    # abductive sink _run_abductive is already gated).
                    abd = await generate_abductive_hypotheses(
                        self.pool, result, observation,
                        client=client, backend_url=backend, model=model,
                        domain=self.domain, max_hypotheses=max_per_shape,
                        store=False,
                    )
                    all_candidates.extend(abd)

                # Other shapes can be added on demand — they're
                # autonomous so plugging them into a question is less
                # natural, but the door is open if a deployment needs it.
        else:
            # No LLM configured — the novelty-only path only makes
            # sense for path_bridge. Abductive / mechanistic / etc.
            # need LLM reasoning to produce useful output. Codex P2
            # (0.7.0 final): guard the fallback with an explicit
            # path_bridge shape check so callers requesting only
            # abductive shapes don't get path_bridge rows sneakily
            # persisted.
            if "path_bridge" in active_shapes:
                pb = await _generate_hypotheses(
                    self.pool, result,
                    client=None, backend_url=None, model=None,
                    domain=self.domain,
                    store=False, max_results=max_per_shape,
                )
                for c in pb:
                    c.seed_query = question
                all_candidates.extend(pb)

        # 0.6.0 Stage E: storage path. The generators were called with
        # store=False so we control persistence here; this is what
        # makes store=False actually dry-run, and it ensures only the
        # max_per_shape * len(shapes) rows hit the DB.
        if store and all_candidates:
            from nmem_sym.hypothesis import store_hypotheses
            for c in all_candidates:
                if not c.seed_query:
                    c.seed_query = question
            await store_hypotheses(self.pool, all_candidates)

        return all_candidates

    async def hypothesis_stats(self) -> dict:
        """Return hypothesis metrics: total, by status, hit rate."""
        return await _hypothesis_stats(self.pool)

    # ── Dreamstate ──────────────────────────────────────────

    async def start_dreamstate(self) -> asyncio.Task:
        """Start background dreamstate exploration loop."""
        self._dreamstate = DreamstateScheduler(
            self.pool, self.embedder,
            vllm_backends=self.vllm_backends, vllm_model=self.vllm_model,
            domain=self.domain,
        )
        return self._dreamstate.start()

    def stop_dreamstate(self):
        """Stop background dreamstate loop."""
        if self._dreamstate:
            self._dreamstate.stop()
            self._dreamstate = None

    async def dreamstate_once(self) -> DreamstateStats:
        """Run a single dreamstate exploration cycle (for testing/manual)."""
        scheduler = DreamstateScheduler(
            self.pool, self.embedder,
            vllm_backends=self.vllm_backends, vllm_model=self.vllm_model,
            domain=self.domain,
        )
        return await scheduler.run_once()

    async def dreamstate_session(self, max_cycles: int | None = None) -> list[DreamstateStats]:
        """Run a full dreamstate session with convergence gating."""
        scheduler = DreamstateScheduler(
            self.pool, self.embedder,
            vllm_backends=self.vllm_backends, vllm_model=self.vllm_model,
            domain=self.domain,
        )
        return await scheduler.run_session(max_cycles=max_cycles)

    # ── Prediction (optional plugin) ────────────────────────

    async def predict(self, action: str, config=None):
        """Convenience: run a one-shot causal-forward prediction.

        Returns a PredictionResult with categorised outcomes.
        """
        from nmem_sym.prediction import PredictionPlugin, PredictionConfig
        plugin = PredictionPlugin(self, config=config)
        return await plugin.predict(action)

    async def predict_baseline(self, context: str, config=None):
        """Convenience: predict outcomes from context without an action."""
        from nmem_sym.prediction import PredictionPlugin
        plugin = PredictionPlugin(self, config=config)
        return await plugin.predict_baseline(context)

    @staticmethod
    def compare_predictions(with_action, baseline):
        """Convenience: diff two PredictionResults for marginal impact."""
        from nmem_sym.prediction import PredictionPlugin
        return PredictionPlugin.compare(with_action, baseline)

    async def predict_causal(
        self,
        action: str,
        mode: str = "observe",
        llm_reasoning: bool = False,
        config=None,
    ):
        """Convenience: run a causal prediction with do-operator support.

        Args:
            action: Natural language description of the proposed action.
            mode: "observe" = standard. "do" = interventional (Pearl's do-operator).
            llm_reasoning: If True, run LLM phase for confounder/condition analysis.
            config: Optional PredictionConfig override.
        """
        from nmem_sym.prediction import PredictionPlugin
        plugin = PredictionPlugin(self, config=config)
        return await plugin.predict_causal(
            action, mode=mode, llm_reasoning=llm_reasoning,
        )

    # ── LTM fallback insert (0.5.5.1) ────────────────────────
    #
    # Used by observe_outcome and observe_hypothesis_evidence when the
    # host doesn't provide a MemorySystem. nmem 0.7.0's
    # `nmem_long_term_memory` table has 11 NOT NULL columns with
    # Python-side SQLAlchemy defaults — raw INSERTs bypass those, so
    # the helper must supply them explicitly. Reported by the
    # emergent-gravity deployment after 0.5.4 upgrade.
    #
    # The metadata column is added by nmem-sym migration 009 since nmem
    # 0.7.0 doesn't ship it; migration 009 is idempotent so this code
    # path also works on a future nmem 0.8.0 that ships it natively.

    async def _ltm_fallback_insert(
        self,
        *,
        content: str,
        key: str,
        category: str,
        metadata: dict,
        agent_id: str | None = None,
        record_type: str = "evidence",
    ) -> int:
        """Insert a row into nmem_long_term_memory with sensible defaults
        for every NOT NULL column. Returns the inserted id.

        Defaults match the SQLAlchemy LongTermMemory model in nmem 0.7.0;
        when nmem ships Postgres-side DEFAULT clauses, these become
        redundant overrides that produce the same result.
        """
        agent_id = agent_id or memory_agent_id()
        embedding = self.embedder.embed(content)
        row = await self.pool.fetchrow(
            """
            INSERT INTO nmem_long_term_memory
                (agent_id, category, key, content, embedding, metadata,
                 importance, auto_importance, salience, access_count,
                 promoted_to_shared, source, record_type, grounding,
                 status, version)
            VALUES ($1, $2, $3, $4, $5::vector, $6::jsonb,
                    5,    TRUE,   1.0, 0,
                    FALSE, 'nmem-sym', $7, 'inferred',
                    'validated', 1)
            RETURNING id
            """,
            agent_id,
            category,
            key,
            content,
            json.dumps(embedding),
            json.dumps(metadata),
            record_type,
        )
        return row["id"]

    # ── Prediction grounding helpers (0.4.2) ────────────────
    #
    # Background: PredictionPlugin._dreamstate_ground (prediction.py:1236)
    # already runs every dreamstate cycle and scans pending predictions
    # for matching LTM evidence. The implicit contract — that the host
    # application must write LTM entries describing observed outcomes —
    # was undocumented prior to 0.4.2 and caused total_resolved=0 in
    # several deployments. These helpers make the contract explicit.

    async def observe_outcome(
        self,
        prediction_id: int,
        outcome_description: str,
        mem=None,
    ) -> int:
        """Write an LTM entry describing an observed outcome.

        After the host application takes an action it previously
        predicted, call this with the actual observed outcome. The
        next dreamstate grounding cycle will pick it up and transition
        the prediction's status to 'confirmed' if the description
        matches semantically (cosine > NMEM_SYM_PREDICTION_GROUNDING_SIMILARITY,
        default 0.7).

        Args:
            prediction_id: The symbol_predictions.id to ground.
            outcome_description: Natural-language description of what
                actually happened. Will be embedded and matched against
                the predicted outcome_label.
            mem: Optional nmem MemorySystem. If provided, uses
                mem.ltm.save() so the entry participates in normal nmem
                consolidation. If None, writes directly into
                nmem_long_term_memory with minimal fields.

        Returns:
            The LTM entry id.
        """
        if mem is not None:
            entry = await mem.ltm.save(
                content=outcome_description,
                key=f"prediction_{prediction_id}_outcome",
                category="prediction_outcome",
                metadata={"prediction_id": prediction_id},
            )
            return entry["id"] if isinstance(entry, dict) else entry.id

        # Fallback: write straight into the LTM table via the shared
        # helper that supplies all NOT NULL fields with the same
        # defaults as the SQLAlchemy model. Pre-0.5.5.1 this INSERT
        # omitted those fields and failed on every real nmem 0.7.0
        # deployment.
        return await self._ltm_fallback_insert(
            content=outcome_description,
            key=f"prediction_{prediction_id}_outcome",
            category="prediction_outcome",
            metadata={"prediction_id": prediction_id},
            record_type="evidence",
        )

    async def confirm_prediction(
        self,
        prediction_id: int,
        evidence: list[int] | None = None,
    ) -> None:
        """Explicitly mark a prediction as confirmed without the embedding scan.

        Use when the host already knows the outcome and doesn't want to
        wait for the next dreamstate cycle. Applies LTP to the
        prediction's causal path edges, same as automatic grounding.

        Args:
            prediction_id: The symbol_predictions.id to confirm.
            evidence: Optional list of LTM entry ids supporting the
                confirmation. Stored in confirmed_by.
        """
        from nmem_sym.plasticity import apply_ltp
        # T061: guard on the status actually CHANGING so a repeated confirm is a no-op — RETURNING
        # yields a row (→ LTP) only on the real transition, never re-strengthening the path each call.
        row = await self.pool.fetchrow(
            """
            UPDATE symbol_predictions
            SET status = 'confirmed',
                confirmed_by = $2::jsonb,
                resolved_at = NOW()
            WHERE id = $1 AND status IS DISTINCT FROM 'confirmed'
            RETURNING causal_path_edges
            """,
            prediction_id,
            json.dumps(evidence or []),
        )
        if row and row["causal_path_edges"]:
            raw = row["causal_path_edges"]
            path_edges = raw if isinstance(raw, list) else json.loads(raw)
            if path_edges:
                await apply_ltp(self.pool, path_edges)

    async def refute_prediction(
        self,
        prediction_id: int,
        evidence: list[int] | None = None,
    ) -> None:
        """Explicitly mark a prediction as refuted without the embedding scan.

        Use when the host knows the predicted outcome did not occur.
        Applies LTD to the prediction's causal path edges.

        Args:
            prediction_id: The symbol_predictions.id to refute.
            evidence: Optional list of LTM entry ids supporting the
                refutation.
        """
        from nmem_sym.plasticity import apply_ltd
        # T061: guard on a real transition (idempotent) — a repeated refute must not re-weaken.
        row = await self.pool.fetchrow(
            """
            UPDATE symbol_predictions
            SET status = 'refuted', resolved_at = NOW()
            WHERE id = $1 AND status IS DISTINCT FROM 'refuted'
            RETURNING causal_path_edges
            """,
            prediction_id,
        )
        if row and row["causal_path_edges"]:
            raw = row["causal_path_edges"]
            path_edges = raw if isinstance(raw, list) else json.loads(raw)
            if path_edges:
                # A refuted prediction FALSIFIED this causal path → contradiction (recovery-eligible if a
                # later regime change re-supports it), not disuse. (T120)
                await apply_ltd(self.pool, path_edges, cause="contradiction")

    # ── Hypothesis grounding helpers (0.5.4) ──────────────────
    #
    # Mirror the 0.4.2 prediction helpers above. Background: until 0.5.4,
    # nothing in nmem-sym ever called `update_hypothesis_status` —
    # hypotheses stayed 'speculative' until 30-day TTL archival, so the
    # system never learned which hypothesis families turned out true.
    # These helpers close the gap, same pattern as observe_outcome /
    # confirm_prediction / refute_prediction. See
    # .dev-notes/0.5.4-implementation-plan.md.

    async def confirm_hypothesis(
        self,
        hypothesis_id: int,
        evidence: list[int] | None = None,
    ) -> None:
        """Explicit grading: mark a hypothesis as grounded and apply LTP
        to its path edges.

        Same contract shape as `confirm_prediction`. Use when the host
        knows the hypothesis turned out true and doesn't want to wait
        for the auto-grounding cycle.
        """
        from nmem_sym.hypothesis import update_hypothesis_status
        from nmem_sym.plasticity import apply_ltp
        # T061: apply LTP ONLY on a real transition into 'grounded' — a repeated confirm of an
        # already-grounded hypothesis must not re-strengthen its path edges each call.
        changed = await update_hypothesis_status(
            self.pool, hypothesis_id, "grounded", grounded_by=evidence,
        )
        if not changed:
            return
        row = await self.pool.fetchrow(
            "SELECT path_edges FROM symbol_hypotheses WHERE id = $1",
            hypothesis_id,
        )
        if row and row["path_edges"]:
            raw = row["path_edges"]
            path_edges = raw if isinstance(raw, list) else json.loads(raw)
            if path_edges:
                await apply_ltp(self.pool, path_edges)

    async def refute_hypothesis(
        self,
        hypothesis_id: int,
        evidence: list[int] | None = None,
    ) -> None:
        """Explicit grading: mark a hypothesis as disputed and apply LTD
        to its path edges.

        Same contract shape as `refute_prediction`. Use when the host
        knows the hypothesis turned out false.
        """
        from nmem_sym.hypothesis import update_hypothesis_status
        from nmem_sym.plasticity import apply_ltd
        # T061: apply LTD ONLY on a real transition into 'disputed' (idempotent per verdict).
        changed = await update_hypothesis_status(
            self.pool, hypothesis_id, "disputed", grounded_by=evidence,
        )
        if not changed:
            return
        row = await self.pool.fetchrow(
            "SELECT path_edges FROM symbol_hypotheses WHERE id = $1",
            hypothesis_id,
        )
        if row and row["path_edges"]:
            raw = row["path_edges"]
            path_edges = raw if isinstance(raw, list) else json.loads(raw)
            if path_edges:
                # A disputed (false) hypothesis FALSIFIED its path → contradiction, not disuse. (T120)
                await apply_ltd(self.pool, path_edges, cause="contradiction")

    async def observe_hypothesis_evidence(
        self,
        hypothesis_id: int,
        evidence_description: str,
        mem=None,
        supports: bool = True,
    ) -> int:
        """Write an LTM entry tagged with the hypothesis id so the next
        dreamstate auto-grounding cycle can match it.

        The `supports` parameter records the polarity of the evidence.
        This matters because the auto-grounder uses embedding similarity,
        which does NOT distinguish supportive content from negated
        statements ("X reduces Y" vs "X does NOT reduce Y" embed
        similarly). Without a polarity marker, refuting evidence
        accidentally confirms the hypothesis.

        Use:
          - `supports=True` (default) — the observation confirms or is
            consistent with the hypothesis. Auto-grounder may transition
            to `'grounded'` on a similarity match.
          - `supports=False` — the observation refutes the hypothesis.
            The entry is written for audit but the auto-grounder
            **explicitly ignores** it. If you want plasticity feedback
            applied, **also call** `refute_hypothesis(hypothesis_id)` —
            this helper only persists the observation, it does not
            transition status by itself.

        Recorded as `metadata.supports` in the LTM row alongside
        `metadata.hypothesis_id`. Caught by codex peer review of 0.5.4.

        Args:
            hypothesis_id: The symbol_hypotheses.id this evidence may
                ground.
            evidence_description: Natural-language description of the
                observation. Will be embedded and matched against the
                hypothesis description.
            mem: Optional nmem MemorySystem. When provided, uses
                mem.ltm.save() so the entry participates in normal nmem
                consolidation. When None, writes directly into
                nmem_long_term_memory with minimal fields.
            supports: Polarity of the evidence; see above. Default True.

        Returns:
            The LTM entry id.
        """
        metadata = {"hypothesis_id": hypothesis_id, "supports": bool(supports)}
        if mem is not None:
            # T057: go through mem.ltm.save so the write emits `ltm.saved` and the entry participates
            # in normal consolidation + graph extraction (the raw fallback below bypasses that event).
            # `agent_id` is REQUIRED by core LTMTier.save (this omitted it → TypeError → the mem-path
            # threw); `record_type='evidence'` matches the fallback; `metadata` now round-trips (core
            # T057 gave save() a metadata param backed by the nmem_long_term_memory.metadata column).
            entry = await mem.ltm.save(
                agent_id=memory_agent_id(),
                content=evidence_description,
                key=f"hypothesis_{hypothesis_id}_evidence",
                category="hypothesis_evidence",
                record_type="evidence",
                metadata=metadata,
            )
            return entry["id"] if isinstance(entry, dict) else entry.id

        # Fallback: write straight into the LTM table via the shared
        # helper. See _ltm_fallback_insert for the NOT NULL field
        # handling.
        return await self._ltm_fallback_insert(
            content=evidence_description,
            key=f"hypothesis_{hypothesis_id}_evidence",
            category="hypothesis_evidence",
            metadata=metadata,
            record_type="evidence",
        )
