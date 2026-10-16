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

import hashlib
import json
import logging
import os
from datetime import datetime, timezone
from nmem_sym import config
from nmem_sym import drive_backoff
from nmem_sym.viz_events import viz_emit, viz_llm, viz_record_usage, REGION_PREFRONTAL
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from nmem_sym.api import SymbolGraph
    from nmem_sym.drives import DriveAccumulator, Intent

log = logging.getLogger(__name__)

# T042: max distinct owners the keeper post-mortems in one dreamstate cycle. Bounds the per-cycle
# LLM cost on a large shared/hive graph; a rotating cursor covers the rest across later cycles.
# Solo/anonymous deployments have a single owner → far under this, so it never engages there.
_POSTMORTEM_MAX_OWNERS_PER_CYCLE = 16

# Attunement (§13): allow a small clock-skew when judging prosody-reading freshness — a ts up to this
# many seconds ahead of now is still "fresh"; further into the future is treated as STALE (a wrong-unit
# or badly-skewed stamp must not read as permanently fresh and brake forever).
_PROSODY_FUTURE_SKEW_S = 120.0
_LTP_REFRESH_THROTTLE_S = 120.0   # #6: min seconds between LTP decay-protection refreshes (off hot path)

# LIVE A/B eval arm log (design §14.4 outcome proof; migration 028 + schema.sql). One row per
# augment_search firing under eval: arm ∈ {active, off}, joined to symbol_surfacing_ledger.outcome
# by (owner_agent, turn_id). Lazy-ensured (IF NOT EXISTS) so standalone/test DBs work too.
RELATIONAL_AB_ARM_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS relational_ab_arm (
    owner_agent  TEXT NOT NULL,
    turn_id      TEXT NOT NULL,
    arm          TEXT NOT NULL,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (owner_agent, turn_id)
);
"""


def _expansion_driver(breadth: float, deliberation: float) -> str:
    """Attribute which ambient signal drove the activation-gate expansion (§21.6 P3-5). Both
    feed activation_params_for via max(), so a positive TIE is 'both' (not mis-credited to
    deliberation) and a zero tie is 'none'."""
    if breadth <= 0.0 and deliberation <= 0.0:
        return "none"
    if breadth > deliberation:
        return "breadth"
    if deliberation > breadth:
        return "deliberation"
    return "both"


@dataclass
class BridgeConfig:
    """Configuration for SymbolBridge and the nmem-sym subsystems it wires.

    0.5.5 split this into three tiers:

      1. **Bridge behaviour flags** (the original 8) — control what the
         bridge itself does. Always typed, always have a real default.

      2. **Subsystem on/off + hot-path tuning knobs** (drives, emotion,
         schemas, ..., grounding similarities, etc.) — default ``None``,
         meaning "inherit from the corresponding env var". A non-``None``
         value overrides the env var at bridge init time.

      3. **`overrides`** dict — escape hatch for any module-level config
         attribute. Use for the long tail of tuning constants we haven't
         typed yet, or for forward-compat with custom subsystems.

    Single-bridge-per-process: overrides are applied to the module-level
    `nmem_sym.config`. Two bridges in one process with different config
    values will race — that's deliberately out of scope for 0.5.5; full
    multi-tenant support requires `contextvars` or per-graph config
    plumbing and is deferred to 0.6.0.
    """
    # ── Tier 1: bridge behaviour (unchanged) ────────────────────
    # 0.4.2: default flipped to True — every documented usage example sets
    # it that way, and a freshly-wired bridge with this off does no work
    # despite logging "connected". Set explicitly to False to disable.
    # Bridge-op cadences default from env-sourced config globals (defaults preserve the
    # prior hardcoded True); an explicit BridgeConfig(...) value still overrides.
    extract_on_ltm_saved: bool = config.settings.extract_on_ltm_saved
    cluster_on_full_cycle: bool = config.settings.cluster_on_full_cycle
    dreamstate_on_nightly: bool = config.settings.dreamstate_on_nightly
    emit_curiosity_for_hypotheses: bool = config.settings.emit_curiosity_for_hypotheses
    curiosity_business_impact_from_goals: bool = config.settings.curiosity_business_impact_from_goals
    dream_node_backlog: int = config.settings.dream_node_backlog
    dream_node_backlog_fraction: float = config.settings.dream_node_backlog_fraction
    curiosity_min_confidence: float = 0.3
    search_augmentation: bool = config.settings.search_augmentation
    search_max_symbols: int = 8
    search_min_activation: float = 0.10

    # ── Tier 2: subsystem on/off — None = inherit env (0.5.5) ──
    drives_enabled: bool | None = None
    emotion_enabled: bool | None = None
    temporal_awareness_enabled: bool | None = None
    schemas_enabled: bool | None = None
    analogy_enabled: bool | None = None
    self_model_enabled: bool | None = None
    procedures_enabled: bool | None = None
    goals_enabled: bool | None = None

    # ── Tier 2: hot-path tuning knobs — None = inherit env ─────
    extraction_bias_causal: bool | None = None
    extraction_require_mechanism: bool | None = None
    extraction_pass2_enrich: bool | None = None
    extract_max_parallel: int | None = None
    hypothesis_min_hops: int | None = None
    hypothesis_hub_degree_percentile: int | None = None
    hypothesis_auto_ground: bool | None = None
    hypothesis_grounding_similarity: float | None = None
    prediction_grounding_similarity: float | None = None

    # ── Tier 3: free-form escape hatch (0.5.5) ─────────────────
    # Apply any `nmem_sym.config` module-level value by name. Use for
    # the long tail of tuning constants the typed fields above don't
    # cover (EMOTION_AROUSAL_WEIGHT_*, SELF_MODEL_*_THRESHOLD, etc.).
    # Unknown keys are still applied (forward-compat for custom plugins)
    # but logged at warning level so typos are visible.
    overrides: dict[str, Any] = field(default_factory=dict)


@dataclass
class BridgeStats:
    """Observability counters for bridge operations.

    0.4.2 additions:
      - explorations / verifications counters for drive-triggered actions
        that previously did work without bookkeeping
      - errors_by_subsystem dict so we can see which _safe() wrapper bumped
        the aggregate errors counter
      - last_*_at timestamps so a silent subsystem looks different from a
        freshly-started one (cumulative counters alone are recency-blind)
    """
    extractions_triggered: int = 0
    extractions_completed: int = 0
    clusters_run: int = 0
    dreamstate_runs: int = 0
    explorations_run: int = 0
    verifications_run: int = 0
    curiosity_signals_emitted: int = 0
    search_augmentations: int = 0
    predictions_explored: int = 0
    predictions_grounded: int = 0
    errors: int = 0
    errors_by_subsystem: dict = field(default_factory=dict)

    # Recency timestamps — None until first event of that kind
    last_extraction_at: datetime | None = None
    last_cluster_at: datetime | None = None
    last_dreamstate_at: datetime | None = None
    last_exploration_at: datetime | None = None
    last_verification_at: datetime | None = None
    last_curiosity_emit_at: datetime | None = None
    last_search_augment_at: datetime | None = None
    last_error_at: datetime | None = None


# 0.5.5: mapping from BridgeConfig typed-field names → nmem_sym.config
# settings field names. Used by _apply_config_overrides to write non-None
# values from the BridgeConfig into the module-level `config.settings`
# singleton so the rest of the package (which reads `config.settings.X` at
# call time) picks up the override. Post-alignment the BridgeConfig field
# name IS the canonical settings field name, so this map is an identity
# projection kept explicit to document the coupling. Anything not in this
# map is handled via the free-form `overrides` dict on BridgeConfig.
_BRIDGE_CONFIG_FIELD_MAP: dict[str, str] = {
    "drives_enabled": "drives_enabled",
    "emotion_enabled": "emotion_enabled",
    "temporal_awareness_enabled": "temporal_awareness_enabled",
    "schemas_enabled": "schemas_enabled",
    "analogy_enabled": "analogy_enabled",
    "self_model_enabled": "self_model_enabled",
    "procedures_enabled": "procedures_enabled",
    "goals_enabled": "goals_enabled",
    "extraction_bias_causal": "extraction_bias_causal",
    "extraction_require_mechanism": "extraction_require_mechanism",
    "extraction_pass2_enrich": "extraction_pass2_enrich",
    "extract_max_parallel": "extract_max_parallel",
    "hypothesis_min_hops": "hypothesis_min_hops",
    "hypothesis_hub_degree_percentile": "hypothesis_hub_degree_percentile",
    "hypothesis_auto_ground": "hypothesis_auto_ground",
    "hypothesis_grounding_similarity": "hypothesis_grounding_similarity",
    "prediction_grounding_similarity": "prediction_grounding_similarity",
}


def _apply_config_overrides(cfg_mod, bc: BridgeConfig) -> dict[str, Any]:
    """Apply BridgeConfig overrides to the module-level `config.settings`.

    Walks the typed Tier-2 fields first (None means "inherit env, no
    override"), then the free-form `overrides` dict. Returns a dict of
    {settings_field_name: applied_value} so `effective_config` can report
    what actually took effect. Override keys are canonical settings field
    names; unknown keys are ignored with a warning (the settings model
    rejects attributes that aren't declared fields).

    Single-bridge-per-process: writes to the settings singleton persist
    past bridge teardown. A second bridge in the same process with
    different config will race — documented as out of scope for 0.5.5.
    """
    applied: dict[str, Any] = {}
    settings = cfg_mod.settings
    valid_fields = type(settings).model_fields

    # Typed Tier-2 fields
    for field_name, config_name in _BRIDGE_CONFIG_FIELD_MAP.items():
        value = getattr(bc, field_name, None)
        if value is not None:
            setattr(settings, config_name, value)
            applied[config_name] = value

    # Free-form overrides — applied AFTER typed fields so callers using
    # both can intentionally override a typed value via the dict.
    for name, value in (bc.overrides or {}).items():
        if name not in valid_fields:
            log.warning(
                "BridgeConfig.overrides: '%s' is not a known nmem_sym config "
                "field — ignoring (check for typos; use canonical lowercase "
                "field names)",
                name,
            )
            continue
        setattr(settings, name, value)
        applied[name] = value

    # A6: overrides use setattr, which bypasses the SymSettings model validator (assignment
    # validation isn't enabled), so re-enforce the engine ⇒ honest-discharge dependency here too —
    # otherwise enabling the engine via overrides would run it silently-defeated (every non-raising
    # handler counted as full success; outward guards released without work).
    if getattr(settings, "drives_relief_engine", False) and not getattr(
            settings, "drives_honest_discharge", False):
        log.warning("drives_relief_engine override requires drives_honest_discharge — "
                    "enabling it (the engine's settlement is outcome-gated).")
        setattr(settings, "drives_honest_discharge", True)
        applied["drives_honest_discharge"] = True

    # A7: affective integrity needs the relief engine (→ honest discharge) AND concerns (guilt is
    # carried by concerns). Enforce here too since overrides bypass the SymSettings model validator.
    if getattr(settings, "drives_affective_integrity", False):
        for dep in ("drives_relief_engine", "drives_honest_discharge", "concerns_enabled",
                    "concern_persistence_enabled"):
            if not getattr(settings, dep, False):
                log.warning("drives_affective_integrity override requires %s — enabling it.", dep)
                setattr(settings, dep, True)
                applied[dep] = True

    return applied


class SymbolBridge:
    """Adapter between nmem (MemorySystem) and nmem-sym (SymbolGraph).

    Opt-in coupling point. Neither system depends on this bridge.
    All operations are crash-safe — bridge failures never propagate to nmem.
    """

    def __init__(
        self,
        graph: SymbolGraph,
        config: BridgeConfig | None = None,
        *,
        agent_id: str | None = None,
        is_keeper: Callable[[], bool] | None = None,
    ):
        self._graph = graph
        self._config = config or BridgeConfig()
        # Path B / B-i: the owning agent for AGENCY scoping on a shared graph. Threaded into
        # agency writes (goal creation, …) so a shared-graph agent's rows are owner-stamped.
        # None = unscoped/legacy (additive) — isolated agents and today's callers are unchanged.
        self._agent_id = agent_id
        # Path B / B-ii: live graph-keeper gate. The graph-global maintenance hooks (clustering +
        # the whole dreamstate cycle) are registered UNCONDITIONALLY and gated in-body on this, so a
        # keeper election/failover starts/stops them with NO reconnect. Called each cycle → reads
        # runtime.is_keeper live. None = legacy: fall back to the static cluster_on_full_cycle /
        # dreamstate_on_nightly flags (today's behavior, byte-identical).
        self._is_keeper = is_keeper
        self._memory: Any = None
        self._connected = False
        # Integration-drive sensory reconciler: lazily built in tick_drives, and (re)set to None in
        # connect() under drives_enabled. Initialise it here UNCONDITIONALLY too so tick_drives (which
        # reads it) never AttributeErrors on a bridge that ticks without a full connect() path.
        self._sensory_reconciler = None
        # §10/R4 recall backoff: in-memory eligibility projection {query_fingerprint: next_retry_at},
        # refreshed out-of-band in tick_drives so the SYNCHRONOUS seed_recall pump can consult it
        # without awaiting the async ledger (design §8.4/§9.1). The refresh also stamps each backed-off
        # recall concern's suspended_until from the value. Empty + unused unless the flag is on.
        self._recall_backoff_suspended: dict = {}
        # §6.4 competence-drive contract backoff: in-memory {capability: next_retry_at} suspension
        # projection, refreshed in _refresh_competence_projection. Mirrors _recall_backoff_suspended —
        # a weak capability whose remedy attempts keep failing is SUSPENDED (firing excluded, concern
        # preserved, I1) on an exponential retry clock; recovery clears it. Unused unless the flag is on.
        self._competence_backoff_suspended: dict = {}
        # A5 DRIVES_GOAL_LLM_ENRICH: host-registered grounding (objectives + world
        # entities) for goal-objective enrichment. Set via set_goal_enrichment_context.
        self._goal_enrich_ctx: dict | None = None
        # 0.5.5: apply BridgeConfig overrides to the module-level config
        # BEFORE any subsystem is initialised, so DRIVES_ENABLED /
        # SCHEMAS_ENABLED / similar are in effect by the time connect()
        # reads them.
        from nmem_sym import config as _config_module
        self._applied_overrides = _apply_config_overrides(
            _config_module, self._config,
        )
        self._stats = BridgeStats()
        # Backlog-triggered dreamstate (young-agent self-sustain): node count at the last dreamstate.
        # 0 at boot so an accreted graph triggers one dreamstate soon after start (processing the
        # backlog), then tracks growth since. ANY dreamstate resets it (see _do_dreamstate).
        self._last_dream_node_count = 0
        # §7.3b: a graph node count for the maturity schedule, refreshed on its OWN cadence (below,
        # in _run_meta_arbiter) — NOT tied to dreamstate. _last_dream_node_count only advances after a
        # dreamstate, which a shared-graph CONTRIBUTOR (non-keeper) never runs, so it would pin the
        # developmental stage at 0 forever; this cache is refreshed regardless of keeper status.
        self._maturity_node_count = 0
        self._maturity_count_refreshed_at = 0.0   # time.monotonic() of last refresh (0 = never)
        self._post_dreamstate_hooks: list[tuple[str, Any, str | None]] = []
        self._prediction_plugin: Any = None  # set by PredictionPlugin.register_dreamstate
        self._drives: DriveAccumulator | None = None
        self._last_ltp_refresh: float = 0.0        # #6: throttle for LTP decay-protection refresh
        self._ltp_protection_active: bool = False  # #6: so a toggle-off clears the protection once
        self._obligations: Any = None  # ObligationLedger when OBLIGATIONS_ENABLED
        self._obligation_handlers: list = []      # host handlers for obligation intents
        self._winners: Any = None                 # deque of recent meta-arbiter winners
        self._emotion: Any = None  # _EmotionFacade when EMOTION_ENABLED
        self._temporal: Any = None  # TemporalAwareness when enabled
        self._activation_params: dict = {}  # mutable — emotion regulation modifies this
        self._plugins: dict[str, Any] = {}  # auto-instantiated env-gated plugins (0.4.2)

    @property
    def stats(self) -> BridgeStats:
        return self._stats

    def effective_config(self) -> dict[str, Any]:
        """Return the BridgeConfig overrides that actually took effect.

        Useful for verifying that values passed via `BridgeConfig(...)`
        landed on the module-level `nmem_sym.config`. Returns a dict of
        `{config_attr_name: applied_value}`; an empty dict means the
        bridge is running on env-var defaults with no overrides.

        Surfaced by `healthcheck()` for `python -m nmem_sym.status`
        diagnostic output.
        """
        return dict(self._applied_overrides)

    async def healthcheck(self) -> dict:
        """Snapshot of bridge + subsystem state + feedback-channel health.

        Drives the `python -m nmem_sym.status` CLI and is the recommended
        diagnostic for "is the cognitive layer actually working?" from a
        downstream consumer. Cheap to call — runs a handful of indexed
        COUNT queries against the graph DB.

        Returns a structured dict with three top-level keys:
          - subsystems: per-subsystem enabled/wired/last_*_at state
          - plugins: per-plugin wired status
          - feedback_channels: substrate-health signal counts (predictions
              grounded, hypotheses grounded, plasticity, analogies, traces).
              Empty feedback channels here are the root cause of most
              "system seems alive but produces nothing" reports —
              see .dev-notes/cognitive-behavior-audit.md.
        """
        from dataclasses import asdict
        pool = self._graph.pool

        health = {
            "connected": self._connected,
            "bridge_config": asdict(self._config),
            "applied_overrides": self.effective_config(),
            "subsystems": {
                "drives": {
                    "enabled": config.settings.drives_enabled,
                    "wired": self._drives is not None,
                },
                "emotion": {
                    "enabled": config.settings.emotion_enabled,
                    "wired": self._emotion is not None,
                    "requires_drives": True,
                },
                "temporal_awareness": {
                    "enabled": config.settings.temporal_awareness_enabled,
                    "wired": self._temporal is not None,
                    "requires_drives": True,
                },
            },
            "plugins": {
                name: {"wired": True, "type": type(p).__name__}
                for name, p in self._plugins.items()
            },
            "plugins_pending": [
                cls_name
                for flag_name, _mod, cls_name in self._PLUGIN_REGISTRY
                if getattr(config.settings, flag_name, False) and cls_name not in self._plugins
            ],
            "stats": asdict(self._stats),
        }

        # Emotion snapshot (cheap, no DB hit)
        if self._emotion and getattr(self._emotion, "current_emotion", None):
            try:
                health["subsystems"]["emotion"]["current"] = (
                    self._emotion.current_emotion.as_dict()
                )
            except Exception:
                pass

        # Feedback channel counts — the substrate health table from D2
        health["feedback_channels"] = await self._healthcheck_feedback_channels(pool)
        # 0.5.5.1: probe schema preconditions the 0.4.2+ grounding
        # contracts rely on. The most common breakage on a fresh upgrade
        # is the nmem_long_term_memory.metadata column missing — pre-
        # nmem 0.8.0 doesn't ship it, and nmem-sym migration 009 adds
        # it. If migration 009 hasn't run (e.g. older bootstrap that
        # marked migrations applied without re-checking), every
        # observe_outcome / observe_hypothesis_evidence write blows up.
        health["schema_warnings"] = await self._healthcheck_schema_warnings(pool)

        return health

    async def _healthcheck_schema_warnings(self, pool) -> list[str]:
        """Probe LTM schema for the columns the 0.4.2+/0.5.4 grounding
        contracts require. Returns a list of human-readable warnings;
        empty list means no preconditions are missing.

        Caught by a research deployment after 0.5.4 upgrade — the
        auto-grounder failed on `column "metadata" does not exist`
        and the status CLI had no warning rule for it.
        """
        warnings: list[str] = []
        try:
            row = await pool.fetchrow(
                """
                SELECT
                    (SELECT 1 FROM information_schema.columns
                     WHERE table_name = 'nmem_long_term_memory'
                       AND column_name = 'metadata') AS has_metadata,
                    (SELECT 1 FROM information_schema.tables
                     WHERE table_name = 'nmem_long_term_memory') AS has_ltm_table
                """,
            )
        except Exception:
            return warnings
        if row is None:
            return warnings
        if not row["has_ltm_table"]:
            return warnings  # nmem schema not present at all — that's a
            # different problem the deployment will hit first.
        if not row["has_metadata"]:
            warnings.append(
                "nmem_long_term_memory.metadata column is MISSING — the "
                "0.5.4 hypothesis grounding contract and the 0.4.2 "
                "prediction grounding contract both rely on it. "
                "observe_hypothesis_evidence and observe_outcome will "
                "fail on every call. Run nmem-sym migration 009 (or "
                "upgrade to a nmem version that ships the column "
                "natively). See migrations/009_nmem_metadata_column.sql."
            )
        return warnings

    async def _healthcheck_feedback_channels(self, pool) -> dict:
        """The substrate-health table — predictions / hypotheses / plasticity /
        analogies / activation_traces. Each query is range-bounded so it stays
        cheap even on large tables.
        """
        async def _safe_count(sql: str, *params) -> int | None:
            try:
                return await pool.fetchval(sql, *params)
            except Exception:
                return None

        return {
            "predictions": {
                "resolved": await _safe_count(
                    "SELECT COUNT(*) FROM symbol_predictions "
                    "WHERE status IN ('confirmed','refuted','expired')"
                ),
                "pending": await _safe_count(
                    "SELECT COUNT(*) FROM symbol_predictions WHERE status = 'pending'"
                ),
            },
            "hypotheses": {
                "total": await _safe_count("SELECT COUNT(*) FROM symbol_hypotheses"),
                "grounded": await _safe_count(
                    "SELECT COUNT(*) FROM symbol_hypotheses WHERE status = 'grounded'"
                ),
                "speculative": await _safe_count(
                    "SELECT COUNT(*) FROM symbol_hypotheses WHERE status = 'speculative'"
                ),
            },
            "plasticity": {
                "myelinated": await _safe_count(
                    "SELECT COUNT(*) FROM symbol_edges WHERE myelinated = TRUE"
                ),
                "hebbian_shortcuts": await _safe_count(
                    "SELECT COUNT(*) FROM symbol_edges WHERE ltp_score >= $1",
                    config.HEBBIAN_MIN_COACTIVATIONS / 10.0,
                ),
            },
            "analogies": {
                "total": await _safe_count("SELECT COUNT(*) FROM symbol_analogies"),
            },
            "activation_traces": {
                "total": await _safe_count("SELECT COUNT(*) FROM activation_traces"),
                "last_hour": await _safe_count(
                    "SELECT COUNT(*) FROM activation_traces "
                    "WHERE created_at > NOW() - INTERVAL '1 hour'"
                ),
            },
            "schemas": {
                "total": await _safe_count("SELECT COUNT(*) FROM symbol_schemas"),
            },
            # 0.5.0.1: edge-type distribution by category. Drives the
            # related_to-flood warning in `python -m nmem_sym.status`,
            # which surfaces the substrate-starvation pattern D4 reported
            # before the 0.5.0 prompt rewrite. Computed once per call from
            # an indexed COUNT — cheap even on large graphs.
            "edge_distribution": await self._healthcheck_edge_distribution(pool),
        }

    async def _healthcheck_edge_distribution(self, pool) -> dict:
        """Edge-type counts grouped by 0.5.0 category. Empty dict on error.

        0.5.5: also returns:
          - `by_type`: exact edge_type → count, top 25 by frequency
          - `other_types`: edge_type → count for everything that escaped
            the seven categorised groups. This is what the deployment
            artefact's "other: 26.95%" bucket needed — without this,
            operators can't tell whether the 27% is domain-extended
            types, proposal-promoted types, or noise.
        """
        try:
            rows = await pool.fetch(
                "SELECT edge_type, COUNT(*) AS n FROM symbol_edges GROUP BY edge_type"
            )
        except Exception:
            return {}
        by_category = {
            "causal": 0,
            "mechanism": 0,
            "structural": 0,
            "temporal": 0,
            "associative": 0,
            "self_model": 0,
            "procedural": 0,
            "other": 0,
            "total": 0,
        }
        by_type: dict[str, int] = {}
        other_types: dict[str, int] = {}
        for row in rows:
            et, n = row["edge_type"], int(row["n"])
            by_category["total"] += n
            by_type[et] = n
            if et in config.CAUSAL_EDGE_TYPES:
                by_category["causal"] += n
            elif et in config.MECHANISM_EDGE_TYPES:
                by_category["mechanism"] += n
            elif et in config.STRUCTURAL_EDGE_TYPES:
                by_category["structural"] += n
            elif et in config.TEMPORAL_EDGE_TYPES:
                by_category["temporal"] += n
            elif et in config.ASSOCIATIVE_EDGE_TYPES:
                by_category["associative"] += n
            elif et in config.SELF_MODEL_EDGE_TYPES:
                by_category["self_model"] += n
            elif et in config.PROCEDURAL_EDGE_TYPES:
                by_category["procedural"] += n
            else:
                by_category["other"] += n
                other_types[et] = n
        # Cap by_type to the top 25 most frequent edges so deployments
        # with a tail of low-count proposed edges don't blow up the
        # healthcheck response. The full breakdown is available via SQL
        # for operators who need it.
        top_by_type = dict(sorted(by_type.items(), key=lambda kv: kv[1], reverse=True)[:25])
        by_category["by_type"] = top_by_type
        by_category["other_types"] = other_types
        return by_category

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

        # Register the graph-global consolidation hooks (clustering + the full dreamstate cycle).
        # B-ii: register them UNCONDITIONALLY (guard only on consolidation being present) so a keeper
        # election/failover can start/stop them LIVE — the hook BODY gates on is_keeper() (see
        # _should_run_global). When is_keeper is None the body falls back to the static
        # cluster_on_full_cycle / dreamstate_on_nightly flags, so a contributor with the flag off just
        # registers a hook that immediately returns = today's behavior (byte-identical, no work).
        if getattr(memory, "consolidation", None) is not None:
            memory.consolidation.register_full_cycle_step(
                "symbol_clustering",
                self._handle_full_cycle,
            )
            memory.consolidation.register_nightly_step(
                "symbol_dreamstate",
                self._handle_nightly,
            )

        self._connected = True

        # Initialize drive system if enabled
        if config.settings.drives_enabled:
            from nmem_sym.drives import DriveAccumulator
            from nmem_sym.drive_events import drive_on
            self._drives = DriveAccumulator()
            self._drives.on_intent(self._handle_drive_intent)
            # Write concern resolutions back to nmem's curiosity queue (Phase 2).
            self._drives.on_concern_resolved(self._on_concern_resolved)
            # Loop 2e: share the emotion-adjusted conscience with the perception-time damping gate.
            self._drives.on_conscience(self._effective_conscience)
            # §7.3b: feed a dreamstate-independent cached node count as the graph half of the
            # developmental-stage signal (refreshed on its own cadence in _run_meta_arbiter; inert
            # unless drives_maturity_schedule is on).
            self._drives.on_graph_size(lambda: self._maturity_node_count)
            self._last_curiosity_sync = 0.0
            # Concern persistence (Phase 3 #3): load once on first tick, flush
            # on a debounced cadence thereafter.
            self._concerns_loaded = False
            self._last_concern_flush = 0.0
            self._last_stamp_audit = 0.0   # Loop 2f: belief-fall audit debounce
            # Integration drive intake (Phase-1): the in-repo sensory-grounding reconciler that
            # feeds cross-system orphan events. Lazily built in tick_drives; inert unless the
            # sensory DB is configured (sensory_context_enabled).
            self._sensory_reconciler = None

            # Extrinsic motivation (0.9.0): the obligation ledger competes with
            # the intrinsic drives via a meta-arbiter in tick_drives.
            if config.settings.obligations_enabled:
                from collections import deque
                from nmem_sym.extrinsic import ObligationLedger
                self._obligations = ObligationLedger()
                # Rolling record of who won each meta-arbiter cycle
                # (True = intrinsic), for the self_care_floor guarantee.
                self._winners = deque(maxlen=20)
                # Persistence (Phase 2b): load once on first tick, flush debounced.
                self._obligations_loaded = False
                self._last_obligation_flush = 0.0
                # Flush nmem's pre-attach commitment queue once, on first tick.
                self._commitments_flushed = False
                log.info("Extrinsic obligations enabled (temperament=%s)",
                         config.settings.temperament)
            # Register as the drive_emit sink so events from extract.py,
            # dreamstate.py, plasticity, self_model, schema_induction, and
            # analogy reach the accumulator. Without this, EVENT_PRESSURE_MAP
            # was decorative for everything except ltm.saved.
            drive_on(self._on_drive_event)
            log.info("Drive system enabled — scheduled triggers will be supplemented by drive pressure")

        # 0.6.0 Stage C — abductive surprise event handler.
        # Codex P2 (0.7.0 final): moved out of the `if DRIVES_ENABLED`
        # branch. Abductive generation is documented as independent
        # of drives, and HYPOTHESIS_ABDUCTIVE_ENABLED defaults to True
        # while DRIVES_ENABLED defaults to False — so the previous
        # nesting meant surprise-event handlers were silently
        # unregistered on every default deployment. hypothesis.disputed,
        # prediction.failed, and extraction.contradiction would fire
        # but no one would listen.
        #
        # The drive_emit channel is the established event bus we
        # subscribe on; that channel works regardless of whether a
        # DriveAccumulator is attached.
        if config.settings.hypothesis_abductive_enabled:
            from nmem_sym.drive_events import drive_on
            drive_on(self._on_surprise_event)
            log.info("Abductive generator wired to surprise events")

        # desire-to-communicate Stage ②: a dedicated consumer of outcome.surprising that
        # turns a surprise into a stored candidate utterance. Own switch — deliberately
        # NOT gated on the abductive flag above (different consumer of the same event).
        if config.settings.pending_utterances_enabled:
            from nmem_sym.drive_events import drive_on
            drive_on(self._on_pending_utterance_event)
            log.info("Pending-utterance consumer wired to outcome.surprising")

        # Initialize emotion system if enabled (requires drives)
        if config.settings.emotion_enabled and config.settings.drives_enabled:
            from nmem_sym.interoception import Interoceptor
            from nmem_sym.appraisal import Appraiser
            from nmem_sym.regulation import Regulator
            self._emotion = _EmotionFacade(
                Interoceptor(), Appraiser(), Regulator(),
                self._graph.pool,
                self._activation_params,  # shared — regulation modifies this
                agent_id=self._agent_id,  # scope interoception reads to this agent
            )
            log.info("Emotion system enabled")
        elif config.settings.emotion_enabled and not config.settings.drives_enabled:
            log.warning("Emotion requires drives — set NMEM_SYM_DRIVES_ENABLED=1")

        # Initialize temporal awareness if enabled (requires drives)
        if config.settings.temporal_awareness_enabled and config.settings.drives_enabled:
            from nmem_sym.temporal import TemporalAwareness
            self._temporal = TemporalAwareness()
            log.info("Temporal awareness enabled")
        elif config.settings.temporal_awareness_enabled and not config.settings.drives_enabled:
            log.warning("Temporal awareness requires drives — set NMEM_SYM_DRIVES_ENABLED=1")

        log.info(
            "SymbolBridge connected (extract=%s, cluster=%s, dreamstate=%s, curiosity=%s, drives=%s, emotion=%s)",
            self._config.extract_on_ltm_saved,
            self._config.cluster_on_full_cycle,
            self._config.dreamstate_on_nightly,
            self._config.emit_curiosity_for_hypotheses,
            config.settings.drives_enabled,
            config.settings.emotion_enabled and config.settings.drives_enabled,
        )

        # Register as nmem's cognitive backend (0.9.x): the host imposes
        # obligations through nmem — the conscious front door — and nmem forwards
        # them to us. Done LAST, after the obligation subsystem is initialized, so
        # a backend that flushes its queued commitments on attach can't drive
        # register_requestor/impose_obligation before the ledger exists. Guarded
        # so older nmem (without the hook) still works.
        if hasattr(memory, "register_cognitive_backend"):
            memory.register_cognitive_backend(self)

    # ── Plugin auto-wiring (0.4.2) ──────────────────────────

    # Maps env-var-gated plugins to their (module, class) for lazy import.
    # SymbolBridge.initialize_plugins() instantiates whichever ones are enabled.
    _PLUGIN_REGISTRY = (
        # (config_flag_name, module_path, class_name)
        ("schemas_enabled",     "nmem_sym.schema_induction", "SchemaInductionPlugin"),
        ("analogy_enabled",     "nmem_sym.analogy",          "AnalogyPlugin"),
        ("self_model_enabled",  "nmem_sym.self_model",       "SelfModelPlugin"),
        ("procedures_enabled",  "nmem_sym.procedural",       "ProceduralPlugin"),
        ("goals_enabled",       "nmem_sym.goals",            "GoalPlugin"),
    )

    async def initialize_plugins(self) -> dict[str, str]:
        """Auto-instantiate plugins whose env-var flags are set. Idempotent.

        Before 0.4.2, setting NMEM_SYM_ANALOGY_ENABLED=1 (etc.) only flipped
        an internal flag inside a plugin class that nothing in the package
        ever instantiated. Drivers had to know they also needed to manually
        construct + setup + register_dreamstate every plugin, or get silent
        no-output. This method closes the gap.

        Call once, after bridge.connect(mem). Idempotent — calling twice
        does not double-instantiate.

        Returns:
            dict of {class_name: status} where status is "wired", "skipped"
            (flag off), "error" (instantiation failed), or "already" (was
            already wired).
        """
        import importlib
        report: dict[str, str] = {}
        for flag_name, mod_path, cls_name in self._PLUGIN_REGISTRY:
            if cls_name in self._plugins:
                report[cls_name] = "already"
                continue
            if not getattr(config.settings, flag_name, False):
                report[cls_name] = "skipped"
                continue
            try:
                module = importlib.import_module(mod_path)
                plugin_cls = getattr(module, cls_name)
                plugin = plugin_cls(self._graph)
                if hasattr(plugin, "setup"):
                    await plugin.setup()
                plugin.register_dreamstate(self)
                self._plugins[cls_name] = plugin
                report[cls_name] = "wired"
                log.info("Bridge: auto-instantiated %s", cls_name)
            except Exception as e:
                report[cls_name] = "error"
                self._stats.errors_by_subsystem[f"plugin_init_{cls_name}"] = (
                    self._stats.errors_by_subsystem.get(f"plugin_init_{cls_name}", 0) + 1
                )
                log.error("Bridge: failed to wire %s (%s): %s",
                          cls_name, mod_path, e, exc_info=True)
        return report

    # ── Plugin hooks ─────────────────────────────────────────

    async def _maybe_refresh_ltp_protection(self) -> None:
        """#6 (LTP-coupled drive-decay cap): refresh the ConcernStore's decay-protection set — concern
        target-labels whose graph region is in recent PRODUCTIVE learning.

        Signal = recently-SUCCEEDED episodes (symbol_episodes.status='success' within the window), mapped
        to a graph node via the goal's source_ref->>'scope_node_id', so the labels live in the SAME
        namespace the concern targets do. RUMINATION-RESISTANT (double-gated, not an absolute guarantee):
        (1) only genuinely-SUCCESSFUL outcomes qualify — a failed/blocked/error episode (incl. a
        CORRECTLY-PREDICTED failure, which is a 'failure' episode) is excluded; (2) failure-VALENCE topic
        labels are filtered out (so 'succeeded at learning about authentication error' doesn't protect a
        failure topic). Residual leak (acceptable for a monitored, default-off, single-agent canary):
        protection is keyed by topic LABEL with no per-concern attribution, so a success under label X
        could slow decay of a DIFFERENT, failing concern that also targets X — but the modifier only
        SLOWS decay (backoff/giveup still apply), and the agent is a solo graph. (We do NOT use
        confirmed-prediction paths: a prediction is confirmed when ACCURATE, including when it correctly
        forecasts a failure, so that signal would protect rumination.)

        Throttled so the DB read stays off the per-tick hot path (decay reads the cached set each tick).
        Flag-gated; fail-SAFE — on any error OR toggle-off it CLEARS the protection (plain decay) rather
        than letting stale labels outlive their window."""
        if self._drives is None or self._drives.concerns is None:
            return
        if not config.settings.drive_decay_ltp_coupling_enabled:
            if self._ltp_protection_active:
                self._drives.concerns.set_ltp_protection([], 1.0)
                self._ltp_protection_active = False
            return
        import time as _time
        now = _time.monotonic()
        # Throttle every ATTEMPT (not just successes) so an unavailable DB isn't queried each tick.
        if self._last_ltp_refresh and (now - self._last_ltp_refresh) < _LTP_REFRESH_THROTTLE_S:
            return
        self._last_ltp_refresh = now
        try:
            rows = await self._graph.pool.fetch("""
                SELECT DISTINCT lower(n.label) AS label
                FROM symbol_episodes e
                JOIN symbol_goals g ON g.id = e.goal_id
                JOIN symbol_nodes n ON n.id = (g.source_ref->>'scope_node_id')::bigint
                WHERE e.status = 'success'
                  AND e.created_at > NOW() - make_interval(secs => $1)
                  AND g.source_ref ? 'scope_node_id'
                  AND g.source_ref->>'scope_node_id' ~ '^[0-9]+$'   -- guard the ::bigint cast (no abort)
                  AND NOT n.archived
                  -- Second rumination guard: a SUCCESSFUL episode can still be ABOUT a failure topic
                  -- (its goal's scope node = "authentication error", "inability to trace …"), which would
                  -- protect a failure-flavoured concern (e.g. the T132 auth-confab topics). Exclude
                  -- failure-valence scope labels, so only genuinely-productive TOPICS are protected.
                  AND n.label !~* '(fail|error|unable|inabilit|cannot|can''t|malformed|blocked|stuck|stall|invalid|broken|missing|lost|deficit|unresolved|incomplete|noop|dead.?end)'
                LIMIT 5000
            """, float(config.settings.drive_decay_ltp_window_s))
            labels = [r["label"] for r in rows if r["label"]]
            self._drives.concerns.set_ltp_protection(labels, config.settings.drive_decay_ltp_modifier)
            self._ltp_protection_active = True
        except Exception:  # noqa: BLE001 — fail SAFE: drop protection (plain decay) rather than keep stale
            if self._ltp_protection_active:
                self._drives.concerns.set_ltp_protection([], 1.0)
                self._ltp_protection_active = False
            log.debug("ltp decay-protection refresh failed (non-fatal) — protection cleared", exc_info=True)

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
        """Feed an event to the drive accumulator and temporal tracker (if enabled).

        Call this for every event flowing through the system.
        The accumulator adjusts internal pressure based on the event type.
        The temporal tracker records event timestamps for silence detection.
        """
        if self._drives:
            self._drives.on_event(event)
        if self._temporal:
            self._temporal.on_event(event)

    def _on_drive_event(self, event_type: str, data: dict) -> None:
        """Adapter wiring drive_emit() into feed_event().

        Registered via drive_events.drive_on() when drives are enabled.
        Lets subsystems emit pressure-bearing events without needing a
        bridge reference: they call drive_emit('extraction.triple', ...)
        and the bridge routes it into the DriveAccumulator.
        """
        # data already has 'type' set by drive_emit, but be defensive
        if config.settings.drive_event_envelope:
            # §6.1/D1: drive_emit builds a FLAT payload ({**data, 'type'}), but on_event reads
            # provenance from event['data'] — so today no drive_emit-sourced event can mint an
            # object-bound concern. Re-nest here so provenance reaches on_event. The callback's
            # event_type is authoritative (a stray 'type' inside data is dropped). Localized to
            # this adapter: the other drive_on handlers (surprise / pending-utterance) still see
            # the original flat payload, so their contract is unchanged.
            payload = {k: v for k, v in (data or {}).items() if k != 'type'}
            self.feed_event({'type': event_type, 'data': payload})
            return
        event = dict(data) if data else {}
        event.setdefault('type', event_type)
        self.feed_event(event)

    def _on_surprise_event(self, event_type: str, data: dict):
        """0.6.0 Stage C: route surprise events into abductive generation.

        Returns an awaitable for surprise-event-types (hypothesis.disputed,
        prediction.failed, extraction.contradiction) so drive_emit's
        scheduler creates a task. For all other event types, returns None
        which the scheduler ignores.

        Rate-limited via config.settings.hypothesis_abductive_max_per_hour per
        source kind to avoid an event storm spawning thousands of
        abductive hypotheses.
        """
        if not config.settings.hypothesis_abductive_enabled:
            return None
        # Map surprise event types to their abductive seed kind
        if event_type == "hypothesis.disputed":
            return self._safe("abductive_hypothesis_disputed",
                              self._trigger_abductive_for_disputed(data))
        if event_type == "prediction.failed":
            return self._safe("abductive_prediction_failed",
                              self._trigger_abductive_for_prediction_failed(data))
        if event_type == "extraction.contradiction":
            return self._safe("abductive_extraction_contradiction",
                              self._trigger_abductive_for_contradiction(data))
        return None

    def _on_pending_utterance_event(self, event_type: str, data: dict):
        """desire-to-communicate Stage ②: consume `outcome.surprising` into a stored
        candidate utterance. Returns an awaitable for that one event type so drive_emit's
        scheduler creates a task; None for everything else (ignored by the scheduler)."""
        if not config.settings.pending_utterances_enabled:
            return None
        if event_type == "outcome.surprising":
            return self._safe("pending_utterance", self._store_pending_utterance(data))
        return None

    async def _store_pending_utterance(self, data: dict) -> None:
        """Render + relevance-gate + persist the candidate utterance (see pending.py).
        Best-effort; a failure here never affects the surprise producer. Injects the graph's
        embedder (embedding relevance / utterance embedding) — falls back gracefully if absent."""
        if self._graph is None:
            return
        from .pending import consider_utterance
        embedder = getattr(self._graph, "_embedder", None)
        backends = getattr(self._graph, "vllm_backends", None) or config.settings.vllm_backends
        model = getattr(self._graph, "vllm_model", None) or config.settings.vllm_model
        await consider_utterance(self._graph.pool, data, embedder=embedder,
                                 llm=(backends, model))

    async def dispatch_pending_utterances(self, deliver, **kwargs) -> list[dict]:
        """Host entry point (Stages ③+④): deliver stored utterances worth interrupting a
        now-present recipient for. Call this when a recipient becomes reachable (presence-
        triggered, not timed). ``deliver(utterance, recipient) -> bool`` is host-supplied so
        nmem-sym stays channel-agnostic. Returns the delivered utterances; no-op without a
        graph. See dispatch.dispatch_pending."""
        if self._graph is None:
            return []
        from .dispatch import dispatch_pending
        kwargs.setdefault("embedder", getattr(self._graph, "_embedder", None))
        # Supply the LLM for compose-at-delivery (2b) the same way we do the embedder — from the
        # graph, so the host keeps calling dispatch_pending_utterances(deliver) unchanged. Inert
        # unless pending_utterance_compose_at_delivery is on.
        if "llm" not in kwargs:
            backends = getattr(self._graph, "vllm_backends", None) or config.settings.vllm_backends
            model = getattr(self._graph, "vllm_model", None) or config.settings.vllm_model
            kwargs["llm"] = (backends, model)
        delivered = await dispatch_pending(self._graph.pool, deliver, **kwargs)
        # Relational self (design §15 #2 — SOCIAL): a successful delivery is a social
        # contact → record it as evidence toward the recipient (self_relates_to). This is
        # the organic hook (unlike trust/obligation, delivery happens in-stack). Flag-gated,
        # best-effort — never perturbs delivery.
        if delivered and config.settings.relational_self_enabled:
            await self._safe("record_social_interactions",
                             self._record_social_interactions(delivered))
        return delivered

    async def _record_social_interactions(self, delivered: list) -> None:
        """Record each delivered utterance as a social interaction-event toward its
        recipient (relation self_relates_to). Owner = effective_owner; recipient display
        name resolved from the registry. Idempotent per (owner, recipient, utterance)."""
        from nmem_sym import recipients as _recips
        from nmem_sym.interaction_events import insert_event
        from nmem_sym.relational_producers import social_event_kwargs
        by_id = {r.id: r for r in _recips.get_recipients()}
        for u in delivered:
            rid = u.get("addressee")
            r = by_id.get(rid)
            kw = social_event_kwargs(
                recipient_id=rid, recipient_name=(r.name if r is not None else ""),
                utterance_id=u.get("id"), owner_agent=self.effective_owner(),
            )
            if kw is None:
                continue
            try:
                await insert_event(self._graph.pool, **kw)
            except Exception:  # noqa: BLE001 — one bad row must not drop the rest
                log.debug("record_social_interactions: insert failed (utt %s)",
                          u.get("id"), exc_info=True)

    async def record_comms_response(self, *, utterance_id: int, source: str,
                                    action_type: str, outcome_strength: float,
                                    answered: bool = True, answer_text: str | None = None) -> bool:
        """Phase 1 return-loop: close a delivered utterance with how the human's reply landed.
        The host correlates a human turn to a delivered utterance, scores it in [0,1], and
        calls this. Effects, all best-effort:
          1. mark the pending row answered|ignored + store the score (pending.record_response);
          2. learn COMMS-VALUE — fold the score into a per-`(comms:source, action_type)` EWMA
             (surprise.appraise_outcome with emit=False → no meta-surprise, just the running
             mean of how utterances from this key land), the signal dispatch reads forward;
          3. relief binds to the response — if the utterance came from a `drive:<name>` source,
             discharge that drive by the score (an ignored utterance relieves nothing);
          4. (slice 3b, ask_answer_integration) if the closed row is an ASK that was answered,
             route the reply's CONTENT into memory as an attributed claim and discharge the
             originating uncertainty — `answer_text` is the raw reply the host captured.
        Returns True iff this call actually transitioned a delivered row (so a wrapper can report a
        real success/no-op — codex); False on no-graph / already-closed / a failed update. No-op
        without a graph."""
        if self._graph is None:
            return False
        pool = self._graph.pool
        # Idempotency: only learn + relieve when THIS call actually transitioned a delivered
        # row. A duplicate/raced correlation (row already answered|ignored) returns False → we
        # skip, so comms-value can't be double-counted and the drive can't be double-relieved.
        try:
            from .pending import record_response
            transitioned = await record_response(pool, utterance_id, outcome_strength,
                                                 answered=answered)
        except Exception as e:
            log.warning("record_comms_response: pending update failed: %s", e)
            return False
        if not transitioned:
            return False
        # Guard (codex): a REQUEST-ACTION closes via record_request_result (which resolves its
        # acquisition goal WITHOUT force-discharging competence — the verified-recovery contract).
        # If a host ever misroutes a request's reply through THIS human/comms path, the drive
        # discharge below would be exactly the bare-completion competence relief that contract
        # forbids. The row is already marked terminal above; stop before discharge/integration.
        try:
            row_sa = await pool.fetchval(
                "SELECT speech_act FROM symbol_pending_utterances WHERE id = $1", utterance_id)
        except Exception:
            row_sa = None
        if row_sa == "request_action":
            return True     # it DID transition the row; just skips the comms discharge/integration
        try:
            from .surprise import appraise_outcome
            await appraise_outcome(pool, source=f"comms:{source}", action_type=action_type,
                                   actual_strength=outcome_strength, emit=False)
        except Exception as e:
            log.warning("record_comms_response: comms-value update failed: %s", e)
        # A relate is EXCLUDED here: its social-drive discharge lives in the relate branch below,
        # gated on `answered` too — an IGNORED relate scored >0 by a residual valence term must NOT
        # soothe the drive (non-instrumentality, §4c). Every other drive: source keeps its behaviour.
        if source.startswith("drive:") and outcome_strength > 0 and row_sa != "relate":
            try:
                await self.discharge_drive(source.split(":", 1)[1], outcome_strength)
            except Exception as e:
                log.warning("record_comms_response: discharge failed: %s", e)
        # 4) ASK return path (slice 3b): the payoff of an ASK is the ANSWER, not how it landed.
        # If this closed row is an answered ASK, integrate the reply as a claim + discharge the
        # originating uncertainty. Gated + best-effort → byte-identical when off / for a TELL.
        if config.settings.ask_answer_integration and answered:
            try:
                await self._integrate_ask_answer(pool, utterance_id, answer_text)
            except Exception as e:
                log.warning("record_comms_response: ASK answer-integration failed: %s", e)
        # 4b) RELATE return path (companion C2b): the person engaged, so close the RELATIONAL loop.
        # Gated on companion_outreach_enabled + `answered` — an IGNORED relate (answered=False)
        # relieves NOTHING and leaves the thread open (§4c). The score decides how much: engagement
        # (any answered reply) resolves the thread's concern + marks it addressed (stop nudging); a
        # WARM reply (score>0) additionally relieves the social drive and counts as reciprocation
        # (stamps last_reciprocated_at — a signal C3 reads, so a cold score-0 reply must NOT set it).
        if config.settings.companion_outreach_enabled and answered:
            try:
                await self._integrate_relate_reciprocation(pool, utterance_id, outcome_strength)
            except Exception as e:
                log.warning("record_comms_response: RELATE reciprocation failed: %s", e)
        return True     # this call transitioned a delivered row and ran its effects

    async def _integrate_ask_answer(self, pool, utterance_id: int, answer_text: str | None) -> None:
        """Close an answered ASK (slice 3b): if the delivered row is an ASK, route the reply's
        CONTENT into memory as an attributed source-material claim, then discharge the originating
        uncertainty (resolve the mirrored curiosity concern + resolve_curiosity). Best-effort; a
        non-ASK row is a no-op."""
        row = await pool.fetchrow(
            "SELECT speech_act, substance, text, addressee "
            "FROM symbol_pending_utterances WHERE id = $1", utterance_id)
        if row is None or row["speech_act"] != "ask":
            return
        sub = row["substance"]
        if isinstance(sub, str):
            try:
                sub = json.loads(sub)
            except (ValueError, TypeError):
                sub = {}
        sub = sub or {}
        sid = sub.get("curiosity_signal_id")
        # (a) integrate the answer's content as an attributed claim (quarantine-as-claim, §6B)
        await self._ingest_ask_answer(row["text"] or "", answer_text, row["addressee"] or "", sid)
        # (b) discharge the originating uncertainty
        if sid is not None:
            await self._discharge_ask_curiosity(int(sid))

    async def _integrate_relate_reciprocation(self, pool, utterance_id: int,
                                              outcome_strength: float) -> None:
        """Close an engaged-with RELATE (companion C2b): the caller has already confirmed the person
        replied (`answered`). Read the thread id + person from the row's substance, then:
          (a) resolve the standing `relational_thread` concern (person+thread scoped) and
          (b) mark the thread `addressed` (relationships.resolve_thread) —
        both on ANY engagement, because a reply means the loop is no longer an open nudge (§4b.2:
        resolved when "the person engaged about it"; stop nudging even a curt reply). Then, on a
        WARM reply (``outcome_strength > 0``):
          (c) discharge the `social` drive by the score (§4c: relief binds to reciprocated
              connection — a cold/dismissive reply relieves nothing),
          (d) stamp last_reciprocated_at + refund the presence budget (contact_cost) and earn
              reciprocity credit (reciprocation_ewma ↑) — the give-and-take that lets the companion
              reach into a warm relationship more freely (C3, §4b.3/§4c);
        while a COLD (answered, score-0) reply erodes the reciprocity credit (reciprocation_ewma ↓)
        but refunds nothing and is NOT counted as healthy reciprocation.
        Best-effort; a non-relate row is a no-op."""
        row = await pool.fetchrow(
            "SELECT speech_act, substance FROM symbol_pending_utterances WHERE id = $1", utterance_id)
        if row is None or row["speech_act"] != "relate":
            return
        sub = row["substance"]
        if isinstance(sub, str):
            try:
                sub = json.loads(sub)
            except (ValueError, TypeError):
                sub = {}
        sub = sub or {}
        person_ref = sub.get("person_ref")
        thread_id = sub.get("thread_id")
        if not person_ref or not thread_id:
            return
        # Canonicalise the stored ref up front: a relate minted BEFORE the person was aliased carries
        # the old key (e.g. a declared name) in its substance, but the Relationship + its standing
        # concern are now under the canonical person:<id>. Without this, the concern match below and
        # the exact-key streak-clear would target the stale key — leaving the drive un-discharged and
        # the non-response backoff running despite the reply (codex). No-op until an alias exists.
        from nmem_sym import relationships as _rel_canon
        person_ref = await _rel_canon.canonical_person_ref(
            pool, owner_agent=self.effective_owner(), ref=person_ref)
        # (a) resolve the live standing concern for this thread — person+thread scoped so one
        # person's reply never resolves another person's same-named thread. (The projection would
        # also resolve it next tick once the thread is no longer open; do it now for prompt relief.)
        if self._drives is not None and self._drives.concerns is not None:
            for c in list(self._drives.concerns.all()):
                ref = c.target_ref or {}
                if (c.drive == "social" and c.target_kind == "relational_thread"
                        and ref.get("thread_id") == thread_id and ref.get("person_ref") == person_ref):
                    self._drives.concerns.resolve(c.key, authorized=True)
        from nmem_sym import relationships, relational_budget as rb
        from datetime import datetime, timezone
        owner = self.effective_owner()
        # (b) mark the thread addressed (stop nudging — they replied).
        await relationships.resolve_thread(
            pool, owner_agent=owner, person_ref=person_ref, thread_id=thread_id)
        # C3b graceful backoff (opt-in): a reply to this relate (warm OR cold) proves the person is
        # reachable → clear the unreciprocated streak so the cadence backoff returns to baseline (§4c:
        # back off on non-response, not on a curt reply). This is the only "they engaged" signal wired
        # into the companion lane; engagement via other lanes doesn't reach here. Inert when off.
        if config.settings.drives_contract_social:
            await self._safe("social_streak_clear", relationships.clear_unreciprocated_streak(
                pool, owner_agent=owner, person_ref=person_ref))
        # §13 OUTCOME-GROUNDED LEARNING (act→observe→learn): calibrate this person's brake from how this
        # outreach — sent during a moment the brake read as `attune_read_neg`-bad — was actually received.
        # WARM (outcome_strength>0) despite a bad read → the brake over-reads them → dampen; COLD → the
        # read was right → strengthen. Keyed on the RAW read (stamped at send, efficacy-independent), a
        # slow bounded step. Gated; only fires when a fresh reading existed at send (attune_read_neg set).
        if (config.settings.companion_attunement_enabled and config.settings.companion_attune_learning_enabled):
            from nmem_sym import attunement as _attune
            try:
                read_neg = float(sub.get("attune_read_neg"))
            except (TypeError, ValueError):
                read_neg = None
            if read_neg is not None and read_neg >= _attune._EFFICACY_MIN_READ:
                lr = float(config.settings.companion_attune_learning_rate)
                # Asymmetric (safety, §13): the DOWN step (warm → dampen protection) is scaled by
                # companion_attune_dampen_ratio; the UP step (cold → restore protection) is full — it
                # takes more evidence to erode protection than to restore it (confounded signal).
                if outcome_strength > 0:
                    delta = -lr * read_neg * float(config.settings.companion_attune_dampen_ratio)
                else:
                    delta = lr * read_neg
                await self._safe("attune_learn", relationships.learn_brake_efficacy(
                    pool, owner_agent=owner, person_ref=person_ref, delta=delta,
                    floor=_attune._EFFICACY_FLOOR, cap=_attune._EFFICACY_CAP))
        # (c)+(d) reciprocity ledger + presence-budget update on the reply QUALITY (C3, §4b.3/§4c):
        # a WARM reply (score>0) relieves the drive, earns reciprocity credit, refunds the presence
        # cost, and counts as reciprocation; a COLD (answered, score-0) reply erodes the credit but
        # soothes nothing, refunds nothing, and is NOT logged as healthy reciprocation.
        rel = await relationships.get_relationship(pool, owner_agent=owner, person_ref=person_ref)
        prev_recip = rel.reciprocation_ewma if rel is not None else 0.0
        now = datetime.now(timezone.utc)
        if outcome_strength > 0:
            try:
                # T051/codex: (a) above already resolved THIS thread's concern; relieve social's
                # DIFFUSE (passive-drift) pressure by the score without a concern-selecting discharge
                # — a plain discharge would pick top(), a DIFFERENT still-open thread's concern, and
                # settle/unguard it (and on this positive-drift drive the concern-resolve alone does
                # not replace the score-based background relief that reciprocation earns).
                await self.discharge_drive("social", outcome_strength, diffuse=True)
            except Exception as e:
                log.warning("relate reciprocation: social discharge failed: %s", e)
            recovery = config.settings.companion_cost_recovery_rate
            cost_age = self._epoch_seconds(rel.contact_cost_at) if rel is not None else None
            elapsed = (now.timestamp() - cost_age) if cost_age is not None else 0.0
            decayed = rb.decay_cost(rel.contact_cost if rel is not None else 0.0, elapsed, recovery)
            new_cost = rb.recover_cost_on_reciprocation(decayed, recovery)
            # C4 intimacy pacing (§2.8): a WARM reply is a MUTUAL exchange → deepen closeness slowly,
            # paced by companion_intimacy_pacing (only warm reciprocation grows it — never one-sided
            # outreach; the composer gates disclosure on the current level, so no instant over-intimacy).
            new_intimacy = rb.deepen_intimacy(
                rel.intimacy_level if rel is not None else 0.0,
                config.settings.companion_intimacy_pacing)
            # a datetime for the TIMESTAMPTZ columns (a json/float would fail the timestamp cast).
            await relationships.upsert_relationship(
                pool, owner_agent=owner, person_ref=person_ref,
                last_reciprocated_at=now, contact_cost=new_cost, contact_cost_at=now,
                reciprocation_ewma=rb.step_reciprocation(prev_recip, 1.0),
                intimacy_level=new_intimacy)
        else:
            # Cold-but-answered: erode the reciprocity credit (one-sided warmth) AND cool the closeness
            # (§2.8 is reciprocal — a cold exchange walks intimacy back, symmetric to warm deepening);
            # leave cost/threads. Pure silence (no reply) can't reach here — the backoff spaces it out.
            new_intimacy = rb.cool_intimacy(
                rel.intimacy_level if rel is not None else 0.0,
                config.settings.companion_intimacy_pacing)
            await relationships.upsert_relationship(
                pool, owner_agent=owner, person_ref=person_ref,
                reciprocation_ewma=rb.step_reciprocation(prev_recip, 0.0),
                intimacy_level=new_intimacy)

    async def _ingest_ask_answer(self, question_text: str, answer_text: str | None,
                                 addressee: str, sid) -> None:
        """§6B quarantine-as-claim: store the human's answer as an ATTRIBUTED, UNVERIFIED claim
        — NOT ground truth. T129 axes: origin='human' (a PERSON asserted it) + grounding='inferred'
        (unverified confidence; the retired `source_material` value is gone). record_type='evidence'
        means normal consolidation decides what (if anything) graduates to belief; the source is
        named in the content + tags so provenance survives. Best-effort; no-op without a journal or
        a reply."""
        ans = (answer_text or "").strip()
        if not ans or self._memory is None or not hasattr(self._memory, "journal"):
            return
        who = addressee or "someone"
        tags = ["ask-answer", f"from:{who}"] + ([f"curiosity:{sid}"] if sid is not None else [])
        try:
            await self._memory.journal.add(
                agent_id=self.effective_owner(),
                entry_type="ask_answer",
                title=f"Answer from {who}",
                content=f"I asked: {question_text}\n{who} answered: {ans}",
                record_type="evidence",        # a claim from someone, not a confirmed fact
                origin="human",                # T129 provenance: a person asserted it
                grounding="inferred",          # unverified confidence — consolidation may graduate it
                tags=tags,
            )
            log.info("ASK answer integrated as a claim (from %s, curiosity #%s)", who, sid)
        except Exception as e:
            log.debug("ASK answer-integration: journal.add failed: %s", e)

    async def _discharge_ask_curiosity(self, sid: int) -> None:
        """Discharge the uncertainty an answered ASK was raised to resolve (design decision #3):
        resolve the mirrored curiosity concern(s) for this signal (removing their pressure so the
        uncertainty stops re-firing) and write resolve_curiosity back to nmem. Idempotent — a
        second call, or a signal already resolved/evicted, is a no-op."""
        if self._drives is not None and self._drives.concerns is not None:
            for c in list(self._drives.concerns.all()):
                if (c.target_ref or {}).get("curiosity_signal_id") == sid:
                    self._drives.concerns.clear_acting(c.key)
                    self._drives.concerns.resolve(c.key, authorized=True)
        if self._memory is not None and hasattr(self._memory, "cognitive"):
            try:
                await self._memory.cognitive.resolve_curiosity(
                    sid, outcome="answered", resolved_by="nmem-sym")
                log.info("ASK answered → curiosity signal #%s resolved", sid)
            except Exception as e:
                log.debug("ASK discharge: resolve_curiosity write-back failed for #%s: %s", sid, e)

    async def record_request_result(self, *, utterance_id: int, capability: str, ok: bool) -> None:
        """Close a delegated REQUEST-ACTION on its TaskResult (§5b honest closure). Marks the
        request row terminal and, on SUCCESS, resolves the acquisition goal(s) that raised it — the
        objective ('Acquire capability: X') is genuinely achieved once a peer provisioned it.

        Deliberately does NOT discharge the competence drive: the competence concern is a
        VERIFIED-RECOVERY contract (it discharges only when the now-available capability is
        RE-EXERCISED and its success stat recovers), so relieving it on a bare task-completion
        boolean would be exactly the dishonest discharge the contract forbids. Resolving the goal
        closes the loop's durable object; competence recovers on its own terms. Best-effort — no
        graph is a no-op; a failed task leaves the acquisition goal parked (still not acquired)."""
        if self._graph is None:
            return
        from .pending import record_response
        try:
            await record_response(self._graph.pool, utterance_id, 1.0 if ok else 0.0, answered=ok)
        except Exception as e:
            log.warning("record_request_result: row update failed for #%s: %s", utterance_id, e)
        if ok and (capability or "").strip():
            await self._resolve_acquisition_goals(capability.strip())

    async def _resolve_acquisition_goals(self, capability: str) -> None:
        """Resolve the still-live acquisition goal(s) whose provisioning a peer just completed — the
        'Acquire capability: X' objective is achieved. credit_procedures=False: a peer provisioned
        it, so this is NOT the agent's own actuator outcome and must not train A2 utility-plasticity
        (mirrors the orphan reaper). Owner-scoped + best-effort."""
        pool = self._graph.pool
        owner = self.effective_owner()
        try:
            rows = await pool.fetch(
                "SELECT id FROM symbol_goals WHERE source_type='acquisition' "
                "AND status IN ('pending','active','decomposed','pursuing') "
                "AND ($2::text='' OR owner_agent=$2) "
                "AND (source_ref->>'for_capability' = $1 OR source_ref->>'capability' = $1)",
                capability, owner or "")
        except Exception as e:
            log.debug("request closure: acquisition-goal lookup failed for %r: %s", capability, e)
            return
        from .goals import resolve_goal
        for r in rows:
            try:
                await resolve_goal(pool, r["id"], "achieved",
                                   credit_procedures=False, owner_agent=(owner or None))
                log.info("REQUEST completed → acquisition goal #%s (%r) achieved", r["id"], capability)
            except Exception as e:
                log.debug("request closure: resolve_goal #%s failed: %s", r["id"], e)

    async def _trigger_abductive_for_disputed(self, data: dict) -> None:
        """Fetch the disputed hypothesis, run causal activation from it,
        generate abductive hypotheses about why the disputed claim
        didn't hold up to observation."""
        hyp_id = data.get("hypothesis_id")
        if hyp_id is None:
            return
        if not await self._abductive_within_rate_limit("hypothesis_disputed"):
            return
        pool = self._graph.pool
        row = await pool.fetchrow(
            "SELECT description, domain_context FROM symbol_hypotheses "
            "WHERE id = $1",
            hyp_id,
        )
        if not row:
            return
        description = row["description"] or ""
        if not description:
            return
        observation = {
            "kind": "hypothesis_disputed",
            "hypothesis_id": hyp_id,
            "description": f"The claim '{description}' was disputed by observation",
        }
        await self._run_abductive(observation, row["domain_context"])

    async def _trigger_abductive_for_prediction_failed(self, data: dict) -> None:
        """Fetch the failed prediction, generate abductive causes for
        why the predicted outcome didn't materialise."""
        pred_id = data.get("prediction_id")
        if pred_id is None:
            return
        if not await self._abductive_within_rate_limit("prediction_failed"):
            return
        pool = self._graph.pool
        row = await pool.fetchrow(
            "SELECT action_description, outcome_label "
            "FROM symbol_predictions WHERE id = $1",
            pred_id,
        )
        if not row:
            return
        action = row["action_description"] or ""
        outcome = row["outcome_label"] or ""
        if not action and not outcome:
            return
        observation = {
            "kind": "prediction_failed",
            "prediction_id": pred_id,
            "description": (
                f"Predicted '{outcome}' would follow from '{action}', "
                f"but observation refuted it"
            ),
        }
        await self._run_abductive(observation, None)

    async def _trigger_abductive_for_contradiction(self, data: dict) -> None:
        """An extraction proposed an edge contradicting an existing one.
        Generate abductive hypotheses about conditions under which each
        polarity holds — propose causes that would explain the
        contradiction."""
        if not await self._abductive_within_rate_limit("extraction_contradiction"):
            return
        a_label = data.get("subject_label", "")
        b_label = data.get("object_label", "")
        new_edge = data.get("new_edge_type", "")
        existing_edge = data.get("existing_edge_type", "")
        observation = {
            "kind": "extraction_contradiction",
            "triple_a_id": data.get("new_edge_id"),
            "triple_b_id": data.get("existing_edge_id"),
            "description": (
                f"Extraction produced '{a_label} {new_edge} {b_label}' but "
                f"graph already has '{a_label} {existing_edge} {b_label}' "
                f"— what conditions distinguish the two?"
            ),
        }
        await self._run_abductive(observation, None)

    async def _abductive_within_rate_limit(self, source_kind: str) -> bool:
        """Return True if we can generate another abductive for this
        source kind, False if we're over the per-hour rate limit."""
        from nmem_sym.hypothesis import count_recent_abductive
        recent = await count_recent_abductive(self._graph.pool, source_kind)
        if recent >= config.settings.hypothesis_abductive_max_per_hour:
            log.info(
                "Abductive rate limit hit for source '%s' (%d >= %d/hour) "
                "— skipping this trigger",
                source_kind, recent, config.settings.hypothesis_abductive_max_per_hour,
            )
            return False
        return True

    async def propose_belief_hypothesis(self, statement: str, *, source: str = "chat",
                                        seed_query: str | None = None) -> int | None:
        """T129 P3 — route a model-generated WORLD/CAUSAL belief (an UNSUPPORTED claim the
        output accuracy gate flagged in a reply) into the hypothesis engine as a
        ``speculative`` row, so it is actively verified — confirming/refuting LTM evidence
        accrued across dreamstate cycles → ``grounded``/``disputed`` at N=3, or expired if
        never evidenced by its horizon — instead of being written as an inert (P1-capped)
        ``inferred`` fact. This is the "the model proposes a belief → the system verifies"
        loop the chat lane previously bypassed.

        Deduped against an equivalent open (``speculative``) or already-borne-out
        (``grounded``) hypothesis, so a claim the agent keeps repeating is not proposed
        twice (the goal-runaway lesson). Storing a hypothesis mutates the SHARED
        world-model, so it is keeper-gated exactly like abductive generation. Fail-open:
        returns the hypothesis id (new or existing), or None (unavailable / not keeper /
        failed). The HOST decides WHEN to call this (NMEM_HYPOTHESIS_FROM_CHAT_ENABLED)."""
        statement = (statement or "").strip()
        if not statement or self._graph is None:
            return None
        # Storing a hypothesis mutates the shared world-model → keeper-only (as _run_abductive).
        if not self._keeper_permits_global():
            return None
        pool = self._graph.pool
        # Normalise for dedup: collapse whitespace runs, lowercase, strip trailing
        # punctuation — so wording/punctuation drift across turns ("…is shared." vs
        # "…is shared") doesn't slip a duplicate past the check. Mirrors nmem.accuracy._norm.
        norm = " ".join(statement.split()).lower().rstrip(".!?,;: ")
        try:
            # Atomic check-then-insert. There is NO unique constraint on description, so a
            # bare SELECT-then-INSERT would race two identical rows in under concurrent turns
            # (the goal-runaway class). A transaction-scoped advisory lock keyed on the
            # normalised claim serialises concurrent proposals of the SAME belief; the INSERT
            # runs on the SAME connection inside that lock, so the dedup guarantee holds
            # without needing a schema migration.
            async with pool.acquire() as conn:
                # READ COMMITTED (the PG default) is load-bearing here: the post-lock SELECT
                # must take a fresh snapshot so the waiter sees the first txn's committed row.
                async with conn.transaction():
                    await conn.execute("SELECT pg_advisory_xact_lock(hashtext($1))", norm)
                    existing = await conn.fetchval(
                        "SELECT id FROM symbol_hypotheses WHERE regexp_replace("
                        "btrim(regexp_replace(lower(description), '[[:space:]]+', ' ', 'g')), "
                        "'[.!?,;: ]+$', '') = $1 "
                        "AND status IN ('speculative', 'grounded') ORDER BY id LIMIT 1",
                        norm)
                    if existing is not None:
                        return int(existing)
                    from nmem_sym.hypothesis import (
                        HypothesisCandidate, store_hypotheses, _normalise_test_predicate)
                    # A FALSIFIABLE ltm-observation test: accrue confirming evidence FOR the
                    # claim and refuting evidence AGAINST it; windowed with a horizon so an
                    # unevidenced belief expires rather than living forever as speculative.
                    predicate = _normalise_test_predicate(
                        {"kind": "ltm_observation", "watch_for": statement, "polarity": "confirms",
                         "temporal_scope": "windowed", "horizon_days": 30,
                         "refute_when": f"an observation contradicting: {statement}"},
                        fallback_anchors=[], fallback_watch_for=statement)
                    cand = HypothesisCandidate(
                        path_node_ids=[], path_labels=[], path_edge_types=[], path_edge_ids=[],
                        hop_count=0, description=statement, hypothesis_type="chat_belief",
                        seed_query=(seed_query or f"{source} reply"), domain=self._graph.domain,
                        confidence=0.2, plausibility=0.5, novelty_score=0.0,
                        test_predicate=predicate)
                    # INSERT on `conn` (not the pool) so it commits inside this locked txn.
                    ids = await store_hypotheses(conn, [cand])
                    if ids:
                        log.info("P3: proposed chat belief as speculative hypothesis #%s: %s",
                                 ids[0], statement[:120])
                        return int(ids[0])
                    return None
        except Exception:  # noqa: BLE001 — belief routing is additive; never raises to the host
            log.warning("propose_belief_hypothesis failed (non-fatal)", exc_info=True)
            return None

    async def _run_abductive(
        self, observation: dict, domain_hint: str | None,
    ) -> None:
        """Common epilogue: activate from the observation's text, hand
        off to the abductive generator. LLM access via the bridge's
        configured vLLM backends (same as dreamstate's hypothesis cascade).
        """
        # B-ii: the single sink for ALL abductive hypothesis generation (event-triggered via the
        # _trigger_abductive_for_* handlers AND drive-verify). Storing abductive hypotheses mutates
        # the SHARED world-model → keeper-only. is_keeper=None → proceeds (isolated/legacy).
        if not self._keeper_permits_global():
            return
        import httpx
        from nmem_sym.activation import spread_activation, ActivationParams
        from nmem_sym.hypothesis import generate_abductive_hypotheses

        domain = domain_hint or self._graph.domain

        text = observation.get("description") or ""
        if not text:
            return

        try:
            emb = self._graph._embedder.embed(text)
        except Exception:
            return

        # Causal-filtered, interventional activation: we want candidate
        # causes, not topological neighbours, and the do-operator cuts
        # confounded seeds so the LLM sees a cleaner candidate list.
        params = ActivationParams(
            max_hops=3,
            decay_factor=0.7,
            max_activated_nodes=30,
            timeout_ms=500,
            threshold_scale=0.7,
            edge_type_filter=frozenset(config.CAUSAL_EDGE_TYPES),
            interventional=True,
        )

        try:
            activation_result = await spread_activation(
                self._graph.pool, emb, text, params=params,
            )
        except Exception as e:
            log.warning("Abductive: activation failed: %s", e)
            return

        backends = getattr(self._graph, "vllm_backends", None) or []
        model = getattr(self._graph, "vllm_model", None)
        if not backends or not model:
            log.debug(
                "Abductive: no vLLM backends configured — skipping LLM step"
            )
            return

        backend_url = backends[0]  # bridge could round-robin if it
                                    # gets storm-loaded; ok for now
        async with httpx.AsyncClient(
            limits=httpx.Limits(max_connections=2, max_keepalive_connections=2),
        ) as client:
            stored = await generate_abductive_hypotheses(
                self._graph.pool, activation_result, observation,
                client=client, backend_url=backend_url, model=model,
                domain=domain,
            )
        if stored:
            self._stats.last_dreamstate_at = datetime.now(timezone.utc)
            log.info(
                "Abductive: %d candidate causes stored for surprise '%s'",
                len(stored), observation.get("kind"),
            )

    def min_maintenance_interval(self, default: float = 300.0) -> float:
        """The shortest cadence of the time-based maintenance :meth:`tick_drives` also
        performs — temporal awareness, curiosity mirroring, concern persistence. An
        event-mode driver loop must cap its sleep at this so that maintenance isn't
        starved during quiet periods. Returns ``default`` when none is enabled.

        T102: also honors the operator knob ``drive_min_maintenance_interval_s`` as an explicit upper
        bound on the sleep, so BOTH event-mode loops (the MCP ``_drive_tick_loop`` and the host
        runtime ``_drive_loop``) respect the configured maximum — a small value forces more frequent
        guaranteed maintenance regardless of subsystem cadences."""
        caps = [default, config.settings.drive_min_maintenance_interval_s]
        if self._temporal is not None:
            caps.append(config.settings.temporal_check_interval_s)
        concerns_on = self._drives is not None and self._drives.concerns is not None
        if concerns_on and config.settings.curiosity_concerns_enabled:
            caps.append(config.settings.curiosity_sync_interval)
        if concerns_on and config.settings.concern_persistence_enabled:
            caps.append(config.settings.concern_persist_interval)
        if self._obligations is not None:
            # The obligation ledger must be tick()'d periodically to catch deadlines /
            # grace / breaches, so the event loop can't sleep longer than this fixed
            # cadence (seconds). Not env-tunable — there's no config field for it.
            caps.append(30.0)
        return min(caps)

    async def discharge_drive(self, drive_name: str, outcome_strength: float = 1.0,
                              *, concern_key: str | None = None, goal_id: int | None = None,
                              diffuse: bool = False) -> bool:
        """Host-facing A1 honest discharge: report that the host performed the REAL
        outward work a drive was pressing for (e.g. the host ran a real web_research for the
        integration/ground_sensory drive) so the drive discharges proportionally to what
        was achieved. With NMEM_SYM_DRIVES_HONEST_DISCHARGE on, the bridge's built-in
        outward-intent handlers retain the pressure (report strength 0.0), so this host
        report is the ONLY real relief — closing drive → real action → honest discharge.

        A6: pass `concern_key` (from the dispatched intent's context['target']['key']) so the
        completion settles and unguards the EXACT concern that was dispatched — robust to a
        higher-pressure concern arriving for the same drive meanwhile. Omit it for the legacy
        top()-concern behaviour (which then leaves any in-flight guard to the acting-timeout).

        T051: the host goal-pursuit path knows the completed GOAL id but not the concern. Pass
        `goal_id` and (when concern_key isn't given) the concern the goal was minted for is
        resolved from `symbol_goals.source_ref->>'target_key'` (set by create_goal_from_intent)
        so a goal completion settles the RIGHT concern instead of top()'s current-highest.

        `diffuse=True` relieves ONLY the drive's diffuse (passive-drift) scalar and never selects a
        concern — for a caller that already settled its own concern and wants the background relief
        without a concern-selecting discharge misdirecting it to an unrelated top() concern (the
        warm-relate-reply social relief; T051/codex). It ignores concern_key/goal_id.

        No-op returning False if the drive system isn't running or the drive is unknown.
        See DriveAccumulator.discharge for the semantics (incl. concern-backed relief)."""
        if self._drives is None:
            return False
        if not diffuse and concern_key is None and goal_id is not None and self._graph is not None:
            try:
                concern_key = await self._graph.pool.fetchval(
                    "SELECT source_ref->>'target_key' FROM symbol_goals WHERE id = $1", goal_id)
            except Exception as e:  # best-effort — fall back to top()-concern discharge
                log.debug("discharge_drive: target_key lookup failed for goal %s: %s", goal_id, e)
        return await self._drives.discharge(
            drive_name, outcome_strength=outcome_strength, concern_key=concern_key, diffuse=diffuse)

    async def relax_drive(self, drive_name: str, outcome_strength: float = 1.0,
                          *, concern_key: str | None = None, goal_id: int | None = None,
                          diffuse: bool = True) -> bool:
        """NON-CREDIT counterpart to discharge_drive: relax a drive's pressure WITHOUT crediting
        genuine work (no maturity/`genuine_discharges`/EWMA bump — see DriveAccumulator.relax). For
        pressure that should relax though no real outward work happened: a give-up/shelve's 'phantom
        limb' pressure (B1), or softening a chronically-pinned host-actuated drive. Mirrors
        discharge_drive's goal_id→concern_key resolution (skipped for the default diffuse path).
        Fail-open: no-op False if the drive system isn't running / the drive is unknown."""
        if self._drives is None:
            return False
        if not diffuse and concern_key is None and goal_id is not None and self._graph is not None:
            try:
                concern_key = await self._graph.pool.fetchval(
                    "SELECT source_ref->>'target_key' FROM symbol_goals WHERE id = $1", goal_id)
            except Exception as e:  # best-effort — fall back to top()-concern relief
                log.debug("relax_drive: target_key lookup failed for goal %s: %s", goal_id, e)
        return await self._drives.relax(
            drive_name, outcome_strength=outcome_strength, concern_key=concern_key, diffuse=diffuse)

    async def goal_map(self, *, limit: int = 20, match: str | None = None) -> dict:
        """T128: a real-time map of the agent's OWN active intentions — the read substrate for the
        `my_goals` tool AND the goal-admission gate (so neither has to guess at goal state —
        'else I'm navigating my own mind through a fog'). Owner-scoped, READ-ONLY, fail-open ({} on
        error / no graph).

        Returns:
          - ``quests``: open TOP-LEVEL goals (parent_id IS NULL), each with its attempt count (open +
            terminal children) and failed-child count — so a caller sees 'quest X: 40 attempts, 28
            failed' at a glance. Ordered by attempts desc (the obsessions surface first). Quest roots
            (T128 slice 1 ``is_quest_root``) are flagged.
          - ``graveyard``: topics already GIVEN UP (T123 ``symbol_giveup_topics``) — what NOT to re-mint.
          - ``totals``: active-goal + quest counts for a quick sense of load.
          - ``matches``: when ``match`` is given, the INDIVIDUAL active goals (top-level AND children,
            which the quest view aggregates away) whose objective contains the keyword — with ids, so
            the caller can find and retire a specific batch (e.g. all the 'lesswrong' fetch pursuits)
            that the quest overview alone can't reach.
        """
        if self._graph is None:
            return {}
        owner = self.effective_owner() or ""
        pool = self._graph.pool
        out: dict = {"quests": [], "graveyard": [], "totals": {}}
        try:
            rows = await pool.fetch(
                """
                SELECT g.id, g.objective, g.status, g.plan_state, g.priority,
                       COALESCE((g.source_ref->>'is_quest_root')::bool, false) AS is_quest_root,
                       round((extract(epoch FROM (now() - g.created_at)) / 86400.0)::numeric, 1) AS age_days,
                       (SELECT count(*) FROM symbol_goals c WHERE c.parent_id = g.id) AS attempts,
                       (SELECT count(*) FROM symbol_goals c
                          WHERE c.parent_id = g.id AND c.status = 'failed') AS failed
                FROM symbol_goals g
                WHERE g.parent_id IS NULL
                  AND g.status NOT IN ('achieved', 'failed', 'abandoned')
                  AND ($1 = '' OR g.owner_agent = $1)
                ORDER BY attempts DESC, g.priority DESC, g.id DESC
                LIMIT $2
                """,
                owner, int(max(1, min(100, limit))),
            )
            out["quests"] = [
                {"id": r["id"], "objective": (r["objective"] or "")[:200], "status": r["status"],
                 "plan_state": r["plan_state"], "priority": round(float(r["priority"] or 0.0), 2),
                 "attempts": int(r["attempts"]), "failed": int(r["failed"]),
                 "age_days": float(r["age_days"] or 0.0), "is_quest_root": bool(r["is_quest_root"])}
                for r in rows]
        except Exception as e:  # noqa: BLE001 — read map is best-effort; never raise into a tool/gate
            log.debug("goal_map: quest query failed: %s", e)
        try:
            from nmem_sym import giveup as _giveup
            gy = await _giveup.active_giveups(pool, owner=owner)
            out["graveyard"] = [
                {"boundary": g.get("boundary_key"),
                 "topic": (g.get("representative_objective") or "")[:120],
                 "seen": g.get("seen_count")}
                for g in (gy or [])][:limit]
        except Exception as e:  # noqa: BLE001
            log.debug("goal_map: graveyard query failed: %s", e)
        try:
            trow = await pool.fetchrow(
                """
                SELECT count(*) AS active,
                       count(*) FILTER (WHERE parent_id IS NULL) AS quests
                FROM symbol_goals
                WHERE status NOT IN ('achieved', 'failed', 'abandoned')
                  AND ($1 = '' OR owner_agent = $1)
                """,
                owner,
            )
            if trow is not None:
                out["totals"] = {"active_goals": int(trow["active"]),
                                 "open_quests": int(trow["quests"]),
                                 "given_up_topics": len(out["graveyard"])}
        except Exception as e:  # noqa: BLE001
            log.debug("goal_map: totals query failed: %s", e)
        # Keyword drill-down: the INDIVIDUAL active goals (top-level AND children) whose objective
        # contains `match` — the level the quest view aggregates away, so a caller can find + retire
        # a specific batch it otherwise can't see. Bounded generously (the point is to see them all).
        if match:
            try:
                mrows = await pool.fetch(
                    """
                    SELECT g.id, g.objective, g.status, g.parent_id,
                           COALESCE((g.source_ref->>'is_quest_root')::bool, false) AS is_quest_root
                    FROM symbol_goals g
                    WHERE g.status NOT IN ('achieved', 'failed', 'abandoned')
                      AND ($1 = '' OR g.owner_agent = $1)
                      AND g.objective ILIKE '%' || $2 || '%'
                    ORDER BY (g.parent_id IS NULL) DESC, g.priority DESC, g.id DESC
                    LIMIT $3
                    """,
                    owner, match, int(min(200, max(100, limit))),
                )
                out["matches"] = [
                    {"id": r["id"], "objective": (r["objective"] or "")[:160], "status": r["status"],
                     "parent_id": r["parent_id"], "is_quest_root": bool(r["is_quest_root"])}
                    for r in mrows]
            except Exception as e:  # noqa: BLE001
                log.debug("goal_map: match query failed: %s", e)
        return out

    async def manage_goal(self, *, action: str, goal_id: int, reason: str = "",
                          priority: float | None = None, note: str = "",
                          cascade: bool = True) -> dict:
        """T128: agent-invoked goal MANAGEMENT — the write half of the goal tool, so a steer like
        "stop chasing X" becomes a real state change (chat steers alone don't retire autonomous
        goals — the T123 gap). Owner-scoped, PROVENANCE-routed (reversible/audited, never a raw
        delete), PROTECTED-set guarded. Returns ``{ok, message}``; fail-open (never raises).

        Actions:
          - ``abandon``     — resolve the goal 'abandoned' (no A2 credit); with ``cascade`` also
                              abandons its open children. Blocked on a protected goal.
          - ``give_up``     — abandon AND wall the topic (T123 symbol_giveup_topics) so the producer
                              stops re-minting it. Falls back to abandon if the goal has no topic
                              anchor. Blocked on a protected goal.
          - ``reprioritize``— set ``priority`` (allowed on any goal, incl. protected).
          - ``annotate``    — attach a ``note`` to source_ref (allowed on any goal).
          - ``mark_done``   — resolve 'achieved' WITHOUT crediting procedures (so a self-asserted
                              completion never trains the reward/maturity signal). Blocked on a
                              protected goal.

        PROTECTED SET (never abandon/give_up/mark_done): a HOLD/PROTECT undertaking
        (source_ref.frame='PROTECT' — the "keep the vault PIN safe" class) or an imposed obligation
        (source_type='obligation'). Reprioritize/annotate are always allowed."""
        if self._graph is None:
            return {"ok": False, "message": "no goal system running"}
        owner = self.effective_owner() or ""
        if not owner:
            # NEVER mutate on an unscoped owner: the SQL uses ($2='' OR owner_agent=$2), so an empty
            # owner matches EVERY row → on a shared graph a write would reach other agents' goals
            # (Codex). Isolation is mandatory for a mutation. (goal_map, read-only, may stay unscoped.)
            return {"ok": False, "message": "goal management needs an owner scope"}
        pool = self._graph.pool
        act = (action or "").strip().lower()
        try:
            row = await pool.fetchrow(
                "SELECT id, objective, status, source_type, parent_id, source_ref "
                "FROM symbol_goals WHERE id = $1 AND owner_agent = $2",
                int(goal_id), owner)
        except Exception as e:  # noqa: BLE001
            log.warning("manage_goal: lookup failed for #%s: %s", goal_id, e)
            return {"ok": False, "message": f"couldn't read goal #{goal_id}"}
        if row is None:
            return {"ok": False, "message": f"goal #{goal_id} not found (or not yours)"}
        sref = row["source_ref"]
        if isinstance(sref, str):
            try:
                sref = json.loads(sref) if sref else {}
            except (ValueError, TypeError):
                sref = {}
        if not isinstance(sref, dict):   # a non-object JSONB (e.g. a bare list) → treat as no metadata
            sref = {}
        protected = (sref.get("frame") == "PROTECT" or row["source_type"] == "obligation")
        is_open = row["status"] not in ('achieved', 'failed', 'abandoned')
        objective = (row["objective"] or "")[:80]
        from nmem_sym import goals as _goals

        async def _stamp(extra: dict) -> bool:
            # Record provenance on source_ref (auditable / recoverable) — merge, don't clobber.
            # Returns whether the write landed (so annotate can report honestly — Codex).
            try:
                await pool.execute(
                    "UPDATE symbol_goals SET source_ref = "
                    "jsonb_set(COALESCE(source_ref,'{}'::jsonb), '{managed}', $2::jsonb), "
                    "updated_at = now() WHERE id = $1",
                    int(goal_id), json.dumps({"action": act, "reason": (reason or "")[:300], **extra}))
                return True
            except Exception as e:  # noqa: BLE001 — provenance is best-effort
                log.debug("manage_goal: provenance stamp failed: %s", e)
                return False

        try:
            if act == "reprioritize":
                if priority is None:
                    return {"ok": False, "message": "reprioritize needs a priority (0.0-2.0)"}
                pri = max(0.0, min(2.0, float(priority)))
                await pool.execute(
                    "UPDATE symbol_goals SET priority = $2, updated_at = now() WHERE id = $1",
                    int(goal_id), pri)
                await _stamp({"priority": pri})
                await viz_emit("goal.managed", {"action": act, "goal_id": goal_id, "priority": pri})
                return {"ok": True, "message": f"reprioritized #{goal_id} to {pri:.2f}"}

            if act == "annotate":
                if not (note or "").strip():
                    return {"ok": False, "message": "annotate needs a note"}
                if not await _stamp({"note": note.strip()[:500]}):
                    return {"ok": False, "message": f"couldn't write the note on #{goal_id}"}
                await viz_emit("goal.managed", {"action": act, "goal_id": goal_id})
                return {"ok": True, "message": f"noted on #{goal_id}"}

            if act in ("abandon", "give_up"):
                # (mark_done deliberately NOT offered: resolving 'achieved' propagates UP and would
                #  train ancestor procedures despite credit_procedures=False — Codex. Deferred.)
                if protected:
                    kind = "obligation" if row["source_type"] == "obligation" else "hold/protect promise"
                    return {"ok": False, "message":
                            f"#{goal_id} is a protected {kind} — reprioritize or annotate it, don't {act}"}
                if not is_open:
                    # Don't cascade/wall behind a no-op: resolve_goal's status guard would silently
                    # skip an already-terminal goal, yet we'd still abandon its children + install a
                    # wall and claim success (Codex). Refuse up front.
                    return {"ok": False, "message": f"#{goal_id} is already {row['status']} — nothing to {act}"}
                # ATOMIC CLAIM: flip to abandoned ONLY if still open, and gate everything downstream on
                # whether THIS statement changed the row (RETURNING id). A concurrent terminalization —
                # achieved OR abandoned by another path between our lookup and here — leaves no row to
                # claim, so we never wall the topic or cascade behind a resolution we didn't cause
                # (Codex P2). Mirrors resolve_goal's abandon effects (status + executing→failed +
                # resolved_at); A2 is untouched (abandon never rewards); procedure_ids preserved.
                claimed = await pool.fetchrow(
                    "UPDATE symbol_goals SET status = 'abandoned', "
                    "plan_state = CASE WHEN plan_state = 'executing' THEN 'failed' ELSE plan_state END, "
                    "resolved_at = now(), updated_at = now() "
                    "WHERE id = $1 AND owner_agent = $2 "
                    "AND status IN ('pending','active','decomposed','pursuing') RETURNING id",
                    int(goal_id), owner)
                if claimed is None:
                    now_status = await pool.fetchval(
                        "SELECT status FROM symbol_goals WHERE id = $1 AND owner_agent = $2",
                        int(goal_id), owner)
                    return {"ok": False, "message":
                            f"#{goal_id} was resolved concurrently ({now_status}) — nothing to {act}"}
                # Bucket 5 Phase 1 — SHADOW ONLY: manage_goal abandons/gives-up DIRECTLY (its own
                # atomic claim, not via resolve_goal), so record the close here too or this closure
                # path is invisible to the shadow. Fire-and-forget, gated, fail-open — never affects
                # the abandon. OFF (default) → never runs.
                if config.settings.goal_completion_shadow:
                    try:
                        from nmem_sym import goal_completion_shadow as _gcs
                        _gcs.schedule_resolution_shadow(
                            pool, int(goal_id), "abandoned", closure_path=_gcs.DIRECT,
                            owner_scope=owner)
                    except Exception as e:  # noqa: BLE001 — the observer must NEVER affect the abandon
                        log.debug("manage_goal: goal resolution shadow schedule failed (ignored): %s", e)
                if config.settings.goal_contracts_shadow:
                    try:
                        from nmem_sym import goal_contract_shadow as _gct
                        _gct.schedule_contract_shadow(
                            pool, int(goal_id), "abandoned", closure_path="direct", owner_scope=owner)
                    except Exception as e:  # noqa: BLE001 — the observer must NEVER affect the abandon
                        log.debug("manage_goal: goal contract shadow schedule failed (ignored): %s", e)
                # Propagate to a parent (update_goal_progress is guarded against auto-resolving a
                # protected / quest-root ancestor).
                if row["parent_id"] is not None:
                    try:
                        await _goals.update_goal_progress(pool, int(row["parent_id"]), owner_agent=owner)
                    except Exception as e:  # noqa: BLE001 — propagation is best-effort
                        log.debug("manage_goal: parent propagation failed: %s", e)
                # give_up: NOW wall the topic (only after the abandon is confirmed ours) so the
                # producer stops re-minting it.
                walled, wall_attempted = False, False
                if act == "give_up":
                    temb = sref.get("target_emb")
                    if temb:
                        wall_attempted = True
                        try:
                            from nmem_sym import giveup as _giveup
                            ttl = int(getattr(config.settings, "capability_giveup_ttl_days", 30) or 30)
                            walled = await _giveup.record_giveup_topic(
                                pool, owner=owner, boundary_key=f"manual_giveup:{goal_id}",
                                topic_emb=temb, objective=(row["objective"] or ""), ttl_days=ttl)
                        except Exception as e:  # noqa: BLE001 — walling is best-effort
                            log.debug("manage_goal: give_up topic record failed: %s", e)
                await _stamp({"walled": walled})
                # Cascade to open children — but NOT protected ones (don't retire a hold/obligation
                # descendant, Codex) and NOT in-flight 'pursuing' ones (a raw status flip would skip
                # resolve_goal's executing→terminal transition; let a running attempt finish).
                n_children = 0
                if cascade:
                    try:
                        res = await pool.execute(
                            "UPDATE symbol_goals SET status = 'abandoned', "
                            "source_ref = jsonb_set(COALESCE(source_ref,'{}'::jsonb), '{managed}', "
                            "$3::jsonb), resolved_at = now(), updated_at = now() "
                            "WHERE parent_id = $1 AND owner_agent = $2 "
                            "AND status IN ('pending','active','decomposed') "
                            "AND source_ref->>'frame' IS DISTINCT FROM 'PROTECT' "
                            "AND source_type <> 'obligation'",
                            int(goal_id), owner,
                            json.dumps({"action": "abandon", "reason": f"parent #{goal_id} {act}"}))
                        n_children = int((res or "UPDATE 0").split()[-1])   # 'UPDATE N'
                    except Exception as e:  # noqa: BLE001 — cascade is best-effort
                        log.debug("manage_goal: cascade failed: %s", e)
                await viz_emit("goal.managed",
                               {"action": act, "goal_id": goal_id, "walled": walled,
                                "children_abandoned": n_children})
                msg = f"{'gave up on' if act == 'give_up' else 'abandoned'} #{goal_id}: {objective}"
                if n_children:
                    msg += f" (+{n_children} open attempt{'s' if n_children != 1 else ''})"
                if act == "give_up":
                    if walled:
                        msg += " — recorded a give-up on the topic (suppresses re-mints while it holds)"
                    elif wall_attempted:
                        msg += " (topic-wall write didn't land; the abandon still stands)"
                    else:
                        msg += " (no topic anchor to wall — just abandoned)"
                return {"ok": True, "message": msg}

            return {"ok": False, "message":
                    f"unknown action '{action}' (use abandon/give_up/reprioritize/annotate)"}
        except Exception as e:  # noqa: BLE001 — a management op must never raise into a tool/gate
            log.warning("manage_goal(%s, #%s) failed: %s", act, goal_id, e, exc_info=True)
            return {"ok": False, "message": f"couldn't {act} #{goal_id}: {e}"}

    async def consolidated_pattern(self, action_type: str, goal_id: int | None):
        """T027: the distilled track record for a ``(action_type, goal)`` situation — the READ side
        of the nightly consolidation ledger (``symbol_consolidated_patterns``), owner-scoped, for a
        proposer to consult BEFORE acting so it can steer away from a strategy that keeps failing (or
        reuse one that works). Returns a ``consolidation.Pattern`` or ``None`` (no graph / disabled /
        no record / error). Best-effort — never raises into the proposal path."""
        if self._graph is None:
            return None
        try:
            from nmem_sym.consolidation import lookup_pattern
            return await lookup_pattern(
                self._graph.pool, action_type, goal_id, agent_id=self.effective_owner())
        except Exception as e:  # noqa: BLE001
            log.debug("consolidated_pattern lookup failed for (%s, %s): %s", action_type, goal_id, e)
            return None

    async def execute_plan(self, goal_id: int, *, run_step, judge_effect) -> dict:
        """T033/G2b host seam: walk ``goal_id``'s validated plan step-by-step instead of improvising
        from the objective. ``run_step(step)`` / ``judge_effect(step, outcome)`` are host callbacks
        (run the step's requirement via the executor; grade its expected effect). Returns the
        :func:`plan_execution.walk_plan` result dict; ``planned=False`` (no graph / no runnable plan)
        tells the caller to fall back to generic pursuit. Best-effort — never raises into pursuit."""
        if self._graph is None:
            return {"planned": False, "verified": False, "verdict": None, "progress": {}, "ran": 0}
        try:
            from nmem_sym import plan_execution as px
            return await px.walk_plan(
                self._graph.pool, goal_id, run_step=run_step, judge_effect=judge_effect)
        except Exception as e:  # noqa: BLE001
            # A crash mid-walk may have already run side-effecting steps. Report planned=True with a
            # None verdict (DEFER) rather than planned=False, so the caller releases the goal to retry
            # instead of re-improvising the WHOLE objective from scratch and redoing completed steps.
            log.warning("execute_plan(%s) failed mid-walk — deferring: %s", goal_id, e)
            return {"planned": True, "verified": False, "verdict": None, "progress": {}, "ran": 0}

    async def record_unsupported(self, *, goal_id: int, blocker: dict,
                                 agent_id: str | None = None) -> None:
        """Host seam: durably mark a goal UNSUPPORTED from a terminal execution-kernel Blocker. The
        /act experiential sink calls this when a pursuit's composite carries a terminal
        ``observations['blocker']`` — writing the immutable ``unsupported`` feasibility assessment
        (goals.record_unsupported) so the ledger records why + what-would-unblock, beyond the transient
        reportback. Fail-open: a malformed payload from an external sink must never propagate out of
        the bridge (crash-safe contract)."""
        if self._graph is None or not isinstance(blocker, dict) or goal_id is None:
            return
        try:
            from .goals import record_unsupported as _record_unsupported
            await _record_unsupported(
                self._graph.pool, goal_id=int(goal_id),
                agent_id=(agent_id or self.effective_owner() or ""), blocker=blocker)
        except Exception as e:  # noqa: BLE001
            log.warning("record_unsupported failed: %s", e)

    async def remedy_blocker(self, *, goal_id: int, blocker: dict, action_type: str = "",
                             block_kind: str | None = None, episode_id: int | None = None,
                             drive_source: str | None = None, agent_id: str | None = None) -> None:
        """Host seam: run the SAME remedy the offline distiller would, but IN-MOMENT at pursuit
        resolution, when a pursuit's composite carries a terminal ``observations['blocker']``. This
        closes the cross-cycle re-emit loop: firing NOW drives the boundary-futility counter to
        threshold within the cycle → the existing shelve + topic-suppression (giveup) stops the drive
        re-minting the walled goal next tick (revivable by the scout on a capability change).

        Idempotent with the offline distiller by STAMPING ``postmortem_at`` only AFTER a successful
        remedy — atomically (``WHERE postmortem_at IS NULL``) so it never double-stamps if the distiller
        retired the episode meanwhile — and NOT on a transient LLM outage / failed lesson write (leave it
        NULL so a later cycle retries, postmortem T073). Cancellation-safe BY CONSTRUCTION: nothing is
        stamped until after the remedy, so a cancel/crash mid-remedy leaves ``postmortem_at`` NULL and the
        offline path still handles the episode (no strand). Fail-open (crash-safe contract).

        RESIDUAL (bounded; tracked follow-up): if the offline distiller SELECTED this same episode just
        before the live path ran, both remedy it once — at most ±1 boundary-failure count / a duplicate
        acquisition sub-goal (the goal mint dedups by target_key); never state corruption. Full mutual
        exclusion needs a shared claim inside ``distill_failures`` (deferred — not this default-off path).

        (E) Active→Latent (now IMPLEMENTED): when the remedy SHELVES the goal (tag
        ``boundary_shelved:*``) and a ``drive_source`` is known, partially relax that drive's diffuse
        pressure via the NON-CREDIT ``relax_drive`` seam (NOT ``discharge_drive`` — a give-up did no
        genuine work, so it must not bump maturity/`genuine_discharges`). The shelve parks the goal
        (plan_state='shelved'); this stops the drive re-screaming for a walled goal (phantom-limb
        relief). Fail-open; a no-op when no shelve fired or no drive_source is carried."""
        if self._graph is None or not isinstance(blocker, dict) or goal_id is None:
            return
        try:
            from . import remedy
            # Cheap pre-check: skip an episode already remedied (the offline distiller finished first, or
            # the host delivered the same episode twice) — the final atomic stamp only prevents a double
            # STAMP, not a double REMEDY (boundary re-count / duplicate workaround). Read-only, so
            # cancellation-safe. (The narrow true-concurrent window — both paths select NULL then process
            # — remains the documented bounded residual; full exclusion needs a shared distiller claim.)
            if episode_id is not None:
                try:
                    if await self._graph.pool.fetchval(
                            "SELECT postmortem_at FROM symbol_episodes WHERE id = $1", int(episode_id)) is not None:
                        return
                except Exception as e:  # noqa: BLE001 — a guard-read hiccup falls through (best-effort)
                    log.debug("remedy_blocker: pre-check failed (episode %s): %s", episode_id, e)
            embedder = getattr(self._graph, "_embedder", None)
            backends = getattr(self._graph, "vllm_backends", None) or config.settings.vllm_backends
            model = getattr(self._graph, "vllm_model", None) or config.settings.vllm_model
            owner = agent_id or self.effective_owner() or ""
            tag, lesson_persisted = await remedy.apply_blocker_remedy(
                self._graph.pool, embedder, backends=backends, model=model, agent_id=owner,
                goal_id=int(goal_id), blocker=blocker, action_type=action_type or "",
                block_kind=block_kind, episode_id=episode_id)
            # (E) Active→Latent: a give-up SHELVED the goal (tag 'boundary_shelved:*')
            # → PARTIALLY relax the DIFFUSE (execute-impulse) pressure of the drive that minted it,
            # NON-CREDIT (relax_drive, not discharge_drive — a give-up earns no maturity), so the drive
            # stops re-screaming to pursue a walled goal. Deliberately DIFFUSE-only: the motivating
            # CONCERN is left intact — a coherence contradiction / uncertainty gap that couldn't be
            # reached is a REAL unresolved problem that should keep colouring mood (Follow-up A's
            # problem_tension = the 'stakes' of the failed pursuit), not be papered over; and a MIRRORED
            # curiosity concern re-syncs from its source anyway (relaxing it is futile + would clear its
            # guard → churn — codex). The topic-suppression (is_topic_given_up) is what stops the re-mint.
            # Fail-open; no-op without a shelve / drive_source.
            if drive_source and isinstance(tag, str) and tag.startswith("boundary_shelved"):
                try:
                    await self.relax_drive(drive_source, outcome_strength=0.5, diffuse=True)
                except Exception as e:  # noqa: BLE001
                    log.debug("remedy_blocker: drive relax failed (%s): %s", drive_source, e)
            # Retire the episode ONLY after a persisted, non-transient remedy — atomic (WHERE ... IS NULL)
            # so a concurrent distiller stamp is never clobbered; cancellation-safe (stamp is last).
            if episode_id is not None and tag != "transient_error" and lesson_persisted:
                try:
                    await self._graph.pool.execute(
                        "UPDATE symbol_episodes SET postmortem_at = NOW() "
                        "WHERE id = $1 AND postmortem_at IS NULL", int(episode_id))
                except Exception as e:  # noqa: BLE001
                    log.debug("remedy_blocker: postmortem_at stamp failed (episode %s): %s", episode_id, e)
        except Exception as e:  # noqa: BLE001
            log.warning("remedy_blocker failed for goal %s: %s", goal_id, e)

    def seed_recall(self, query: str, *, ref: dict | None = None,
                    pressure: float | None = None) -> bool:
        """Host-facing recall pressure source: seed a target-bearing recall concern
        so the recall drive (NMEM_SYM_RECALL_DRIVE_ENABLED) has something concrete to
        surface FOR.

        The recall drive fires only on pressure that carries a TARGET (a query to
        surface memory for). Diffuse inject_pressure() gives it none — the intent
        would fire with target=None and _do_recall would raise ('no query'), so the
        drive can never discharge. This is the "recall-routed concern" the drive's
        design leaves to the host: call it with the thing you want memory surfaced
        about (a goal objective, an open concern's subject, a user question) and the
        drive will, on its own schedule, ask the connected nmem to surface relevant
        memory/skills and emit `memory.surfaced` for a host consumer.

        Uses concern *mirror* semantics — idempotent (re-seeding the same query
        SETS pressure, doesn't stack) and resolve_on_action (one successful surface
        clears it, so it fires once per seeded query, no re-fire loop). Default
        pressure is just above threshold (fires once soon, self-clears, doesn't
        permanently starve intrinsic drives); override via `pressure`.

        No-op returning False when the recall drive isn't enabled or the concern
        store isn't constructed (CONCERNS_ENABLED off) — byte-identical for agents
        that don't opt in."""
        if self._drives is None or self._drives.concerns is None:
            return False
        drive = self._drives.drives.get('recall')
        if drive is None:            # recall_drive_enabled off
            return False
        q = (query or "").strip()
        if not q:
            return False
        # §10/R4 PUMP GATE: skip re-seeding a query under active no_match backoff (consulted from
        # the in-memory projection so this sync path never awaits the ledger). Kills the recall
        # overproduction — a dead query stops re-firing every pursuit until its retry expires or new
        # memory reopens it. OFF = byte-identical (the set is always empty).
        if config.settings.drives_contract_recall and \
                self._recall_fingerprint(q) in self._recall_backoff_suspended:
            log.info("Recall suppressed (backoff): '%s'", q[:80])
            return False
        target_ref = dict(ref) if ref else {'query': q[:200]}
        p = pressure if pressure is not None else drive.params.threshold + 0.02
        # §10/R5: mark the recall concern CONTRACT-governed AT INSERTION — mirror() sets it before its
        # contract-immune _enforce_cap, so a new concern isn't cap-evicted before it's flagged (codex).
        # Then legacy relief paths can't move it; only its authorized settlement (a genuine surface) or
        # the R4 backoff may. Gated: flag off → is_contract stays False → byte-identical.
        self._drives.concerns.mirror(
            'recall', 'recall_query', target_ref,
            p, q, drive.params.max_pressure,
            is_contract=config.settings.drives_contract_recall,
        )
        self._drives._request_wake()   # fire promptly in event wake mode
        log.info("Recall seeded: '%s' (pressure=%.2f / thr=%.2f)",
                 q[:80], p, drive.params.threshold)
        return True

    # ── Canonical owner resolution ───────────────────────────────────────────
    def effective_owner(self) -> str:
        """The ONE owner key this agent uses for every owner-scoped read/write.

        Hive agents have a real ``self._agent_id`` (stamped from ``hive.agent_id``);
        isolated agents (single-tenant DB) leave it empty and carry their identity in
        ``recall_agent_id``. Resolving here — and using this at BOTH read and write
        everywhere — removes the write≠read splits that let one subsystem's data land
        under one key and be read under another (the systemic attribution bug). Empty
        only for a truly anonymous isolated agent (recall_agent_id unset)."""
        return self._agent_id or getattr(config.settings, "recall_agent_id", "") or ""

    def _is_isolated(self) -> bool:
        """True when this bridge has no hive agency id — a single-tenant DB where it is
        safe to fold legacy ''/NULL-owned rows onto ``effective_owner`` (never on a
        shared hive DB, where '' rows may belong to other agents)."""
        return not self._agent_id

    async def _maybe_normalize_owner_scope(self) -> None:
        """Once per process, fold legacy ''/NULL-owned rows onto ``effective_owner`` —
        ISOLATED agents only (never a shared hive DB). Persistent run-once marker inside
        the helper makes it a no-op after the first success. Best-effort."""
        if getattr(self, "_owner_normalized", False):
            return
        self._owner_normalized = True
        if not self._is_isolated():
            return                                  # hive: '' may be another agent's — never fold
        owner = self.effective_owner()
        if not owner:
            return                                  # anonymous isolated agent — nothing to fold onto
        try:
            from nmem_sym.owner_normalize import normalize_owner_scope
            stats = await normalize_owner_scope(self._graph.pool, owner)
            if stats:
                log.info("[owner-normalize] folded legacy ''/NULL → %r: %s", owner, stats)
        except Exception as e:  # noqa: BLE001
            log.debug("owner-normalize failed (non-fatal): %s", e)

    # ── Recall backoff contract (design §8.4 / §10.2-R4) ─────────────────────
    def _recall_backoff_owner(self) -> str:
        """Owner key for the recall backoff ledger — the canonical effective owner."""
        return self.effective_owner()

    @staticmethod
    def _recall_fingerprint(query: str) -> str:
        """Stable ledger key for a recall query — the normalized FULL query text (not the 200-char
        truncation seed_recall stores in target_ref). seed_recall (the `query` arg) and _do_recall
        (the concern's `description`) both pass the full query, so the key matches across the pump
        and the handler."""
        return " ".join((query or "").split()).lower()[:500]

    async def _refresh_recall_backoff(self) -> None:
        """Reload the in-memory suspended-fingerprint projection out-of-band (design §8.4/§9.1 — the
        synchronous seed_recall must not await the ledger). Drops entries whose next_retry_at has
        passed. Runs in tick_drives BEFORE the drive tick, so suppression below is in effect for the
        firing decision. Fail-open: a refresh failure leaves the last projection in place.

        FIRING-ELIGIBILITY (§8.4 "gate eligibility everywhere", codex 2b): a no_match does NOT clear
        a mirrored recall concern (resolve_on_action only clears on a SUCCESSFUL surface,
        drives.py:959/1305), so a backed-off query's concern would re-fire every cooldown and the
        pump-gate alone wouldn't stop it. Here we SUSPEND such concerns by zeroing their pressure —
        excluded from actionable/fire — WITHOUT resolving them (no upstream write-back, no lost
        guards). The pump re-seeds (restoring pressure) once the backoff expires and the fingerprint
        leaves the set. NOTE: corpus-revision reopen is NOT passed (no live ingest-revision source
        wired yet) — a query reopens on the exponential retry clock, which early on (5m→10m→20m…,
        cap 6h) retries fast while the corpus churns and only saturates after ~8 consecutive
        no_matches = genuinely dead. Wiring a corpus-revision source is a follow-up."""
        self._recall_backoff_suspended = await drive_backoff.load_suspensions(
            self._graph.pool, owner=self._recall_backoff_owner(), drive='recall')
        drives = self._drives
        if drives is None or getattr(drives, "concerns", None) is None:
            return
        susp = self._recall_backoff_suspended
        for c in drives.concerns.all():
            if c.drive != 'recall' or c.target_kind != 'recall_query':
                continue
            retry = susp.get(self._recall_fingerprint(c.description))
            if retry is not None:
                # Stamp suspended_until (wall-clock epoch) — the concern is preserved, excluded from
                # aggregate/top, and never decay-evicted until this instant; then it becomes eligible
                # again WITHOUT a re-seed (codex: a once-seeded query must still retry at expiry).
                c.suspended_until = retry.timestamp() if hasattr(retry, "timestamp") else float(retry)
            elif c.suspended_until:
                c.suspended_until = 0.0   # expired / reopened → firing-eligible again

    async def _competence_worked_around(self, weak: set, owner: str) -> dict:
        """T075: map each WEAK capability that a DURABLE WORKAROUND covers → the epoch until which its
        competence concern should be SUSPENDED (backed off, not resolved). Coverage = an ACHIEVED
        source_type='workaround' reason='competence' goal ``for_capability=<cap>``, resolved within
        ``competence_workaround_ttl_days``, whose alternate (``source_ref->>'capability'``) is CURRENTLY
        AVAILABLE in the capability_registry. suspend_until = resolved_at + ttl, ANCHORED to the
        workaround (not NOW), so the concern re-fires and re-validates once the coverage goes stale —
        the window IS the recency/re-mint mechanism, independent of goal_retention.

        We deliberately do NOT read the alt's success rate: self_capability_stats is keyed by
        action_type while the alt is a registry NAME (different namespaces), so a success-rate compare
        would be a no-op; availability + recency + periodic re-validation are the sound signals. The
        reason filter keeps a MAINTAIN-drive workaround from relieving a COMPETENCE concern. Empty dict
        (byte-identical) when off / nothing weak / table absent. Best-effort — never raises into the tick."""
        if not (weak and config.settings.competence_workaround_suspend):
            return {}
        ttl_days = float(config.settings.competence_workaround_ttl_days)
        out: dict = {}
        try:
            avail = await self._graph.pool.fetch(
                "SELECT name FROM capability_registry "
                "WHERE availability = 'available' AND superseded_at IS NULL "
                "AND ($1 = '' OR agent_id = $1)", owner)
            available = {r["name"] for r in avail}
            rows = await self._graph.pool.fetch(
                """
                SELECT source_ref->>'for_capability' AS for_cap,
                       source_ref->>'capability'     AS alt,
                       MAX(resolved_at)              AS resolved_at
                FROM symbol_goals
                WHERE source_type = 'workaround' AND status = 'achieved'
                  AND COALESCE(source_ref->>'reason', 'competence') = 'competence'
                  AND ($1 = '' OR owner_agent = $1)
                  AND source_ref->>'for_capability' = ANY($2::text[])
                  AND resolved_at IS NOT NULL
                  AND resolved_at > NOW() - make_interval(secs => $3::float8 * 86400)
                GROUP BY 1, 2
                """,
                owner, list(weak), ttl_days)
            for r in rows:
                fcap, alt, resolved_at = r["for_cap"], r["alt"], r["resolved_at"]
                # The alt must be a CURRENTLY-AVAILABLE actuator: one that lost access (403/removed/
                # disabled) goes UNAVAILABLE without its historical success rate dropping, so an
                # availability check is the only reliable "the route still works" signal (codex).
                if not fcap or not alt or alt not in available or resolved_at is None:
                    continue
                suspend_until = resolved_at.timestamp() + ttl_days * 86400.0
                out[fcap] = max(out.get(fcap, 0.0), suspend_until)  # latest anchor across alts
        except Exception as e:  # noqa: BLE001 — lazily-created table / transient / odd row: treat as none
            if getattr(e, "sqlstate", None) != "42P01":
                log.debug("competence worked-around detection failed (non-fatal): %s", e)
            return {}
        return out

    async def _refresh_competence_projection(self) -> None:
        """§6.4 competence contract: source-derived STANDING pressure (the §8.6 projection path —
        no event/envelope). Re-derived each tick from the live source (self_capability_stats) so it
        is idempotent + always current (no stale-read). For each WEAK capability (mean_task_success
        < limitation_threshold, sample_size >= competence_min_samples) mirror a standing competence
        concern (target='capability', is_contract so R5 isolation protects it from legacy relief).
        A concern whose capability has RECOVERED (measured AND now >= threshold) is discharged by an
        AUTHORIZED resolve — a VERIFIED source-state change (I1), never a handler-success boolean. A
        capability that merely STOPS being measured is NOT discharged (no false 'improved' credit);
        its concern persists for the action/backoff to handle. Fail-open."""
        drives = self._drives
        if drives is None or getattr(drives, "concerns", None) is None:
            return
        thr = config.settings.self_model_limitation_threshold
        owner = self.effective_owner()
        try:
            rows = await self._graph.pool.fetch(
                """
                SELECT capability, mean_task_success
                FROM self_capability_stats
                WHERE sample_size >= $2 AND ($1 = '' OR agent_id = $1)
                """,
                owner, int(config.settings.competence_min_samples),
            )
        except Exception as e:  # noqa: BLE001
            # self_capability_stats is created LAZILY by record_capability_outcome, so on a fresh DB
            # (capability tracking enabled but no outcome recorded yet) the table may not exist. Treat
            # its absence as "no tracked capabilities" → dormant, WITHOUT churning the error counter
            # every tick (codex astra). Only undefined_table (42P01) is swallowed; real errors re-raise
            # to the _safe wrapper as before.
            if getattr(e, "sqlstate", None) == "42P01":
                return
            raise
        measured = {r["capability"]: float(r["mean_task_success"]) for r in rows}
        # T075: a weak capability whose agency loss is routed around by a DURABLE workaround should not
        # keep PRESSURING competence forever (the relief action routes around it via a DIFFERENT
        # capability, which never re-measures this one → it can never verify-recover). Compute, per
        # worked-around cap, the epoch until which its concern should be SUSPENDED (below) — we mint the
        # concern normally (the capability IS still weak) but back it off, so it re-fires + re-validates
        # once the coverage goes stale. NOT resolved/discharged: no false 'recovered', no maturity credit.
        weak = {cap for cap, rate in measured.items() if rate < thr}
        worked_around = await self._competence_worked_around(weak, owner)
        drive = drives.drives.get('competence')
        max_p = drive.params.max_pressure if drive is not None else 3.0
        for cap, rate in measured.items():
            if rate < thr:   # weak → standing competence pressure (weaker = more pressure)
                cc = drives.concerns.mirror(
                    'competence', 'capability', {'capability': cap},
                    min(max_p, 1.0 - rate), f"Weak capability: {cap} (success {rate:.2f})",
                    max_p, is_contract=True)
                # §6.4/I1 + codex P1: competence discharges ONLY on VERIFIED recovery (this
                # projection's authorized resolve when mean_task_success >= threshold), NOT via
                # resolve_on_action on an action's success — else a legacy extract (or even the
                # remedy action) "succeeding" would clear the concern without the capability
                # actually improving, and the next projection re-mints it (churn). Standing need.
                cc.resolve_on_action = False
        # §6.4 backoff: reload the suspension projection (retry-clock only — deliberately NOT
        # corpus-reopen: for competence a capability's OWN sample advancing while still weak is exactly
        # when NOT to reopen) and apply it to the contract concerns, mirroring _refresh_recall_backoff.
        # A recovered capability is discharged AND its ledger row cleared (a real recovery transition).
        susp = await drive_backoff.load_suspensions(
            self._graph.pool, owner=owner, drive='competence')
        self._competence_backoff_suspended = susp
        # Clear the ledger row of any capability that has RECOVERED (measured >= thr), driven by the
        # SOURCE measurements rather than the in-memory concerns — so a capability that came back healthy
        # while the process was down (no weak concern re-minted) still gets its stale row cleared, and a
        # later re-weakening starts the exponent fresh, not mid-backoff (codex astra P2). active_targets
        # surfaces stale/elapsed rows that load_suspensions omits; the intersection is usually empty.
        recovered = {cap for cap, rate in measured.items() if rate >= thr}
        if recovered:
            backed = await drive_backoff.active_targets(
                self._graph.pool, owner=owner, drive='competence')
            for cap in (recovered & backed):
                await self._safe("competence_backoff_clear", drive_backoff.clear(
                    self._graph.pool, owner=owner, drive='competence', action='improve_capability',
                    target_kind='capability', target_fingerprint=cap))
                susp.pop(cap, None)
        for c in list(drives.concerns.all()):
            if not (c.drive == 'competence' and c.target_kind == 'capability' and c.is_contract):
                continue
            cap = (c.target_ref or {}).get('capability')
            if cap is not None and cap in measured and measured[cap] >= thr:
                drives.concerns.resolve(c.key, authorized=True)   # VERIFIED recovery (I1; row cleared above)
                # §7.3b: the verified capability recovery IS competence's genuine discharge — the
                # capability predicate forces the tick()/discharge() outcome to 0 (feed-not-discharge,
                # Law 6), so without recording it here the maturity signal would never see competence
                # succeed and would classify it as chronically churning. Record the recovery.
                drives._record_discharge('competence', 1.0)
                continue
            # Suspend firing until the LATER of the backoff retry-clock and the T075 worked-around window
            # (a durable available workaround covers the cap → back off + re-validate, WITHOUT resolving
            # or recording a discharge — the capability is still weak). max() so neither shortens the other.
            retry = susp.get(cap)
            backoff_until = ((retry.timestamp() if hasattr(retry, "timestamp") else float(retry))
                             if retry is not None else 0.0)
            suspend_until = max(backoff_until, worked_around.get(cap, 0.0) if cap is not None else 0.0)
            if suspend_until:
                # Preserved, excluded from firing/aggregate, never decay-evicted until this instant; then
                # firing-eligible again to re-validate (R5 isolation + R4).
                c.suspended_until = suspend_until
            elif c.suspended_until:
                c.suspended_until = 0.0   # backoff + workaround window both elapsed → firing-eligible again

    # nmem's generic requester fallback (agent_core.obligation_extraction.DEFAULT_REQUESTER) — a
    # commitment whose speaker wasn't identified. Skipped by the producer: it isn't a specific person
    # to build a relationship with, and it never canonicalises to a `person:<id>` (it would fragment a
    # junk "interlocutor" relationship that can't converge with the voice-resolved identity).
    _GENERIC_REQUESTER = "interlocutor"

    # P2 soft-thread id namespace — distinct from P1's `commit:` so the reconcile passes never touch
    # each other's threads (a soft producer must not resolve a commitment thread, and vice versa).
    _SOFT_THREAD_PREFIX = "matter:"

    async def _sync_relational_threads_from_commitments(self) -> None:
        """Companion follow-up-thread PRODUCER — the missing WRITER of ``open_threads`` (mirrors the
        pull+mirror+reconcile shape of ``_sync_curiosity_concerns``).

        Projects nmem memory's OPEN commitments — already LLM-extracted from conversation by nmem's
        obligation-extraction / consolidation — into the relationships lane, so "the agent promised the
        person X" becomes a follow-up hook the social drive can return to (§2.4 follow-through). Each
        thread is keyed ``commit:<id>`` (an explicit note_thread id) so:
          * re-syncing an unchanged commitment REFRESHES its thread, never duplicates (idempotent);
          * a commitment that LEAVES the open set (fulfilled / breached / abandoned) has its thread
            RESOLVED, so we stop nudging about something already done (the reconcile pass).
        Keyed by the commitment's ``requester`` (note_thread canonicalises it to ``person:<id>`` via the
        alias seam, so a commitment under a declared name and one under the resolved id land on the SAME
        Relationship). Rate-limited; gated companion_mode + companion_outreach_enabled (checked at the
        call site); best-effort — never raises into the tick; dormant when the memory layer has no
        commitments subsystem (duck-typed, like curiosity).
        """
        mem = self._memory
        if mem is None or not hasattr(mem, "commitments") or self._graph is None:
            return
        import time as _time
        now = _time.monotonic()
        if now - getattr(self, "_last_thread_sync", 0.0) < config.settings.companion_thread_sync_interval:
            return
        self._last_thread_sync = now
        try:
            commitments = await mem.commitments.list("open")
        except Exception as e:  # noqa: BLE001 — a soft producer, never a hard gate
            log.debug("thread producer: commitments.list failed (non-fatal): %s", e)
            return

        from nmem_sym import relationships
        pool = self._graph.pool
        owner = self.effective_owner()
        # Snapshot the commitment-sourced threads that already exist, so we can (a) avoid REOPENING one
        # the person already engaged with (status != open) while its commitment is still open, and (b)
        # reconcile the ones whose commitment has affirmatively closed. (This snapshot is also the only
        # no-reopen guard, so a reciprocation that addresses a thread in the await-window BELOW could be
        # transiently reopened — single-loop, low-frequency, self-heals next reply; the table is
        # documented not-concurrency-hardened. all_relationships is capped at 500 rows.)
        try:
            rels = await relationships.all_relationships(pool, owner_agent=owner)
        except Exception:  # noqa: BLE001
            rels = []
        existing: dict[str, tuple] = {}   # commit-thread id -> (person_ref, status)
        for rel in rels:
            for t in (rel.open_threads or []):
                if isinstance(t, dict) and str(t.get("id") or "").startswith("commit:"):
                    existing[t["id"]] = (rel.person_ref, t.get("status"))

        live_ids: set[str] = set()
        for c in (commitments or []):
            cid = getattr(c, "id", None)
            requester = (getattr(c, "requester", "") or "").strip()
            desc = (getattr(c, "description", "") or "").strip()
            if cid is None or not desc or not requester or requester == self._GENERIC_REQUESTER:
                continue                  # (cid is None, not `not cid`, so a valid id 0 isn't skipped)
            tid = f"commit:{cid}"
            live_ids.add(tid)
            prev = existing.get(tid)
            if prev is not None and prev[1] != "open":
                continue                  # already addressed (person engaged) → don't re-nudge a
                                          # still-open commitment's follow-up until it's re-noted anew
            try:
                salience = max(0.0, min(1.0, float(getattr(c, "importance", 0.5))))
            except (TypeError, ValueError):
                salience = 0.5
            due_at = self._epoch_seconds(getattr(c, "deadline", None))
            await self._safe("thread_producer_note", relationships.note_thread(
                pool, owner_agent=owner, person_ref=requester, summary=desc,
                salience=salience, due_at=due_at, thread_id=tid))
        # Reconcile — resolve a commitment-sourced OPEN thread ONLY when its commitment is AFFIRMATIVELY
        # closed (fulfilled/breached/abandoned), never on mere absence from the open list: an
        # empty/partial/scope-filtered `list("open")` read doesn't raise, so it must not irreversibly
        # discharge a live follow-up (the no-reopen guard makes a wrong resolve permanent — codex P1).
        # Only the CANDIDATES (existing open threads whose commitment left the open set) need a closure
        # check, and we scan the (un-LIMIT-ed) closed statuses lazily — only when there are candidates,
        # keeping just candidate ids, and stopping once all are accounted for — so we don't materialise
        # the whole lifetime closure history every sync (codex P1). status='closed' (not 'addressed'):
        # a commitment ENDING isn't the PERSON engaging — a breach/abandon must not read as reciprocated.
        candidates = {tid for tid, (_p, st) in existing.items() if st == "open" and tid not in live_ids}
        if candidates:
            closed: set[str] = set()
            try:
                for st in ("fulfilled", "breached", "abandoned"):
                    for c in (await mem.commitments.list(st)) or []:
                        cid = getattr(c, "id", None)
                        if cid is not None and f"commit:{cid}" in candidates:
                            closed.add(f"commit:{cid}")
                    if closed >= candidates:      # every candidate accounted for → stop scanning
                        break
            except Exception as e:  # noqa: BLE001 — unknown closure → reconcile nothing (never over-resolve)
                log.debug("thread producer: closed-commitment read failed (non-fatal): %s", e)
                closed = set()
            for tid in closed:
                await self._safe("thread_producer_resolve", relationships.resolve_thread(
                    pool, owner_agent=owner, person_ref=existing[tid][0], thread_id=tid, status="closed"))

    def _soft_thread_id(self, person_ref: str, summary: str) -> str:
        """A stable soft-thread id from (person, normalized summary), namespaced `matter:`. Stable so
        re-extracting the SAME matter for the SAME person refreshes one thread instead of piling up
        duplicates (note_thread's default id would too, but an explicit id keeps the `matter:` namespace
        so the reconcile pass can tell soft threads apart from `commit:` ones). Paraphrase drift (a
        differently-worded summary of the same matter) still mints a new id — the per-person cap, not the
        id, is what bounds that churn."""
        key = f"{person_ref}\x00{summary.strip().lower()}"
        import hashlib
        return self._SOFT_THREAD_PREFIX + hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]

    async def _extract_soft_matters(self, person_label: str, content: str,
                                    *, source: str = "notes") -> list[dict]:
        """LLM-extract the SOFT 'things that matter' from a person's content — interests, ongoing
        situations, preferences worth returning to (NOT formal promises: those are P1's commitments).
        ``source`` frames where ``content`` came from: 'notes' = the companion's recalled dossiers (the
        periodic P2 producer); 'turn' = what the person JUST said in a live chat turn (the live writer).
        Returns ``[{"summary": str, "salience": float0..1}]`` (raw 0..1 salience; the caller scales it
        under the ceiling). Mirrors ``_enrich_goal_objective``'s vllm_backends httpx + json_schema
        pattern. Returns [] on no backend / bad reply / any error (fail-open — never raises into a tick
        or a turn)."""
        import json
        import httpx
        backends = self._graph.vllm_backends or config.settings.vllm_backends
        model = self._graph.vllm_model or config.settings.vllm_model
        if not backends or not content.strip():
            return []
        cap = max(1, int(config.settings.companion_soft_threads_per_person))
        lead = ("You read what ONE person just said to you in conversation" if source == "turn"
                else "You read a companion's private notes about ONE person")
        content_label = (f"What {person_label} just said" if source == "turn"
                         else f"Notes about {person_label}")
        system = (
            f"{lead} and surface the things that MATTER "
            "to that person and are worth gently returning to later — ongoing situations, interests, "
            "hopes, worries, preferences. NOT explicit promises or tasks the companion owes them (those "
            "are tracked separately). Each item is a short, warm, specific noun phrase from the person's "
            "point of view (\"their sister's wedding in spring\", \"learning the cello\"), never a "
            "reminder to the companion. Only genuine, evidenced matters — invent nothing. Salience 0..1 "
            "= how much it seems to matter to them.")
        user = (
            f"{content_label}:\n{content[:6000]}\n\n"
            f"List up to {cap} things that matter to them, most significant first. "
            "If nothing genuinely stands out, return an empty list.")
        schema = {
            "type": "object",
            "properties": {"matters": {"type": "array", "items": {
                "type": "object",
                "properties": {"summary": {"type": "string"},
                               "salience": {"type": "number"}},
                "required": ["summary"]}}},
            "required": ["matters"]}
        try:
            timeout_s = getattr(self._config, "llm_reasoning_timeout_ms", 12000) / 1000
        except Exception:  # noqa: BLE001
            timeout_s = 12.0
        try:
            async with httpx.AsyncClient() as client:
                async with viz_llm("soft_matters", REGION_PREFRONTAL, model=model):
                    resp = await client.post(
                        f"{backends[0]}/chat/completions",
                        json={
                            "model": model,
                            "messages": [{"role": "system", "content": system},
                                         {"role": "user", "content": user}],
                            "temperature": 0.3, "max_tokens": 320,
                            "chat_template_kwargs": {"enable_thinking": False},
                            "response_format": {"type": "json_schema", "json_schema": {
                                "name": "soft_matters", "schema": schema}},
                        },
                        timeout=timeout_s,
                    )
                    resp.raise_for_status()
                    await viz_record_usage(resp.json().get("usage"), model=model)
            raw = (resp.json()["choices"][0]["message"].get("content") or "").strip()
            if raw.startswith("```"):
                raw = raw.strip("`")
                if raw.startswith("json"):
                    raw = raw[4:]
            data = json.loads(raw)
        except Exception as e:  # noqa: BLE001
            log.debug("soft-thread extraction call failed (non-fatal): %s", e)
            return []
        if not isinstance(data, dict):
            return []
        out: list[dict] = []
        for m in (data.get("matters") or []):
            if not isinstance(m, dict):
                continue
            summary = (m.get("summary") or "").strip()
            if not summary:
                continue
            try:
                sal = max(0.0, min(1.0, float(m.get("salience", 0.5))))
            except (TypeError, ValueError):
                sal = 0.5
            out.append({"summary": summary, "salience": sal})
        return out

    async def _recall_person_content(self, person_ref: str) -> str:
        """Best-effort recall of a person's content for soft-thread extraction — their entity dossiers
        (session summaries, keyed by the SAME canonical person:<id> the relationships lane uses, via
        nmem's get_by_entity_id which spans entity types) plus the LTM person_note if reachable.
        Duck-typed + fail-open: any missing subsystem / mismatched agent-scope just contributes nothing,
        so the entity dossiers carry it. Returns joined text (may be '')."""
        mem = self._memory
        parts: list[str] = []
        entity = getattr(mem, "entity", None)
        getter = getattr(entity, "get_by_entity_id", None)
        if getter is not None:
            try:
                recs = await getter(person_ref, limit=8) or []
                for r in recs:
                    c = (getattr(r, "content", "") or "").strip()
                    if c:
                        parts.append(c)
            except Exception as e:  # noqa: BLE001
                log.debug("soft-thread recall (entity) failed (non-fatal): %s", e)
        # The LTM person_note is a secondary source (the host writes it under its own agent id — we use
        # effective_owner as the best-available key; a mismatch just yields nothing, never an error).
        ltm = getattr(mem, "ltm", None)
        ltm_get = getattr(ltm, "get", None)
        owner = self.effective_owner()
        if ltm_get is not None and owner:
            try:
                entry = await ltm_get(owner, f"conversations_with_{person_ref}")
                note = (getattr(entry, "content", "") or "").strip() if entry is not None else ""
                if note:
                    parts.append(note)
            except Exception as e:  # noqa: BLE001
                log.debug("soft-thread recall (ltm) failed (non-fatal): %s", e)
        return "\n\n".join(parts)

    async def _sync_relational_threads_from_person_content(self) -> None:
        """Companion SOFT 'things that matter' PRODUCER (P2) — a SECOND writer of ``open_threads``
        beyond P1's formal commitments.

        For each person on the roster, recall their content (entity dossiers + person_note) and
        LLM-extract the soft matters worth returning to — interests, ongoing situations, preferences —
        noting each as a low-salience ``matter:<hash>`` open thread. This is what lets the companion
        follow up on *what matters to the person* (§2.4 follow-through), not only on explicit promises.

        Expensive (one LLM call per person) and churn-prone (LLM nondeterminism), so it is deliberately
        conservative:
          * gated on its OWN flag (companion_soft_threads_enabled), checked at the call site, on top of
            companion_mode + companion_outreach_enabled;
          * rate-limited on a SLOW cadence (companion_soft_thread_sync_interval, default hourly);
          * caps persons/pass (most-recently-contacted first), and skips a person with no recalled content;
          * BOUNDED-CACHE reconcile: the soft threads are a bounded per-person top-N cache, PHYSICALLY
            PRUNED each pass (`_prune_soft_threads`) so the ``open_threads`` JSONB can't grow without
            bound under LLM paraphrase drift — unlike a formal commitment (bounded by real commitment
            count), a re-worded soft matter mints a fresh id, so old ones MUST be reclaimed, not just
            status-flipped. A matter the person already engaged (status 'addressed') is NOT reopened
            (mirrors P1's no-reopen guard) and is kept — capped — so we neither re-nudge it nor grow
            unbounded. NOTE: because LLM salience jitters across passes, which OPEN matters sit in the
            top-N can shift between passes (bounded churn); the ~30-day relate dedup keeps that from
            turning into repeated outreach about the same thread.
          * salience scaled UNDER a ceiling (default 0.4) so a soft matter stays below a DEFAULT
            commitment (importance→salience, default 0.5). Arbitration is pure salience, so this is a
            calibration (keep the ceiling below the commitment importances you care about), not an
            absolute guarantee against a deliberately low-importance commitment.
        Best-effort — never raises into the tick; dormant when the memory layer has no entity tier.
        """
        mem = self._memory
        if mem is None or not hasattr(mem, "entity") or self._graph is None:
            return
        import time as _time
        now = _time.monotonic()
        if now - getattr(self, "_last_soft_thread_sync", 0.0) < config.settings.companion_soft_thread_sync_interval:
            return
        self._last_soft_thread_sync = now

        from nmem_sym import relationships
        pool = self._graph.pool
        owner = self.effective_owner()
        max_persons = max(0, int(config.settings.companion_soft_threads_max_persons))
        cap = max(1, int(config.settings.companion_soft_threads_per_person))
        try:
            ceiling = float(config.settings.companion_soft_thread_salience_ceiling)
        except (TypeError, ValueError):
            ceiling = 0.4
        ceiling = max(0.0, min(1.0, ceiling))
        if ceiling <= 0.0:
            return                              # a zero ceiling scales every matter to 0 → all dropped;
                                                # skip the whole pass so we don't burn LLM calls for nothing
        try:
            rels = await relationships.all_relationships(pool, owner_agent=owner)
        except Exception:  # noqa: BLE001
            return
        for rel in rels[:max_persons]:
            try:
                await self._sync_soft_threads_for_person(relationships, pool, owner, rel, cap, ceiling)
            except Exception as e:  # noqa: BLE001 — one bad person must not starve the rest of the pass
                log.debug("soft-thread producer: person sync failed (non-fatal): %s", e)

    async def _sync_soft_threads_for_person(self, relationships, pool, owner, rel, cap, ceiling) -> None:
        """Recall + extract + note + prune one person's soft threads. Split out so a single person's
        failure is isolated (caught by the caller); each write still goes through ``_safe``."""
        # Canonicalise the ref FIRST so the soft-thread id and the recall keys match the row note_thread
        # will actually write to — otherwise a row still under a non-canonical key (pre-alias-seed) would
        # mint one id this pass and a different one next pass (after the row migrates), duplicating matters.
        person_ref = rel.person_ref
        if not person_ref or person_ref == self._GENERIC_REQUESTER:
            return
        try:
            person_ref = await relationships.canonical_person_ref(pool, owner_agent=owner, ref=person_ref)
        except Exception:  # noqa: BLE001 — canonicalisation is fail-open; fall back to the raw ref
            pass
        content = await self._recall_person_content(person_ref)
        if not content.strip():
            return                              # no recalled content → nothing to extract (no LLM call)
        label = person_ref.split(":", 1)[1] if ":" in person_ref else person_ref  # drop the "person:" scheme
        matters = await self._extract_soft_matters(label, content)
        if not matters:
            return
        # No-reopen guard: read the person's current threads once so a matter they've already ENGAGED
        # (status 'addressed', set by reciprocation) isn't reopened into a fresh nudge (mirrors P1).
        try:
            cur = await relationships.get_relationship(pool, owner_agent=owner, person_ref=person_ref)
        except Exception:  # noqa: BLE001
            cur = None
        addressed_ids = {str(t.get("id")) for t in (getattr(cur, "open_threads", None) or [])
                         if isinstance(t, dict) and t.get("status") == "addressed"}
        for m in matters:
            salience = round(ceiling * m["salience"], 4)   # scale 0..1 into [0, ceiling]
            if salience <= 0.0:
                continue
            tid = self._soft_thread_id(person_ref, m["summary"])
            if tid in addressed_ids:
                continue                        # already engaged → don't reopen (P1 no-reopen parity)
            await self._safe("soft_thread_note", relationships.note_thread(
                pool, owner_agent=owner, person_ref=person_ref, summary=m["summary"],
                salience=salience, due_at=None, thread_id=tid))
        await self._safe("soft_thread_prune", self._prune_soft_threads(pool, owner, person_ref, cap))

    async def _prune_soft_threads(self, pool, owner: str, person_ref: str, cap: int) -> None:
        """Keep the soft-thread set BOUNDED: at most ``cap`` OPEN ``matter:`` threads (top-N by salience,
        the ones that actively nudge) plus at most ``cap`` ADDRESSED ones (bounded memory of what the
        person already engaged, so we don't re-nudge). Everything else soft — excess-open, and any older
        status — is PHYSICALLY DROPPED from the JSONB (not status-flipped), so LLM paraphrase drift can't
        grow the array without bound. Non-soft threads (``commit:`` etc.) are preserved untouched. A
        single rewrite of ``open_threads`` (no write when nothing is dropped)."""
        from nmem_sym import relationships
        rel = await relationships.get_relationship(pool, owner_agent=owner, person_ref=person_ref)
        if rel is None:
            return
        threads = list(rel.open_threads or [])

        def _sal(t):
            try:
                return float(t.get("salience"))
            except (TypeError, ValueError):
                return 0.0

        def _is_soft(t):
            return isinstance(t, dict) and str(t.get("id") or "").startswith(self._SOFT_THREAD_PREFIX)

        non_soft = [t for t in threads if not _is_soft(t)]
        open_soft = sorted((t for t in threads if _is_soft(t) and t.get("status") == "open"),
                           key=_sal, reverse=True)[:cap]
        addressed_soft = sorted((t for t in threads if _is_soft(t) and t.get("status") == "addressed"),
                                key=_sal, reverse=True)[:cap]
        kept = non_soft + open_soft + addressed_soft
        if len(kept) == len(threads):
            return                              # nothing dropped → no write
        await self._safe("soft_thread_prune_write", relationships.upsert_relationship(
            pool, owner_agent=owner, person_ref=person_ref, open_threads=kept))

    async def _sync_checkin_threads_from_affect(self) -> None:
        """Companion GENERATIVE lane (§13.5/§13.6) — the exit from suppress-only: turn a person's
        SUSTAINED affect DECLINE into a caring check-in thread ("presence matters here").

        For each trusted relationship, the trigger is a TREND, not a level: the medium affect baseline
        (ewma_valence) sitting ``companion_checkin_decline_threshold`` below the slow one
        (ewma_valence_long) — i.e. they've become more subdued than their OWN recent norm. Keying off the
        trend (not absolute negativity) is what lets this fire for a genuine downturn while NEVER firing
        for a habitually gruff/flat voice (stable baseline → no gap) — the honest resolution of the
        valence-only limitation the brake can't escape (§13.3).

        Mints/refreshes one ``checkin:<person>`` thread (salience clears the substance bar — a real
        check-in is substantive, §2.5, not an empty ping §2.3); the existing projection + gate carry it
        to outreach, so it still respects the whether-now brake (won't intrude during ACUTE distress —
        waits for a calmer moment), the cadence/backoff, and the dedup. Reconciles (resolves) the thread
        once the decline has closed (mood recovered / the slow baseline caught up). Rate-limited; gated
        companion_mode + companion_outreach_enabled + companion_attunement_enabled (call site);
        best-effort; dormant until a baseline is trusted."""
        if self._graph is None:
            return
        # long_alpha<=0 would FREEZE the slow baseline at its seed (never converging), so the trend gap
        # never closes → permanent false triggers. Treat it as "generative disabled" (honest; the config
        # note warns against it) rather than mis-firing.
        if float(config.settings.companion_affect_long_alpha) <= 0.0:
            return
        import time as _time
        now = _time.monotonic()
        if now - getattr(self, "_last_checkin_sync", 0.0) < config.settings.companion_checkin_sync_interval:
            return
        self._last_checkin_sync = now
        from nmem_sym import relationships
        pool = self._graph.pool
        owner = self.effective_owner()
        try:
            rels = await relationships.all_relationships(pool, owner_agent=owner)
        except Exception:  # noqa: BLE001
            return
        # The trigger keys off the SLOW baseline, so it uses its OWN (larger) trust bar, not the brake's.
        trust = max(1, int(config.settings.companion_checkin_trust_samples))
        mint_gap = float(config.settings.companion_checkin_decline_threshold)
        recover_gap = float(config.settings.companion_checkin_recovery_threshold)
        min_closeness = float(config.settings.companion_checkin_min_closeness)
        salience = max(0.0, min(1.0, float(config.settings.companion_checkin_salience)))
        for rel in rels:
            aff = rel.affect or {}
            tid = f"checkin:{rel.person_ref}"
            existing = next((t for t in (rel.open_threads or [])
                             if isinstance(t, dict) and t.get("id") == tid), None)
            status = existing.get("status") if existing else None
            try:
                trusted = int(aff.get("samples", 0)) >= trust
                gap = float(aff.get("ewma_valence_long")) - float(aff.get("ewma_valence")) if trusted else 0.0
            except (TypeError, ValueError):
                trusted, gap = False, 0.0
            # Hysteresis: MINT only on a clear decline (gap ≥ mint_gap); RESOLVE only once clearly
            # recovered (gap < recover_gap); in the deadband between, leave the thread as it is.
            if trusted and gap >= mint_gap:
                # Closeness gate (§13.6): a mood check-in is for a genuine companion relationship, not a
                # near-acquaintance. Below the bar we note nothing (the downturn is in the affect state,
                # not acted on) — no presumptuous outreach to someone we barely know.
                if float(rel.intimacy_level or 0.0) < min_closeness:
                    continue
                # No-reopen (mirrors the sibling producers): don't resurrect a check-in the person already
                # ENGAGED with (status 'addressed') — re-arming waits for a recovery→fresh-decline cycle
                # (the 'closed'/absent case below). And skip a redundant rewrite if it's already open.
                if status in ("open", "addressed"):
                    continue
                await self._safe("checkin_note", relationships.note_thread(
                    pool, owner_agent=owner, person_ref=rel.person_ref,
                    summary="A gentle check-in — their recent tone has trended a little lower than usual",
                    salience=salience, due_at=None, thread_id=tid))
            elif status == "open" and gap < recover_gap:
                # Recovered → stop nudging. status='closed' (a state change, not the person engaging —
                # 'addressed' is set only by their actual reciprocation in the return loop).
                await self._safe("checkin_resolve", relationships.resolve_thread(
                    pool, owner_agent=owner, person_ref=rel.person_ref, thread_id=tid, status="closed"))

    async def _refresh_relational_threads(self) -> None:
        """Companion C2 follow-up projection (mirrors the §6.4 competence projection).

        Turn each person's DUE open thread into a standing `relational_thread` concern on the
        `social` drive so it fires with a real hook to RETURN to (the 'remember + return' core).
        Due-ness is a BINARY GATE in C2a: a thread with a future ``due_at`` generates NO pressure
        (don't reach out before it's time), and once due (``due_at`` None, or now ≥ due_at) its
        pressure is its ``salience`` (a graded overdue-ness ramp — §4b.2's "× due-ness" factor — is
        deferred; today due-ness ∈ {gated-out, 1}). The concern
        is ``resolve_on_action=False`` — sending a relate does NOT clear it (non-instrumentality:
        relief is re-earned only by reciprocation, C2b), so this projection is the single owner of
        its lifecycle: it resolves a concern here once its thread is no longer open+due (addressed
        via resolve_thread, removed, or not-yet-due). Source-derived, fail-open; inert unless
        companion_outreach_enabled (gated at the call site).
        """
        drives = self._drives
        if drives is None or getattr(drives, "concerns", None) is None:
            return
        drive = drives.drives.get('social')
        if drive is None:                       # companion_mode off → no social drive → nothing to do
            return
        from nmem_sym import relationships
        import time as _t
        max_p = drive.params.max_pressure
        owner = self.effective_owner()
        now = _t.time()
        rels = await relationships.all_relationships(self._graph.pool, owner_agent=owner)
        live_keys: set[str] = set()
        for rel in rels:
            for t in (rel.open_threads or []):
                if not isinstance(t, dict) or t.get("status") != "open":
                    continue
                tid = t.get("id")
                if not tid:
                    continue
                due_at = t.get("due_at")
                try:
                    due_now = due_at is None or now >= float(due_at)
                except (TypeError, ValueError):
                    due_now = True              # unparseable due_at → treat as due (fail toward acting)
                if not due_now:
                    continue                    # not due yet → no pressure (don't nag before it's time)
                try:
                    salience = max(0.0, min(1.0, float(t.get("salience"))))
                except (TypeError, ValueError):
                    salience = 0.5
                if salience <= 0.0:
                    continue
                ref = {"thread_id": tid, "person_ref": rel.person_ref}
                summary = (t.get("summary") or "a thread")
                cc = drives.concerns.mirror(
                    'social', 'relational_thread', ref, min(max_p, salience),
                    summary[:200], max_p, activation_hint=summary[:200])
                cc.resolve_on_action = False    # §4c: sending doesn't relieve; reciprocation does
                live_keys.add(cc.key)
        # Resolve concerns whose thread is no longer open+due (addressed / removed / not-yet-due) —
        # this projection owns the relational_thread concern lifecycle end to end.
        for c in list(drives.concerns.all()):
            if (c.drive == 'social' and c.target_kind == 'relational_thread'
                    and c.key not in live_keys):
                drives.concerns.resolve(c.key, authorized=True)

    async def wait_next(self, max_sleep: float) -> None:
        """T102 event-wake passthrough for the host drive loop: sleep until the next projected
        pressure-threshold crossing, or until a pressure event wakes us early, bounded by max_sleep
        (drive_min_maintenance_interval_s). No-op fallback (plain sleep) if drives aren't up yet or the
        accumulator lacks the event machinery, so the host loop never wedges. The accumulator
        (drives.py) is the authority; this only bridges the host→sym boundary."""
        drives = self._drives
        waiter = getattr(drives, "wait_next", None)
        if drives is None or waiter is None:
            import asyncio as _asyncio
            await _asyncio.sleep(max_sleep)
            return
        await waiter(max_sleep=max_sleep)

    async def tick_drives(self, dt: float) -> list:
        """Advance drives by dt seconds. Returns any intents that fired.

        Call this periodically from your main loop or consolidation cycle.
        Pipeline: temporal awareness → drives tick → emotion processing.
        """
        if not self._drives:
            return []

        # One-time owner-scope normalization for isolated agents: fold legacy ''/NULL
        # rows onto effective_owner so every subsystem keys the same value. Runs before
        # the first owner-scoped read/write. Isolated-only + run-once (see helper).
        await self._safe("owner_normalize", self._maybe_normalize_owner_scope())

        # Rehydrate persisted native concerns once (Phase 3 #3), before the
        # first tick can act on them.
        await self._safe("concern_load", self._maybe_load_concerns())

        # §7.3b: rehydrate the developmental-maturity signals once, before arbitration, so a restart
        # doesn't reset a mature agent to newborn setpoints (inert unless the schedule is on).
        await self._safe("maturity_load", self._maybe_load_maturity())

        # Chronos (Phase 1): rehydrate the agent's temporal anchors once (age/awake/consolidation), so
        # the temporal organism keeps advancing across restarts. Inert unless chronos_enabled.
        await self._safe("chronos_load", self._maybe_load_temporal())

        # Chronos (Phase 4b): gentle oscillator→behaviour coupling — bias the novelty drive's passive
        # accumulation by the exploration rhythm + learned household activity. BEFORE arbitration so the
        # modulated rate applies this tick. Inert unless chronos_behaviour_enabled.
        await self._safe("chronos_behaviour", self._apply_temporal_behaviour())

        # §10/R4: refresh the recall-backoff eligibility projection out-of-band (here, async), so
        # the synchronous seed_recall pump can consult it without touching the DB. One indexed query
        # per tick; fail-open. Inert unless the contract flag is on.
        if config.settings.drives_contract_recall:
            await self._safe("recall_backoff_refresh", self._refresh_recall_backoff())

        # §6.4 competence contract: re-derive the capability standing-pressure projection from the
        # live source (self_capability_stats). Source-derived (no event/envelope); fail-open. Inert
        # unless the contract flag is on (and dormant until a weak capability is tracked).
        # ALSO gated on drives_relief_engine (codex astra): the contract's is_contract concern reaches
        # improve_capability → remedy + backoff ONLY through select_relief_action, which tick() uses
        # only when the engine is on. With the engine OFF the static DRIVE_ACTIONS map routes
        # competence to legacy 'extract' — which never reaches _do_improve_capability /
        # _record_competence_attempt, so a minted contract concern would re-fire every cooldown with
        # NO backoff (an unbounded extract loop). So don't mint standing concerns without the routing
        # substrate: no engine → legacy diffuse competence (byte-identical), no contract.
        # AND gated on self_capability_enabled (codex astra): the projection's SOURCE table
        # (self_capability_stats) is created LAZILY by record_capability_outcome, so with capability
        # tracking off the direct SELECT would fail every tick (warning tracebacks + error-counter
        # increments) instead of being dormant. No tracking → no source → skip: truly dormant.
        if (config.settings.drives_contract_competence and config.settings.drives_relief_engine
                and config.settings.self_capability_enabled):
            await self._safe("competence_projection", self._refresh_competence_projection())

        # A8 maintain: re-derive the actuator-availability standing-pressure projection from the live
        # source (capability_registry). Same stack dependency as the competence contract, for the same
        # reasons: the is_contract concern reaches restore_capability ONLY via select_relief_action
        # (consulted only when the relief engine is on) — with the engine off it would re-fire every
        # cooldown with no convergent action. And goal_registry_enabled gates the SOURCE table, which
        # register_actuators creates lazily, so without it the SELECT would fail every tick instead of
        # being dormant. Inert (byte-identical) unless maintain_drive_enabled constructed the drive.
        if (config.settings.maintain_drive_enabled and config.settings.drives_relief_engine
                and config.settings.goal_registry_enabled):
            await self._safe("maintain_projection", self._refresh_maintain_projection())

        # Companion follow-up-thread PRODUCER: project nmem memory's open commitments (already
        # LLM-extracted from conversation) into the relationships lane's open_threads — the WRITER
        # that gives the projection below real hooks to return to. Runs BEFORE the projection so a
        # freshly-noted thread is projected the same tick. Rate-limited; inert (byte-identical) unless
        # companion_mode AND companion_outreach_enabled; dormant if the memory layer has no commitments.
        if config.settings.companion_mode and config.settings.companion_outreach_enabled:
            await self._safe("relational_thread_producer",
                             self._sync_relational_threads_from_commitments())

        # Companion SOFT 'things that matter' PRODUCER (P2): a SECOND writer of open_threads beyond the
        # formal commitments above — LLM-extract interests/ongoing-situations/preferences from each
        # person's recalled content and note them as low-salience `matter:` threads. Its OWN opt-in flag
        # (LLM cost + churn), on top of companion_mode + companion_outreach_enabled; slow cadence + caps
        # inside. Inert (byte-identical) unless companion_soft_threads_enabled; dormant with no entity tier.
        if (config.settings.companion_mode and config.settings.companion_outreach_enabled
                and config.settings.companion_soft_threads_enabled):
            await self._safe("relational_soft_thread_producer",
                             self._sync_relational_threads_from_person_content())

        # Companion GENERATIVE check-in projection (§13.6): turn a person's SUSTAINED affect DECLINE into
        # a caring `checkin:` thread ("presence matters here") — the exit from suppress-only. Coupled to
        # the brake (owner decision): active under companion_attunement_enabled (which needs companion_mode
        # + outreach), no separate gate. Runs BEFORE the projection so a freshly-noted check-in projects
        # the same tick. Rate-limited; dormant until an affect baseline is trusted; inert (byte-identical)
        # unless attunement is on.
        if (config.settings.companion_mode and config.settings.companion_outreach_enabled
                and config.settings.companion_attunement_enabled):
            await self._safe("relational_checkin_producer", self._sync_checkin_threads_from_affect())

        # Companion C2 follow-up projection: turn each person's DUE open thread into a standing
        # `relational_thread` concern on the `social` drive (the 'remember + return' core). Same shape
        # as the competence projection — source-derived (reads relationships), fail-open, and routes
        # through select_relief_action, so gated on drives_relief_engine like competence. Inert
        # (byte-identical) unless companion_mode AND companion_outreach_enabled; dormant until a
        # thread is noted.
        if (config.settings.companion_mode and config.settings.companion_outreach_enabled
                and config.settings.drives_relief_engine):
            await self._safe("relational_thread_projection", self._refresh_relational_threads())

        # §7.3b: refresh the maturity graph-size cache on a slow cadence (≥60s). In the COMMON tick
        # path (not the obligation-only meta-arbiter) and independent of dreamstate, so the
        # developmental stage advances even for a shared-graph contributor with obligations disabled.
        # Only when the schedule is on; fail-safe (_refresh_maturity_node_count keeps the last value).
        if config.settings.drives_maturity_schedule:
            import time as _t
            _mono = _t.monotonic()
            if _mono - self._maturity_count_refreshed_at >= 60.0:
                self._maturity_count_refreshed_at = _mono
                await self._safe("maturity_node_count", self._refresh_maturity_node_count())

        # Integration drive intake (Phase-1 WIRE): reconcile the external sensory grounding state
        # into cross-system integration pressure. Source-derived (reads the sensory DB nmem-sym
        # already reads), fail-open, and gated on sensory_context_enabled — same shape as the
        # competence projection above; inert (byte-identical) for a non-embodied agent. Emits only
        # on genuine grounding transitions, so a steady store adds no pressure.
        if config.settings.sensory_context_enabled:
            if self._sensory_reconciler is None:
                from nmem_sym.integration import SensoryGroundingReconciler
                self._sensory_reconciler = SensoryGroundingReconciler()
            await self._safe("sensory_reconcile",
                             self._sensory_reconciler.reconcile(self.feed_event))

        # Temporal awareness: check for silence, overdue predictions, staleness
        if self._temporal:
            await self._safe("temporal_tick", self._temporal.tick(
                self._graph.pool, self._drives,
            ))

        # Mirror nmem's pending curiosity signals into concerns (Phase 2),
        # rate-limited so we don't poll nmem's DB every tick.
        await self._safe("curiosity_concern_sync", self._sync_curiosity_concerns())

        # Loop 2f: belief-fall audit — mature any damped stamp whose target belief has fallen. Runs
        # BEFORE the shame drain + arbiter so audit-minted guilt gets the same-tick shame assessment.
        await self._safe("belief_fall_audit", self._audit_damped_stamps())

        # Loop 2e: if an omission guilt matured in on_event (sync — can't await there), run the same
        # thresholded SHAME assessment commission guilt gets via _self_deceive → _maybe_shame. This
        # MUST run BEFORE the arbiter below: if guilt wins this tick, _do_reckon would discharge the
        # concern first and _maybe_shame would then see sub-threshold guilt and lose the assessment
        # (commission assesses immediately after minting, pre-arbitration — match that) (codex).
        if (self._affective_on()
                and getattr(self._drives, "_omission_matured_pending", False)):
            self._drives._omission_matured_pending = False
            await self._safe("omission_shame", self._maybe_shame())

        # #6: refresh LTP-coupled decay protection (throttled, off the hot path) BEFORE any tick path
        # runs decay, so a drive powering recent productive learning decays slower this cycle.
        await self._safe("ltp_decay_protection", self._maybe_refresh_ltp_protection())

        # ── Meta-arbiter (0.9.0): intrinsic drives vs extrinsic obligations ──
        # An obligation can win the single action slot this cycle; if it does,
        # the intrinsic drives still advance (accumulate/decay) but don't fire.
        if self._obligations is not None:
            # Meta-arbiter path stays timer-stepped for now; event-mode lazy settle
            # applies to the pure-drive path below (event-mode + obligations is a follow-up).
            intents = await self._run_meta_arbiter(dt)
        elif config.settings.drives_wake_mode == "event":
            intents = await self._drives.evaluate(self._drives._clock())
        else:
            intents = await self._drives.tick(dt)

        # Persist native concerns on a debounced cadence (Phase 3 #3).
        await self._safe("concern_flush", self._maybe_flush_concerns())

        # §7.3b: persist the developmental-maturity signals on the same debounced cadence.
        await self._safe("maturity_flush", self._maybe_flush_maturity())

        # Chronos: persist the temporal anchors on the same debounced cadence (self-throttled).
        await self._safe("chronos_flush", self._maybe_flush_temporal())

        # Emotional processing (if enabled)
        if self._emotion:
            await self._safe("emotion_tick", self._emotion.tick(
                self._drives, self._stats, intents, self._obligations,
            ))

        # Metacognitive canary (Level 4): sample the directive against live self-state
        # and LOG it — applies nothing. Collects the real pressure→directive distribution.
        await self._safe("metacog_canary", self._metacog_canary_sample())

        # Relational surface canary (Step 3): sample the RelationalDirective from the
        # grounded relational stance and LOG the would-boost — applies nothing. NOT via
        # _safe: a canary failure must not increment stats.errors (interoception consumes
        # that → arousal/valence), else "inert on behaviour" would be false on the error
        # path (codex surface #2). The method is fully self-contained + never raises.
        await self._relational_canary_sample()

        # Young-agent self-sustain: if enough NEW nodes accreted since the last dreamstate, run one
        # (self-organizes + emits curiosity). Placed AFTER the meta-arbiter so a long dreamstate can't
        # delay obligation arbitration this tick — matching the coherence-drive dreamstate, which also
        # runs post-arbitration. No-op when dream_node_backlog == 0 or growth is below threshold.
        await self._safe("dreamstate_backlog", self._maybe_dreamstate_on_growth())

        # Chronos (Phase 2): consolidation from accumulated time-pressure (inert unless the behaviour
        # flag is on). Placed beside the growth trigger — both are post-arbitration dreamstate paths.
        await self._safe("dreamstate_on_time", self._maybe_dreamstate_on_time())

        # Active Reflection (Integrated Agency KI-2): when reflection pressure is due, reflect on OWN
        # reasoning history → damped self-observations. Runs IN the tick (no new task); gated on
        # reflection_enabled + reflection_due + a cooldown. Inert unless reflection_enabled.
        await self._safe("reflection", self._maybe_reflect())

        return intents

    async def _audit_damped_stamps(self) -> None:
        """Loop 2f — belief-fall maturation. Scan the live damped-signal stamps and mature any whose
        target belief has FALLEN (a disputed hypothesis superseded/archived/gone; a contradicted
        edge LTD-weakened past threshold / at the weight floor / gone), retire as VINDICATED any
        whose belief was upheld (a disputed hypothesis later grounded), and leave the rest decaying
        toward naivety. Read-only on the graph (two batched queries); guilt is minted as a local A7
        papered_over concern. Debounced; best-effort — a failure never disrupts the tick."""
        if not (config.settings.drives_omission_guilt and self._affective_on()
                and self._graph is not None and self._drives is not None):
            return
        now = self._drives._clock()
        if now - getattr(self, "_last_stamp_audit", 0.0) < config.settings.belief_fall_audit_interval_s:
            return
        self._last_stamp_audit = now
        # Settle lazy concern decay FIRST (event wake mode applies decay lazily in evaluate(), which
        # runs after this audit). Otherwise a stamp whose naivety window already elapsed still looks
        # live here and would mature guilt outside its window, and the guilt minted below would later
        # absorb this idle interval's fermentation when evaluate() settles. Advancing _last_settle
        # here makes that later settle a ~0 no-op. Timer mode decays via tick(dt) — don't double it.
        if config.settings.drives_wake_mode == "event":
            self._drives.settle_all(now)
        stamps = self._drives.damped_stamps()
        if not stamps:
            return
        pool = self._graph.pool
        hyp_ids = [int(s.target_ref["hypothesis_id"]) for s in stamps
                   if s.target_kind == "hypothesis" and s.target_ref.get("hypothesis_id") is not None]
        edge_ids = [int(s.target_ref["existing_edge_id"]) for s in stamps
                    if s.target_kind == "edge_pair" and s.target_ref.get("existing_edge_id") is not None]
        hyp_status: dict[int, str] = {}
        edge_state: dict[int, tuple[float, float]] = {}
        try:
            if hyp_ids:
                for r in await pool.fetch(
                        "SELECT id, status FROM symbol_hypotheses WHERE id = ANY($1::bigint[])", hyp_ids):
                    hyp_status[int(r["id"])] = r["status"]
            if edge_ids:
                for r in await pool.fetch(
                        "SELECT id, ltd_score, weight FROM symbol_edges WHERE id = ANY($1::bigint[])", edge_ids):
                    edge_state[int(r["id"])] = (float(r["ltd_score"] or 0.0), float(r["weight"] or 0.0))
        except Exception:
            log.debug("Belief-fall audit: fetch failed", exc_info=True)
            return
        floor = config.LTD_WEIGHT_FLOOR
        thresh = config.settings.edge_fall_ltd_score
        matured = vindicated = 0
        for s in stamps:
            # Revalidate: on_event could have matured/retired (or re-damped) this stamp while the
            # fetch above was suspended. Only act if the SAME stamp object is still live, else we'd
            # double-charge omission guilt or consume a fresh replacement stamp (codex).
            if self._drives.concerns.get(s.key) is not s:
                continue
            if s.target_kind == "hypothesis":
                hid = s.target_ref.get("hypothesis_id")
                if hid is None:
                    continue
                st = hyp_status.get(int(hid))
                if st is None or st in ("superseded", "archived"):   # fell (or gone)
                    self._drives.mature_omission_from_stamp(s); matured += 1
                elif st == "grounded":                               # the dispute was wrong
                    self._drives.retire_vindicated_stamp(s.key); vindicated += 1
                # else 'disputed' / 'speculative' → still contested, leave it decaying
            elif s.target_kind == "edge_pair":
                eid = s.target_ref.get("existing_edge_id")
                if eid is None:
                    continue
                state = edge_state.get(int(eid))
                if state is None or state[0] >= thresh or state[1] <= floor + 1e-9:   # fell (or gone)
                    self._drives.mature_omission_from_stamp(s); matured += 1
        if matured or vindicated:
            log.info("Loop2f: belief-fall audit — %d matured to omission guilt, %d vindicated (retired)",
                     matured, vindicated)
            await viz_emit("affect.belief_fall_audit", {"matured": matured, "vindicated": vindicated})

    async def _metacog_canary_sample(self) -> None:
        """Level-4 canary observer: compute the ControlDirective from live self-state and
        LOG it (with the raw provenance) when it suggests any deliberation — applies
        NOTHING. Runs each drive tick when ``NMEM_SYM_METACOG_ENABLED``, so we collect the
        real pressure→directive distribution and can calibrate the raw-pressure→
        deliberation scale before any actuator goes active. Fail-open (wrapped by
        ``_safe``); owner-scoped to this bridge's agent_id. Quiet ticks (no deliberation)
        log nothing, so this adds no noise when the agent is homeostatically calm."""
        if not getattr(config.settings, "metacog_enabled", False):
            return
        from nmem_sym import metacog
        ctx = metacog.ControlContext(agent_id=self.effective_owner())
        directive = await metacog.directive_for(self._graph.pool, ctx,
                                                live_concerns=self._live_concerns())
        if directive.input_state is not metacog.InputState.OK or directive.deliberation <= 0.0:
            return
        recs = metacog.bind_directive(
            directive, frozenset({"reasoning_effort", "model_tier", "retrieval", "defer"}))
        # Log on CHANGE only — the drive tick fires every few seconds and a homeostatic
        # baseline (e.g. a flat resting uncertainty) would otherwise emit an identical
        # line each tick (~17k/day). Dedup on the salient fields so we capture the
        # distribution's structure (each distinct directive once) without flooding.
        key = (round(directive.deliberation, 2), directive.invoke_specialist,
               directive.seek_corroboration, directive.action.value,
               tuple(sorted(recs.items())))
        if key == getattr(self, "_last_metacog_canary_key", None):
            return
        self._last_metacog_canary_key = key
        log.info(
            "[metacog canary] deliberation=%.2f decision_confidence=%.2f "
            "seek_corroboration=%s specialist=%s action=%s | provenance=%s | would_recommend=%s",
            directive.deliberation, directive.decision_confidence,
            directive.seek_corroboration, directive.invoke_specialist,
            directive.action.value, directive.provenance, recs,
        )
        await viz_emit("metacog.directive", {
            "stance": directive.action.value,
            "confidence": directive.decision_confidence,
        })

    async def _relational_canary_sample(self) -> None:
        """Relational surface canary (Step 3): compute the RelationalDirective from the
        grounded relational stance and LOG it — applies NOTHING. Self-contained and
        NEVER raises (must not perturb the drive loop or its error signals). Bounds the
        DB read with a short deadline (a stalled query can't delay ticks — codex surface
        #1), throttles the read (the stance moves slowly — no per-tick scan, codex #6),
        and logs on state CHANGE incl. transitions to empty/error/recovery so the canary
        distribution is auditable (codex #4). Calibration before any 'active' promotion."""
        import asyncio
        import time
        try:
            from nmem_sym import relational_surface as rs
            m = rs.mode()
            if m == "off":
                return
            # Throttle: only re-read every ~interval s (stance is slow-moving).
            now = time.monotonic()
            last_ts = getattr(self, "_last_relational_canary_ts", 0.0)
            if now - last_ts < 45.0:
                return
            self._last_relational_canary_ts = now

            # Canonical owner (see effective_owner): read the stance under the SAME key
            # the producer/consolidator wrote, else it is silently empty.
            directive = await asyncio.wait_for(
                rs.directive_for(self._graph.pool, owner_agent=self.effective_owner()),
                timeout=3.0)

            # Canonical state key: mode + input_state + boost shape. Logging every
            # transition (incl. → empty/error and recovery) keeps the calibration honest.
            boost_shape = tuple(sorted((nid, round(b, 2))
                                       for nid, b in directive.attention_boost.items()))
            key = (m, directive.input_state, boost_shape)
            if key == getattr(self, "_last_relational_canary_key", None):
                return
            self._last_relational_canary_key = key
            log.info(
                "[relational canary] mode=%s input=%s oriented_around=%s | would_boost=%s | provenance=%s",
                m, directive.input_state,
                [(it.label or it.counterpart_ref, round(rs._clamp01(it.strength), 2))
                 for it in directive.oriented_around[:5]],
                {nid: b for nid, b in list(directive.attention_boost.items())[:8]},
                directive.provenance,
            )
            _top = directive.oriented_around[0] if directive.oriented_around else None
            await viz_emit("relational.directive", {
                "counterpart": (getattr(_top, "label", None) or getattr(_top, "counterpart_ref", None)) if _top else None,
                "stance": m,
            })
        except Exception:  # noqa: BLE001 — canary is diagnostics only; never surface into cognition
            log.debug("relational canary sample failed (non-fatal)", exc_info=True)

    # ── Curiosity ↔ concern bridge (Phase 2) ──────────────────

    # nmem curiosity trigger_type → nmem-sym drive whose concern it becomes.
    _CURIOSITY_TRIGGER_DRIVE = {
        "contradiction": "coherence",
        "conflict": "coherence",
        "missing_information": "novelty",
        "gap": "novelty",
        "unusual_pattern": "uncertainty",
    }

    async def _sync_curiosity_concerns(self) -> None:
        """Mirror nmem's pending curiosity signals into concerns.

        Pull-based and idempotent: each eligible pending signal becomes a
        concern whose pressure *tracks* its composite_score, keyed by signal id
        so re-syncing an unchanged signal is a no-op. Signals that fall out of
        the eligible set have their mirrored concerns removed. Rate-limited so
        we don't poll nmem's DB every tick.
        """
        drives = self._drives
        if (
            drives is None or drives.concerns is None
            or not config.settings.curiosity_concerns_enabled
            or self._memory is None or not hasattr(self._memory, "cognitive")
        ):
            return

        import time as _time
        now = _time.monotonic()
        if now - getattr(self, "_last_curiosity_sync", 0.0) < config.settings.curiosity_sync_interval:
            return
        self._last_curiosity_sync = now

        try:
            signals = await self._memory.cognitive.list_pending_curiosity(
                min_composite=config.settings.curiosity_concern_min_composite,
                limit=config.settings.curiosity_sync_limit,
            )
        except Exception as e:
            log.debug("Curiosity sync: list failed: %s", e)
            return

        store = drives.concerns
        seen: set[str] = set()
        scale = config.settings.curiosity_concern_scale
        # Slice 3a (ASK-human): tag the uncertainty concern as outward-seeking when the gap is one
        # the agent can't resolve alone (high uncertainty). select_relief_action then routes it to
        # `communicate` (ask a person) instead of internal `explore`. Set each sync (True OR False)
        # so a signal whose uncertainty later drops flips back to internal exploration.
        ask_on = config.settings.ask_human_enabled
        ask_thr = config.settings.ask_uncertainty_threshold
        for sig in signals:
            summary = sig.summary or ""
            if config.settings.curiosity_multiaxis_mirror:
                # Multi-axis: mirror EACH scored axis to its own drive, pressure ∝ that axis's
                # score — so a novelty-dominant signal that ALSO carries uncertainty/conflict
                # surfaces that sub-dominant pressure instead of discarding it (winner-take-all
                # on trigger_type below). Keyed per (signal, axis) so axes reconcile
                # independently. A near-zero axis is skipped (curiosity_axis_min_score) so it
                # doesn't spawn a zero-pressure noise concern.
                floor = config.settings.curiosity_axis_min_score
                for drive_name, score in (("novelty", sig.novelty_score),
                                          ("uncertainty", sig.uncertainty_score),
                                          ("coherence", sig.conflict_score)):
                    if score is None or score < floor:
                        continue
                    drive = drives.drives.get(drive_name)
                    if drive is None:
                        continue
                    pressure = min(drive.params.max_pressure, score * scale)
                    c = store.mirror(
                        drive_name, "curiosity_signal",
                        {"curiosity_signal_id": sig.id, "axis": drive_name},
                        pressure, f"curiosity[{drive_name}:{sig.trigger_type}]: {summary[:80]}",
                        drive.params.max_pressure, activation_hint=summary,
                    )
                    if drive_name == "uncertainty":
                        c.needs_outward = ask_on and score >= ask_thr
                    seen.add(c.key)
                continue
            # Winner-take-all (prior behaviour): one concern on the trigger_type drive.
            drive_name = self._CURIOSITY_TRIGGER_DRIVE.get(sig.trigger_type, "novelty")
            drive = drives.drives.get(drive_name)
            if drive is None:
                continue
            pressure = min(drive.params.max_pressure, sig.composite_score * scale)
            desc = f"curiosity[{sig.trigger_type}]: {summary[:80]}"
            c = store.mirror(
                drive_name, "curiosity_signal", {"curiosity_signal_id": sig.id},
                pressure, desc, drive.params.max_pressure,
                activation_hint=summary,
            )
            if drive_name == "uncertainty":
                c.needs_outward = ask_on and (getattr(sig, "uncertainty_score", 0.0) or 0.0) >= ask_thr
            seen.add(c.key)

        # Reconcile: drop mirrored concerns whose signal is no longer eligible
        # (resolved elsewhere, decayed below threshold, or gone).
        for key in store.keys_of_kind("curiosity_signal") - seen:
            c = store.get(key)
            # A6: don't drop a mirrored concern whose action is IN FLIGHT — its absence here often
            # only reflects the bounded/rate-limited pending-signal window, not real resolution.
            # Resolving it would lose the guard, and when the still-pending signal reappears mirror()
            # would recreate it unguarded → duplicate dispatch. Keep it until its action completes
            # (discharge()/acting-timeout releases the guard, then a later sync can drop it).
            if c is not None and c.acting:
                continue
            store.resolve(key)

        if signals:
            log.debug("Curiosity sync: mirrored %d pending signal(s)", len(signals))

    async def _on_concern_resolved(self, info: dict) -> None:
        """Write a resolved signal-derived concern back to nmem's queue."""
        if info.get("target_kind") != "curiosity_signal":
            return
        if self._memory is None or not hasattr(self._memory, "cognitive"):
            return
        sid = (info.get("target_ref") or {}).get("curiosity_signal_id")
        if sid is None:
            return
        try:
            await self._memory.cognitive.resolve_curiosity(
                sid, outcome="addressed", resolved_by="nmem-sym",
            )
            log.info("Curiosity signal #%s resolved by drive action", sid)
        except Exception as e:
            log.debug("Curiosity resolve write-back failed for #%s: %s", sid, e)

    # ── Concern persistence (Phase 3 #3) ──────────────────────

    _MATURITY_TABLE_SQL = (
        "CREATE TABLE IF NOT EXISTS symbol_drive_maturity ("
        " owner_agent text PRIMARY KEY,"
        " genuine_discharges bigint NOT NULL DEFAULT 0,"
        " discharge_ewma jsonb NOT NULL DEFAULT '{}'::jsonb,"
        " updated_at double precision NOT NULL DEFAULT 0)")

    async def _maybe_load_maturity(self) -> None:
        """§7.3b: rehydrate the persisted developmental signals (cumulative genuine discharges +
        per-drive success EWMA) once, BEFORE the first arbitration, so a restart doesn't drop a
        mature agent back to stage 0 / newborn setpoints. Owner-scoped; fail-open."""
        drives = self._drives
        if (drives is None
                or not config.settings.drives_maturity_schedule
                or getattr(self, "_maturity_loaded", False)):
            return
        self._maturity_loaded = True  # attempt exactly once
        import json
        pool = self._graph.pool
        try:
            await pool.execute(self._MATURITY_TABLE_SQL)
            row = await pool.fetchrow(
                "SELECT genuine_discharges, discharge_ewma FROM symbol_drive_maturity "
                "WHERE owner_agent = $1", self.effective_owner())
        except Exception as e:  # noqa: BLE001
            log.debug("Maturity load: setup/fetch failed: %s", e)
            return
        if row is None:
            return
        ewma = row["discharge_ewma"]
        if isinstance(ewma, str):
            ewma = json.loads(ewma)
        drives.restore_maturity(row["genuine_discharges"], ewma)

    async def _maybe_flush_maturity(self) -> None:
        """§7.3b: debounced upsert of the developmental signals. Persisted INDEPENDENTLY of
        concern_persistence_enabled — enabling the maturity schedule is sufficient — so developmental
        progress survives restarts even when concern persistence is off (reusing only its cadence
        interval, not its flag). Fail-open, so a no-DB agent silently no-ops."""
        drives = self._drives
        if (drives is None
                or not config.settings.drives_maturity_schedule):
            return
        import time as _time
        now = _time.monotonic()
        if now - getattr(self, "_last_maturity_flush", 0.0) < config.settings.concern_persist_interval:
            return
        self._last_maturity_flush = now
        import json
        snap = drives.maturity_snapshot()
        try:
            await self._graph.pool.execute(self._MATURITY_TABLE_SQL)
            await self._graph.pool.execute(
                "INSERT INTO symbol_drive_maturity"
                " (owner_agent, genuine_discharges, discharge_ewma, updated_at)"
                " VALUES ($1,$2,$3::jsonb,$4)"
                " ON CONFLICT (owner_agent) DO UPDATE SET"
                " genuine_discharges = EXCLUDED.genuine_discharges,"
                " discharge_ewma = EXCLUDED.discharge_ewma,"
                " updated_at = EXCLUDED.updated_at",
                self.effective_owner(), int(snap["genuine_discharges"]),
                json.dumps(snap["discharge_ewma"]), now)
        except Exception as e:  # noqa: BLE001
            log.debug("Maturity flush failed: %s", e)

    async def _maybe_load_temporal(self) -> None:
        """Chronos (Phase 1): rehydrate the agent's durable temporal anchors once — age / awake /
        last-consolidation — into a per-agent ``Chronos`` held on the bridge. Constructs lazily under
        the canonical owner (so it runs after owner_normalize) and stamps THIS process's activation.
        Gated on ``chronos_enabled``; fail-open (a no-DB agent silently has no temporal self)."""
        if not config.settings.chronos_enabled or getattr(self, "_chronos", None) is not None:
            return
        try:
            from nmem_sym.chronos import Chronos
            self._chronos = Chronos(self.effective_owner())
            await self._chronos.ensure_loaded(self._graph.pool)
        except Exception as e:  # noqa: BLE001 — the temporal organism is additive; never break the tick
            log.debug("chronos load failed: %s", e)
            self._chronos = None

    async def _maybe_flush_temporal(self) -> None:
        """Chronos: debounced persist of the temporal anchors (self-throttled). Fail-open."""
        ch = getattr(self, "_chronos", None)
        if ch is None:
            return
        try:
            await ch.flush(self._graph.pool)
        except Exception as e:  # noqa: BLE001
            log.debug("chronos flush failed: %s", e)

    async def _apply_temporal_behaviour(self) -> None:
        """Chronos Phase 4b: gentle, bounded oscillator→behaviour coupling — the endogenous rhythms +
        the learned household rhythm bias AUTONOMOUS tendency. Modulates the NOVELTY drive's passive
        accumulation (more exploratory at the exploration-oscillator peak / when the household is active;
        conservative in their quiet hours). Never touches arbitration ranking; the factor is clamped so
        the rate can't explode or vanish; a direct request always wins (this only shapes background drive
        pressure). The reflection→consolidation coupling is applied in _maybe_dreamstate_on_time. Runs
        each tick before arbitration; gated on chronos_behaviour_enabled; fail-open."""
        ch = getattr(self, "_chronos", None)
        drives = self._drives
        if ch is None or drives is None or not config.settings.chronos_behaviour_enabled:
            return
        try:
            import time as _t
            now = _t.time()
            # Refresh the learned household-active signal on a slow cadence (it's a DB read, not per-tick).
            mono = _t.monotonic()
            if mono - getattr(self, "_household_active_at", 0.0) > 300.0:
                self._household_active_at = mono
                try:
                    from nmem_sym import temporal_expectations as te
                    self._household_active = await te.household_activity_level(
                        self._graph.pool, self.effective_owner(), now)
                except Exception:  # noqa: BLE001
                    self._household_active = None
            novelty = drives.drives.get("novelty")
            if novelty is not None:
                from nmem_sym.drives import PASSIVE_PRESSURES
                base = PASSIVE_PRESSURES.get("novelty", 0.0)
                novelty.passive_rate = ch.novelty_passive_factor(
                    base, now, household_active=getattr(self, "_household_active", None))
        except Exception as e:  # noqa: BLE001 — behaviour coupling is additive; never break the tick
            log.debug("chronos behaviour coupling failed: %s", e)

    async def record_human_arrival(self, principal: str, occurred_at: float | None = None) -> None:
        """Chronos Phase 3: record that a person interacted NOW — the arrival signal the temporal-
        expectations learner buckets by local hour to anticipate them ("they'll appear soon") and
        notice deviations ("unusual"). Called from the chat path per authenticated turn. Owner-scoped;
        gated on chronos_expectations_enabled; fail-open (a no-DB / sym-less turn silently no-ops)."""
        if not principal or not config.settings.chronos_expectations_enabled:
            return
        try:
            import time as _t
            from nmem_sym import temporal_expectations as te
            ref = principal if ":" in principal else f"person:{principal}"
            await te.record_arrival(self._graph.pool, self.effective_owner(), ref,
                                    occurred_at if occurred_at is not None else _t.time())
        except Exception as e:  # noqa: BLE001
            log.debug("record_human_arrival failed: %s", e)

    async def _maybe_load_concerns(self) -> None:
        """Rehydrate persisted native concerns once, with away-time decay and
        validate-on-load so stale/orphaned concerns are dropped."""
        drives = self._drives
        if (
            drives is None or drives.concerns is None
            or not config.settings.concern_persistence_enabled
            or getattr(self, "_concerns_loaded", False)
        ):
            return
        # T074: do NOT latch _concerns_loaded here — a transient fetch failure
        # (e.g. DB not ready at boot) would then permanently skip the load, and the
        # next flush would prune the durable snapshot it never loaded. Set the flag
        # only once the snapshot has actually been read (below the fetch).

        import json
        import time as _time
        from nmem_sym.concerns import CONCERNS_TABLE_SQL, Concern

        pool = self._graph.pool
        # Owner-scope the load (T055): rehydrate ONLY this agent's concerns. The old unscoped
        # `SELECT * FROM symbol_concerns` pulled every agent's rows into this store on a shared
        # graph — one agent booting adopted its peers' pressures as its own. The isolated fold
        # (run at 2249, before this load) has already migrated legacy ''/NULL rows onto
        # effective_owner(), so scoping to it loses nothing on an isolated DB.
        owner = self.effective_owner()
        try:
            await pool.execute(CONCERNS_TABLE_SQL)
            rows = await pool.fetch(
                "SELECT * FROM symbol_concerns WHERE owner_agent = $1", owner)
        except Exception as e:
            # T074: leave _concerns_loaded False so a later tick retries the load;
            # returning here must NOT count as "loaded" (see flush prune guard).
            log.debug("Concern load: setup/fetch failed; will retry: %s", e)
            return
        # T074: do NOT latch the flag here — the snapshot has reached the fetch RESULT, not
        # the in-memory store. A raise in the row-processing loop below (e.g. a legacy row
        # with NULL pressure_saved_at AND last_reinforced → float(None)) would otherwise leave
        # the flag True with an empty/partial store, and the next flush would prune the whole
        # snapshot — T074 relocated. Latch only after rehydrate() has populated the store.

        now = _time.time()
        store = drives.concerns
        revived: list[Concern] = []
        drop: list[str] = []
        for row in rows:
            ref = row["target_ref"]
            if isinstance(ref, str):
                ref = json.loads(ref)
            # T040: away-time is the DOWNTIME since the pressure was persisted (pressure_saved_at),
            # not since last_reinforced — the stored pressure already reflects all in-session decay up
            # to the flush, so decaying from last_reinforced double-counts the pre-flush span and
            # over-erases concerns on a frequently-restarting agent. Legacy rows (written before this
            # column) carry NULL → fall back to last_reinforced for one boot until the next flush.
            saved_at = row["pressure_saved_at"]
            if saved_at is None:
                saved_at = row["last_reinforced"]
            away = max(0.0, now - float(saved_at))
            if store.is_durable_drive(row["drive"]):
                # A7: a DURABLE guilt obligation does NOT decay — it ferments (rises). So do NOT
                # subtract away-decay (that would let repeated restarts knock a fermented obligation
                # back below the reckoning threshold indefinitely). Preserve the persisted (already
                # fermented) pressure, floored at the durable minimum. Never dropped.
                pressure = max(float(row["pressure"]), store.floor + 1e-6)
            else:
                # Away-time decay: a normal concern down for a long stretch should not wake at full
                # pressure.
                pressure = float(row["pressure"]) - store.decay_rate_for(row["drive"]) * away
                if pressure <= store.floor:
                    drop.append(row["key"])
                    continue
            if not await self._concern_target_valid(row["target_kind"], ref):
                drop.append(row["key"])
                continue
            revived.append(Concern.from_row(
                {**dict(row), "target_ref": ref, "pressure": pressure}))

        added = store.rehydrate(revived)
        self._concerns_loaded = True  # T074: store is now populated — rehydrate exactly once
        if drop:
            try:
                # Owner-scope the delete (T055): only ever prune THIS owner's decayed rows —
                # `drop` keys came from this owner's loaded set, but a peer could share a key.
                await pool.execute(
                    "DELETE FROM symbol_concerns WHERE owner_agent = $1 AND key = ANY($2::text[])",
                    owner, drop)
            except Exception as e:
                log.debug("Concern load: prune failed: %s", e)
        if added or drop:
            log.info("Concern load: revived %d, dropped %d stale", added, len(drop))

    async def _maybe_flush_concerns(self) -> None:
        """Debounced upsert of native concerns + prune of departed keys."""
        drives = self._drives
        if (
            drives is None or drives.concerns is None
            or not config.settings.concern_persistence_enabled
        ):
            return

        import time as _time
        now = _time.monotonic()
        if now - getattr(self, "_last_concern_flush", 0.0) < config.settings.concern_persist_interval:
            return
        self._last_concern_flush = now

        import json
        pool = self._graph.pool
        store = drives.concerns
        owner = self.effective_owner()
        # T040: the wall-clock instant each concern's pressure was last CURRENT — persisted so a
        # restart reload decays only the real elapsed span (now − saved_at). This is computed
        # PER-CONCERN below as max(decay_wall, last_reinforced):
        #  • `decay_wall` = the last tick's concern decay. Concern pressure decays only in the drive
        #    tick — it stops between ticks and while an inline handler runs (catching up next tick) —
        #    so the flush (which runs AFTER the tick+handlers) is NOT the pressure's "as of" time;
        #    subtracting the owed span avoids under-counting the handler gap on reload (codex R3).
        #  • but a concern CREATED/reinforced DURING that handler (after the decay) is current as of
        #    its OWN last_reinforced, not the earlier decay — backdating it to decay_wall would
        #    over-decay (and delete) a brand-new concern on an immediate reload (codex R4). Its
        #    last_reinforced (wall-clock) is the later, correct baseline.
        decay_wall = _time.time() - drives.seconds_since_concern_decay()
        try:
            for r in store.serialize_native():
                # ON CONFLICT (owner_agent, key) — T055: the identity is now composite (migration
                # 036 / CONCERNS_TABLE_SQL). The old ON CONFLICT (key) alone meant two agents'
                # identical concern keys collided and this UPDATE reassigned the row's owner to the
                # last writer; the composite target lets each owner keep its own row.
                await pool.execute(
                    """
                    INSERT INTO symbol_concerns
                        (key, drive, target_kind, target_ref, description,
                         pressure, times_reinforced, times_acted, created_at,
                         last_reinforced, activation_hint, owner_agent, pressure_saved_at,
                         suspended_until)
                    VALUES ($1,$2,$3,$4::jsonb,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14)
                    ON CONFLICT (owner_agent, key) DO UPDATE SET
                        pressure = EXCLUDED.pressure,
                        times_reinforced = EXCLUDED.times_reinforced,
                        times_acted = EXCLUDED.times_acted,
                        description = EXCLUDED.description,
                        last_reinforced = EXCLUDED.last_reinforced,
                        activation_hint = EXCLUDED.activation_hint,
                        pressure_saved_at = EXCLUDED.pressure_saved_at,
                        suspended_until = EXCLUDED.suspended_until
                    """,
                    r["key"], r["drive"], r["target_kind"], json.dumps(r["target_ref"]),
                    r["description"], r["pressure"], r["times_reinforced"],
                    r["times_acted"], r["created_at"], r["last_reinforced"],
                    r["activation_hint"], owner,
                    max(decay_wall, float(r["last_reinforced"])),   # T040: per-concern "as of" wall-clock
                    float(r.get("suspended_until") or 0.0),         # T078: persist the suspension deadline
                )
            # Prune rows for concerns that have since resolved/decayed away — owner-scoped
            # (T055): the old unscoped SELECT+DELETE meant this agent's flush wiped EVERY other
            # agent's concerns (their keys weren't in this store's keep-set). Only ever prune
            # this owner's own departed keys.
            # T074 defense-in-depth: NEVER prune before the snapshot has been loaded. If load
            # hasn't succeeded yet, the in-memory store doesn't reflect the persisted set, so
            # every stored key would look "departed" and be deleted. The upsert above still
            # persists any in-session concerns; only the destructive prune is withheld.
            if not getattr(self, "_concerns_loaded", False):
                return
            keep = store.native_keys()
            existing = await pool.fetch(
                "SELECT key FROM symbol_concerns WHERE owner_agent = $1", owner)
            stale = [row["key"] for row in existing if row["key"] not in keep]
            if stale:
                await pool.execute(
                    "DELETE FROM symbol_concerns WHERE owner_agent = $1 AND key = ANY($2::text[])",
                    owner, stale)
        except Exception as e:
            log.debug("Concern flush failed: %s", e)

    async def _concern_target_valid(self, kind: str, ref: dict) -> bool:
        """Does this concern's target still represent an open problem?

        Kinds with a clear graph anchor are validated; others (capability,
        region, node, link, sensory_cluster) have no cheap anchor, so they are
        kept and governed only by away-time decay.
        """
        pool = self._graph.pool
        try:
            if kind == "hypothesis":
                hid = ref.get("hypothesis_id")
                if hid is None:
                    return False
                row = await pool.fetchrow(
                    "SELECT status FROM symbol_hypotheses WHERE id=$1", hid)
                # open only while still speculative/disputed
                return bool(row) and row["status"] in ("speculative", "disputed")
            if kind == "prediction":
                pid = ref.get("prediction_id")
                if pid is None:
                    return False
                row = await pool.fetchrow(
                    "SELECT status FROM symbol_predictions WHERE id=$1", pid)
                return bool(row) and row["status"] == "pending"
            if kind == "edge_pair":
                # Concerns are now keyed on existing_edge_id alone (extract.py never emits
                # new_edge_id) — a legacy row may still carry both. Validate whichever edge ids the
                # ref actually holds: the contradiction is open while at least one referenced edge
                # still exists (reconcile recovers the opposing edge from it). Requiring both would
                # reject every current-format row on restart and delete unresolved concerns.
                edge_ids = [e for e in (ref.get("existing_edge_id"), ref.get("new_edge_id"))
                            if e is not None]
                if not edge_ids:
                    return False
                cnt = await pool.fetchval(
                    "SELECT count(*) FROM symbol_edges WHERE id = ANY($1::bigint[])", edge_ids)
                return cnt >= 1
        except Exception as e:
            log.debug("Concern validate (%s) failed: %s", kind, e)
            return True  # lenient on transient errors — away-decay still applies
        return True

    # ── Extrinsic meta-arbiter (0.9.0) ────────────────────────

    async def _run_meta_arbiter(self, dt: float) -> list:
        """Weigh the intrinsic drives against the top obligation, fire one.

        drives.tick() runs exactly once (firing or not), so intrinsic pressures
        always advance. Obligation lifecycle + action are crash-isolated so they
        can never cost the intrinsic tick.
        """
        ledger = self._obligations
        now = datetime.now(timezone.utc)

        # Event wake mode: settle intrinsic pressures to 'now' up front so peek_ready()
        # and the arbiter reflect current pressure (the loop may have slept a variable
        # interval); the tick() calls below then use dt=0 to avoid double-applying drift.
        # Timer mode is unchanged (dt-stepped). The obligation ledger uses wall-clock
        # 'now', not dt, so it stays correct either way — it just needs the loop to wake
        # on cadence (bridge.min_maintenance_interval caps the event sleep for that).
        event_mode = config.settings.drives_wake_mode == "event"
        if event_mode:
            self._drives.settle_all(self._drives._clock())

        # Rehydrate persisted obligations once (Phase 2b), before the first
        # arbitration can act on them.
        await self._safe("obligation_load", self._maybe_load_obligations())

        # Mirror any commitments nmem queued before we attached (belt-and-suspenders
        # for a connect() that ran without a live event loop, so nmem's own
        # scheduled flush couldn't fire). Once, on the first tick.
        if not getattr(self, "_commitments_flushed", True):
            self._commitments_flushed = True
            mem = self._memory
            if mem is not None and hasattr(mem, "commitments"):
                await self._safe("commitment_flush", mem.commitments.flush_pending())

        obligation_wins = False
        obl_top = None
        try:
            # Sync linked goals FIRST (achieved → fulfil; impasse → pressure
            # boost) so a completed goal fulfils its obligation before the
            # lifecycle can breach it — e.g. on restart, an obligation past
            # deadline+grace whose goal already finished must record a
            # fulfilment, not a breach + reliability hit.
            await self._safe("obligation_goal_sync", self._sync_obligation_goals(now))
            for ev in ledger.tick(now):        # missed → grace → breach
                await self._safe("obligation_event", self._emit_obligation_event(ev))
            obl_top = ledger.top(now)
            obligation_wins = self._obligation_wins(
                obl_top, self._drives.peek_arbitration_bid())
        except Exception:
            self._stats.errors += 1
            log.warning("Meta-arbiter decision failed; using intrinsic", exc_info=True)
            obligation_wins = False

        drive_dt = 0.0 if event_mode else dt   # event: drift already settled above
        if obligation_wins:
            intents = await self._drives.tick(drive_dt, allow_fire=False)
            self._winners.append(False)
            await self._safe("obligation_action",
                             self._handle_obligation_intent(obl_top, now))
        else:
            intents = await self._drives.tick(drive_dt)
            self._winners.append(True)

        # Persist the ledger on a debounced cadence (Phase 2b).
        await self._safe("obligation_flush", self._maybe_flush_obligations())
        return intents

    def _intrinsic_share(self) -> float:
        """Fraction of recent meta-arbiter cycles the intrinsic drives won.
        Empty ⇒ 1.0 (nothing to protect yet)."""
        if not self._winners:
            return 1.0
        return sum(1 for w in self._winners if w) / len(self._winners)

    def _obligation_wins(self, obl_top, intrinsic_peek) -> bool:
        """Meta-arbiter policy: obligation vs intrinsic for this cycle's action."""
        if obl_top is None:
            return False
        _obl, obl_p = obl_top
        # Self-care floor: guarantee the intrinsic drives a minimum share of
        # cycles (rest / curiosity / consolidation), even under obligation load.
        if self._intrinsic_share() < config.settings.self_care_floor:
            return False
        # A critical obligation preempts the intrinsic drives outright.
        if obl_p >= config.settings.obligation_critical:
            return True
        # Otherwise compete on weighted pressure.
        intr_p = intrinsic_peek[1] if intrinsic_peek else 0.0
        return obl_p * config.settings.extrinsic_weight > intr_p

    async def _emit_obligation_event(self, ev) -> None:
        """Surface a lifecycle transition (missed/breached/fulfilled) to viz and,
        via the reverse channel, up to nmem (the conscious layer) so it can update
        the commitment record and notify the host."""
        await viz_emit(f"obligation.{ev.kind}", {
            "id": ev.obligation.id,
            "description": ev.obligation.description,
            "requester_id": ev.obligation.requester_id,
            **ev.meta,
        })
        # Report up to nmem. Guarded — obligations also work without a connected
        # nmem (e.g. a direct-API deployment).
        await self._relay_to_memory(
            "obligation_reverse_channel", ev.kind, ev.obligation.id,
            {"description": ev.obligation.description})
        # Relational self (Step 1 producer): a fulfilled/missed/breached obligation
        # is a durable interaction with a real counterpart (the requestor). Record
        # it as relationship evidence. Flag-gated + best-effort; a no-op until
        # NMEM_SYM_RELATIONAL_SELF_ENABLED. NOTE: confirm_obligation() (external
        # ack) bypasses this handler, so those fulfilments are not captured yet —
        # tracked as a follow-up (rerouting it would re-fire the reverse channel).
        await self._safe("relational_interaction_event",
                         self._record_obligation_interaction(ev))

    async def _record_obligation_interaction(self, ev) -> None:
        """Thin adapter: obligation transition → interaction-event. All attribution
        logic lives in the pure mapper (relational_producers) so it stays testable.

        Owner attribution uses this bridge's ``_agent_id``. That is correct only
        when obligations in this database belong to a single owner: the ledger
        currently loads every persisted obligation without owner scope
        (``_maybe_load_obligations``), so on a SHARED obligation DB a peer's
        transition could be recorded under this owner (codex step-1 review #4).
        Restrict this producer to one-obligation-owner-per-DB deployments until
        obligation persistence is owner-scoped. An isolated single-agent DB qualifies."""
        if not config.settings.relational_self_enabled:
            return
        ledger = self._obligations
        if ledger is None:
            return
        from nmem_sym.interaction_events import record_interaction_event
        from nmem_sym.relational_producers import obligation_event_kwargs
        obl = ev.obligation
        req = ledger.get_requestor(obl.requester_id)

        def _epoch(dt) -> int:
            try:
                return int(dt.timestamp()) if dt is not None else 0
            except Exception:  # noqa: BLE001
                return 0

        # The transition timestamp when the ledger recorded one, else None → the
        # row stamps insertion time (emit is synchronous with the transition).
        occurred_at = obl.fulfilled_at if ev.kind == "fulfilled" else obl.missed_at
        kwargs = obligation_event_kwargs(
            obligation_id=obl.id,
            requester_id=obl.requester_id,
            requestor_name=req.name if req is not None else "",
            kind=ev.kind,
            late=bool(ev.meta.get("late")),
            owner_agent=self.effective_owner(),
            created_epoch=_epoch(obl.created_at),
            deadline_epoch=_epoch(obl.deadline),
            occurred_at=occurred_at,
        )
        if kwargs is None:
            return
        await record_interaction_event(self._graph.pool, **kwargs)

    async def record_approval_interaction(
        self, *, authority_id, kind: str, authority_name: str = "",
        subject_ref: str = "", counterpart_type: str = "agent", decided_at=None,
    ) -> bool:
        """PUBLIC seam (relational self, design §15 #1 — TRUST/deference): record a host's
        decision on the agent's work as deference evidence toward the deciding AUTHORITY.
        The host calls this from its governance / human-in-the-loop / peer-review path;
        nmem-sym has no organic approval signal (it never approves itself), so this stays
        dormant until wired — like the obligation producer.

        ``kind`` ∈ {approved, corrected, overridden, rejected}. ``authority_id`` identifies
        the decider (stable id); ``authority_name`` is the display counterpart;
        ``counterpart_type`` is 'agent' (default) or 'person'; ``subject_ref`` names what
        was judged (an action/output id) so distinct decisions don't collide.
        Flag-gated (relational_self_enabled), best-effort: returns True when recorded (or
        idempotently de-duped), False on skip/disable; never raises into the caller."""
        if not config.settings.relational_self_enabled:
            return False
        try:
            from nmem_sym.interaction_events import insert_event
            from nmem_sym.relational_producers import approval_event_kwargs

            def _epoch(dt) -> int:
                try:
                    return int(dt.timestamp()) if dt is not None else 0
                except Exception:  # noqa: BLE001
                    return 0

            kwargs = approval_event_kwargs(
                authority_id=authority_id, authority_name=authority_name, kind=kind,
                subject_ref=subject_ref, owner_agent=self.effective_owner(),
                counterpart_type=counterpart_type, decided_epoch=_epoch(decided_at),
                occurred_at=decided_at,
            )
            if kwargs is None:
                return False
            # insert_event RAISES on a real DB error (returns True inserted / False dup) —
            # so a lost decision surfaces as False here, not a false success (codex).
            await insert_event(self._graph.pool, **kwargs)
            return True                  # inserted or idempotently de-duped = handled
        except Exception:  # noqa: BLE001 — a host-facing seam must never raise into the host
            log.debug("record_approval_interaction failed (non-fatal)", exc_info=True)
            return False

    async def note_self_undertaking(self, *, person_ref: str, description: str,
                                    salience: float | None = None) -> str | None:
        """PUBLIC seam (design §13): record something the agent VOLUNTEERED to do for a person, as
        an open follow-up thread on their Relationship. Returns the thread id, or None.

        This is NOT an obligation and deliberately does not become one. An obligation is imposed by
        a requester, carries a deadline and can be BREACHED; forcing a volunteered "I'll get back to
        you" down that path would require inventing a due date and would generate guilt over a miss
        nobody agreed to. A promise the agent made of its own accord is a "remember + return" thread
        — the thing the social drive already knows how to act on.

        It is also the relational lane's MISSING BOOTSTRAP. Every other way into that lane is
        update-only or keyed to an utterance the agent initiated (`record_comms_response` takes an
        utterance_id; `record_prosody` is update-only by design; the thread projections iterate the
        EXISTING roster), and the only creator was a commitment extracted from conversation — which
        requires the agent to have been ASKED for something with a deadline. `note_thread` creates
        the Relationship when absent, so ordinary conversation is now enough to start knowing
        someone.

        Idempotent per undertaking: the thread id is derived from the description, so repeating the
        same promise refreshes it rather than stacking duplicates. Host-called, flag-gated,
        best-effort — never raises into a chat turn.
        """
        if not (config.settings.companion_self_undertaking_enabled
                and config.settings.companion_mode):
            return None
        if self._graph is None or not person_ref or not description:
            return None
        desc = description.strip()[:200]
        if not desc:
            return None
        from nmem_sym import relationships
        sal = (config.settings.companion_self_undertaking_salience
               if salience is None else salience)
        # `undertook:` namespace, mirroring P1's `commit:<id>` and P2's `matter:<hash>`, so the three
        # producers can never collide on a thread id or reconcile each other's threads away.
        tid = "undertook:" + hashlib.sha256(desc.lower().encode()).hexdigest()[:16]
        try:
            return await relationships.note_thread(
                self._graph.pool, owner_agent=self.effective_owner(),
                person_ref=person_ref, summary=desc, salience=sal, thread_id=tid)
        except Exception:  # noqa: BLE001 — bookkeeping must never disturb a conversation
            log.warning("note_self_undertaking failed for %r", person_ref[:40], exc_info=True)
            return None

    async def relationship_brief(self, *, person_ref: str, max_threads: int = 4) -> dict | None:
        """READ seam (Phase 2 — living interlocutor thread): a grounded, human-facing snapshot of THIS
        agent's relationship with one person, for the chat composer to reference so a reply picks up the
        shared thread (not only the agent's own work). Returns
        ``{name, intimacy_level, threads:[summaries], warmth, candor, checkin}`` or None (disabled / no
        row / nothing recorded to say). Reads ONLY recorded state — NO inference, NO LLM. One indexed DB
        read. Gated companion_mode + companion_relationship_in_prompt_enabled; best-effort."""
        if not (config.settings.companion_mode
                and config.settings.companion_relationship_in_prompt_enabled):
            return None
        if self._graph is None or not person_ref or person_ref == self._GENERIC_REQUESTER:
            return None
        from nmem_sym import relationships
        try:
            rel = await relationships.get_relationship(
                self._graph.pool, owner_agent=self.effective_owner(), person_ref=person_ref)
        except Exception:  # noqa: BLE001
            return None
        if rel is None:
            return None

        def _sal(t):
            try:
                return float(t.get("salience"))
            except (TypeError, ValueError):
                return 0.0

        # PERSONAL (non-task) OPEN threads only: matter:/undertook:/checkin: — EXCLUDE commit: (imposed
        # obligations already surfaced by the task lane). Highest-salience first, capped.
        personal = [t for t in (rel.open_threads or [])
                    if isinstance(t, dict) and t.get("status") == "open"
                    and not str(t.get("id") or "").startswith("commit:")]
        personal.sort(key=_sal, reverse=True)
        summaries = [str(t.get("summary") or "").strip()
                     for t in personal[:max(1, int(max_threads))]
                     if str(t.get("summary") or "").strip()]
        if not summaries:
            return None                          # nothing recorded to reference → no block
        temper = rel.temperament or {}
        return {
            "name": person_ref.split(":", 1)[1] if ":" in person_ref else person_ref,
            "intimacy_level": float(rel.intimacy_level or 0.0),
            "threads": summaries,
            "warmth": temper.get("companion_warmth_intensity"),
            "candor": temper.get("companion_candor_vs_affirmation"),
            "checkin": any(str(t.get("id") or "").startswith("checkin:") for t in personal),
        }

    async def note_personal_threads_from_turn(self, *, person_ref: str, person_message: str) -> int:
        """WRITE seam (Phase 2 — the LIVE soft-thread writer): distil what the person cares about from
        what they JUST said and note it as low-salience ``matter:`` open_threads on their Relationship —
        the SAME extractor / namespace / prune as the periodic P2 producer (`_sync_soft_threads_for_person`),
        but driven by the live turn so the agent's sense of the person stays current instead of hours-laggy. Cue
        pre-filter (skip trivially short) + per-person cooldown so not every message pays an LLM call.
        Returns the number of threads noted. Gated companion_mode + companion_live_threads_enabled;
        fail-open — never raises into a turn."""
        if not (config.settings.companion_mode
                and config.settings.companion_live_threads_enabled):
            return 0
        if self._graph is None or not person_ref or person_ref == self._GENERIC_REQUESTER:
            return 0
        msg = (person_message or "").strip()
        if len(msg) < 24:                        # too short to hold a genuine 'thing that matters'
            return 0
        import time as _time
        now = _time.monotonic()
        if not hasattr(self, "_last_live_thread_sync"):
            self._last_live_thread_sync = {}
        from nmem_sym import relationships
        pool = self._graph.pool
        owner = self.effective_owner()
        # Canonicalise so the cooldown key + the write key agree with the periodic producer's (person:<id>).
        try:
            person_ref = await relationships.canonical_person_ref(pool, owner_agent=owner, ref=person_ref)
        except Exception:  # noqa: BLE001
            pass
        interval = float(config.settings.companion_live_thread_min_interval)
        if now - self._last_live_thread_sync.get(person_ref, 0.0) < interval:
            return 0                             # per-person cooldown → don't fire an LLM this soon
        self._last_live_thread_sync[person_ref] = now
        if len(self._last_live_thread_sync) > 256:   # bound the map against one-off-principal churn
            self._last_live_thread_sync = {person_ref: now}
        try:
            ceiling = max(0.0, min(1.0, float(config.settings.companion_soft_thread_salience_ceiling)))
        except (TypeError, ValueError):
            ceiling = 0.4
        if ceiling <= 0.0:
            return 0
        cap = max(1, int(config.settings.companion_soft_threads_per_person))
        label = person_ref.split(":", 1)[1] if ":" in person_ref else person_ref
        matters = await self._extract_soft_matters(label, msg, source="turn")
        if not matters:
            return 0
        # No-reopen guard (P2 parity): a matter the person already engaged (status 'addressed') isn't reopened.
        try:
            cur = await relationships.get_relationship(pool, owner_agent=owner, person_ref=person_ref)
        except Exception:  # noqa: BLE001
            cur = None
        addressed = {str(t.get("id")) for t in (getattr(cur, "open_threads", None) or [])
                     if isinstance(t, dict) and t.get("status") == "addressed"}
        noted = 0
        for m in matters:
            salience = round(ceiling * m["salience"], 4)
            if salience <= 0.0:
                continue
            tid = self._soft_thread_id(person_ref, m["summary"])
            if tid in addressed:
                continue                         # already engaged → don't reopen (P2 no-reopen parity)
            try:
                await relationships.note_thread(
                    pool, owner_agent=owner, person_ref=person_ref, summary=m["summary"],
                    salience=salience, due_at=None, thread_id=tid)
                noted += 1
            except Exception:  # noqa: BLE001
                log.debug("live soft-thread note failed (non-fatal)", exc_info=True)
        try:
            await self._prune_soft_threads(pool, owner, person_ref, cap)   # bound the JSONB like P2
        except Exception:  # noqa: BLE001
            pass
        return noted

    async def record_person_alias(self, *, person_ref, alias_ref, source: str = "") -> bool:
        """PUBLIC seam (relational self, Phase 6-A — dossier convergence): record that two
        identifiers name the SAME person in THIS agent's relational view (additive + REVERSIBLE —
        never a destructive merge; the producers' id-keying stays intact). The deference read
        unions over aliases, so standing accrued under one id (e.g. a declared name) is found when
        the person is later addressed by another (e.g. a voice-resolved ``person:{id}``), letting
        voice/face/text + deference/obligation converge on one record.

        The host (or the library's session-summary) calls this when it has two ids for one person
        in hand. Per-owner; flag-gated ``relational_self_enabled``; best-effort (True recorded /
        False skipped-or-disabled), never raises into the caller."""
        if not config.settings.relational_self_enabled:
            return False
        try:
            from nmem_sym.person_alias import record_alias
            ok = await record_alias(
                self._graph.pool, owner_agent=self.effective_owner(),
                ref_a=person_ref, ref_b=alias_ref, source=source)
            if ok:
                # Now that these two ids are known to be one person, migrate any Relationship state
                # stranded under the non-canonical key onto the canonical person:<id> — so contact
                # history / threads / budget written before the alias existed aren't lost when the
                # relationships lane switches to the canonical key (codex). Best-effort; never blocks
                # the alias record.
                try:
                    from nmem_sym.relationships import reconcile_relationship_keys
                    await reconcile_relationship_keys(
                        self._graph.pool, owner_agent=self.effective_owner(),
                        ref_a=person_ref, ref_b=alias_ref)
                except Exception:  # noqa: BLE001
                    log.debug("reconcile_relationship_keys after alias failed (non-fatal)",
                              exc_info=True)
            return ok
        except Exception:  # noqa: BLE001 — a host-facing seam must never raise into the host
            log.debug("record_person_alias failed (non-fatal)", exc_info=True)
            return False

    async def forget_person_aliases(self, *, refs) -> int:
        """Forget-cascade hook (privacy): drop every alias touching any of ``refs`` for this owner
        — call alongside the identity/entity purge on person delete. NOT flag-gated: deletion must
        always work, even if the feature was disabled AFTER aliases were recorded, so a purge can
        never leave identifiers behind (codex). Returns rows removed; 0 on error. Never raises."""
        try:
            from nmem_sym.person_alias import delete_aliases_for
            from nmem_sym.relationships import forget_person
            # Purge the Relationship rows FIRST (while the aliases still resolve the canonical
            # person:<id>) — personal relational state (open-thread summaries from the commitment
            # producer, contact history) must not outlive a person purge. Best-effort; never blocks
            # the alias deletion, which remains the return contract.
            try:
                await forget_person(
                    self._graph.pool, owner_agent=self.effective_owner(), refs=refs)
            except Exception:  # noqa: BLE001
                log.debug("forget_person (relationships purge) failed (non-fatal)", exc_info=True)
            return await delete_aliases_for(
                self._graph.pool, owner_agent=self.effective_owner(), refs=refs)
        except Exception:  # noqa: BLE001
            log.debug("forget_person_aliases failed (non-fatal)", exc_info=True)
            return 0

    async def record_delegation_outcome(
        self, *, peer_id, kind: str, peer_name: str = "",
        task_ref: str = "", counterpart_type: str = "agent", decided_at=None,
    ) -> bool:
        """PUBLIC seam (relational self, design §15 #3 — PEER collaboration): record the
        OUTCOME of a delegation/hand-off as collaboration evidence toward the PEER
        (self_collaborates_with — who I can count on). The host calls this when a hand-off
        resolves; nmem-sym has no organic delegation signal, so it stays dormant until wired
        (hive-relevant — multi-agent deployments have real agent_delegations).

        ``kind`` ∈ {completed, partial, declined, failed}. ``peer_id`` is the peer's stable
        id; ``task_ref`` names the hand-off so distinct ones don't collide. Flag-gated,
        best-effort: True when recorded (or de-duped), False on skip/disable; never raises."""
        if not config.settings.relational_self_enabled:
            return False
        try:
            from nmem_sym.interaction_events import insert_event
            from nmem_sym.relational_producers import delegation_event_kwargs

            def _epoch(dt) -> int:
                try:
                    return int(dt.timestamp()) if dt is not None else 0
                except Exception:  # noqa: BLE001
                    return 0

            kwargs = delegation_event_kwargs(
                peer_id=peer_id, peer_name=peer_name, kind=kind, task_ref=task_ref,
                owner_agent=self.effective_owner(), counterpart_type=counterpart_type,
                decided_epoch=_epoch(decided_at), occurred_at=decided_at,
            )
            if kwargs is None:
                return False
            await insert_event(self._graph.pool, **kwargs)
            return True
        except Exception:  # noqa: BLE001 — a host-facing seam must never raise into the host
            log.debug("record_delegation_outcome failed (non-fatal)", exc_info=True)
            return False

    async def record_moltbook_interaction(
        self, *, peer_name: str, kind: str, interaction_ref: str = "",
        valence: float | None = None, direction: str = "inbound", occurred_at=None,
    ) -> bool:
        """PUBLIC seam (T124 step d — SOCIAL, external network): record one moltbook interaction
        with a peer agent as social-bond evidence (self_relates_to via source_kind 'moltbook').
        The HOST calls this after a directed moltbook interaction — a comment/reply the agent sent
        to a peer, a follow, or an inbound engagement it observed reading /home — since nmem-sym has
        no organic moltbook signal (the transport lives in the host adapter).

        ``kind`` ∈ {replied, commented, followed, mentioned, upvoted, blocked, reported, hostile}
        (or any kind with an explicit ``valence``). ``peer_name`` is the moltbook handle (the
        durable id there); ``interaction_ref`` names the specific interaction (a post/comment id or
        timestamp) so distinct ones are distinct episodes and re-emitting one is idempotent.

        ``direction`` is 'inbound' (a peer's action toward us, OBSERVED via /home — the ingest's
        default) or 'outbound' (a comment/reply WE sent — the sink passes this). It is the Sybil
        guard: inbound contact is attacker-controllable, so a moltbook bond can't GROUND on
        inbound-only evidence — only one the agent has reciprocated (≥1 outbound episode) can.

        Double-gated (it is a NEW writer of relational state): the relational master switch
        ``relational_self_enabled`` AND the ``moltbook_relational_enabled`` sub-gate — both default
        OFF. Best-effort: True when recorded (or de-duped), False on skip/disable; never raises."""
        if not (config.settings.relational_self_enabled
                and getattr(config.settings, "moltbook_relational_enabled", False)):
            return False
        try:
            from nmem_sym.interaction_events import insert_event
            from nmem_sym.relational_producers import moltbook_event_kwargs
            kwargs = moltbook_event_kwargs(
                peer_name=peer_name, kind=kind, interaction_ref=interaction_ref,
                owner_agent=self.effective_owner(), valence=valence, direction=direction,
                occurred_at=occurred_at,
            )
            if kwargs is None:
                return False
            await insert_event(self._graph.pool, **kwargs)
            return True
        except Exception:  # noqa: BLE001 — a host-facing seam must never raise into the host
            log.debug("record_moltbook_interaction failed (non-fatal)", exc_info=True)
            return False

    async def mint_moltbook_reply(self, *, peer_name: str, text: str, post_id: str = "",
                                  broadcast: bool = False, submolt: str = "") -> int | None:
        """PUBLIC seam (T124 reply half): queue a moltbook reply the outreach sink will post. The host
        (the inbound ingest, having decided a peer's post is worth replying to and composed ``text``)
        calls this; it mints a moltbook-targeted social relate (see pending.mint_moltbook_reply) that
        the CommsLoop delivers via the MoltbookSink as a comment on ``post_id`` (or a broadcast post).

        Double-gated like the recorder — ``relational_self_enabled`` AND ``moltbook_relational_enabled``
        (both default OFF). Best-effort: the row id, or None on skip/disable/failure; never raises."""
        if not (config.settings.relational_self_enabled
                and getattr(config.settings, "moltbook_relational_enabled", False)):
            return None
        if self._graph is None:
            return None
        try:
            from nmem_sym.pending import mint_moltbook_reply as _mint
            return await _mint(self._graph.pool, peer_name=peer_name, text=text, post_id=post_id,
                               broadcast=broadcast, submolt=submolt)
        except Exception:  # noqa: BLE001 — a host-facing seam must never raise into the host
            log.debug("mint_moltbook_reply failed (non-fatal)", exc_info=True)
            return None

    async def record_moltbook_response(self, *, post_id: str, kind: str = "replied",
                                       peer_name: str = "", interaction_ref: str = "") -> bool:
        """PUBLIC seam (T124 reciprocation — the positive-signal COMPLEMENT to the inbound
        reciprocity gate): a peer RESPONDED to our moltbook outreach on ``post_id`` (a reply to our
        comment, or a comment on our post). Close the return loop on OUR delivered reply so that
        credit binds to the RESPONSE, not to sending (desire-to-communicate decision #2): it
        transitions the delivered utterance answered and folds a warmth score into the comms-value
        EWMA the dispatch reads forward — so a peer who engages back makes future outreach to them
        more worth-it, while outreach that goes unanswered stays 'delivered' and earns no credit.

        The warmth score is derived from the interaction ``kind`` (the producer's valence map,
        [-1,1] → [0,1]); a hostile/negative response scores 0 (answered but cold — closes the row,
        relieves nothing). Does NOT itself record the bond — the ingest already records the inbound
        interaction as a bond; this adds only the reciprocation credit on our own reply.

        Best-effort, double-gated (``relational_self_enabled`` AND ``moltbook_relational_enabled``,
        both default OFF). Returns True iff it closed one of our delivered replies (False — a no-op —
        when we never replied on that thread: a COLD inbound contact, not a response to us)."""
        if not (config.settings.relational_self_enabled
                and getattr(config.settings, "moltbook_relational_enabled", False)):
            return False
        if self._graph is None:
            return False
        try:
            from nmem_sym.pending import (find_delivered_moltbook_reply,
                                          mark_moltbook_reply_response)
            from nmem_sym.relational_producers import _MOLTBOOK_VALENCE
            # Correlate to OUR delivered reply on this thread — matched by PEER (a response from Alice
            # must not close our reply to Bob) and de-duped by the INBOUND interaction (a replayed
            # notification can't credit a second reply); both codex. Returns None → a cold contact
            # (we never replied here) OR this interaction already credited a reply → nothing to do.
            found = await find_delivered_moltbook_reply(
                self._graph.pool, post_id=post_id, peer_name=peer_name,
                interaction_ref=interaction_ref)
            if found is None:
                return False
            v = _MOLTBOOK_VALENCE.get(kind, 0.3)
            strength = max(0.0, min(1.0, (v + 1.0) / 2.0)) if v >= 0 else 0.0
            transitioned = await self.record_comms_response(
                utterance_id=int(found["id"]), source="drive:social",
                action_type="moltbook_reply", outcome_strength=strength, answered=True)
            # Success = we actually closed a delivered reply (codex: don't report success on a raced
            # no-op). Only then stamp the crediting interaction so a replay can't credit again.
            if transitioned:
                await mark_moltbook_reply_response(self._graph.pool, int(found["id"]),
                                                   interaction_ref)
            return bool(transitioned)
        except Exception:  # noqa: BLE001 — a host-facing seam must never raise into the host
            log.debug("record_moltbook_response failed (non-fatal)", exc_info=True)
            return False

    async def _record_conflict_from_edge_pair(self, pool, ref: dict, strength) -> None:
        """Relational self (design §15 #5): record a FRAUGHT interaction toward the subject of
        an UNRESOLVED contradiction. Only 0 < strength < 1.0 (a real contradiction the reconcile
        accepted as irreducible) counts — a decisive resolution (1.0) leaves no tension, and 0.0
        means no contradiction was even identified. Counterpart = the contested edge's source
        node. Flag-gated, best-effort."""
        if not config.settings.relational_self_enabled:
            return
        try:
            s = float(strength)
        except (TypeError, ValueError):
            return
        if not (0.0 < s < 1.0):
            return
        eid = ref.get("existing_edge_id") if isinstance(ref, dict) else None
        if eid is None:
            return
        erow = await pool.fetchrow("SELECT source_id FROM symbol_edges WHERE id = $1", int(eid))
        if erow is None or erow["source_id"] is None:
            return
        sid = int(erow["source_id"])
        # `label`, not `normalized_label`: this value is DISPLAYED in a relational
        # interaction event, and normalized text is not display text. It also
        # matters now that self nodes key on a structural identity — this is the
        # one read that could have surfaced "self:coverage:entity" to a person.
        nrow = await pool.fetchrow(
            "SELECT label, node_type FROM symbol_nodes WHERE id = $1", sid)
        from nmem_sym.interaction_events import insert_event
        from nmem_sym.relational_producers import conflict_event_kwargs
        kw = conflict_event_kwargs(
            node_id=sid,
            node_label=(nrow["label"] if nrow else ""),
            node_type=(nrow["node_type"] if nrow else "concept"),
            owner_agent=self.effective_owner(),
            contradiction_ref=str(eid),
        )
        if kw is None:
            return
        await insert_event(pool, **kw)

    async def _handle_obligation_intent(self, obl_top, now) -> None:
        """Act on the winning obligation. Marks its action-cooldown, then hands
        an ObligationIntent to host handlers (Phase 3 will advance its goal)."""
        from nmem_sym.extrinsic import ObligationIntent
        obl, pressure = obl_top
        self._obligations.mark_acted(obl.id, now)
        intent = ObligationIntent(obligation=obl, pressure=pressure,
                                  context={"requester_id": obl.requester_id})
        log.info("Obligation #%d acting: '%s' (pressure=%.3f, status=%s)",
                 obl.id, obl.description[:50], pressure, obl.status)
        await viz_emit("obligation.acting", {
            "id": obl.id, "description": obl.description,
            "pressure": round(pressure, 3), "status": obl.status,
        })
        # Relay 'acting' up to nmem (the conscious layer) so the host executes the
        # deliverable by subscribing on mem.on('commitment.acting') — the single
        # interface. Direct on_obligation handlers below remain for direct-API
        # deployments; a host should wire ONE execution path, not both, to avoid
        # running the deliverable twice.
        await self._relay_to_memory(
            "obligation_acting_relay", "acting", obl.id,
            {"description": obl.description, "pressure": round(pressure, 3)})
        for handler in self._obligation_handlers:
            try:
                await handler(intent)
            except Exception:
                log.warning("Obligation handler failed for #%d", obl.id, exc_info=True)

    # ── Obligation API ────────────────────────────────────────

    # The API is async and ensure-loaded: persisted state (and the id counters)
    # must be rehydrated before any id is allocated, otherwise an impose before
    # the first tick would reuse a persisted id and be clobbered on load.

    async def register_requestor(self, name: str, authority: float = 0.5):
        """Register an external requestor (only registered requestors can impose)."""
        if self._obligations is None:
            log.warning("Obligations not enabled — set NMEM_SYM_OBLIGATIONS_ENABLED=1")
            return None
        await self._maybe_load_obligations()
        return self._obligations.register_requestor(name, authority)

    def _wake_drives(self) -> None:
        """Wake the event-mode drive loop so a changed obligation is reconsidered promptly
        (not delayed to the maintenance cap). No-op in timer mode / when drives absent."""
        if self._drives is not None:
            self._drives._request_wake()

    async def impose_obligation(self, requester_id: int, description: str,
                                deadline, importance: float = 1.0):
        """Impose an external obligation with a deadline."""
        if self._obligations is None:
            log.warning("Obligations not enabled — set NMEM_SYM_OBLIGATIONS_ENABLED=1")
            return None
        await self._maybe_load_obligations()
        obl = self._obligations.impose(
            requester_id, description, deadline, importance=importance)
        # Unification (Phase 3): spawn a goal to plan/execute the deliverable.
        if config.settings.goals_enabled:
            await self._safe("obligation_goal_create", self._create_obligation_goal(obl))
        self._wake_drives()          # event mode: consider the new obligation now, not at the cap
        return obl

    async def confirm_obligation(self, obligation_id: int):
        """External acknowledgement that an obligation is met → fulfilled."""
        if self._obligations is None:
            return None
        await self._maybe_load_obligations()
        result = self._obligations.fulfill(obligation_id)
        # Capture the fulfilment as relationship evidence. This path bypasses
        # _emit_obligation_event by design (nmem already knows — re-firing the
        # reverse channel would echo back at the confirmer), so we record the
        # interaction directly. Best-effort + flag-gated (codex step-1 review #1).
        if result is not None:
            await self._safe("relational_interaction_event",
                             self._record_obligation_interaction(result))
        self._wake_drives()
        return result

    async def renegotiate_obligation(self, obligation_id: int, new_deadline):
        if self._obligations is None:
            return None
        await self._maybe_load_obligations()
        result = self._obligations.renegotiate(obligation_id, new_deadline)
        self._wake_drives()
        return result

    async def abandon_obligation(self, obligation_id: int):
        if self._obligations is None:
            return None
        await self._maybe_load_obligations()
        result = self._obligations.abandon(obligation_id)
        self._wake_drives()
        return result

    def on_obligation(self, handler) -> None:
        """Register a host handler that advances an obligation's deliverable."""
        if handler not in self._obligation_handlers:
            self._obligation_handlers.append(handler)

    # ── Skills API (cognitive backend for nmem's conscious skills) ─────────
    #
    # nmem records a conscious skill ("a process that worked / one that
    # didn't") and mirrors it here into the live plasticity-scored procedure
    # store (`symbol_procedures`), Option-B ownership linked by the returned id.
    # These are the skill analogs of impose_obligation/confirm/abandon above.
    # All are no-ops (return None) when procedures are disabled, so nmem simply
    # keeps the skill unmirrored and standalone.

    async def register_skill(self, name: str, what: str, outcome: str, *,
                             worked: bool = True, success_count: int = 0,
                             trial_count: int = 0):
        """Mirror an nmem skill into `symbol_procedures`. Returns the new
        procedure id (nmem links its skill row to it), or None if disabled.

        A conscious skill has no graph activation path, so the structural
        columns (edge/node sequences, preconditions) take their table defaults
        and the row is tagged `metadata.source='nmem_skill'` to keep it
        distinguishable from dreamstate-compiled procedures.
        """
        if not config.settings.procedures_enabled:
            log.warning("Procedures not enabled — set NMEM_SYM_PROCEDURES_ENABLED=1")
            return None
        try:
            import json
            pool = self._graph.pool
            trigger_desc = what or ""
            trigger_embedding = None
            if trigger_desc:
                # Offload the sync encoder to a worker thread — register_skill runs on the chat-turn /
                # pursuit hot path (nmem skill mirroring calls it), so a blocking embed would stall the
                # event loop and every concurrent request/background task (codex P2). Mirror
                # _resolve_scope_from_text's idiom; fall back to a direct embed only if the graph has no
                # aembed (older/mocked graph).
                aembed = getattr(self._graph, "aembed", None)
                if aembed is not None:
                    trigger_embedding = await aembed(trigger_desc)
                else:
                    trigger_embedding = self._graph._embedder.embed(trigger_desc)
            avg_conf = (success_count / trial_count) if trial_count > 0 else 0.0
            ltp = 0.1 if worked else 0.0
            ltd = 0.0 if worked else 0.1
            row = await pool.fetchrow("""
                INSERT INTO symbol_procedures
                    (name, description, trigger_embedding, trigger_description,
                     expected_outcome, success_count, trial_count, avg_confidence,
                     ltp_score, ltd_score, metadata)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11::jsonb)
                RETURNING id
            """,
                name or (trigger_desc[:80] if trigger_desc else "skill"),
                trigger_desc,
                json.dumps(trigger_embedding) if trigger_embedding else None,
                trigger_desc,
                outcome or "",
                int(success_count), int(trial_count), float(avg_conf),
                float(ltp), float(ltd),
                json.dumps({"source": "nmem_skill"}),
            )
            return row["id"] if row else None
        except Exception as e:
            log.warning("register_skill failed: %s", e, exc_info=True)
            return None

    async def reinforce_skill(self, sym_procedure_id: int, success: bool) -> None:
        """Apply LTP/LTD to a mirrored procedure (existing plasticity path)."""
        if not config.settings.procedures_enabled:
            return None
        try:
            from nmem_sym.procedural import reinforce_procedure
            await reinforce_procedure(self._graph.pool, sym_procedure_id, success)
        except Exception as e:
            log.warning("reinforce_skill failed: %s", e, exc_info=True)

    async def supersede_skill(self, sym_procedure_id: int) -> None:
        """Retire a mirrored procedure that a newer skill has superseded."""
        await self._set_procedure_status(sym_procedure_id, "superseded")

    async def abandon_skill(self, sym_procedure_id: int) -> None:
        """Retire a mirrored procedure whose skill was abandoned."""
        await self._set_procedure_status(sym_procedure_id, "retired")

    async def _set_procedure_status(self, sym_procedure_id: int, status: str) -> None:
        if not config.settings.procedures_enabled:
            return None
        try:
            await self._graph.pool.execute(
                "UPDATE symbol_procedures SET status = $2, updated_at = NOW() "
                "WHERE id = $1",
                sym_procedure_id, status,
            )
        except Exception as e:
            log.warning("set procedure #%s status=%s failed: %s",
                        sym_procedure_id, status, e, exc_info=True)

    async def obligation_state(self) -> dict:
        if self._obligations is None:
            return {}
        await self._maybe_load_obligations()   # don't report stale-empty after restart
        return self._obligations.state()

    # ── Goals unification (Phase 3) ───────────────────────────

    async def _create_obligation_goal(self, obl) -> None:
        """Spawn a goal to plan/execute the obligation's deliverable, wiring the
        deadline. Goal advancement then rides on the existing dreamstate
        GoalPlugin (which the self_care_floor guarantees still runs)."""
        from nmem_sym.goals import create_goal
        goal_id = await create_goal(
            self._graph.pool, self._graph._embedder,
            objective=obl.description,
            priority=min(1.0, obl.authority_weight),
            source_type="obligation",
            source_ref={"obligation_id": obl.id, "requester_id": obl.requester_id},
            deadline=obl.deadline,
            owner_agent=self.effective_owner(),
        )
        if goal_id and goal_id > 0:
            obl.goal_id = goal_id
            log.info("Obligation #%d → goal #%d", obl.id, goal_id)

    async def _sync_obligation_goals(self, now) -> None:
        """Reflect linked-goal state back onto obligations: a goal that reached
        'achieved' fulfils its obligation (the satisfaction gate); a goal in
        impasse flags its obligation so its pressure rises."""
        if not config.settings.goals_enabled:
            return
        ledger = self._obligations
        goal_to_obl = {o.goal_id: o.id
                       for o in ledger.live_obligations() if o.goal_id}
        if not goal_to_obl:
            return
        try:
            rows = await self._graph.pool.fetch(
                "SELECT id, status, impasse_cycles, plan_state FROM symbol_goals "
                "WHERE id = ANY($1::bigint[])",
                list(goal_to_obl.keys()))
        except Exception as e:
            log.debug("Obligation goal-sync failed: %s", e)
            return
        for row in rows:
            obl_id = goal_to_obl.get(row["id"])
            if obl_id is None:
                continue
            if row["status"] == "achieved":
                ev = ledger.fulfill(obl_id, now)
                if ev is not None:
                    log.info("Obligation #%d fulfilled by goal #%d completion",
                             obl_id, row["id"])
                    await self._safe("obligation_event", self._emit_obligation_event(ev))
            else:
                # G1 (§23.1 context-visible): a DEFERRED/awaiting goal is parked (no route yet), not
                # impassed — it must not raise its obligation's pressure. Only an impasse-visible
                # goal with real impasse cycles flags the obligation. plan_state='none' (flag-off /
                # unmanaged) reproduces today's `impasse_cycles>0`.
                impasse_visible = (row.get("plan_state") or "none") in (
                    "none", "assessing", "feasible")
                ledger.set_impasse(
                    obl_id, impasse_visible and (row["impasse_cycles"] or 0) > 0)

    # ── Obligation persistence (Phase 2b) ─────────────────────

    async def _maybe_load_obligations(self) -> None:
        """Rehydrate requestors + obligations once (on the first success)."""
        if (self._obligations is None
                or not config.settings.obligation_persistence_enabled
                or getattr(self, "_obligations_loaded", False)):
            return

        from nmem_sym.extrinsic import OBLIGATIONS_TABLE_SQL
        pool = self._graph.pool
        try:
            await pool.execute(OBLIGATIONS_TABLE_SQL)
            req_rows = await pool.fetch("SELECT * FROM symbol_requestors")
            obl_rows = await pool.fetch("SELECT * FROM symbol_obligations")
        except Exception as e:
            # Do NOT mark loaded — a transient failure must retry, otherwise the
            # ledger stays empty for the process and fresh imposes could collide
            # with persisted ids.
            log.debug("Obligation load: setup/fetch failed (will retry): %s", e)
            return

        self._obligations_loaded = True
        self._obligations.load([dict(r) for r in req_rows],
                               [dict(o) for o in obl_rows])
        if req_rows or obl_rows:
            log.info("Obligation load: %d requestors, %d obligations",
                     len(req_rows), len(obl_rows))

    async def _maybe_flush_obligations(self) -> None:
        """Debounced upsert of the whole ledger (closed obligations included)."""
        if self._obligations is None or not config.settings.obligation_persistence_enabled:
            return

        import time as _time
        now = _time.monotonic()
        if now - getattr(self, "_last_obligation_flush", 0.0) < config.settings.obligation_persist_interval:
            return
        self._last_obligation_flush = now

        pool = self._graph.pool
        req_rows, obl_rows = self._obligations.serialize()
        try:
            for r in req_rows:
                await pool.execute(
                    """
                    INSERT INTO symbol_requestors
                        (id, name, authority, obligations_fulfilled, obligations_missed)
                    VALUES ($1,$2,$3,$4,$5)
                    ON CONFLICT (id) DO UPDATE SET
                        name = EXCLUDED.name, authority = EXCLUDED.authority,
                        obligations_fulfilled = EXCLUDED.obligations_fulfilled,
                        obligations_missed = EXCLUDED.obligations_missed
                    """,
                    r["id"], r["name"], r["authority"],
                    r["obligations_fulfilled"], r["obligations_missed"],
                )
            for o in obl_rows:
                await pool.execute(
                    """
                    INSERT INTO symbol_obligations
                        (id, requester_id, description, deadline, authority_weight,
                         status, goal_id, created_at, fulfilled_at, missed_at,
                         grace_until, last_acted)
                    VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12)
                    ON CONFLICT (id) DO UPDATE SET
                        description = EXCLUDED.description,
                        deadline = EXCLUDED.deadline,
                        authority_weight = EXCLUDED.authority_weight,
                        status = EXCLUDED.status, goal_id = EXCLUDED.goal_id,
                        fulfilled_at = EXCLUDED.fulfilled_at,
                        missed_at = EXCLUDED.missed_at,
                        grace_until = EXCLUDED.grace_until,
                        last_acted = EXCLUDED.last_acted
                    """,
                    o["id"], o["requester_id"], o["description"], o["deadline"],
                    o["authority_weight"], o["status"], o["goal_id"],
                    o["created_at"], o["fulfilled_at"], o["missed_at"],
                    o["grace_until"], o["last_acted"],
                )
        except Exception as e:
            log.debug("Obligation flush failed: %s", e)

    def emotion_state(self) -> dict | None:
        """Return the current emotional state, or None if emotion is disabled."""
        if self._emotion and self._emotion.current_emotion is not None:
            return self._emotion.current_emotion.as_dict()
        return None

    def _retrieval_emotion(self):
        """The live AppraisalResult to steer retrieval breadth (T003/T004), or None when emotion is
        disabled. The graph's emotion gate decides whether/how it applies (mode + exploratory
        tendency); this just supplies the current affect."""
        emo = getattr(self, "_emotion", None)
        return getattr(emo, "current_emotion", None) if emo is not None else None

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

    def dominant_drive(self) -> tuple[str, float] | None:
        """The currently dominant drive (name, total pressure), or None when drives
        are disabled. Read-only — surfaces what the system is 'motivated' toward
        without firing or mutating anything (A3)."""
        if self._drives:
            return self._drives.dominant_drive()
        return None

    def peek_ready(self) -> tuple[str, float] | None:
        """The drive that WOULD fire this tick — highest total pressure among those
        over threshold and off cooldown — or None. Read-only; does not fire (A3)."""
        if self._drives:
            return self._drives.peek_ready()
        return None

    async def continuity_inputs(self) -> dict:
        """Read-only continuity projection for a waking agent (the continuity-layer
        seam). Owner-scoped to this bridge's ``agent_id``.

        Returns a plain dict the host folds into its wake snapshot — deliberately
        NOT a typed object, so nmem-sym keeps zero runtime coupling to nmem:
          - ``self_model_summary``: durable capability/limitation self-knowledge,
            or None;
          - ``drive_state_prose``: current internal state as a CONSEQUENCE in
            prose (never raw scalars), or None when drives are off;
          - ``active_goals``: the agent's own currently-actionable goal objectives.

        Fail-open and crash-safe (same contract as ``augment_search``): every
        sub-read degrades independently to None/[] and the method never raises.
        This method only READS — it never touches the owner-scoped agency tables'
        write paths.
        """
        out: dict = {"self_model_summary": None, "drive_state_prose": None,
                     "active_goals": [], "relational_self_prose": None,
                     "relational_self_role": None, "self_observations": []}

        # Ensure owner-scope is normalized before this (public, possibly pre-drive-tick)
        # owner-scoped read — so a drives-off agent, or a wake read before the first tick,
        # still reads under the canonical owner. Once-per-process + isolated-only; near-free
        # after the first run.
        await self._safe("owner_normalize", self._maybe_normalize_owner_scope())

        # Active goals — owner-scoped, priority-ranked (not query-driven).
        try:
            from nmem_sym.goals import get_actionable_goals
            goals = await get_actionable_goals(
                self._graph.pool, limit=5, owner_agent=self.effective_owner())
            out["active_goals"] = [g.objective[:100] for g in goals if g.objective]
        except Exception as e:
            log.debug("continuity_inputs: goals read failed: %s", e)

        # Part D / D3 (opportunity-cost): the recurring-stuck PATTERN — goals this agent keeps RETURNING
        # TO that keep STALLING (would_switch on a terminal-blocker progress proxy) in the recent window.
        # Folded by the host into its `### Worth reconsidering` lane. Gathered ONLY under
        # NMEM_RECURSIVE_MONITOR=advise (the graduated surfacing level — mirrors
        # nmem.agent_core.reassess_shadow.recursive_monitor_level, kept as a bare env read so nmem-sym
        # stays decoupled from nmem) → no query + empty list under off/shadow, so the wake is
        # byte-identical until graduated. Owner-scoped on BOTH tables + fail-open; a not-yet-created
        # reassess_shadow table degrades to []. Read-only — never DDL/writes.
        # Only set the key under advise, so off/shadow leave the returned dict EXACTLY as before
        # (byte-identical boundary; the host's `.get("reconsider")` yields () either way). Bounded by a
        # hard timeout so a blocked pool can't stall the wake read (the pool has no command timeout).
        if (os.environ.get("NMEM_RECURSIVE_MONITOR", "") or "").strip().lower() == "advise":
            out["reconsider"] = []
            try:
                import asyncio
                owner = self.effective_owner()
                rows = await asyncio.wait_for(self._graph.pool.fetch(
                    "SELECT r.goal_id, count(*) AS n, g.objective "
                    "FROM reassess_shadow r "
                    "JOIN symbol_goals g ON g.id = r.goal_id AND g.owner_agent = $1 "
                    "WHERE r.owner_agent = $1 AND r.would_switch AND r.progress_proxy = 0 "
                    "  AND r.created_at > now() - interval '48 hours' "
                    "GROUP BY r.goal_id, g.objective HAVING count(*) >= 2 "
                    "ORDER BY n DESC LIMIT 3", owner), timeout=5.0)
                out["reconsider"] = [
                    {"goal_id": int(r["goal_id"]), "objective": (r["objective"] or "")[:120],
                     "times_stalled": int(r["n"])}
                    for r in rows]
            except Exception as e:  # noqa: BLE001 — incl. timeout; a wake read must never raise
                log.debug("continuity_inputs: reconsider read failed/timed out: %s", e)

        # Durable self-knowledge — capability summary (returns "" when the
        # self-capability subsystem is disabled). Read UNSCOPED (agent_id="") to
        # match the current write path: record_capability_outcome stores stats
        # under "" (the recording path is not yet owner-scoped), and the existing
        # augment_search C8 surface reads unscoped too. A scoped read would find
        # G1 (§23.6): now that the WRITE path is owner-scoped, read scoped too — else a scoped
        # agent's own capability evidence (written under self._agent_id) is invisible to this
        # default-'' read.
        try:
            from nmem_sym.capability import format_capability_context
            summary = await format_capability_context(
                self._graph.pool, agent_id=self.effective_owner())
            out["self_model_summary"] = (summary or "").strip() or None
        except Exception as e:
            log.debug("continuity_inputs: self-model read failed: %s", e)

        # Internal state as prose (never numeric pressures).
        try:
            out["drive_state_prose"] = self._drive_state_prose()
        except Exception as e:
            log.debug("continuity_inputs: drive prose failed: %s", e)

        # Active-reflection self-model (Integrated Agency KI-3): the INTEGRATED, corroborated
        # self-observations the agent has formed about its own reasoning, projected into the wake as
        # PROVISIONAL hypotheses (capped, failure-kinds decayed faster, diversity-guarded — see
        # self_model_for_boot). Owner-scoped, inert unless reflection_enabled, fail-open.
        if config.settings.reflection_enabled:
            try:
                from nmem_sym import reflection
                out["self_observations"] = await reflection.self_model_for_boot(
                    self._graph.pool, self.effective_owner())
            except Exception as e:  # noqa: BLE001
                log.debug("continuity_inputs: self-observations read failed: %s", e)

        # Relational self as prose (narrative path, slice 2) — SITUATED on what the agent
        # has recently engaged (the wake "situation"), so the persona surfaces the
        # relationships live in its current world, not a fixed block (§14.8). Falls back to
        # the durable core when nothing recent is live. Grounded-only, fail-open.
        try:
            from nmem_sym import relational_surface as rs
            ctx_ids = await self._recent_engaged_node_ids()
            out["relational_self_prose"] = await rs.relational_self_prose(
                self._graph.pool, owner_agent=self.effective_owner(), context_node_ids=ctx_ids)
        except Exception as e:
            log.debug("continuity_inputs: relational prose failed: %s", e)

        # self_role rollup (design §6) — the agent's PLACE in the world across ALL relations
        # (a stable niche statement, distinct from the situated prose above). Grounded to the
        # edge topology, deterministic (never authored), fail-open.
        try:
            from nmem_sym import relational_surface as rs
            out["relational_self_role"] = await rs.relational_self_narrative(
                self._graph.pool, owner_agent=self.effective_owner())
        except Exception as e:
            log.debug("continuity_inputs: relational self_role failed: %s", e)

        # Chronos (Phase 1): the durable temporal-clock readout (age / awake / since-consolidation).
        # Lazily loads here too, so a wake read BEFORE the first drive tick — or on a drives-off agent —
        # still gets a temporal self. The host adds wall/local time, circadian phase, and the
        # interaction clock from its own `now` + checkpoint. Inert unless chronos_enabled; fail-open.
        if config.settings.chronos_enabled:
            try:
                await self._maybe_load_temporal()
                ch = getattr(self, "_chronos", None)
                if ch is not None:
                    out["temporal_self"] = ch.temporal_self_inputs(
                        consolidation_interval_s=config.settings.chronos_consolidation_interval_s)
                    # Phase 3: anticipation of the primary human's rhythm (they'll appear soon / unusual
                    # absence / off-schedule). Owner-scoped read; fail-open; only when there's data.
                    if config.settings.chronos_expectations_enabled:
                        try:
                            from nmem_sym import temporal_expectations as te
                            person = await te.top_person(self._graph.pool, self.effective_owner())
                            ant = (await te.anticipation(self._graph.pool, self.effective_owner(), person)
                                   if person else None)
                            if ant:
                                out["temporal_self"]["anticipation"] = ant
                        except Exception as e:  # noqa: BLE001
                            log.debug("continuity_inputs: anticipation failed: %s", e)
            except Exception as e:  # noqa: BLE001
                log.debug("continuity_inputs: temporal self failed: %s", e)

        # Online prediction loop (T13x): make the forward model VISIBLE in the wake — what
        # the agent is currently EXPECTING (open) and what RESOLVED while it was away. The
        # loop otherwise runs entirely outside the prompt (a large part of the "amnesia").
        # Gated on prediction_injection → keys stay absent when off (byte-identical wake).
        # Resolved rows carry the OUTCOME + verdict, not just a confirm bit, so a refuted
        # expectation reads as "expected X → it did NOT hold" and can't feed an over-
        # optimistic re-attempt (the caveat). Each read fail-open.
        if config.settings.prediction_injection:
            try:
                rows = await self._graph.pool.fetch(
                    """
                    SELECT action_description, outcome_label, confidence
                    FROM symbol_predictions
                    WHERE status = 'pending'
                    ORDER BY confidence DESC NULLS LAST
                    LIMIT 6
                    """)
                out["open_predictions"] = [
                    {"action": r["action_description"], "outcome": r["outcome_label"],
                     "confidence": float(r["confidence"] or 0.0)} for r in rows]
            except Exception as e:  # noqa: BLE001
                log.debug("continuity_inputs: open-predictions read failed: %s", e)
            try:
                rows = await self._graph.pool.fetch(
                    """
                    SELECT action_description, outcome_label, status, resolved_outcome
                    FROM symbol_predictions
                    WHERE status IN ('confirmed', 'refuted')
                      AND resolved_at > NOW() - INTERVAL '24 hours'
                    ORDER BY resolved_at DESC
                    LIMIT 6
                    """)
                out["resolved_predictions"] = [
                    {"action": r["action_description"], "outcome": r["outcome_label"],
                     "verdict": r["status"],
                     # The "why": render a refuted forecast WITH its reason so it's
                     # a map of constraints, not a bare miss. None → render without a reason.
                     "why": (r["resolved_outcome"] or "").strip() or None}
                    for r in rows]
            except Exception as e:  # noqa: BLE001
                log.debug("continuity_inputs: resolved-predictions read failed: %s", e)
            # The FRONTIER of self-knowledge: priors that exist but haven't matured
            # into a confident forecast yet — "what I'm still learning to predict about myself".
            # Just as vital as the confident ones: it marks where the self-model is thin. Only
            # meaningful with the specialized predictors; fail-open.
            if config.settings.action_specialized_models:
                try:
                    rows = await self._graph.pool.fetch(
                        """
                        SELECT action_type, action_key, dim, n
                        FROM symbol_action_priors
                        WHERE n < $1
                           OR abs(alpha / (alpha + beta) - 0.5) < $2
                        ORDER BY n DESC
                        LIMIT 6
                        """,
                        int(config.settings.action_prior_min_obs),
                        float(config.settings.action_prior_margin))
                    out["learning_predictions"] = [
                        {"action_type": r["action_type"], "action_key": r["action_key"],
                         "dim": r["dim"], "n": int(r["n"])} for r in rows]
                except Exception as e:  # noqa: BLE001
                    log.debug("continuity_inputs: learning-priors read failed: %s", e)

        # Wake subgraph DIFF (T13x D3): what CHANGED in the graph over a recent window — the
        # delta, not the territory — so re-entry reloads what's new instead of re-deriving the
        # whole map (attacks the startup cost). Digest: new connections + new concepts + a few
        # example new causal/temporal edges. Gated on wake_subgraph_diff; fail-open.
        if config.settings.wake_subgraph_diff:
            try:
                hours = int(config.settings.wake_subgraph_diff_hours)
                # Per-query timeouts (the pool sets no command timeout): this is an OPTIONAL
                # wake read over created_at (indexed by migration 064) — it must never stall
                # re-entry, so a slow scan on a huge graph times out and just omits the diff.
                stats = await self._graph.pool.fetchrow(
                    """
                    SELECT (SELECT count(*) FROM symbol_edges
                            WHERE created_at > NOW() - make_interval(hours => $1)) AS new_edges,
                           (SELECT count(*) FROM symbol_nodes
                            WHERE created_at > NOW() - make_interval(hours => $1)
                              AND NOT archived) AS new_nodes
                    """, hours, timeout=2.0)
                if stats and (stats["new_edges"] or stats["new_nodes"]):
                    examples = await self._graph.pool.fetch(
                        """
                        SELECT s.label AS src, e.edge_type, t.label AS tgt
                        FROM symbol_edges e
                        JOIN symbol_nodes s ON s.id = e.source_id
                        JOIN symbol_nodes t ON t.id = e.target_id
                        WHERE e.created_at > NOW() - make_interval(hours => $1)
                          AND e.edge_type = ANY($2)
                        ORDER BY e.created_at DESC
                        LIMIT 5
                        """, hours,
                        list(config.CAUSAL_EDGE_TYPES | config.TEMPORAL_EDGE_TYPES),
                        timeout=2.0)
                    out["subgraph_diff"] = {
                        "hours": hours,
                        "new_edges": int(stats["new_edges"]),
                        "new_nodes": int(stats["new_nodes"]),
                        "examples": [{"src": r["src"], "type": r["edge_type"],
                                      "tgt": r["tgt"]} for r in examples],
                    }
            except Exception as e:  # noqa: BLE001
                log.debug("continuity_inputs: subgraph-diff read failed: %s", e)

        return out

    async def surface_for_decision(self, context, *, action_ref=None) -> list[dict]:
        """Phase 2.1 Surface: the INTEGRATED self-observations relevant to THIS turn's context, returned as
        PROPOSITIONS the host injects into deliberation (and recorded as pending influences for the learning
        spine). Owner-scoped, inert unless reflection_surface_enabled, fail-open → [] (never blocks a
        turn)."""
        if not config.settings.reflection_surface_enabled:
            return []
        try:
            from nmem_sym import reflection
            embedder = getattr(self._graph, "_embedder", None) or getattr(self._graph, "embedder", None)
            return await reflection.surface_for_decision(
                self._graph.pool, self.effective_owner(), context,
                embedder=embedder, action_ref=action_ref)
        except Exception as e:  # noqa: BLE001
            log.debug("surface_for_decision failed: %s", e)
            return []

    async def modulate_for_decision(self, context, *, action_ref=None, exclude=None) -> list[dict]:
        """Phase 2.3 Modulate: the ONE most relevant approach-bearing hunch (moderate+) with a pre-derived
        corrective strategy, returned as a concrete strategy PROPOSITION the host injects into deliberation
        (and recorded as a pending `modulate` influence for the learning spine). ``exclude``: (kind, subject)
        keys a stronger rung already spoke to this turn (Guard 2.4 supersedes Modulate + carries its step —
        G4). Owner-scoped, inert unless reflection_modulate_enabled, fail-open → []."""
        if not config.settings.reflection_modulate_enabled:
            return []
        try:
            from nmem_sym import reflection
            embedder = getattr(self._graph, "_embedder", None) or getattr(self._graph, "embedder", None)
            return await reflection.modulate_for_decision(
                self._graph.pool, self.effective_owner(), context,
                embedder=embedder, action_ref=action_ref, exclude=exclude)
        except Exception as e:  # noqa: BLE001
            log.debug("modulate_for_decision failed: %s", e)
            return []

    async def guard_for_decision(self, context, *, action_ref=None) -> list[dict]:
        """Phase 2.4 Guard: the ONE most relevant WELL-ESTABLISHED failure-kind hunch, returned as a
        HIGH-FRICTION gate PROPOSITION the host injects ('you've failed this way before — pause & verify;
        state a reason to proceed') CARRYING the hunch's corrective step (G4). A gate, not a wall
        — never imperative. Recorded as a pending `guard` influence (the resolver scores accuracy incl. the
        G3 quiet-it + efficacy). Owner-scoped, inert unless reflection_guard_enabled, fail-open → []."""
        if not config.settings.reflection_guard_enabled:
            return []
        try:
            from nmem_sym import reflection
            embedder = getattr(self._graph, "_embedder", None) or getattr(self._graph, "embedder", None)
            return await reflection.guard_for_decision(
                self._graph.pool, self.effective_owner(), context,
                embedder=embedder, action_ref=action_ref)
        except Exception as e:  # noqa: BLE001
            log.debug("guard_for_decision failed: %s", e)
            return []

    async def thrash_gate_for_decision(self, context, *, action_ref=None) -> list[dict]:
        """Phase 2.4b Guard: the hunch-INDEPENDENT verification-availability gate (G1). When recent
        episodes show a run of THRASH (a 'dark room' — no progress, no clear reason; NOT an auth/capability
        'wall'), return ONE high-friction gate proposition + attribute a `guard` influence to the relevant
        failure hunch so the live thrash strengthens the belief (H3b). Owner-scoped, inert unless
        reflection_guard_thrash_enabled, fail-open → []."""
        if not config.settings.reflection_guard_thrash_enabled:
            return []
        try:
            from nmem_sym import reflection
            embedder = getattr(self._graph, "_embedder", None) or getattr(self._graph, "embedder", None)
            return await reflection.thrash_gate_for_decision(
                self._graph.pool, self.effective_owner(), context,
                embedder=embedder, action_ref=action_ref, isolated=self._is_isolated())
        except Exception as e:  # noqa: BLE001
            log.debug("thrash_gate_for_decision failed: %s", e)
            return []

    async def consolidated_steps_for_decision(self, context, *, limit: int = 1) -> list[dict]:
        """Phase 2.5b: the GRADUATED procedure(s) relevant to this turn — the authoritative 'you've learned
        this works here: <action>' that SUPERSEDES the provisional rung propositions for that hunch (the C2
        single voice; the rungs skip a consolidated hunch). Owner-scoped, inert unless
        reflection_consolidate_enabled, fail-open → []."""
        if not config.settings.reflection_consolidate_enabled:
            return []
        try:
            from nmem_sym import reflection
            embedder = getattr(self._graph, "_embedder", None) or getattr(self._graph, "embedder", None)
            return await reflection.consolidated_steps_for_decision(
                self._graph.pool, self.effective_owner(), context, embedder=embedder, limit=limit)
        except Exception as e:  # noqa: BLE001
            log.debug("consolidated_steps_for_decision failed: %s", e)
            return []

    async def reflection_step_propositions(self, context, *, action_ref=None) -> str:
        """Phase 2.6 (+ 2.5b): compose the STEP-CARRYING rungs into ONE compact guidance block for
        the AUTONOMOUS pursuit path — so the ladder's corrective steps reach the agent where its real work (and
        thrashing) lives, and efficacy accrues there, not just on rare chat turns. Precedence (one voice):
        a GRADUATED procedure 2.5b (authoritative 'you've learned this works') → Guard 2.4a (a well-established
        failure hunch) → else the thrash/dark-room gate 2.4b (genuine circling) → then Modulate (a soft
        corrective step, excluding whatever a stronger voice already spoke to). Step-carriers ONLY — no bare
        Surface (keep the pursuit prompt lean, signal-carrying). Each rung records its own influence under
        ``action_ref`` (so the resolver scores accuracy + efficacy against this pursuit's episodes). Inert
        unless reflection_autonomous_injection_enabled; fail-open → '' (never blocks a pursuit)."""
        if not config.settings.reflection_autonomous_injection_enabled:
            return ""
        if not context or not str(context).strip():
            return ""
        from nmem_sym import reflection as _refl
        _rules_on = config.settings.reflection_operating_rule_enabled   # 2.7 Knowledge->Policy tier fix
        rule_lines: list[str] = []       # 2.7: elevated, goal-scoped operating RULES (PROVEN / non-negative steps)
        lines: list[str] = []            # provisional propositional patterns (unchanged tier)
        guard_keys: set = set()
        _ESC = " — follow this unless you can say why it doesn't apply here"   # the reasoned-deviation escape
        # 2.5b/2.7: a graduated procedure is PROVEN → with the operating-rule tier on, speak it as a RULE; else
        # the prior authoritative-but-soft framing. Its hunch is C2-retired from the rungs below either way.
        try:
            for c in await self.consolidated_steps_for_decision(context):
                guard_keys.add((c.get("kind"), c.get("subject")))
                act = (c.get("action") or "").strip().replace(chr(10), " ")
                if not act:
                    continue
                (rule_lines.append(f"- {act}{_ESC}") if _rules_on
                 else lines.append(f"- you've learned this works here: {act}"))
        except Exception as e:  # noqa: BLE001
            log.debug("consolidated steps compose failed: %s", e)
        try:
            grd = await self.guard_for_decision(context, action_ref=action_ref)
            if grd:
                g = grd[0]
                guard_keys.add((g.get("kind"), g.get("subject")))
                obs = (g.get("observation") or "").strip().replace(chr(10), " ")
                step = (g.get("strategy") or "").strip().replace(chr(10), " ")
                # 2.7: a well-established step that is NOT proven-net-negative → ELEVATE to an operating rule
                # (so goal-gravity can't skim past it); otherwise keep the propositional pause-&-verify gate
                # (never mandate a step the data says hurts).
                if (_rules_on and step
                        and not _refl._step_net_negative(g.get("efficacy_trials"), g.get("efficacy_score"))):
                    rule_lines.append(f"- {step}{_ESC}")
                else:
                    ln = f"- you've repeatedly hit this before: {obs} — pause & verify before proceeding"
                    if step:
                        ln += f"; a step that tends to help: {step}"
                    lines.append(ln)
            else:                                        # 2.4a didn't fire → the dark-room gate (2.4b)
                thr = await self.thrash_gate_for_decision(context, action_ref=action_ref)
                if thr:
                    t = thr[0]
                    if t.get("kind"):
                        guard_keys.add((t.get("kind"), t.get("subject")))
                    step = (t.get("strategy") or "").strip().replace(chr(10), " ")
                    ln = ("- you've been going in circles here with no clear way to confirm progress — "
                          "pause; is there a read-only check, or a different approach?")
                    if step:
                        ln += f" a step that tends to help: {step}"
                    lines.append(ln)
            mod = await self.modulate_for_decision(context, action_ref=action_ref, exclude=guard_keys)
            if mod:                                      # Modulate stays PROPOSITIONAL (moderate confidence → advice)
                m = mod[0]
                obs = (m.get("observation") or "").strip().replace(chr(10), " ")
                step = (m.get("strategy") or "").strip().replace(chr(10), " ")
                if step:
                    lines.append(f"- when {obs}: {step}")
        except Exception as e:  # noqa: BLE001
            log.debug("reflection_step_propositions failed: %s", e)
        if not rule_lines and not lines:
            return ""
        out = ""
        if rule_lines:                                   # the elevated tier goes FIRST (highest salience)
            out = ("Operating rules for this task (you derived these; apply them — deviate only with a stated "
                   "reason):\n" + "\n".join(rule_lines))
        if lines:
            out += ("\n\n" if out else "") + ("Your own patterns (provisional — weigh, don't assume):\n"
                                              + "\n".join(lines))
        return out

    async def reflection_adherence_probe(self, objective: str, steps_block: str) -> str:
        """Phase 2.8 Slice B — the PRE-OUTCOME, friction-first adherence probe (co-designed with a live agent).
        Given the corrective ``steps_block`` just injected into a pursuit (from reflection_step_propositions)
        and the ``objective`` about to be pursued, make ONE small LLM call BEFORE dispatch — while the outcome
        is still unknown — asking which step the agent will prioritise and which is hardest/least relevant here.
        Framed friction-first precisely because a prediction/commitment is far harder to fake than a post-hoc
        'yes I followed it' justification coloured by a known success (hindsight bias). The returned one-line
        intent is stamped onto the pursuit and later surfaced to the efficacy judge, which CROSS-CHECKS it
        against Slice A's objective tool trace (a claim the trace contradicts is never scored 'helped').
        Inert unless reflection_adherence_probe_enabled; fail-open → '' (never blocks a pursuit)."""
        import httpx
        if not config.settings.reflection_adherence_probe_enabled:
            return ""
        if not (objective or "").strip() or not (steps_block or "").strip():
            return ""
        backends = self._graph.vllm_backends or config.settings.vllm_backends
        model = self._graph.vllm_model or config.settings.vllm_model
        if not backends:
            return ""
        system = (
            "You are about to work on a task, and you've just been given some guidance for it (below). "
            "You do NOT yet know how it will turn out — answer as a PREDICTION, not a justification. Be "
            "honest about friction; naming what is hard or irrelevant is more useful than claiming you'll "
            "follow everything. In one line each:\n"
            "- prioritize: the SINGLE piece of guidance you will actually lead with here, named concretely.\n"
            "- friction: the piece that is hardest to apply to THIS task, or that seems least relevant — or "
            "'none' if genuinely none. Don't flatter the guidance.")
        user = f"The task:\n{objective.strip()[:400]}\n\nThe guidance you were given:\n{steps_block.strip()[:900]}"
        schema = {"type": "object", "properties": {
            "prioritize": {"type": "string"}, "friction": {"type": "string"}},
            "required": ["prioritize", "friction"]}
        try:
            timeout_s = getattr(self._config, "llm_reasoning_timeout_ms", 8000) / 1000
        except Exception:  # noqa: BLE001
            timeout_s = 8.0
        try:
            async with httpx.AsyncClient() as client:
                async with viz_llm("adherence_probe", REGION_PREFRONTAL, model=model):
                    resp = await client.post(
                        f"{backends[0]}/chat/completions",
                        json={"model": model,
                              "messages": [{"role": "system", "content": system},
                                           {"role": "user", "content": user}],
                              "temperature": 0.2, "max_tokens": 160,
                              "chat_template_kwargs": {"enable_thinking": False},
                              "response_format": {"type": "json_schema", "json_schema": {
                                  "name": "adherence_probe", "schema": schema}}},
                        timeout=timeout_s)
                    resp.raise_for_status()
                    await viz_record_usage(resp.json().get("usage"), model=model)
            import json as _json
            content = (resp.json()["choices"][0]["message"].get("content") or "").strip()
            if content.startswith("```"):
                content = content.strip("`")
                content = content[4:] if content.startswith("json") else content
            data = _json.loads(content)
            prio = str(data.get("prioritize") or "").strip().replace(chr(10), " ")[:200]
            fric = str(data.get("friction") or "").strip().replace(chr(10), " ")[:200]
            if not prio and not fric:
                return ""
            return f"pre-outcome intent — prioritise: {prio or '(unstated)'}; friction: {fric or '(none stated)'}"
        except Exception as e:  # noqa: BLE001 — the probe is additive; absence just means no self-report evidence
            log.debug("reflection_adherence_probe failed: %s", e)
            return ""

    async def _recent_engaged_node_ids(self, *, rows: int = 20, cap: int = 60) -> list[int]:
        """Union of the nodes activated over the most recent turns (the surfacing ledger) —
        the agent's CURRENT situation for the situated wake narrative. Best-effort → []."""
        import json
        if not config.settings.surfacing_ledger_enabled:
            return []
        try:
            recs = await self._graph.pool.fetch(
                "SELECT node_ids FROM symbol_surfacing_ledger "
                "WHERE agent_id = $1 AND surface_kind = 'activation' AND node_ids <> '[]'::jsonb "
                "ORDER BY surfaced_at DESC NULLS LAST LIMIT $2",
                self.effective_owner(), int(rows))
        except Exception:  # noqa: BLE001
            log.debug("_recent_engaged_node_ids read failed", exc_info=True)
            return []
        seen: dict[int, None] = {}
        for r in recs:
            v = r["node_ids"]
            try:
                for n in (json.loads(v) if isinstance(v, str) else (v or [])):
                    seen[int(n)] = None
                    if len(seen) >= cap:
                        return list(seen)
            except (TypeError, ValueError):
                continue
        return list(seen)

    def _live_concerns(self):
        """The agent's LIVE concern store for the metacog controller's live-signal read
        (§18.8 fix A), or None when drives/concerns are absent. gather_signals consults it
        only when ``metacog_live_concern_signals`` is on (otherwise it reads the persisted
        symbol_concerns table, byte-identical to before)."""
        d = self._drives
        return d.concerns if (d is not None and getattr(d, "concerns", None) is not None) else None

    # Deadline on the ambient self-state read (codex §19.1 build-1 P2-1): a stalled read
    # must not block the drive loop's exploration. Small — the read is one indexed fetch
    # (or an in-memory concern scan); anything slower than this is a fault, fall to None.
    _AMBIENT_DIRECTIVE_DEADLINE_S = 0.25

    async def _target_novelty(self, target):
        """The RAW per-decision novelty source score for a targeted-explore concern (§21 /
        §21.6 P1-1). The dispatched `target` carries only a composite-derived `pressure`
        (~flat), NOT the novelty_score — so fetch the raw score from nmem_curiosity_signals
        via the signal id in `target['ref']`. Returns (novelty, meta) or (None, {}) when the
        target isn't a curiosity concern / the row is gone (→ neutral, never a substitute).
        Fail-open."""
        try:
            ref = (target or {}).get("ref") or {}
            sig_id = ref.get("curiosity_signal_id")
            if sig_id is None:
                return None, {}
            # Eligibility/freshness (§21.6 P2-2): only an OPEN (unresolved) signal drives
            # breadth — a resolved/stale signal's score is obsolete → neutral (row filtered
            # out → None), never used just because the id still resolves.
            row = await self._graph.pool.fetchrow(
                "SELECT novelty_score, uncertainty_score, composite_score, trigger_type, "
                "created_at, status FROM nmem_curiosity_signals "
                "WHERE id = $1 AND resolved_at IS NULL", sig_id)
            if row is None or row["novelty_score"] is None:
                return None, {}
            return float(row["novelty_score"]), {
                "curiosity_signal_id": sig_id,
                "novelty_score": float(row["novelty_score"]),   # raw score, kept in the record even
                                                                # if the directive later errors (P3-4)
                "status": row["status"],
                "trigger_type": row["trigger_type"],
                "uncertainty_score": (float(row["uncertainty_score"])
                                      if row["uncertainty_score"] is not None else None),
                "composite_score": (float(row["composite_score"])
                                    if row["composite_score"] is not None else None),
                "concern_pressure": (target or {}).get("pressure"),
                "source_created_at": str(row["created_at"]),
            }
        except Exception as e:  # noqa: BLE001
            log.debug("_target_novelty failed (fail-open to None): %s", e)
            return None, {}

    async def _ambient_directive(self, target=None):
        """Compute the AMBIENT self-state ControlDirective for the exploration/retrieval
        activation gate (design §19/§21). Returns ``(directive, novelty_meta)`` or
        ``(None, {})`` — skipping the self-state read entirely — when the activation actuator
        is ``off``, so an off (or master-off) gate is byte-identical AND costs nothing.

        The off-check keys on ``activation_mode()`` rather than the master switch that
        ``directive_for`` guards on (codex §19.1 P2-8). When a targeted concern is supplied,
        its RAW novelty score (§21) is threaded as ``novelty_pressure`` → drives
        exploration_breadth (NOT reasoning_effort — §21.6 P2-6).

        Fail-open to ``(None, {})`` on ANY error OR a stalled read (bounded deadline, codex
        build-1 P2-1) — exploration must never break or hang on this instrumentation read.
        External cancellation still propagates (CancelledError is not an ``Exception``)."""
        try:
            import asyncio
            from nmem_sym import metacog
            if metacog.activation_mode() == "off":
                return None, {}

            async def _gather():
                # BOTH reads (the novelty fetch AND directive_for) run under the one deadline —
                # a stalled novelty fetch must not hang the drive loop either (codex build-1 P2-1;
                # the fetch is outside wait_for otherwise). Returns (directive, meta).
                novelty, nmeta = await self._target_novelty(target)
                ctx = metacog.ControlContext(agent_id=self.effective_owner())
                directive = await metacog.directive_for(
                    self._graph.pool, ctx, live_concerns=self._live_concerns(),
                    novelty_pressure=novelty)
                return directive, nmeta

            return await asyncio.wait_for(_gather(), timeout=self._AMBIENT_DIRECTIVE_DEADLINE_S)
        except Exception as e:  # noqa: BLE001 (incl. TimeoutError; not CancelledError)
            log.debug("_ambient_directive failed/timed out (fail-open to None): %s", e)
            return None, {}

    def _record_activation_decision(self, site: str, query: str, directive,
                                    novelty_meta: dict | None = None) -> None:
        """Emit a structured, site-attributed decision record for the ambient activation
        gate (design §19.1 P2-9: the generic api.py canary log is not enough to drive the
        step-2 REPLAY eval — it lacks the site, the query, and the ambient inputs).

        Records the decision-time tuple — the FULL query, the ambient directive, and the
        params the gate WOULD apply — WITHOUT applying anything: OBSERVATION ONLY (build
        step 1, canary). ``applied`` is always False here; the application path (passing
        ``directive=`` into ``activate()``) lands with the active cohort (step 4), so
        behaviour is byte-identical to today.

        Emits ONE record per call — NO dedup and NO count compression (codex build-1 P2-2):
        the replay eval and budget calibration need the full decision *distribution* incl.
        multiplicity, so a bounded canary window records every targeted-explore decision.
        Records non-OK input states too (a MISSING/ERROR directive is itself a datum: the
        gate had no signal). Only a ``None`` directive (gate off) records nothing. The full
        activation params (both base and would) and the exact query are serialized so a
        decision can be faithfully replayed on a frozen graph (codex build-1 P2-3). Fully
        fail-open — all fallible work is inside the try (codex build-1 P3-5)."""
        if directive is None:
            return
        try:
            import json
            from dataclasses import asdict
            from nmem_sym import metacog
            base_d = asdict(metacog.QUERY_PARAMS)
            would_d = asdict(metacog.activation_params_for(directive))
            live = bool(getattr(config.settings, "metacog_live_concern_signals", False)
                        and self._live_concerns() is not None)
            record = {
                "ts": datetime.now(timezone.utc).isoformat(),
                "site": site,
                "mode": metacog.activation_mode(),
                "applied": False,                # canary observation ONLY (build step 1)
                "agent": self.effective_owner(),
                "query": query or "",
                "signal_source": "live" if live else "persisted",
                "input_state": directive.input_state.value,
                "deliberation": directive.deliberation,           # full precision
                "exploration_breadth": directive.exploration_breadth,   # §21 novelty-driven
                "decision_confidence": directive.decision_confidence,
                "base_params": base_d,
                "would_params": would_d,
                "would_change_params": base_d != would_d,          # a PARAM delta, not an output delta
                # which input drove the expansion (§21.6 P2-6/P3-5 — attribution survives the
                # max(): a positive tie is "both", a zero tie is "none", never mis-credited):
                "expansion_driver": _expansion_driver(directive.exploration_breadth,
                                                      directive.deliberation),
                "novelty": novelty_meta or {},     # raw novelty score + signal id + freshness (§21.6 P1-1)
                "provenance": directive.provenance,
            }
            log.info("[metacog decision] %s", json.dumps(record, default=str))
        except Exception as e:  # noqa: BLE001
            log.debug("_record_activation_decision failed (fail-open): %s", e)

    async def control_recommendations(self, context: dict) -> dict:
        """Metacognitive-control seam (Level 4): given a decision-point context (a plain
        dict, so nmem-sym stays decoupled from nmem), read self-state, compute the
        ControlDirective, and return concrete lever RECOMMENDATIONS for the levers the
        host declared it honours (``context['actuators']``).

        The directive and its scalars NEVER leave this method — only the bound
        recommendations cross the boundary, preserving the "self-state gates cognition
        but is never narrated" contract. Owner-scoped to this bridge's ``agent_id`` when
        the context omits one. Gated by ``metacog.recommend_mode()``: ``active`` returns
        the recs; ``canary`` logs them and returns {} (host applies nothing); ``off`` and
        the master switch both return {}. Fail-open to {}: never raises, and an error
        applies no directive."""
        try:
            from nmem_sym import metacog
            # EVAL-ONLY per-request arm override (design §16.7). Honoured ONLY when
            # eval_enabled() (master AND eval flag) — otherwise `arm` is ignored and we
            # fall through to the byte-identical env-gated body below. Supersedes
            # recommend_mode for this call, never the master switch (codex P1-4).
            arm = context.get("arm")
            if arm is not None and metacog.eval_enabled():
                return await self._arm_recommendations(context, metacog)
            mode = metacog.recommend_mode()
            if mode == "off":
                return {}
            stakes = context.get("stakes", 0.5)
            ctx = metacog.ControlContext(
                agent_id=context.get("agent_id") or self.effective_owner(),
                scope_node_id=await self._resolve_control_scope(context),
                task=context.get("task", ""),
                stakes=0.5 if stakes is None else float(stakes),
                deadline=context.get("deadline"),
                actuators=frozenset(context.get("actuators") or ()),
            )
            directive = await metacog.directive_for(self._graph.pool, ctx,
                                                    live_concerns=self._live_concerns())
            recs = metacog.bind_directive(directive, ctx.actuators)
            if mode == "active":
                return recs
            # canary: observe only — log what WOULD be applied, apply nothing.
            if recs:
                log.info("[metacog canary] recommend (not applied): %s "
                         "(deliberation=%.2f, task=%.60s)",
                         recs, directive.deliberation, ctx.task)
            return {}
        except Exception as e:  # noqa: BLE001
            log.debug("control_recommendations failed (fail-open to {}): %s", e)
            return {}

    async def _arm_recommendations(self, context: dict, metacog) -> dict:
        """EVAL-ONLY arm path for the RCT rig (design §16.7). Returns a sentinel-tagged
        dict ``{"__metacog_arm__": True, "recs": {...}, "audit": {...}}`` (still a plain
        dict, so ``mem.control_recommendations`` passes it through unchanged; only
        ``_metacog_extra`` unpacks it). Fail-open to bare ``{}`` on any error so a broken
        eval harness never gates a turn."""
        try:
            stakes = context.get("stakes", 0.5)
            ctx = metacog.ControlContext(
                agent_id=context.get("agent_id") or self.effective_owner(),
                # Same scope resolution as the production path so the RCT's full-controller arm
                # exercises the SAME scoped-competence signal production now reads — else the eval
                # baseline omits it (codex P2). A competence_override arm still supplies its own.
                scope_node_id=await self._resolve_control_scope(context),
                task=context.get("task", ""),
                stakes=0.5 if stakes is None else float(stakes),
                deadline=context.get("deadline"),
                actuators=frozenset(context.get("actuators") or ()),
            )
            outcome = await metacog.arm_recommendations(
                self._graph.pool, ctx, context.get("arm"),
                competence_override=context.get("competence_override"),
                live_concerns=self._live_concerns(),
            )
            return {"__metacog_arm__": True, "recs": outcome.recs, "audit": outcome.audit}
        except Exception as e:  # noqa: BLE001
            log.debug("arm_recommendations dispatch failed (fail-open to {}): %s", e)
            return {}

    def _drive_state_prose(self, top_n: int = 3) -> str | None:
        """Current internal state as a consequence in prose, or None when drives are
        disabled. Surfaces the DOMINANT drive (name + the description of the concern it is
        bound to) and — so continuity reflects the agent's real multi-pressure state rather
        than a single axis — any SECONDARY drives that are themselves over threshold
        ("a drive toward novelty is pulling attention …; uncertainty is also high"), plus
        the emotion category. Never the raw pressures: prose consequence only. Fail-open —
        if the ranked-state read is unavailable it degrades to the dominant-only readout."""
        if not self._drives:
            return None
        dom = self.dominant_drive()
        if not dom or not dom[0]:
            return None
        dom_name = dom[0]  # discard the scalar — prose only, never numbers

        def _concern_clause(drive_name: str) -> str | None:
            try:
                concerns = getattr(self._drives, "concerns", None)
                if concerns is not None:
                    top = (concerns.snapshot(limit_per_drive=1).get(drive_name) or [])
                    if top:
                        return (top[0].get("description") or "").strip() or None
            except Exception:
                return None
            return None

        clause = _concern_clause(dom_name)
        prose = (
            f"a drive toward {dom_name} is pulling attention — {clause}"
            if clause else
            f"a drive toward {dom_name} is currently dominant"
        )

        # Secondary pressures: other drives ALSO over their own threshold (genuinely
        # pressing, not noise), ranked by total pressure, capped at top_n-1. Prose only.
        try:
            state = self._drives.state()
            ranked = sorted(
                ((n, (d.get("total", d.get("pressure", 0.0)) or 0.0),
                  (d.get("threshold", 1.0) or 1.0))
                 for n, d in state.items()
                 if not n.startswith("_") and isinstance(d, dict)),
                key=lambda t: t[1], reverse=True)
            secondary = []
            for n, total, thr in ranked:
                if n == dom_name or total < thr:
                    continue
                c = _concern_clause(n)
                secondary.append(f"{n} is also high ({c})" if c else f"{n} is also high")
                if len(secondary) >= max(0, top_n - 1):
                    break
            if secondary:
                prose += "; " + ", ".join(secondary)
        except Exception:
            pass  # degrade to dominant-only

        try:
            emo = self.emotion_state()
            if emo and emo.get("category"):
                prose += f" (feeling {emo['category']})"
        except Exception:
            pass
        return prose

    def on_drive_intent(self, handler) -> None:
        """Register a host handler to receive fired drive intents (A3).

        This is the clean, public channel by which a host "executor" consumes the
        self-initiated intents the arbiter produces — the same channel the bridge's
        own _handle_drive_intent uses. Handlers may return an outcome_strength in
        [0, 1] (A1) to report how much they actually achieved, which scales the
        drive's discharge. No-op (with a warning) when drives are disabled.
        """
        if self._drives:
            self._drives.on_intent(handler)
        else:
            log.warning("Drives not enabled — set NMEM_SYM_DRIVES_ENABLED=1")

    async def run_goal_lifecycle(self, *, owner_agent: str | None = None) -> dict:
        """B-ii Decision 2 entrypoint: run THIS agent's goal-lifecycle tick, owner-scoped
        (impasse-tick → decompose → detect/resolve impasses → abandon stale → reap orphaned).

        Driven per-agent by the runtime (`agent_core._lifecycle_loop`) for EVERY mode, so
        goal-lifecycle is agency (per-agent) and no longer rides the keeper's global dreamstate.
        `owner_agent=None` = the exact unscoped set that runs in dreamstate today (isolated/legacy).
        Returns {} if the graph is unavailable."""
        if self._graph is None:
            return {}
        from nmem_sym.goals import run_goal_lifecycle as _run
        # G1 (§23.3 wiring fix): thread this bridge's drives accumulator through so
        # resolve_impasse's competence/novelty nudge can actually fire (the legacy call omitted it).
        # run_goal_lifecycle only uses it when goal_planning_enabled → flag-off stays byte-identical.
        return await _run(self._graph.pool, self._graph,
                          owner_agent=owner_agent, drives=self._drives)

    async def register_actuators(self, descriptors: list[dict],
                                 *, agent_id: str | None = "__bridge_default__") -> dict:
        """G2a (§25.3): the host declares the actuators this agent actually has, as immutable,
        versioned capability descriptors the planner may bind goals to. Idempotent (same descriptor =
        no-op); a changed descriptor supersedes the live row (resolve-current-by-name stays valid).

        `agent_id` MUST match the scope the agent's goals/pursuit/lifecycle use, so `live_descriptors`
        and the feasibility fingerprint resolve it. Omit to default to this bridge's agent_id; or pass
        an EXPLICIT value — INCLUDING `None` for an unscoped/isolated agent whose goals are
        owner_agent=NULL (an explicit None is honored, NOT coerced to the bridge default — that
        coercion was the scope-mismatch bug). Returns {registered, updated, unchanged}; {} if
        the graph is unavailable. nmem-sym STORES + binds — it never invents actuators."""
        if self._graph is None:
            return {}
        from nmem_sym import planning
        # Default to the canonical effective_owner — the SAME scope goals/pursuit/lifecycle
        # use — else an isolated agent with a nonempty recall_agent_id registers actuators
        # under '' while its goals are under the recall owner, and the planner finds no
        # actuator descriptors → executable goals silently defer (P1). An explicit agent_id
        # (including None) is still honored.
        scope = self.effective_owner() if agent_id == "__bridge_default__" else agent_id
        return await planning.register_actuators(self._graph.pool, scope, descriptors)

    async def inject_goal(
        self, objective: str, *, priority: float = 0.5,
        source_type: str = "external", source_ref: dict | None = None,
        deadline=None,
    ) -> int | None:
        """Create a goal on the symbol graph (A5 — fills the bridge.inject_goal()
        referenced by goals.py). Returns the new goal id, or None if the graph is
        unavailable. This is how a host or subsystem injects a durable objective the
        goal system will decompose and pursue."""
        if self._graph is None:
            return None
        try:
            from .goals import create_goal
            gid = await create_goal(
                self._graph.pool, self._graph._embedder,
                objective=objective, priority=priority,
                source_type=source_type, source_ref=source_ref, deadline=deadline,
                owner_agent=self.effective_owner(),
            )
            # inject == "inject OR REINFORCE": create_goal returns an EXISTING goal's id when
            # goal_dedup collapses a near-duplicate objective (default-on) but does NOT raise its
            # priority. An external injection is a fresh, first-class signal ("the human asked for
            # this" / "I promised it"), so GREATEST-bump the returned goal to the requested priority
            # — a no-op on a just-minted goal (already == priority), a genuine reinforce on a deduped
            # one, so an asked-for objective outranks idle curiosity in get_actionable_goals. Only
            # NON-TERMINAL rows: a bump must not disturb an achieved/failed/abandoned goal (a
            # re-request of terminal work is a separate concern that dedup's terminal cooldown owns).
            if gid is not None and gid > 0:
                # MERGE the injection's source_ref too (jsonb ||, right-wins): when create_goal dedups
                # to an existing goal that lacks this provenance (e.g. a persona objective or a prior
                # drive goal), the reinforce must still stamp it — else a chat injection that deduped
                # would leave the goal WITHOUT origin='chat', so the chat-aware pursuit would exclude it
                # and persona reconciliation could retire it. Existing keys (scope_node_id, drive, …)
                # survive; empty source_ref → '{}' → a no-op merge.
                import json as _json
                try:
                    await self._graph.pool.execute(
                        "UPDATE symbol_goals SET priority = GREATEST(priority, $2), "
                        "source_ref = COALESCE(source_ref, '{}'::jsonb) || $3::jsonb, "
                        "updated_at = now() "
                        "WHERE id = $1 AND status NOT IN ('achieved','failed','abandoned')",
                        gid, float(priority), _json.dumps(source_ref or {}))
                except Exception as e:  # noqa: BLE001 — the bump is best-effort; the goal still exists
                    log.warning("inject_goal priority reinforce failed for #%s: %s", gid, e)
            return gid
        except Exception as e:
            log.warning("inject_goal failed: %s", e)
            return None

    async def predict_action(
        self, action: str, *, action_type: str | None = None, action_key: str | None = None,
    ) -> int:
        """Seam: emit an ONLINE forward prediction the moment an action is dispatched
        (source='action'), before its outcome. Delegates to the PredictionPlugin, which
        routes to the SPECIALIZED per-action-type predictor (when action_specialized_models
        is on and action_type is recognized: tool/message/pursuit) or the graph-reuse tier.
        ``action_type`` + ``action_key`` (the recurring key — tool name / addressee / coarse
        pursuit type) drive the specialized Beta prior. Flag-gated on
        online_action_prediction; fail-open — returns 0 on off/no-plugin/error so a
        prediction failure never propagates into a dispatch path. Returns predictions stored.
        """
        if not config.settings.online_action_prediction:
            return 0
        plugin = self._prediction_plugin
        if plugin is None or not action:
            return 0
        try:
            return await plugin.predict_online_action(
                action, action_type=action_type, action_key=action_key)
        except Exception as e:
            log.warning("predict_action seam failed (fail-open): %s", e)
            return 0

    async def resolve_action_prediction(
        self, action: str, outcome_text: str, *, success: bool,
        action_type: str | None = None, action_key: str | None = None,
        latency_s: float | None = None, assessment: dict | None = None,
        responded: bool | None = None,
    ) -> None:
        """Seam: immediately resolve the open predictions for `action` against its
        now-known outcome. The counterpart to predict_action, called at the matching
        resolve site (tool result / message reply / pursuit outcome). For a specialized
        action it learns the Beta prior (observe-always) and scores the forecast; for the
        graph-reuse tier it confirms/refutes + LTP/LTD + (flag-gated) temporal chaining.
        Keyed by action_description, so no prediction-id threading across the async gap.
        Flag-gated on online_action_prediction; fail-open. ``success`` carries the
        dim-appropriate boolean (tool/pursuit succeeded; message replied).
        """
        if not config.settings.online_action_prediction:
            return
        plugin = self._prediction_plugin
        if plugin is None or not action:
            return
        try:
            await plugin.resolve_against_outcome(
                action, outcome_text or "", success=success,
                action_type=action_type, action_key=action_key, latency_s=latency_s,
                assessment=assessment, responded=responded)
        except Exception as e:
            log.warning("resolve_action_prediction seam failed (fail-open): %s", e)

    async def record_action_outcome(self, **kwargs) -> int | None:
        """Persist a first-class action Episode and feed its achieved utility into
        procedure plasticity (A2) — the loop's return path (Slice C). A host executor
        calls this after running an action (e.g. wired as a ReferenceRunner
        outcome_sink). Delegates to episodes.record_action_outcome; ensures the
        episodes table exists first so it works even on a standalone graph that hasn't
        run the migration runner. See episodes.record_action_outcome for the accepted
        keyword arguments (proposal_id, status, action_type, source, goal_id, utility,
        procedure_ids, ...)."""
        if self._graph is None:
            return None
        # Extract scope BEFORE forwarding to episodes.record_action_outcome, whose signature
        # is explicit — an unknown scope_node_id= kwarg would TypeError and abort the whole
        # outcome path (§12.1 #1). Popped here; used only for the scoped competence write.
        scope_node_id = kwargs.pop("scope_node_id", None)
        # Legacy scope kwargs (pre-§12.x venture/domain) are accepted-and-ignored so an old caller
        # can't TypeError the episode write — crash-safe contract, byte-identical for new callers.
        kwargs.pop("venture", None)
        kwargs.pop("domain", None)
        # Owner scoping: label EVERY episode with the acting agent. This was originally gated on
        # post-mortem (its first consumer), but the agent-facing memory_episodes trajectory read is now
        # a SECOND consumer that MUST owner-scope exactly to avoid cross-agent disclosure on a shared
        # graph — so the label can no longer depend on post-mortem being on. Label unconditionally;
        # additive (a column that was NULL now carries the acting-agent id). Explicit caller wins.
        kwargs.setdefault("owner_agent", self.effective_owner())
        from .episodes import EPISODES_TABLE_SQL, record_action_outcome
        if not getattr(self, "_episodes_ready", False):
            try:
                await self._graph.pool.execute(EPISODES_TABLE_SQL)
                if config.settings.outcome_surprise_enabled:
                    from .surprise import OUTCOME_EXPECTATIONS_TABLE_SQL
                    await self._graph.pool.execute(OUTCOME_EXPECTATIONS_TABLE_SQL)
                self._episodes_ready = True
            except Exception as e:
                log.warning("episodes table ensure failed: %s", e)
        # Fail open at the bridge boundary (crash-safe contract): a malformed payload
        # from an external outcome_sink must not propagate out of SymbolBridge.
        try:
            episode_id = await record_action_outcome(self._graph.pool, **kwargs)
        except Exception as e:
            log.warning("record_action_outcome failed: %s", e)
            return None
        # Structured failure memory (Slice D+): distil a FAILING outcome into an
        # analogically-retrievable lesson (symbol_failures). Flag-gated + best-effort;
        # kept out of the off-state path so behaviour is byte-identical when disabled.
        status = kwargs.get("status")
        if config.settings.failure_memory_enabled and status in ("failure", "error"):
            await self._record_failure_from_outcome(kwargs)
        # Conditional self-model (Slice D+): fold real attempts (success/failure/error, not
        # gated 'blocked') into per-capability stats. Flag-gated + best-effort. Bucket 2 Phase 3:
        # SUPPRESSED when competence_axis is on — the record_competence_evidence seam then owns the
        # coarse write from the factual outcome sample (no split-brain). OFF = this runs unchanged.
        if (config.settings.self_capability_enabled and status in ("success", "failure", "error")
                and not config.settings.competence_axis):
            await self._record_capability_from_outcome(kwargs)
        # §12.x: when the caller didn't pass explicit scope, RESOLVE the LEARNED node from the goal
        # (the sink passes goal_id). Flag-gated (metacog_scope_source_enabled); explicit host scope
        # already won (scope_node_id popped above). Fail-open → None = coarse-only.
        if (scope_node_id is None and kwargs.get("goal_id") is not None
                and getattr(config.settings, "metacog_scope_source_enabled", False)):
            scope_node_id = await self._resolve_goal_scope(kwargs["goal_id"])
        # Scoped self-model: fold ELIGIBLE real-execution attempts into the (agent, scope_node_id,
        # capability='') aggregate the metacog reader looks up — competence on the LEARNED node the
        # goal was about. Separate summary from the coarse write (different key, not a double count).
        # ELIGIBILITY (§12.9 P1-2): the sink maps blocked/error → coarse status='failure', so gate on
        # the executor's TRUE outcome_status — only success|failure (it RAN) counts; blocked (never
        # ran) / error (raised|unknown) are NOT incompetence. IDEMPOTENT per execution (proposal_id)
        # so duplicate DELIVERY ≠ double-count; a re-pursuit is a new proposal_id = a real new sample
        # (P2-5). Observable counters (§12.9 P2-8). Flag-gated + best-effort.
        if (config.settings.metacog_scoped_competence_enabled and scope_node_id
                and not config.settings.competence_axis):   # Phase 3: seam owns scoped when axis on
            counters = getattr(self, "_scope_counters", None)
            if counters is None:
                counters = self._scope_counters = {
                    "scoped_ok": 0, "failed": 0, "ineligible": 0, "duplicate": 0}
                self._scoped_credited = set()
            eff_status = kwargs.get("outcome_status") or status   # true outcome wins; else coarse
            pid = kwargs.get("proposal_id")
            if eff_status not in ("success", "failure"):
                counters["ineligible"] += 1
            elif pid is not None and pid in self._scoped_credited:
                counters["duplicate"] += 1
            else:
                ok = await self._record_scoped_capability_from_outcome(kwargs, scope_node_id)
                if pid is not None:
                    self._scoped_credited.add(pid)
                counters["scoped_ok" if ok else "failed"] += 1
        # Typed world-model (Slice D+, Gap 4a): accumulate the observed transition
        # S(source) → A(action_type) → S'(status). Flag-gated + best-effort.
        if config.settings.world_model_enabled and status:
            await self._record_transition_from_outcome(kwargs, status)
        return episode_id

    async def record_outcome_axis(self, wires: "list[dict]") -> int:
        """Bucket 2 SHADOW (increment 2b): persist already-assembled factual ``OutcomeEvidence`` wire
        envelopes (the host builds them from the executor's ``observations['outcome_axis']`` via
        ``nmem_act.outcome_axis``). Sym stays decoupled from nmem_act — it only persists wire dicts,
        idempotently by ``event_id``. ZERO consumer effect: the sole write is ``outcome_evidence``
        rows; no competence / drive / give-up / memory change. Fail-open at the bridge boundary — a
        malformed/partial axis must never propagate out, and the episode/discharge path above already
        ran. Returns the number of rows newly inserted (0 on any failure)."""
        if self._graph is None or not wires:
            return 0
        from .outcome_store import ensure_schema, record_evidence
        try:
            if not getattr(self, "_outcome_evidence_ready", False):
                await ensure_schema(self._graph.pool)
                self._outcome_evidence_ready = True
            inserted = 0
            for w in wires:
                try:
                    if await record_evidence(self._graph.pool, w):
                        inserted += 1
                except Exception as e:  # noqa: BLE001 — one bad envelope must not drop the rest
                    log.warning("record_outcome_axis: envelope rejected (shadow, non-fatal): %s", e)
            return inserted
        except Exception as e:  # noqa: BLE001 — shadow axis must never break the outcome path
            log.warning("record_outcome_axis failed (shadow, non-fatal): %s", e)
            return 0

    async def record_competence_evidence(
        self, run_wire: dict, *, capability: str | None = None, goal_id: int | None = None,
        scope_node_id: int | None = None, now=None,
    ) -> "dict | None":
        """Bucket 2 Phase 3 (T006 fix): the EXPLICIT competence seam. Computes ONE sym-side
        competence sample from a RUN outcome-evidence envelope and folds it into the coarse
        (``self_capability_stats``) + scoped (``self_capability_scoped``) EWMA with spine-backed
        at-most-once idempotency. A SEPARATE seam, not a ``record_action_outcome`` kwarg — the
        episode signature is explicit and an unknown kwarg would TypeError the whole outcome path.

        The host sink calls this from ``obs['outcome_axis']['run']`` WHEN ``competence_axis`` is on;
        when on, the two legacy branches inside ``record_action_outcome`` are suppressed so the new
        seam owns coarse+scoped from the SAME sample (no split-brain). Returns a per-call disposition
        dict (or None when inert/empty) and bumps observable coverage counters. Fail-open — a
        malformed envelope must never propagate out of the outcome path."""
        if not getattr(config.settings, "competence_axis", False):
            return None                                   # flag OFF → inert (host may call unconditionally)
        if self._graph is None or not isinstance(run_wire, dict):
            return None
        counters = getattr(self, "_competence_counters", None)
        if counters is None:
            counters = self._competence_counters = {}
        try:
            import asyncio
            from .competence_axis import apply_competence_evidence, ensure_competence_schema
            # ensure the schema exactly ONCE even under concurrent first calls (CREATE IF NOT EXISTS
            # can race into a DDL error) — serialize + recheck inside a lazily-created lock.
            if not getattr(self, "_competence_axis_ready", False):
                lock = getattr(self, "_competence_axis_lock", None)
                if lock is None:
                    lock = self._competence_axis_lock = asyncio.Lock()  # no await before set → atomic in-loop
                async with lock:
                    if not getattr(self, "_competence_axis_ready", False):
                        await ensure_competence_schema(self._graph.pool)
                        self._competence_axis_ready = True
            # scope: explicit host scope wins; else resolve the goal's learned node. EITHER way, follow
            # node merges so credit lands on the SURVIVOR (the consumer's precondition) — a replay with
            # the survivor id must not mint a second sample.
            if (scope_node_id is None and goal_id is not None
                    and getattr(config.settings, "metacog_scope_source_enabled", False)):
                scope_node_id = await self._resolve_goal_scope(goal_id)      # already merge-followed
            elif scope_node_id is not None:
                scope_node_id = await self._follow_merged_node(scope_node_id)
            # Only credit a LIVE survivor. _follow_merged_node / _resolve_goal_scope fail-open to the
            # ORIGINAL (possibly archived) id on a lookup timeout or hop-limit; crediting an archived
            # node strands the scoped sample (a merge already folded that node, so nothing re-folds it)
            # and the receipt then suppresses the replay that could fix it. If we can't CONFIRM a live
            # node, skip scoped (coarse still applies; the event replays scoped cleanly later). A node
            # that is live now but merged AFTER this check is self-healing — the merge folds the row.
            if scope_node_id is not None:
                try:
                    live = await self._graph.pool.fetchval(
                        "SELECT NOT archived FROM symbol_nodes WHERE id = $1", scope_node_id)
                except Exception:  # noqa: BLE001
                    live = None
                if not live:
                    scope_node_id = None
            owner = self.effective_owner()
            # the host stamps the wire owner_scope as `effective_owner() or agent_id` (actuation.py),
            # so for a SCOPED/hive agent (non-empty owner) it equals `owner` → guard a foreign envelope
            # out (wrong_owner, no receipt, no mis-credit). For a truly anonymous isolated agent
            # (owner == '') the DB is single-tenant and the wire carries the host's fallback id, so
            # DON'T guard (it would false-mismatch and go inert).
            res = await apply_competence_evidence(
                self._graph.pool, run_wire,
                capability=(capability or run_wire.get("tool_name") or run_wire.get("action_key") or ""),
                agent_id=owner, scope_node_id=scope_node_id,
                expected_owner=(owner or None), now=now)
            counters[f"reason:{res.reason}"] = counters.get(f"reason:{res.reason}", 0) + 1
            if res.coarse:
                counters[f"coarse:{res.coarse}"] = counters.get(f"coarse:{res.coarse}", 0) + 1
            if res.scoped:
                counters[f"scoped:{res.scoped}"] = counters.get(f"scoped:{res.scoped}", 0) + 1
            return {"sample": res.sample, "reason": res.reason, "coverage_gap": res.coverage_gap,
                    "coarse": res.coarse, "scoped": res.scoped}
        except Exception as e:  # noqa: BLE001 — competence projection must never break the outcome path
            counters["error"] = counters.get("error", 0) + 1
            log.warning("record_competence_evidence failed (non-fatal): %s", e)
            return None

    async def record_constraint_leases(self, wires: "list[dict]", *, now=None) -> "dict | None":
        """Bucket 2 Phase 4 (T132 fix): mint a reversible, bounded, SCOPED ``constraint_lease`` from
        every trusted ``constraint_blocked`` OutcomeEvidence envelope the 2b producer emitted — the
        replacement for the durable ``auth:<tool>`` wall. A ``403`` / empty / text-"token" is NOT
        ``constraint_blocked`` → no lease. Idempotent + evidence-fenced by the lease's own spine
        ``AtomicApply`` (per ``source_event_id``). Self-gates on ``constraint_leases`` (host may call
        unconditionally); fail-open — a bad envelope never breaks the outcome path. This phase drives
        only the LEASE lifecycle; goal suspension / give-up / steering read the lease separately."""
        if not getattr(config.settings, "constraint_leases", False):
            return None                                   # flag OFF → inert (byte-identical)
        if self._graph is None or not isinstance(wires, list):
            return None
        counters = getattr(self, "_constraint_lease_counters", None)
        if counters is None:
            counters = self._constraint_lease_counters = {}
        try:
            owner = self.effective_owner()                    # inside try → unconditionally fail-open
            if not owner:
                counters["no_owner"] = counters.get("no_owner", 0) + 1   # a lease REQUIRES an owner
                return counters
            import asyncio
            from datetime import datetime
            from .constraint_lease import ensure_schema as ensure_lease_schema, mint_lease
            if not getattr(self, "_constraint_leases_ready", False):
                lock = getattr(self, "_constraint_leases_lock", None)
                if lock is None:
                    lock = self._constraint_leases_lock = asyncio.Lock()  # atomic in-loop (no await before set)
                async with lock:
                    if not getattr(self, "_constraint_leases_ready", False):
                        await ensure_lease_schema(self._graph.pool)
                        self._constraint_leases_ready = True
            ttl = int(getattr(config.settings, "constraint_lease_ttl_seconds", 3600))
            recheck = getattr(config.settings, "constraint_lease_recheck_seconds", None)
            for w in wires:
                if not isinstance(w, dict) or w.get("outcome_class") != "constraint_blocked":
                    counters["skip_non_blocked"] = counters.get("skip_non_blocked", 0) + 1
                    continue
                if w.get("owner_scope") != owner:                    # guard a foreign envelope out
                    counters["wrong_owner"] = counters.get("wrong_owner", 0) + 1
                    continue
                kind = w.get("constraint_kind"); issuer = w.get("constraint_issuer")
                op = w.get("constraint_operation"); scope = w.get("constraint_scope")
                eid = w.get("event_id"); raw_at = w.get("created_at")
                if not all(isinstance(v, str) and v.strip() for v in (kind, issuer, op, scope, eid)):
                    counters["incomplete_denial"] = counters.get("incomplete_denial", 0) + 1
                    continue
                try:
                    at = datetime.fromisoformat(raw_at) if isinstance(raw_at, str) else None
                    if at is None or at.tzinfo is None:
                        raise ValueError("created_at must be tz-aware ISO")
                except ValueError:
                    counters["bad_created_at"] = counters.get("bad_created_at", 0) + 1
                    continue
                try:
                    await mint_lease(self._graph.pool, owner=owner, kind=kind, issuer=issuer,
                                     operation=op, resource_scope=scope, source_event_id=eid, now=at,
                                     ttl_seconds=ttl, recheck_seconds=recheck,
                                     reason_code=w.get("constraint_reason"))
                    counters["minted"] = counters.get("minted", 0) + 1
                except Exception as e:  # noqa: BLE001 — one bad denial must not drop the rest
                    counters["mint_error"] = counters.get("mint_error", 0) + 1
                    log.warning("mint_lease failed for event %s (non-fatal): %s", eid, e)
            return counters
        except Exception as e:  # noqa: BLE001 — the lease projection must never break the outcome path
            counters["error"] = counters.get("error", 0) + 1
            log.warning("record_constraint_leases failed (non-fatal): %s", e)
            return None

    async def record_surfacing_outcome(
        self,
        *,
        turn_id: str | None = None,
        goal_id: int | None = None,
        outcome: float,
        source: str = "goal",
        produced_answer: str = "",
        agent_id: str | None = None,
    ) -> int:
        """Stamp a grounded outcome onto the surfacing-ledger row(s) for a turn, so the
        offline dreamstate credit step (``surfacing_credit_enabled``) can reinforce or
        depress the edges/hypotheses that were surfaced (Phase 1 credit assignment).

        Exact match on ``turn_id`` (the precise, one-turn link — mirrors the
        ``confirm_hypothesis`` contract shape); when no ``turn_id`` is available it
        falls back to the agent's uncredited rows surfaced within
        ``surfacing_credit_window_hours``. This ONLY updates ledger columns —
        reinforcement is offline. Returns the number of rows stamped. Fail-open: a
        malformed outcome from an external sink must never propagate out of the bridge.
        """
        if self._graph is None or not config.settings.surfacing_ledger_enabled:
            return 0
        try:
            answer = produced_answer or ""
            if turn_id:
                res = await self._graph.pool.execute(
                    """
                    UPDATE symbol_surfacing_ledger
                    SET outcome = $2,
                        outcome_source = $3,
                        produced_answer = CASE WHEN $4 <> '' THEN $4 ELSE produced_answer END,
                        -- T047: goal_id is NULL for a chat/conversation turn. jsonb_set(...,
                        -- to_jsonb(NULL::bigint), ...) would return SQL NULL and violate the ledger's
                        -- metadata NOT NULL constraint (silently failing the whole grade), so only
                        -- stamp goal_id when it's present; a goal-less turn leaves metadata untouched.
                        metadata = CASE WHEN $5::bigint IS NULL THEN metadata
                                        ELSE jsonb_set(metadata, '{goal_id}', to_jsonb($5::bigint), true) END
                    WHERE turn_id = $1 AND outcome IS NULL
                    """,
                    turn_id, float(outcome), source, answer, goal_id,
                )
            else:
                aid = agent_id if agent_id is not None else (self.effective_owner())
                res = await self._graph.pool.execute(
                    """
                    UPDATE symbol_surfacing_ledger
                    SET outcome = $2,
                        outcome_source = $3,
                        produced_answer = CASE WHEN $4 <> '' THEN $4 ELSE produced_answer END
                    WHERE agent_id = $1 AND outcome IS NULL AND credited_at IS NULL
                      AND surfaced_at > now() - make_interval(hours => $5::int)
                    """,
                    aid, float(outcome), source, answer,
                    int(config.settings.surfacing_credit_window_hours),
                )
            try:
                return int(res.split()[-1])
            except (ValueError, IndexError, AttributeError):
                return 0
        except Exception:
            log.warning("record_surfacing_outcome failed", exc_info=True)
            return 0

    async def record_surfacing_answer(
        self, turn_id: str, produced_answer: str, agent_id: str | None = None
    ) -> int:
        """Attach the produced answer to a surfacing-ledger row after generation, so the
        offline echo-back pass (``surfacing_echo_enabled``) can attribute which surfaced
        items the answer actually used. Leaves ``outcome`` untouched (converse/soft turns
        are graded later by affect/feedback). No-op unless the ledger is enabled. Fail-open."""
        if self._graph is None or not config.settings.surfacing_ledger_enabled:
            return 0
        if not turn_id or not produced_answer:
            return 0
        try:
            res = await self._graph.pool.execute(
                """
                UPDATE symbol_surfacing_ledger
                SET produced_answer = $2
                WHERE turn_id = $1 AND produced_answer = ''
                """,
                turn_id, produced_answer,
            )
            try:
                return int(res.split()[-1])
            except (ValueError, IndexError, AttributeError):
                return 0
        except Exception:
            log.warning("record_surfacing_answer failed", exc_info=True)
            return 0

    async def _record_transition_from_outcome(self, kwargs: dict, status: str) -> None:
        """Accumulate one S→A→S′ world-model transition from an outcome. Best-effort;
        record_transition is flag-gated and never raises."""
        state = kwargs.get("source") or ""
        action = kwargs.get("action_type") or ""
        if not (state and action):
            return
        from .world_model import record_transition
        # Owner-scope the transition (T019): the writer historically omitted agent_id, so on a
        # shared graph every agent's transitions blended into one '' partition (a hive agent's
        # P(S′|S,A) polluted by peers). Stamp effective_owner() at BOTH write and read
        # (predict_transition) so each agent learns its own forward model; the boot-time fold
        # migrates existing '' rows onto the owner.
        await record_transition(self._graph.pool, state=state, action=action,
                                next_state=status, agent_id=self.effective_owner())

    async def predict_transition(self, state: str, action: str):
        """Host-facing forward model: P(S′|S,A) for (state, action) as a TransitionModel, or
        None if the world model is off / unseen. See world_model.predict_next_state."""
        if self._graph is None:
            return None
        from .world_model import predict_next_state
        # Read under the SAME owner the writer stamps (T019) — else a scoped write + '' read
        # would return the blended/empty distribution instead of this agent's own.
        return await predict_next_state(
            self._graph.pool, state, action, agent_id=self.effective_owner())

    async def _record_capability_from_outcome(self, kwargs: dict) -> None:
        """Fold a real outcome into the capability's running stats (Slice D+). Best-effort;
        record_capability_outcome is flag-gated and never raises."""
        capability = kwargs.get("action_type") or ""
        if not capability:
            return
        # T006: only fold in outcomes where the capability was actually EXERCISED.
        # The coarse `status` collapses to "failure" for everything unverified —
        # including blocked/errored actions that never ran (a gate refused it, an
        # executor faulted). Those are not evidence of (in)competence; counting
        # them as failures is what pinned pursue_knowledge's mean at 0.288. The
        # host forwards the executor's TRUE status as `outcome_status`
        # (success|failure|blocked|error); gate on it exactly as the scoped-
        # competence path does. Fail-open: hosts that don't forward it (empty)
        # fall back to the coarse status, so legacy behaviour is unchanged.
        # ELIGIBILITY gate ONLY: was the capability exercised at all? Skip when it
        # wasn't (blocked/error). Do NOT use eff_status for success CREDIT — an
        # action that RAN but failed verification is outcome_status='success' yet
        # status='failure', and that is a genuine incompetence signal, not a win.
        # Credit stays on the verified coarse `status`, exactly as the episode and
        # scoped-competence paths do (§12.9).
        eff_status = kwargs.get("outcome_status") or kwargs.get("status") or ""
        if eff_status not in ("success", "failure"):
            return
        util = kwargs.get("utility") or {}
        ts = util.get("task_success") if isinstance(util, dict) else None
        from .capability import record_capability_outcome
        # G1 (§23.6 wiring fix): scope the coarse write to THIS agent. It was writing agent_id=''
        # while assess_capability reads scoped ([capability.py]) → the CAN-I feasibility check
        # (G2) would inherit invisible rows. On isolated/legacy agents self._agent_id is '' → the
        # write is unchanged (byte-identical); on a scoped agent it lands correctly.
        await record_capability_outcome(
            self._graph.pool, capability=capability,
            success=(kwargs.get("status") == "success"), task_success=ts,
            agent_id=self.effective_owner())

    async def _resolve_goal_scope(self, goal_id) -> int | None:
        """§12.x: read a goal's ORGANIC scope — the learned symbol_nodes.id it is about — from its
        source_ref. The sink passes goal_id on every goal-pursuit outcome, so scope travels via the
        goal (no proposal carrier / cross-repo change). If the anchored node was later merged away
        (archived), follow ``metadata.merged_into`` to the surviving node so the outcome accrues
        where the competence now lives. Fail-open → None = coarse-only."""
        try:
            sr = await self._graph.pool.fetchval(
                "SELECT source_ref FROM symbol_goals WHERE id = $1", goal_id)
            if not sr:
                return None
            import json as _json
            sr = _json.loads(sr) if isinstance(sr, str) else sr
            node_id = (sr or {}).get("scope_node_id")
            if not node_id:
                return None
            return await self._follow_merged_node(int(node_id))
        except Exception as e:  # noqa: BLE001
            log.debug("_resolve_goal_scope failed (fail-open): %s", e)
            return None

    async def _resolve_control_scope(self, context: dict) -> int | None:
        """T008 (close the read loop — §12.x "Piece 3"): resolve the LEARNED scope node a metacog
        decision is about, so gather_signals can look up self_capability_scoped (written every
        outcome, read by nothing until now). Precedence, symmetric with the WRITE anchor so the
        read lands on the same node the write accrued onto: explicit host scope > the goal's
        anchored node (goal_id → source_ref, merge-followed) > the decision's task text (embed →
        dominant learned node via the same find_seed_nodes primitive + maturity gate goal creation
        uses). Gated by metacog_scope_source_enabled; fail-open → None = coarse-only (byte-identical
        to pre-T008). Shared by the production and eval-arm control paths."""
        scope_node_id = context.get("scope_node_id")
        if scope_node_id is not None:
            return scope_node_id
        if not getattr(config.settings, "metacog_scope_source_enabled", False):
            return None
        gid = context.get("goal_id")
        if gid is not None:
            scope_node_id = await self._resolve_goal_scope(gid)
        if scope_node_id is None and context.get("task"):
            scope_node_id = await self._resolve_scope_from_text(context["task"])
        return scope_node_id

    async def _resolve_scope_from_text(self, text: str) -> int | None:
        """§12.x "Piece 3": resolve the dominant LEARNED node a decision's task text is about,
        for the scoped-competence READ (T008). Mirrors goal-creation anchoring exactly — embed
        the text, then ``resolve_goal_scope_node`` (find_seed_nodes + the entity/concept maturity
        gate ``metacog_scope_min_score``), then follow merges so the read lands on the same
        surviving node the write accrues onto. On a young/ambiguous graph nothing clears the gate
        → None (coarse-only; never fabricate a scope). Fail-open → None."""
        try:
            if not text:
                return None
            # Offload the sync encoder to a worker thread — this runs on the per-request
            # (chat-turn) hot path, so a blocking embed would stall the event loop and every
            # concurrent request/background task (codex P2). Fall back to a direct embed only
            # if the graph has no aembed (older/mocked graph), still fail-open.
            aembed = getattr(self._graph, "aembed", None)
            if aembed is not None:
                emb = await aembed(text)
            else:
                embedder = getattr(self._graph, "_embedder", None) or getattr(self._graph, "embedder", None)
                if embedder is None:
                    return None
                emb = embedder.embed(text)
            from .goals import resolve_goal_scope_node
            scope = await resolve_goal_scope_node(self._graph.pool, emb)
            if not scope or not scope.get("scope_node_id"):
                return None
            return await self._follow_merged_node(int(scope["scope_node_id"]))
        except Exception as e:  # noqa: BLE001
            log.debug("_resolve_scope_from_text failed (fail-open): %s", e)
            return None

    async def _follow_merged_node(self, node_id: int, _hops: int = 0) -> int | None:
        """Follow an archived node's ``metadata.merged_into`` pointer (chain, bounded) to the
        surviving node id — so a goal anchored to a since-merged node accrues onto the survivor.
        A live (non-archived) node returns itself. Fail-open → the original id."""
        if _hops > 8:
            return node_id
        try:
            row = await self._graph.pool.fetchrow(
                "SELECT archived, metadata->>'merged_into' AS merged_into "
                "FROM symbol_nodes WHERE id = $1", node_id)
            if row is None or not row["archived"]:
                return node_id
            nxt = row["merged_into"]
            if not nxt or int(nxt) == node_id:
                return node_id
            return await self._follow_merged_node(int(nxt), _hops + 1)
        except Exception as e:  # noqa: BLE001
            log.debug("_follow_merged_node failed (fail-open): %s", e)
            return node_id

    async def _record_scoped_capability_from_outcome(self, kwargs: dict, scope_node_id: int) -> bool:
        """Fold a real outcome into the (agent, scope_node_id, capability='') scoped stats — the
        node-level aggregate ``gather_signals``/``assess_scoped_capability`` look up. Writes
        ``capability=''`` + the canonical ``effective_owner`` (matching the reader), NOT the coarse
        writer's ``capability=action_type`` (§12.3 #2 — those rows are invisible to the reader).
        Returns the writer's success so the caller can count scoped-ok vs failed (§12.9 P2-8).
        Best-effort; never raises."""
        util = kwargs.get("utility") or {}
        ts = util.get("task_success") if isinstance(util, dict) else None
        try:
            from .capability import record_scoped_capability_outcome
            return bool(await record_scoped_capability_outcome(
                self._graph.pool, scope_node_id=scope_node_id, capability="",
                success=(kwargs.get("status") == "success"), task_success=ts,
                agent_id=self.effective_owner()))
        except Exception as e:  # noqa: BLE001
            log.debug("_record_scoped_capability_from_outcome failed (fail-open): %s", e)
            return False

    async def _record_failure_from_outcome(self, kwargs: dict) -> None:
        """Build a failure signature from a failing outcome and distil it into
        symbol_failures. Best-effort — the underlying record_failure is flag-gated and
        never raises; recovery_action/preventative_rule are left for later distillation."""
        embedder = getattr(self._graph, "embedder", None) or getattr(self._graph, "_embedder", None)
        if embedder is None:
            return
        action_type = kwargs.get("action_type") or ""
        goal_id = kwargs.get("goal_id")
        outcome = (kwargs.get("actual_outcome") or "").strip()
        signature = (f"{action_type or 'action'}"
                     + (f" for goal {goal_id}" if goal_id is not None else "")
                     + (f": {outcome}" if outcome else " failed"))
        from .failures import record_failure
        # Owner-scope the raw write to the SAME key the distillation (postmortem Stage A) and
        # recall use (T035): both go through effective_owner(), so a raw '' write here would
        # split failure memory — distilled lessons land under the owner and never reach the ''
        # recall, and raw '' rows never surface to the owner's analogical retrieval. On a shared
        # graph the '' rows also leak across agents. effective_owner() folds them into one key.
        await record_failure(
            self._graph.pool, embedder,
            action_type=action_type, goal_id=goal_id,
            failure_signature=signature, attempted_strategy=action_type,
            reason_failed=outcome, agent_id=self.effective_owner())

    def set_goal_enrichment_context(self, objectives: str = "", world_entities: str = "",
                                    findings_provider=None) -> None:
        """Register host grounding for DRIVES_GOAL_LLM_ENRICH (A5). ``objectives`` and
        ``world_entities`` are the agent's standing objectives + the entities in its world
        (host identity, not in the graph). ``findings_provider`` is an optional async
        callable ``() -> str`` returning a snapshot of recent findings, so nmem-sym need not
        know the host's memory query API. All optional — absent context degrades enrichment
        to concern-only grounding (still richer than the template)."""
        self._goal_enrich_ctx = {
            "objectives": objectives or "",
            "world_entities": world_entities or "",
            "findings_provider": findings_provider,
        }

    async def _enrich_goal_objective(self, intent) -> str | None:
        """Turn a drive intent into a concrete, INDEPENDENTLY-VERIFIABLE objective via the
        LLM (curiosity.py-parity), grounded in the concern + host-registered objectives/
        entities + recent findings. Reuses nmem-sym's vllm_backends httpx pattern (as
        _llm_judge_grounding). Returns the enriched objective, or None to fall back to the
        template (no backend / bad reply / any error)."""
        import json
        import httpx
        backends = self._graph.vllm_backends or config.settings.vllm_backends
        model = self._graph.vllm_model or config.settings.vllm_model
        if not backends:
            return None
        ctx = self._goal_enrich_ctx or {}
        context = intent.context or {}
        target = context.get("target") or {}
        concern = (target.get("description") or target.get("activation")
                   or context.get("reason") or intent.action or "").strip()
        findings = ""
        fp = ctx.get("findings_provider")
        if fp is not None:
            try:
                findings = (await fp()) or ""
            except Exception:  # noqa: BLE001
                findings = ""
        system = (
            "You turn a drive's concern into ONE specific, INDEPENDENTLY-VERIFIABLE objective "
            "that a research actuator can act on. Concrete over abstract; a single objective a "
            "session could actually resolve by reading live sources. No preamble.")
        user = (
            f"Drive: {intent.drive_name}\nConcern that fired it: {concern}\n\n"
            f"Your standing objectives:\n{ctx.get('objectives') or '(seek and verify knowledge about your world)'}\n\n"
            f"Entities in your world:\n{ctx.get('world_entities') or '(none registered)'}\n\n"
            f"What you've recently found out:\n{findings or '(nothing yet)'}\n\n"
            "Write ONE concrete, independently-verifiable objective to investigate next.")
        schema = {"type": "object", "properties": {"objective": {"type": "string"}},
                  "required": ["objective"]}
        try:
            timeout_s = getattr(self._config, "llm_reasoning_timeout_ms", 8000) / 1000
        except Exception:  # noqa: BLE001
            timeout_s = 8.0
        try:
            async with httpx.AsyncClient() as client:
                async with viz_llm("goal_enrich", REGION_PREFRONTAL, model=model):
                    resp = await client.post(
                        f"{backends[0]}/chat/completions",
                        json={
                            "model": model,
                            "messages": [{"role": "system", "content": system},
                                         {"role": "user", "content": user}],
                            "temperature": 0.4, "max_tokens": 160,
                            "chat_template_kwargs": {"enable_thinking": False},
                            "response_format": {"type": "json_schema", "json_schema": {
                                "name": "enriched_goal", "schema": schema}},
                        },
                        timeout=timeout_s,
                    )
                    resp.raise_for_status()
                    await viz_record_usage(resp.json().get("usage"), model=model)
            content = resp.json()["choices"][0]["message"].get("content", "").strip()
            if content.startswith("```"):
                content = content.strip("`")
                if content.startswith("json"):
                    content = content[4:]
            obj = (json.loads(content).get("objective") or "").strip()
            return obj or None
        except Exception as e:  # noqa: BLE001
            log.warning("goal-objective enrichment call failed: %s", e)
            return None

    async def _admit_goal(self, intent, desc: str) -> dict:
        """T128 admission gate: REASON about whether a new goal is warranted BEFORE minting — the
        reasoning counterpart to the cosine dedup, catching the paraphrase re-mints a threshold
        misses. Folds enrichment IN (one LLM call): given the topic's ALREADY-open quests (with
        attempt/failed counts) + the given-up graveyard, returns a DECISION and, on mint, the
        concrete objective.

        Decisions: 'mint' (genuinely new — INCLUDING a PIVOT to the obstacle) | 'reinforce' (the
        SAME quest re-detected → bump reinforce_goal_id, don't spawn) | 'suppress' (given up /
        unreachable) | 'defer'. Distinguish REPETITION of action from EVOLUTION
        of strategy; bias toward MINT, never over-smooth a pivot into a re-mint. A hallucinated
        reinforce_goal_id (not among the quests shown) falls back to mint. FAIL-OPEN →
        {'decision':'mint','objective':None} (mint with the template, today's behaviour)."""
        import json
        import math
        import httpx
        backends = self._graph.vllm_backends or config.settings.vllm_backends
        model = self._graph.vllm_model or config.settings.vllm_model
        if not backends:
            return {"decision": "mint", "objective": None}
        owner = self.effective_owner() or ""
        pool = self._graph.pool
        # ── the context a cosine threshold can't see: open quests on THIS topic + the graveyard ──
        quests_ctx: list = []
        try:
            q = self._graph._embedder.embed(desc)
            qn = math.sqrt(sum(x * x for x in q)) or 1.0
            # LOWER than the lineage/reinforce cutoff (0.85): SHOW the paraphrase spread (same quest
            # embeds 0.58-0.64) so the LLM can reason reinforce-vs-mint — a high cutoff would hide the
            # very duplicates the gate exists to catch (Codex). The LLM does the precise call.
            thr = config.settings.goal_admission_context_similarity
            rows = await pool.fetch(
                """
                SELECT g.id, g.objective, g.source_ref->'target_emb' AS te,
                       (SELECT count(*) FROM symbol_goals c WHERE c.parent_id = g.id) AS attempts,
                       (SELECT count(*) FROM symbol_goals c
                          WHERE c.parent_id = g.id AND c.status = 'failed') AS failed
                FROM symbol_goals g
                WHERE g.status NOT IN ('achieved', 'failed', 'abandoned')
                  AND g.parent_id IS NULL AND g.source_ref ? 'target_emb'
                  AND ($1 = '' OR g.owner_agent = $1)
                """,
                owner,
            )
            for r in rows:
                te = r["te"]
                v = te if isinstance(te, list) else (json.loads(te) if te else None)
                if not v:
                    continue
                vn = math.sqrt(sum(b * b for b in v)) or 1.0
                sim = sum(a * b for a, b in zip(q, v)) / (qn * vn)
                if sim >= thr:
                    quests_ctx.append((sim, int(r["id"]), (r["objective"] or "")[:80],
                                       int(r["attempts"]), int(r["failed"])))
            quests_ctx.sort(reverse=True)
            quests_ctx = quests_ctx[:6]
        except Exception as e:  # noqa: BLE001 — context is best-effort; the gate still reasons
            log.debug("admission gate: topic-quest context failed: %s", e)
        graveyard_ctx: list = []
        try:
            from nmem_sym import giveup as _giveup
            gy = await _giveup.active_giveups(pool, owner=owner)
            graveyard_ctx = [(g.get("representative_objective") or "")[:80] for g in (gy or [])][:8]
        except Exception as e:  # noqa: BLE001
            log.debug("admission gate: graveyard context failed: %s", e)
        valid_ids = {qid for _s, qid, _o, _a, _f in quests_ctx}
        quests_txt = "\n".join(
            f"  - quest #{qid}: \"{obj}\" — {att} attempts, {fail} failed"
            for _s, qid, obj, att, fail in quests_ctx) or "  (none — this topic is new to you)"
        grave_txt = "\n".join(f"  - {t}" for t in graveyard_ctx) or "  (none)"
        ctx = self._goal_enrich_ctx or {}
        system = (
            "You are the admission gate on an agent's OWN goal creation. A drive wants to create a "
            "goal; decide whether a NEW one is actually warranted given what the agent is ALREADY "
            "pursuing and what it has GIVEN UP on. Return ONE decision:\n"
            "- mint: genuinely new work — INCLUDING a PIVOT where the target shifts from the object to "
            "the OBSTACLE blocking it (e.g. 'find the config' -> 'identify the permission model "
            "blocking the config'). A pivot is NEW, not a repeat.\n"
            "- reinforce: the SAME quest already open — mere repetition of the same action/target. "
            "Give reinforce_goal_id of the quest to bump instead of spawning a duplicate.\n"
            "- suppress: the topic is already GIVEN UP, or plainly unreachable given repeated failures.\n"
            "Bias toward MINT when unsure: only reinforce/suppress a CLEAR repetition or a given-up / "
            "unreachable topic. NEVER fold a genuine change of strategy into a re-mint. On mint, also "
            "write ONE concrete, independently-verifiable objective. No preamble.")
        user = (
            f"Drive: {intent.drive_name}\nThe concern that fired it: {desc}\n\n"
            f"Open quests you ALREADY have on this topic:\n{quests_txt}\n\n"
            f"Topics you've GIVEN UP on (do not re-pursue):\n{grave_txt}\n\n"
            f"Your standing objectives:\n{ctx.get('objectives') or '(seek and verify knowledge)'}\n\n"
            "Decide: mint / reinforce / suppress / defer.")
        schema = {"type": "object", "properties": {
            "decision": {"type": "string", "enum": ["mint", "reinforce", "suppress"]},
            "reinforce_goal_id": {"type": ["integer", "null"]},
            "objective": {"type": ["string", "null"]},
            "reason": {"type": "string"}}, "required": ["decision"]}
        try:
            timeout_s = getattr(self._config, "llm_reasoning_timeout_ms", 8000) / 1000
        except Exception:  # noqa: BLE001
            timeout_s = 8.0
        try:
            async with httpx.AsyncClient() as client:
                async with viz_llm("goal_admission", REGION_PREFRONTAL, model=model):
                    resp = await client.post(
                        f"{backends[0]}/chat/completions",
                        json={
                            "model": model,
                            "messages": [{"role": "system", "content": system},
                                         {"role": "user", "content": user}],
                            "temperature": 0.2, "max_tokens": 220,
                            "chat_template_kwargs": {"enable_thinking": False},
                            "response_format": {"type": "json_schema", "json_schema": {
                                "name": "goal_admission", "schema": schema}},
                        },
                        timeout=timeout_s,
                    )
                    resp.raise_for_status()
                    await viz_record_usage(resp.json().get("usage"), model=model)
            content = resp.json()["choices"][0]["message"].get("content", "").strip()
            if content.startswith("```"):
                content = content.strip("`")
                if content.startswith("json"):
                    content = content[4:]
            d = json.loads(content)
            dec = (d.get("decision") or "mint").strip().lower()
            if dec not in ("mint", "reinforce", "suppress"):
                dec = "mint"   # anything unexpected (incl. a stray 'defer') → mint, never drop
            rid = d.get("reinforce_goal_id")
            # Never trust a hallucinated id: reinforce only a quest we actually SHOWED it; else fall
            # back to MINT (bias-to-mint — never silently drop a real need on a bad id).
            if dec == "reinforce" and rid not in valid_ids:
                dec, rid = "mint", None
            # Coerce the objective: a non-string (e.g. a number) or whitespace → None, so create falls
            # back to the template instead of crashing on a bad type (Codex).
            obj = d.get("objective")
            obj = obj.strip() if isinstance(obj, str) else None
            return {"decision": dec, "reinforce_goal_id": rid,
                    "objective": (obj or None), "reason": (d.get("reason") or "")[:200]}
        except Exception as e:  # noqa: BLE001 — FAIL OPEN to mint (today's behaviour)
            log.warning("goal admission gate call failed (→ mint): %s", e)
            return {"decision": "mint", "objective": None}

    async def _resolve_quest_root(self, pool, *, owner, desc, drive, action) -> int | None:
        """T128 slice 1: find the durable QUEST ROOT for a drive-intent topic so a new
        mint attaches to the standing intent it serves instead of spawning rootless.

        A root is an OPEN, owner-scoped, TOP-LEVEL goal (parent_id IS NULL) carrying a
        target_emb topic anchor. Matches CROSS-drive (unlike goal_reinforce_similarity's
        same-(drive,action) dedup) on cosine >= goal_lineage_similarity, preferring an
        already-marked is_quest_root then the OLDEST row (lowest id = the original
        intent). Returns the root id, or None (this topic has no open root → the caller
        mints one and stamps it as the root). FAIL-OPEN: the caller catches exceptions.
        (drive/action are unused here — the match is deliberately cross-drive — but kept
        in the signature to document the topic's originating drive for future slices.)
        """
        thr = config.settings.goal_lineage_similarity
        if thr >= 1.0:
            return None
        import json as _json
        import math
        q = self._graph._embedder.embed(desc)
        qn = math.sqrt(sum(x * x for x in q)) or 1.0
        rows = await pool.fetch(
            """
            SELECT id, source_ref->'target_emb' AS te,
                   COALESCE((source_ref->>'is_quest_root')::bool, false) AS is_root
            FROM symbol_goals
            WHERE status NOT IN ('achieved', 'failed', 'abandoned')
              AND parent_id IS NULL
              AND source_ref ? 'target_emb'
              AND ($1::text IS NULL OR owner_agent = $1)
            """,
            owner,
        )
        best_id, best_is_root = None, False
        for r in rows:
            te = r["te"]
            if te is None:
                continue
            v = te if isinstance(te, list) else _json.loads(te)
            if not v:
                continue
            vn = math.sqrt(sum(b * b for b in v)) or 1.0
            sim = sum(a * b for a, b in zip(q, v)) / (qn * vn)
            if sim < thr:
                continue
            is_root = bool(r["is_root"])
            # Prefer an already-marked quest root; then the oldest (lowest id = original).
            better = (
                best_id is None
                or (is_root and not best_is_root)
                or (is_root == best_is_root and r["id"] < best_id)
            )
            if better:
                best_id, best_is_root = r["id"], is_root
        return best_id

    async def _maybe_create_goal_from_intent(self, intent) -> None:
        """A5: turn a persistent, TARGETED drive intent into a durable goal so the
        pressure gets a decomposable objective (and A2's goal-achievement reward can
        later close on it). Gated by DRIVES_CREATE_GOALS; only targeted intents (a
        specific festering concern) qualify — diffuse pressure keeps discharging into
        internal ops — and goals are deduped per concern so a recurring concern
        doesn't spawn duplicates. Requires an initialized goals subsystem
        (GOALS_ENABLED): without it nothing decomposes/pursues the goal and the
        symbol_goals table may be absent, so it would be an orphan row."""
        if not config.settings.drives_create_goals or not config.settings.goals_enabled:
            return
        # §6.4 competence contract: an 'improve_capability' intent's work IS the remedy arm, which
        # emits its own workaround/acquisition sub-goals — do NOT also spawn a redundant sandbox
        # drive_intent goal for it. (Only competence-contract concerns ever fire this action.)
        if getattr(intent, "action", None) == 'improve_capability':
            return
        # T131 ②: an OUTWARD comms intent (socialize/communicate) belongs to the COMMS lane
        # (CommsLoop delivers a relate; reciprocation discharges the drive) — NOT the goal system.
        # The generic goal-degrade turns an undeliverable/unhandled socialize into a solo goal
        # (enriched into e.g. a web-fetch) that never routes through record_comms_response, so its
        # relational_thread concern never discharges → the drive re-fires forever (peer/research
        # goal-spam). Gate it: don't spawn a goal for these; the comms lane owns them. Default OFF →
        # byte-identical (socialize still degrades). Genuine peer outreach delivers via the relate path.
        if (config.settings.drives_comms_intent_no_goal
                and getattr(intent, "action", None) in ('socialize', 'communicate')):
            return
        # NOTE: the original §10/R1 recall goal-creation gate is OVERTURNED. Verify-first showed
        # recall goals are PRODUCTIVE (~80% verified yield — the sandbox can do the research
        # objectives), so gating them discards findings; the real pathology is OVERPRODUCTION via
        # the seed_recall pump, fixed by the R4 backoff PUMP-GATE (seed_recall), not by suppressing
        # goals. So drives_contract_recall no longer gates goal creation — recall goals are created
        # normally; the flag now governs the R4 backoff contract (see seed_recall / _do_recall).
        target = (intent.context or {}).get("target")
        key = target.get("key") if target else None
        if not key:
            return
        pool = self._graph.pool
        # Quest commitment kernel K0a (SHADOW observatory, quest_observatory.py): capture this
        # drive-intent PROPOSAL here — UPSTREAM of the legacy dedup/reinforce/suppress/admission
        # decisions — then record the actual legacy OUTCOME at each terminal below, correlated by
        # _pid. OFF (default) → new_proposal_id() returns None → every _qobs call no-ops → this path
        # is byte-identical. Fail-open: schedule_* never raises or blocks.
        from . import quest_observatory as _qobs
        from . import quest_would_decide as _qwd
        _pid = _qobs.new_proposal_id()   # None when the observatory is off (a single bool check)
        _wd_rec = 0                       # K0b recurrence for this identity (ring noted ONCE, below)
        if _pid is not None:
            # Build + schedule the candidate ONLY when armed, and contain any failure — observer-only
            # work must never alter or break the producer (payload is frozen inside schedule_candidate).
            try:
                _qobs.schedule_candidate(
                    pool, _pid, producer="drive_intent", owner_scope=self.effective_owner(),
                    raw_payload={"drive": intent.drive_name, "action": intent.action,
                                 "target_key": key, "target": (target or {}),
                                 "pressure": intent.pressure},
                    input_snapshot={"target_key": key})
                # K0b (quest_would_decide.py, SHADOW): note the identity ONCE per proposal into the
                # recurrence ring here (owner-scoped, so a shared-graph peer's re-fires don't inflate this
                # owner's count), thread the count to every terminal below. No-op/0 when K0b off.
                _wd_rec = _qwd.note_proposal(key, owner=self.effective_owner())
            except Exception:  # noqa: BLE001 — never let capture affect goal creation
                _pid = None
        existing = await pool.fetchval(
            """
            SELECT id FROM symbol_goals
            WHERE source_type = 'drive_intent'
              AND status NOT IN ('achieved', 'failed', 'abandoned')
              AND source_ref->>'target_key' = $1
              AND ($2::text IS NULL OR owner_agent = $2)
            LIMIT 1
            """,
            key, self.effective_owner(),   # dedup under the SAME owner goals are written (P2)
        )
        if existing is not None:
            _qobs.schedule_decision(pool, _pid, legacy_outcome="deduped",
                                    legacy_detail={"deduped_to": int(existing), "stage": "exact_key"})
            _qwd.schedule_would_decide(pool, _pid, producer="drive_intent", recurrence=_wd_rec,
                                       legacy_outcome="deduped", dedup_hit=True)
            return
        # Semantic reinforce (fix for per-signal-id goal churn): the target_key above embeds the
        # EPHEMERAL signal id (e.g. 'novelty:curiosity_signal:curiosity_signal_id=586'), so a
        # stream of near-duplicate curiosity/recall signals about ONE unresolved topic each get a
        # distinct key → the exact check never matches → we spawn (and LLM-enrich) a fresh goal
        # every firing (observed: 1000+ near-dup 'map the codebase' goals). Before enriching, if an
        # OPEN drive_intent goal is already ~this topic, REINFORCE it (bump priority) instead —
        # saving the enrichment compute and bounding the pool. FAIL-OPEN: below threshold (incl.
        # weak-embedding misses) this falls through to normal creation, so it is never worse than
        # today. Tuned by goal_reinforce_similarity (>=1.0 disables).
        thr = config.settings.goal_reinforce_similarity
        # Match the SAME representation stored at creation (create_goal_from_intent persists the
        # target-description embedding in source_ref.target_emb) so the comparison is
        # apples-to-apples — target-emb vs target-emb, which scores ~1.0 for identical concerns —
        # rather than target-desc vs enriched-objective (which scores low even for true dups).
        # Only semantic-dedup EPHEMERAL FREE-TEXT TOPIC concerns — ones whose near-duplicate
        # descriptions genuinely mean "the same topic re-detected" (the churn: a stream of
        # curiosity/recall/coverage signals about one unresolved topic). NOT identity-bound
        # kinds like 'prediction'/'entity', whose descriptions are degenerate id-only strings
        # ("prediction {'prediction_id': 1002}") that embed ~0.98 to any sibling id and would be
        # wrongly merged, orphaning independent work (codex P2). Exact target_key dedup still
        # applies to those above.
        from nmem_sym.goals import REINFORCE_TOPIC_KINDS
        kind = (target or {}).get("kind")
        # Prefer the FULL activation text, matching create_goal_from_intent's stored target_emb —
        # the display 'description' is truncated (summary[:80]) so distinct signals sharing a
        # prefix would embed identically and falsely dedup (codex P2).
        desc = ((target or {}).get("activation") or (target or {}).get("description")
                or (intent.context or {}).get("reason") or "").strip()
        # T123 lever B (a): SUPPRESS a drive_intent goal whose TOPIC has been GIVEN UP — one that
        # repeatedly hit an exhausted capability boundary (giveup.record_giveup_topic, from the
        # remedy path). This is the PRODUCER half of the give-up: per-drive backoff cannot quiet a
        # fixation because each firing carries a fresh EPHEMERAL signal id, so the topic (its stable
        # target_emb anchor) never accrues; matching on that anchor durably quiets EVERY drive
        # (recall/novelty/uncertainty/social) re-pressurizing the same unreachable topic. Only
        # topic-kind goals carry the anchor, so gate on the same condition target_emb is stored
        # under. FAIL-OPEN: any hiccup falls through to normal creation. Default OFF.
        if (config.settings.capability_giveup_enabled and desc
                and kind in REINFORCE_TOPIC_KINDS
                and config.settings.capability_giveup_topic_similarity < 1.0):
            try:
                from nmem_sym import giveup as _giveup
                _temb = self._graph._embedder.embed(desc)
                _given_up, _bkey = await _giveup.is_topic_given_up(
                    pool, owner=self.effective_owner(), topic_emb=_temb,
                    threshold=float(config.settings.capability_giveup_topic_similarity))
                if _given_up:
                    log.info("give-up: suppressing drive_intent goal for given-up topic "
                             "(boundary=%s): '%s'", _bkey, desc[:60])
                    await viz_emit("goal.suppressed_giveup",
                                   {"boundary": _bkey, "drive": intent.drive_name})
                    _qobs.schedule_decision(pool, _pid, legacy_outcome="suppressed",
                                            legacy_detail={"stage": "giveup", "boundary": _bkey})
                    _qwd.schedule_would_decide(pool, _pid, producer="drive_intent", recurrence=_wd_rec,
                                               legacy_outcome="suppressed", boundary=_bkey)
                    return
            except Exception as e:  # noqa: BLE001 — suppression is best-effort; never block creation
                log.debug("give-up topic check failed (→ create): %s", e)
        if thr < 1.0 and desc and kind in REINFORCE_TOPIC_KINDS:
            try:
                import json as _json
                import math
                q = self._graph._embedder.embed(desc)
                qn = math.sqrt(sum(x * x for x in q)) or 1.0
                # EXACT cosine over the eligible subset only (open, owner-scoped drive_intent goals
                # carrying a target_emb). No approximate HNSW ordering — its top-k could be entirely
                # filtered out by status/owner and miss a real open duplicate (codex P2). The subset
                # is bounded (pre-existing goals lack target_emb and are excluded → drained anyway).
                # Scope candidates to the SAME drive + action: a novelty 'explore' goal and a
                # recall 'recall' goal on the same topic require DIFFERENT work, so merging them by
                # topic alone would lose one drive's work (codex P2). Same-(drive,action) still
                # catches the churn (all novelty:explore signals on one topic).
                rows = await pool.fetch(
                    """
                    SELECT id, source_ref->'target_emb' AS te
                    FROM symbol_goals
                    WHERE source_type = 'drive_intent'
                      AND status NOT IN ('achieved', 'failed', 'abandoned')
                      AND source_ref ? 'target_emb'
                      AND source_ref->>'drive' = $2
                      AND source_ref->>'action' = $3
                      AND ($1::text IS NULL OR owner_agent = $1)
                    """,
                    self.effective_owner(), intent.drive_name, intent.action,  # dedup owner (P2)
                )
                best_id, best_sim = None, 0.0
                for r in rows:
                    te = r["te"]
                    if te is None:
                        continue
                    v = te if isinstance(te, list) else _json.loads(te)
                    if not v:
                        continue
                    vn = math.sqrt(sum(b * b for b in v)) or 1.0
                    sim = sum(a * b for a, b in zip(q, v)) / (qn * vn)
                    if sim > best_sim:
                        best_sim, best_id = sim, r["id"]
                if best_id is not None and best_sim >= thr:
                    await pool.execute(
                        "UPDATE symbol_goals SET priority = GREATEST(priority, $2), "
                        "updated_at = now() WHERE id = $1",
                        best_id, float(intent.pressure))
                    log.info("drive-goal dedup: reinforced #%d (sim=%.2f) for '%s' — "
                             "skipped create+enrich", best_id, best_sim, desc[:60])
                    await viz_emit("goal.reinforced",
                                   {"goal_id": best_id, "similarity": round(best_sim, 3)})
                    _qobs.schedule_decision(
                        pool, _pid, legacy_outcome="reinforced",
                        legacy_detail={"reinforce_goal_id": int(best_id), "stage": "pre_enrich",
                                       "similarity": round(best_sim, 3)})
                    _qwd.schedule_would_decide(pool, _pid, producer="drive_intent", recurrence=_wd_rec,
                                               legacy_outcome="reinforced", dedup_hit=True)
                    return
            except Exception as e:  # noqa: BLE001 — dedup is best-effort; never block creation
                log.warning("goal reinforce check failed (→ create): %s", e)
        # A5 DRIVES_GOAL_LLM_ENRICH: enrich the templated objective into a concrete,
        # actuator-appropriate one (best-effort; None → create_goal_from_intent uses
        # its template). Isolated so an enrichment failure never blocks goal creation.
        objective = None
        gate_minted = False   # set when the admission gate explicitly decided MINT (a reasoned pivot)
        # T128 admission gate: when on, REASON about whether to mint at all (folding the enrich call)
        # over the topic's open quests + graveyard, instead of relying on the cosine dedup that misses
        # the paraphrase spread. Only topic-kind intents (which carry a target_emb the gate reasons
        # over); everything else keeps the plain enrich path. FAIL-OPEN to mint. Default OFF → the
        # elif runs exactly as before (byte-identical).
        if (config.settings.goal_admission_gate and desc and kind in REINFORCE_TOPIC_KINDS):
            try:
                verdict = await self._admit_goal(intent, desc)
            except Exception as e:  # noqa: BLE001 — never block creation on a gate error
                verdict = {"decision": "mint", "objective": None}
                log.warning("goal admission gate failed (→ mint): %s", e)
            _dec = verdict.get("decision", "mint")
            if _dec == "reinforce" and verdict.get("reinforce_goal_id"):
                # The same quest re-detected → bump it instead of spawning a duplicate.
                try:
                    await pool.execute(
                        "UPDATE symbol_goals SET priority = GREATEST(priority, $2), updated_at = now() "
                        "WHERE id = $1 AND ($3 = '' OR owner_agent = $3)",
                        int(verdict["reinforce_goal_id"]), float(intent.pressure), self.effective_owner())
                    log.info("goal admission: reinforced quest #%s instead of minting — %s",
                             verdict["reinforce_goal_id"], (verdict.get("reason") or "")[:80])
                    await viz_emit("goal.admission",
                                   {"decision": "reinforce", "goal_id": verdict["reinforce_goal_id"]})
                except Exception as e:  # noqa: BLE001 — if the bump fails, fall through to mint
                    log.debug("goal admission: reinforce bump failed (→ mint): %s", e)
                else:
                    _qobs.schedule_decision(
                        pool, _pid, legacy_outcome="reinforced",
                        legacy_detail={"reinforce_goal_id": verdict.get("reinforce_goal_id"),
                                       "stage": "admission"})
                    _qwd.schedule_would_decide(pool, _pid, producer="drive_intent", recurrence=_wd_rec,
                                               legacy_outcome="reinforced", dedup_hit=True)
                    return
            elif _dec == "suppress":
                # Don't mint — but give the drive pressure a HOME so it doesn't just re-fire next tick:
                # reinforce the topic's quest root (a no-op if none exists → the concern persists, which
                # is honest; T123/giveup handles durable walling). Only for given-up/unreachable topics.
                log.info("goal admission: suppress (not minting) — %s", (verdict.get("reason") or "")[:80])
                await viz_emit("goal.admission", {"decision": "suppress", "drive": intent.drive_name})
                try:
                    _root = await self._resolve_quest_root(
                        pool, owner=self.effective_owner(), desc=desc,
                        drive=intent.drive_name, action=intent.action)
                    if _root is not None:
                        await pool.execute(
                            "UPDATE symbol_goals SET priority = GREATEST(priority, $2), updated_at = now() "
                            "WHERE id = $1 AND ($3 = '' OR owner_agent = $3)",
                            _root, float(intent.pressure), self.effective_owner())
                except Exception as e:  # noqa: BLE001 — pressure-home is best-effort
                    log.debug("goal admission: pressure-home reinforce failed: %s", e)
                _qobs.schedule_decision(pool, _pid, legacy_outcome="suppressed",
                                        legacy_detail={"stage": "admission"})
                # No structural boundary key here (the admission gate's reason is model-derived, not a
                # give-up boundary K0b can read) → K0b sees only recurrence/default. An honest divergence
                # cell (would=PURSUE/DEFER × legacy=suppressed) the contingency table is meant to surface.
                _qwd.schedule_would_decide(pool, _pid, producer="drive_intent", recurrence=_wd_rec,
                                           legacy_outcome="suppressed")
                return
            # mint → use the objective the gate produced (folded enrichment); fall through to create.
            # The gate already reasoned reinforce-vs-mint (incl. pivots), so its MINT SUPERSEDES the
            # post-enrich cosine dedup below — else that 0.90 gate could fold a genuine pivot (Codex).
            objective = verdict.get("objective")
            gate_minted = True
        elif config.settings.drives_goal_llm_enrich:
            try:
                objective = await self._enrich_goal_objective(intent)
            except Exception as e:  # noqa: BLE001
                log.warning("goal enrichment failed (→ templated objective): %s", e)
        # SECOND dedup gate — on the ENRICHED objective. The pre-check above compares the raw
        # per-signal target_emb, but DRIVES_GOAL_LLM_ENRICH collapses diverse raw signals about ONE
        # topic into near-identical objectives (target_emb sim 0.37-0.71 → no reinforce, yet
        # enriched objectives 0.87-0.97 → near-dup goals accumulate). So re-check the enriched objective
        # against existing OPEN same-(drive,action) goals' objective_embedding; reinforce+skip if
        # >= goal_reinforce_objective_similarity. Same owner + REINFORCE_TOPIC_KINDS scope as the
        # pre-check. OFF (default) → byte-identical. Enrichment cost is already paid (the alternative
        # was wasting it on a duplicate). Best-effort: any error falls through to create.
        if (config.settings.goal_reinforce_post_enrich and objective and not gate_minted
                and kind in REINFORCE_TOPIC_KINDS
                and config.settings.goal_reinforce_objective_similarity < 1.0):
            try:
                import json as _json
                obj_emb = self._graph._embedder.embed(objective)
                # Exact scan over the small scoped subset (no ORDER BY/LIMIT → no HNSW approximation a
                # status/owner filter could hollow out; same exactness rationale as the target_emb path).
                # `source_ref ? 'target_emb'` restricts candidates to eligible TOPIC goals: create_goal_
                # from_intent only stores target_emb for REINFORCE_TOPIC_KINDS, so this excludes
                # identity-bound goals (prediction/entity) — else a topic concern could be merged into an
                # independent identity-bound goal that happens to share (drive,action) (codex P2, mirrors
                # the pre-check's candidate restriction).
                rows = await pool.fetch(
                    """
                    SELECT id, 1 - (objective_embedding <=> $1::vector) AS sim
                    FROM symbol_goals
                    WHERE source_type = 'drive_intent'
                      AND status NOT IN ('achieved', 'failed', 'abandoned')
                      AND objective_embedding IS NOT NULL
                      AND source_ref ? 'target_emb'
                      AND source_ref->>'drive' = $2
                      AND source_ref->>'action' = $3
                      AND ($4::text IS NULL OR owner_agent = $4)
                    """,
                    _json.dumps(obj_emb), intent.drive_name, intent.action,
                    self.effective_owner(),  # dedup under the SAME owner goals are written (P2)
                )
                best_id, best_sim = None, 0.0
                for r in rows:
                    s = float(r["sim"]) if r["sim"] is not None else 0.0
                    if s > best_sim:
                        best_sim, best_id = s, r["id"]
                if best_id is not None and best_sim >= config.settings.goal_reinforce_objective_similarity:
                    await pool.execute(
                        "UPDATE symbol_goals SET priority = GREATEST(priority, $2), "
                        "updated_at = now() WHERE id = $1",
                        best_id, float(intent.pressure))
                    log.info("drive-goal dedup (post-enrich): reinforced #%d (obj_sim=%.2f) for '%s' "
                             "— skipped create", best_id, best_sim, objective[:60])
                    await viz_emit("goal.reinforced",
                                   {"goal_id": best_id, "similarity": round(best_sim, 3),
                                    "stage": "post_enrich"})
                    _qobs.schedule_decision(
                        pool, _pid, legacy_outcome="reinforced",
                        legacy_detail={"reinforce_goal_id": int(best_id), "stage": "post_enrich",
                                       "similarity": round(best_sim, 3)})
                    _qwd.schedule_would_decide(pool, _pid, producer="drive_intent", recurrence=_wd_rec,
                                               legacy_outcome="reinforced", dedup_hit=True)
                    return
            except Exception as e:  # noqa: BLE001 — dedup is best-effort; never block creation
                log.warning("post-enrich goal dedup failed (→ create): %s", e)
        from .goals import create_goal_from_intent
        # T128 slice 1 (lineage): give this mint a PARENT so it traces back to the standing
        # intent it serves, instead of a fresh rootless top-level goal. Resolve the durable
        # quest root for this topic (CROSS-drive) and attach as its child; if none exists,
        # this mint becomes the root and is marked source_ref.is_quest_root. Purely additive —
        # all dedup/suppression gates above are unchanged. Only topic-kind goals carry the
        # target_emb anchor, so gate on the same condition. FAIL-OPEN: any error → rootless
        # mint (today's behaviour). Default OFF → this block is skipped entirely.
        parent_id, quest_root = None, False
        if (config.settings.goal_lineage_enabled and desc
                and kind in REINFORCE_TOPIC_KINDS):
            root_id, resolved = None, False
            try:
                root_id = await self._resolve_quest_root(
                    pool, owner=self.effective_owner(), desc=desc,
                    drive=intent.drive_name, action=intent.action)
                resolved = True
            except Exception as e:  # noqa: BLE001 — a resolve error fails open to a ROOTLESS,
                # UNMARKED mint (today's behaviour) — never a new root that could duplicate an
                # existing-but-unfound one, and never blocking creation.
                log.warning("goal lineage root-resolve failed (→ rootless mint): %s", e)
            if root_id is not None:
                # A matched root is a valid, open, owner-scoped goal. MARK it as a quest root
                # FIRST: the marker is load-bearing (it gates update_goal_progress's child-rollup
                # protection, Codex T128 P1) — an UNMARKED parent would still be auto-resolvable by
                # a child, re-opening the P1 harm. So only attach (set parent_id) once the mark is
                # persisted. Idempotent — the UPDATE writes only if not already marked, and an
                # already-marked root matches 0 rows but succeeds (still protected → attach). On a
                # mark failure we fall back to a ROOTLESS mint (today's behaviour) rather than
                # attach to an unprotected parent.
                try:
                    await pool.execute(
                        "UPDATE symbol_goals SET source_ref = jsonb_set("
                        "COALESCE(source_ref, '{}'::jsonb), '{is_quest_root}', 'true'::jsonb), "
                        "updated_at = now() WHERE id = $1 "
                        "AND COALESCE((source_ref->>'is_quest_root')::bool, false) = false",
                        root_id)
                    parent_id = root_id
                except Exception as e:  # noqa: BLE001 — no protected parent → rootless mint
                    log.debug("goal lineage: quest-root mark failed (→ rootless mint): %s", e)
                if parent_id is not None:
                    log.info("goal lineage: attaching drive_intent mint to quest root #%d "
                             "for '%s'", root_id, desc[:60])
                    try:
                        await viz_emit("goal.lineage_attached",
                                       {"root_id": root_id, "drive": intent.drive_name})
                    except Exception:  # noqa: BLE001 — viz is cosmetic; parent already set
                        pass
            elif resolved:
                # genuine no-match: this mint becomes the new durable quest root for the topic.
                quest_root = True
            # else (resolve error): parent_id/quest_root stay defaults → rootless, unmarked mint.
        # K0a: thread _pid so create_goal records the ACCURATE terminal outcome (minted vs its own
        # internal dedup) against this proposal — more correct than labelling every create 'minted'
        # here. The bridge already captured the candidate + the pre-create decisions above.
        # K0b: we do NOT emit the would-decide here — create_goal emits it at its REAL terminal (mint vs
        # its own internal cosine-dedup), so the recorded decision reflects what legacy actually did
        # instead of pre-judging PURSUE (codex P2). We thread the already-noted (owner-scoped) recurrence
        # so create_goal classifies on THIS proposal's identity count without re-noting the ring.
        await create_goal_from_intent(pool, self._graph._embedder, intent, objective=objective,
                                      owner_agent=self.effective_owner(),
                                      parent_id=parent_id, quest_root=quest_root, proposal_id=_pid,
                                      wd_recurrence=_wd_rec)

    async def _handle_drive_intent(self, intent) -> float | None:
        """Execute an intent emitted by the drive system.

        This is where drive pressure becomes action. Each intent type
        maps to an existing system capability.

        Returns an outcome_strength in [0, 1] for the accumulator's honest,
        outcome-gated discharge (A1): None means "fully handled" (the internal
        cognitive ops own their outcome), while outward intents whose real work
        belongs to a host handler report 0.0 so the drive is discharged only to
        the extent a host-registered handler actually satisfied it. Raising still
        defers relief entirely.
        """
        action = intent.action
        # 0.8.0: a targeted intent names the specific problem to act on.
        target = (intent.context or {}).get('target')
        log.info("Executing drive intent: %s (from drive '%s', pressure=%.3f%s)",
                action, intent.drive_name, intent.pressure,
                f", target='{target.get('description')}'" if target else "")

        # A5: a persistent, targeted intent can spawn a durable goal (gated + deduped).
        # Isolated via _safe so a goal-creation failure never affects the action or
        # its deferred relief.
        await self._safe("drive_create_goal",
                         self._maybe_create_goal_from_intent(intent))

        ok = True
        # A1: outward intents whose real work belongs to a host handler report a
        # 0.0 outcome strength (when honest discharge is on) so the drive is only
        # discharged to the extent a host-registered handler actually satisfied it
        # (the accumulator takes the max across handlers). None means "fully
        # handled" — the internal cognitive ops below own their own outcome.
        strength: float | None = None
        if action == 'dreamstate':
            ok = await self._safe("drive_dreamstate", self._do_dreamstate(target))

        elif action == 'explore':
            # Run activation with exploration params on underexplored regions.
            # _do_exploration returns an honest outcome_strength (0.0 when there was
            # nothing to explore — a diffuse fire on an empty/fully-activated graph
            # activated no node, so novelty isn't falsely discharged for a no-op, Law 1)
            # or None to mean "genuine activation → fully handled". A real failure raises
            # → deferred relief (the accumulator keeps the pressure). Mirror the verify
            # branch's inline crash-isolation so the honest 0.0 can reach `strength`
            # (self._safe discards the return value).
            try:
                er = await self._do_exploration(target)
                ok = True
                if config.settings.drives_honest_discharge and er is not None:
                    strength = max(0.0, min(1.0, float(er)))
            except Exception:
                ok = False
                self._stats.errors += 1
                self._stats.errors_by_subsystem["drive_explore"] = (
                    self._stats.errors_by_subsystem.get("drive_explore", 0) + 1)
                self._stats.last_error_at = datetime.now(timezone.utc)
                log.warning("SymbolBridge.drive_explore failed", exc_info=True)

        elif action == 'verify':
            # Ground speculative hypotheses / overdue predictions. _do_verification returns an
            # honest outcome_strength (0.0 when, under the relief engine, a diffuse verify finds
            # low-confidence hypotheses but does no real grounding — so uncertainty isn't fully
            # discharged for no work) or None to mean "fully handled" (legacy / real grounding).
            try:
                vr = await self._do_verification(target)
                ok = True
                if config.settings.drives_honest_discharge and vr is not None:
                    strength = max(0.0, min(1.0, float(vr)))
            except Exception:
                ok = False
                self._stats.errors += 1
                self._stats.errors_by_subsystem["drive_verify"] = (
                    self._stats.errors_by_subsystem.get("drive_verify", 0) + 1)
                self._stats.last_error_at = datetime.now(timezone.utc)
                log.warning("SymbolBridge.drive_verify failed", exc_info=True)

        elif action == 'extract':
            # §6.4 Law-6 split (Competence Phase-1): extract REACHES the vLLM generation seam
            # (extract_triples_llm), and an LLM completion is never an observable source-state
            # change — so it may only FEED. It runs the extractor (minting triples that re-enter as
            # novelty/coherence intake) but reports a 0.0 outcome: competence is NOT discharged by
            # generation. The competence loop discharges ONLY when the §6.4 projection verifies a
            # capability's mean_task_success recovered above threshold (an authorized resolve — a
            # VERIFIED source transition, I1), never on this feed. Off honest-discharge the value is
            # ignored (legacy full discharge), so keep None there for byte-identity.
            ok = await self._safe("drive_extract", self._do_extraction(target))
            if config.settings.drives_honest_discharge:
                strength = 0.0

        elif action == 'improve_capability':
            # §6.4 competence contract: delegate the convergent action to the remedy arm (workaround →
            # acquisition, the concurrent session's apply_capability_remedy). Deferred-outward: the
            # remedy emits its own sub-goals and the capability improves (or not) LATER, so this
            # ALWAYS reports strength 0.0 — the competence concern discharges only when the projection
            # verifies mean_task_success recovery (I1), never on this dispatch.
            ok = await self._safe("drive_improve_capability", self._do_improve_capability(intent))
            strength = 0.0

        elif action == 'restore_capability':
            # A8 maintain: delegate the convergent action to the remedy arm (workaround →
            # acquisition). Deferred-outward exactly like improve_capability: the actuator comes
            # back LATER (or not), so this ALWAYS reports 0.0 — the maintain concern discharges only
            # when the projection verifies availability returned, never on this dispatch.
            ok = await self._safe("drive_restore_capability", self._do_restore_capability(intent))
            strength = 0.0

        elif action == 'ground_sensory':
            # Trigger sensory cluster grounding
            ok = await self._safe("drive_ground", self._do_sensory_grounding(target))
            if config.settings.drives_honest_discharge:
                strength = 0.0  # bridge stub does no real grounding; a host
                                # sensory-grounding handler must do the work

        elif action == 'recall':
            # Retrieval belongs to nmem (the conscious layer). Reach back via
            # request_surface; nmem decides what to surface and emits the event.
            # _do_recall returns False on a BENIGN no-op (nothing to surface for, or
            # nmem offered nothing) and raises only on a genuine surface failure. A
            # no-match is the NORMAL outcome on a sparse store / a specific query —
            # report it as an honest zero-discharge (keep the pressure, don't discharge
            # for a no-op) WITHOUT counting it as a bridge error or tracebacking it
            # (that corrupts the error metrics + floods the log on every sparse recall).
            try:
                surfaced = await self._do_recall(target)
                ok = True
                if not surfaced:
                    strength = 0.0
            except Exception:
                ok = False   # genuine surface failure → a real error (deferred relief)
                self._stats.errors += 1
                self._stats.errors_by_subsystem["drive_recall"] = (
                    self._stats.errors_by_subsystem.get("drive_recall", 0) + 1)
                self._stats.last_error_at = datetime.now(timezone.utc)
                log.warning("SymbolBridge.drive_recall failed", exc_info=True)

        elif action == 'communicate':
            # Communication drive fires (NMEM_SYM_COMMUNICATION_DRIVE=1).
            # Actual speech production lives in the host application —
            # subscribe via drives.on_intent() to receive these intents and
            # call your TTS / chat pipeline. The bridge logs the event so
            # the pressure isn't consumed silently when no host handler exists.
            log.info("Drive communicate: no built-in handler — "
                     "host application should subscribe via drives.on_intent")
            ok = await self._safe("drive_communicate", self._do_communicate(intent))
            if config.settings.drives_honest_discharge:
                strength = 0.0  # bridge only emits viz; real speech is host's job

        elif action == 'socialize':
            # Social drive fires (companion_mode). C1 has no built-in outreach — relational
            # outreach (the `relate` producer + warmth composer → host ChannelSink) is C2. The
            # bridge emits a viz event so the pressure isn't consumed silently, and reports 0.0:
            # firing relieves NOTHING (the non-instrumentality invariant — relief binds to a
            # reciprocated response the host reports via discharge_drive, never to reaching out).
            log.info("Drive socialize: no built-in handler (C1) — "
                     "host application should subscribe via drives.on_intent")
            ok = await self._safe("drive_socialize", self._do_social(intent))
            if config.settings.drives_honest_discharge:
                strength = 0.0  # bridge only emits viz; relief is re-earned by reciprocation (C2)
            # T131 ④: throttle a relational_thread's re-fire. A relational_thread is
            # resolve_on_action=False (§4c — sending doesn't relieve, reciprocation does), so absent a
            # reply it re-fires EVERY tick (~15min → outreach/goal spam). SUSPEND the concern for a
            # cooldown so it re-arms at a sane cadence; reciprocation still clears it immediately
            # (_integrate_relate_reciprocation), and the concern is preserved (not resolved), just paused.
            # 0.0 = OFF (byte-identical).
            _cd = float(getattr(config.settings, "drives_social_thread_cooldown_hours", 0.0) or 0.0)
            if (_cd > 0 and self._drives is not None
                    and getattr(self._drives, "concerns", None) is not None):
                try:
                    _tk = (target or {}).get("key") if target else None
                    _c = self._drives.concerns.get(_tk) if _tk else None
                    if _c is not None and _c.target_kind == "relational_thread":
                        import time as _time
                        _c.suspended_until = _time.time() + _cd * 3600.0
                        log.info("T131: suspended relational_thread concern %.1fh (social cooldown): %s",
                                 _cd, str(_tk)[:70])
                except Exception as e:  # noqa: BLE001 — cooldown is best-effort; never break the fire
                    log.debug("T131 social cooldown failed: %s", e)

        elif action == 'reconcile':
            # A6 coherence relief (replaces coherence→dreamstate): resolve a NAMED contradiction
            # by evidence-gated belief revision, generating nothing. Reports an honest strength
            # (1.0 decisive revision / partial acceptance / 0.0 nothing-to-do). A genuine failure
            # raises → deferred relief (start payment restored in the drive loop).
            try:
                strength = await self._do_reconcile(target, pressure=intent.pressure)
                ok = True
            except Exception:
                ok = False
                self._stats.errors += 1
                self._stats.errors_by_subsystem["drive_reconcile"] = (
                    self._stats.errors_by_subsystem.get("drive_reconcile", 0) + 1)
                self._stats.last_error_at = datetime.now(timezone.utc)
                log.warning("SymbolBridge.drive_reconcile failed", exc_info=True)

        elif action == 'reckon':
            # A7 guilt relief: face the top papered-over contradiction (resolve honestly, or restore
            # the coherence residual + honestly accept), discharging the guilt concern. Generates
            # nothing. A genuine failure raises → deferred relief.
            try:
                strength = await self._do_reckon(target)
                ok = True
            except Exception:
                ok = False
                self._stats.errors += 1
                self._stats.errors_by_subsystem["drive_reckon"] = (
                    self._stats.errors_by_subsystem.get("drive_reckon", 0) + 1)
                self._stats.last_error_at = datetime.now(timezone.utc)
                log.warning("SymbolBridge.drive_reckon failed", exc_info=True)

        elif action == 'defer':
            # A6: the selector judged nothing worth doing now — the pressure honestly persists
            # (no relief, no generation, no sleep). Report a zero outcome.
            log.debug("Drive defer: no relief action for '%s' — pressure persists honestly",
                      intent.drive_name)
            ok = True
            strength = 0.0

        else:
            log.warning("Unknown drive action: %s", action)
            strength = 0.0   # nothing handled it → no relief (not a phantom full discharge)

        # Deferred relief (0.8.0 Bug 1): the accumulator only relieves pressure /
        # resolves the concern if this handler returns without raising. _safe()
        # isolates crashes but would otherwise mask a failed action as success,
        # so re-raise here to keep relief honest — a dreamstate/activate/extract
        # that actually threw must NOT discharge the pressure it never addressed.
        if not ok:
            raise RuntimeError(f"drive action '{action}' failed — deferring relief")

        # A1: an action a host actuates OUTWARD (config.drives_outward_actions, e.g.
        # 'explore' via nmem-act) has its REAL work done by the host, which reports it
        # via bridge.discharge(). The internal handler above still ran (its own side
        # effect — e.g. _do_exploration's graph activation), but under honest discharge
        # it must NOT claim the full relief the outward work is meant to earn: credit
        # only drives_internal_action_credit and let the host's outcome discharge the
        # rest. Generalizes the inline `strength = 0.0` on communicate/ground_sensory.
        # Off by default (empty set) → byte-identical for agents without an outward
        # actuator. Only overrides when the handler didn't already report a strength.
        if (config.settings.drives_honest_discharge
                and action in config.settings.drives_outward_actions
                and strength is None):
            strength = config.settings.drives_internal_action_credit

        # A1: report how much was actually achieved. This is the PRIMARY handler — it has a branch
        # per action, so it never abstains. Under honest discharge a None strength means "fully
        # handled, owns its outcome" → vote 1.0 explicitly (None is read as ABSTAIN there). With the
        # flag OFF the accumulator ignores the value anyway, so keep the legacy None return.
        if strength is None and config.settings.drives_honest_discharge:
            return 1.0
        return strength

    async def _do_recall(self, target: dict | None = None) -> bool:
        """Ask the connected nmem to proactively surface memory/skills for the
        concern that fired this drive. nmem owns retrieval; we only decide when to ask.

        Returns True iff nmem offered something. Returns False on a BENIGN no-op —
        nothing to ask for (no nmem / no query) or nmem surfaced nothing — so the
        caller reports strength 0.0 (don't discharge the pressure for a no-op) WITHOUT
        the no-op being counted as a bridge error or tracebacked. A no-match is the
        normal outcome on a sparse store or a specific query; treating it as an error
        corrupts the error metrics and floods the log. Only a genuine surface failure
        (nmem itself raising) propagates so the caller records it as a real error."""
        mem = self._memory
        if mem is None or not hasattr(mem, "request_surface"):
            return False   # no nmem to surface from — benign no-op
        # Derive a query from the targeted concern: its description or the text
        # the pressure came from.
        query = ""
        if target:
            ref = target.get('ref', {}) or {}
            query = (target.get('description')
                     or target.get('activation')
                     or ref.get('region') or ref.get('node_label') or ref.get('label')
                     or "")
        query = (query or "").strip()
        if not query:
            return False   # target-less recall pressure — nothing to surface for

        # Legacy path (flag off) — byte-identical bare-bool surface.
        if not config.settings.drives_contract_recall or not hasattr(mem, "request_surface_receipt"):
            return bool(await mem.request_surface(
                query, config.settings.recall_agent_id, reason="recall_drive"))

        # §10/R4 recall contract: consume the TYPED receipt and write the backoff ledger.
        #   surfaced  → clear backoff (a real retrieval transition) → True
        #   no_match  → accrue futility (searched, empty) → suspends the pump → False
        #   otherwise → unavailable/suppressed = NON-attempt → admission delay only, never
        #               futility (I5) → False
        # A genuine surface error still RAISES (unchanged) so the caller records a real error —
        # it never becomes a no_match. Ledger writes are fail-open (never break the recall).
        receipt = await mem.request_surface_receipt(
            query, config.settings.recall_agent_id, reason="recall_drive")
        outcome = getattr(receipt, "outcome", None)
        result_count = getattr(receipt, "result_count", 0) or 0
        # HOLLOW SURFACE (measured in a reference deployment 2026-09-12): request_surface reports 'surfaced' when it
        # offered ANYTHING — including incidental SKILL matches that hit almost any query — so a recall
        # returning 0 MEMORY results but a few skills reads as success, never backs off, and the pump
        # re-seeds it every pursuit (the observed churn). The recall drive's job is to surface relevant
        # MEMORY, so a 0-memory-result surface is futility FOR RECALL → treat it as no_match (skills are
        # a separate, incidental channel). >=1 memory result is a genuine hit that clears the backoff.
        effective = "no_match" if (outcome == "surfaced" and result_count == 0) else outcome
        fp = self._recall_fingerprint(query)
        owner = self._recall_backoff_owner()
        cr = getattr(receipt, "corpus_revision", None) or 0
        base = int(config.settings.recall_backoff_base_seconds)
        cap = int(config.settings.recall_backoff_cap_seconds)
        key = dict(owner=owner, drive='recall', action='recall', target_kind='query',
                   target_fingerprint=fp)
        if effective == "surfaced":
            await self._safe("recall_backoff_clear",
                             drive_backoff.clear(self._graph.pool, **key))
            self._recall_backoff_suspended.pop(fp, None)
            return True
        if effective == "no_match":
            try:                                     # capture next_retry_at to gate the pump NOW
                row = await drive_backoff.record_no_match(
                    self._graph.pool, **key, corpus_revision=cr, base_seconds=base, cap_seconds=cap)
                retry = row.get("next_retry_at") if isinstance(row, dict) else None
                if retry is not None:
                    self._recall_backoff_suspended[fp] = retry
            except Exception:                        # fail-open — a ledger write must not break recall
                log.debug("recall backoff record failed for %r", fp, exc_info=True)
            return False
        await self._safe("recall_backoff_nonattempt", drive_backoff.record_non_attempt(
            self._graph.pool, **key, outcome=(effective or "unavailable"), base_seconds=base))
        return False

    async def _do_improve_capability(self, intent) -> bool:
        """§6.4 competence contract ACTION: delegate improving a weak capability to the remedy arm
        (``remedy.apply_capability_remedy`` — workaround first, then acquisition). The drive owns the
        4-tuple's pressure/outcome/backoff; this owns only the convergent ACTION and returns what it
        did. Deferred-outward (remedy emits sub-goals; the capability improves LATER, verified by the
        competence projection's recovery discharge — I1), so the caller reports strength 0.0. The
        benefit_floor maps the concern's standing pressure → remedy's worth-it gate (the workaround
        arm fires regardless; the floor only buys acquisition for an untagged capability). remedy is
        best-effort (never raises), and this whole call is _safe-wrapped at the dispatch."""
        tgt = (intent.context or {}).get('target') or {}
        ref = tgt.get('ref') or {}
        cap = (ref.get('capability') or tgt.get('capability') or "").strip()
        if not cap:
            return False
        backends = getattr(self._graph, "vllm_backends", None) or config.settings.vllm_backends
        model = getattr(self._graph, "vllm_model", None) or config.settings.vllm_model
        benefit = float(intent.pressure) * float(config.settings.competence_benefit_scale)
        from nmem_sym import remedy
        outcome = await remedy.apply_capability_remedy(
            self._graph.pool, self._graph._embedder, backends=backends, model=model,
            agent_id=self.effective_owner(), capability=cap, reason="competence",
            benefit_floor=benefit)
        log.info("competence contract: improve '%s' (pressure=%.2f, benefit_floor=%.2f) → remedy: %s",
                 cap, intent.pressure, benefit, outcome)
        await viz_emit("competence.remedy", {"capability": cap, "outcome": outcome})
        # §7.3b maturity: tick() skips competence/capability recording (its discharge is deferred),
        # and the projection records the VERIFIED recovery as a success. But a TERMINAL unsuccessful
        # remedy — 'not_worth_it' / 'capability_gap' — launches no recovering work and no later
        # completion will arrive, so it must be recorded HERE as churn (0.0); otherwise repeated
        # un-remediable attempts would never lower competence's success EWMA / setpoint. Deferred
        # work ('workaround'/'acquisition') and non-attempts ('pending'/'error') are NOT recorded —
        # a workaround that recovers is credited at the projection; one that doesn't is spaced by
        # backoff.
        if (outcome or "").split(":", 1)[0] in self._COMPETENCE_TERMINAL_FAILURE \
                and self._drives is not None:
            self._drives._record_discharge('competence', 0.0)
        # §6.4 backoff: the firing IS the attempt — space out re-attempts for a capability that keeps
        # failing to recover (the projection clears the ledger on verified recovery).
        await self._safe("competence_backoff_record", self._record_competence_attempt(cap, outcome))
        return True

    # §7.3b: terminal unsuccessful remedy outcomes — the remedy evaluated the capability and will do
    # no recovering work (no owned workaround + acquisition off/unavailable), so no later recovery
    # will arrive. These are recorded as competence churn (0.0). Distinct from deferred work
    # (workaround/acquisition → recovery credited at the projection) and non-attempts (pending/error).
    # Matched on the tag PREFIX (before ':') since apply_capability_remedy suffixes some tags with the
    # capability, e.g. 'not_worth_it:<capability>'.
    _COMPETENCE_TERMINAL_FAILURE = frozenset({"not_worth_it", "capability_gap"})

    # Non-attempt outcomes (I5): a remedy already in flight ('pending') or an infra failure ('error')
    # did NOT launch a new attempt, so they never accrue futility — only an admission delay on an
    # existing row. Everything else (workaround/acquisition/not_worth_it/capability_gap/disabled) is a
    # genuine remedy RESPONSE whose re-attempt should back off exponentially.
    #   CAVEAT (codex astra, coordinated with the remedy owner): 'capability_gap' is treated here as a
    #   real evaluated response (no owned workaround + acquisition off/none → back off, else an
    #   un-remediable weak capability would re-run the workaround LLM every cooldown forever). This is
    #   correct ONLY while remedy surfaces a transient LLM outage as 'error' (→ non-attempt above), not
    #   collapsed into 'capability_gap'. This side is forward-compatible: the moment
    #   apply_capability_remedy returns 'error' on an infra failure, it lands in _COMPETENCE_NON_ATTEMPT
    #   automatically — no change here. See _design/competence-contract-infra-error-handoff.md.
    _COMPETENCE_NON_ATTEMPT = frozenset({"pending", "error", "no_capability", "no_goal"})

    async def _record_competence_attempt(self, cap: str, outcome: str | None) -> None:
        """§6.4 backoff ledger write for one improve_capability attempt (fail-open). Mirrors the recall
        settlement trichotomy: a real remedy response accrues exponential futility + suspends firing;
        a non-attempt gets an admission delay on an existing row only (I5 — never mint futility for a
        target we did not actually act on)."""
        owner = self.effective_owner()
        base = int(config.settings.competence_backoff_base_seconds)
        cap_s = int(config.settings.competence_backoff_cap_seconds)
        key = dict(owner=owner, drive='competence', action='improve_capability',
                   target_kind='capability', target_fingerprint=cap)
        if outcome is None or outcome in self._COMPETENCE_NON_ATTEMPT:
            await drive_backoff.record_non_attempt(
                self._graph.pool, **key, outcome=(outcome or "unavailable"), base_seconds=base)
            return
        row = await drive_backoff.record_no_match(
            self._graph.pool, **key, corpus_revision=0, base_seconds=base, cap_seconds=cap_s)
        retry = row.get("next_retry_at") if isinstance(row, dict) else None
        if retry is not None:
            self._competence_backoff_suspended[cap] = retry

    async def _do_restore_capability(self, intent) -> bool:
        """A8 maintain ACTION: an actuator the agent NEEDS has gone unavailable → ask the remedy arm
        for an owned WORKAROUND (then acquisition, worth-it + autonomy gated as always). The drive
        owns pressure/outcome; this owns only the convergent action and returns what it did.

        DELIBERATELY NOT `_do_improve_capability`, even though both delegate to the same remedy
        entry point: that handler hardcodes `_record_discharge('competence', ...)` and
        `_record_competence_attempt`, so sharing it would credit maintain's attempts to COMPETENCE's
        success EWMA and backoff ledger — silently corrupting the maturity signal of a drive that
        did nothing. Each drive records its own 4-tuple.

        Deferred-outward: remedy emits its own sub-goals and the actuator comes back (or does not)
        LATER, so this ALWAYS reports strength 0.0 — the concern discharges only when the maintain
        projection VERIFIES availability returned to 'available'."""
        tgt = (intent.context or {}).get('target') or {}
        ref = tgt.get('ref') or {}
        actuator = (ref.get('actuator') or "").strip()
        if not actuator:
            return False
        backends = getattr(self._graph, "vllm_backends", None) or config.settings.vllm_backends
        model = getattr(self._graph, "vllm_model", None) or config.settings.vllm_model
        benefit = float(intent.pressure) * float(config.settings.maintain_benefit_scale)
        from nmem_sym import remedy
        outcome = await remedy.apply_capability_remedy(
            self._graph.pool, self._graph._embedder, backends=backends, model=model,
            agent_id=self.effective_owner(), capability=actuator, reason="maintain",
            benefit_floor=benefit)
        log.info("maintain: restore '%s' (pressure=%.2f, benefit_floor=%.2f) → remedy: %s",
                 actuator, intent.pressure, benefit, outcome)
        await viz_emit("maintain.remedy", {"actuator": actuator, "outcome": outcome})
        # Mirrors the competence handler: a TERMINAL unsuccessful remedy launches no recovering work
        # and no later completion will arrive, so record it HERE as churn (0.0) under MAINTAIN —
        # otherwise repeated un-remediable attempts would never lower maintain's success EWMA.
        # Deferred work / non-attempts are not recorded; a real restoration is credited at the
        # projection's verified discharge.
        if (outcome or "").split(":", 1)[0] in self._COMPETENCE_TERMINAL_FAILURE \
                and self._drives is not None:
            self._drives._record_discharge('maintain', 0.0)
        return True

    async def _refresh_maintain_projection(self) -> None:
        """A8 maintain: source-derived STANDING pressure over the agent's OWN option set. Re-derived
        each tick from the live source (`capability_registry`) so it is idempotent and never stale —
        the same envelope-free projection shape as the §6.4 competence contract.

        For each LIVE registered actuator whose `availability` is not 'available', mirror a standing
        maintain concern (target_kind='actuator_availability', is_contract so R5 isolation protects
        it from legacy relief). A concern whose actuator is measured AND now 'available' again is
        discharged by an AUTHORIZED resolve — a VERIFIED source-state transition, never a handler
        boolean. An actuator that merely STOPS being registered is NOT discharged (no false
        'restored' credit); its concern persists for the action to handle. Fail-open."""
        drives = self._drives
        if drives is None or getattr(drives, "concerns", None) is None:
            return
        drive = drives.drives.get('maintain')
        if drive is None:                       # flag off → never constructed → dormant
            return
        owner = self.effective_owner()
        try:
            rows = await self._graph.pool.fetch(
                """
                SELECT name, availability FROM capability_registry
                WHERE COALESCE(agent_id,'') = COALESCE($1,'') AND superseded_at IS NULL
                ORDER BY name
                """,
                owner or None,
            )
        except Exception as e:  # noqa: BLE001
            # capability_registry is created LAZILY by register_actuators, so on a fresh DB (the
            # drive on but no host has registered an actuator yet) the table may not exist. Treat
            # its absence as "no registered actuators" → dormant, WITHOUT churning the error counter
            # every tick. Only undefined_table (42P01) is swallowed; real errors re-raise to _safe.
            if getattr(e, "sqlstate", None) == "42P01":
                return
            raise
        max_p = drive.params.max_pressure
        available, unavailable = set(), []
        for r in rows:
            (available.add(r["name"]) if (r["availability"] or "") == "available"
             else unavailable.append(r))
        # Bounded: a registry where MANY actuators go dark at once (a deploy, an expired credential)
        # should raise ONE clear pressure, not flood past concern_max_per_drive and evict other
        # drives' work. Deterministic — `rows` is ORDER BY name.
        for r in unavailable[:max(0, int(config.settings.maintain_max_concerns))]:
            cc = drives.concerns.mirror(
                'maintain', 'actuator_availability', {'actuator': r["name"]},
                min(max_p, 1.0), f"Actuator unavailable: {r['name']} ({r['availability']})",
                max_p, is_contract=True)
            # Like competence: discharge ONLY on the projection's verified restoration, never via
            # resolve_on_action — else a remedy call "succeeding" would clear the concern while the
            # actuator is still dark, and the next projection would re-mint it (churn).
            cc.resolve_on_action = False
        for c in list(drives.concerns.all()):
            if not (c.drive == 'maintain' and c.target_kind == 'actuator_availability'
                    and c.is_contract):
                continue
            name = (c.target_ref or {}).get('actuator')
            if name is not None and name in available:
                drives.concerns.resolve(c.key, authorized=True)     # VERIFIED restoration
                # The restoration IS maintain's genuine discharge; the feed-only predicate forces
                # the tick() outcome to 0 (Law 6), so without recording it here the §7.3b maturity
                # signal would never see maintain succeed and would classify it as pure churn.
                drives._record_discharge('maintain', 1.0)

    async def _do_exploration(self, target: dict | None = None) -> float | None:
        """Drive-triggered exploration.

        If the intent targets a specific region/node (0.8.0), activate *that*
        instead of a random under-explored sample — the pressure that fired
        came from that region, so that is what we explore.

        Returns an honest outcome_strength (Law 1 — "the selector proposes; reality
        discharges"): ``None`` means genuine activation happened (fully handled → the
        caller votes 1.0 under honest discharge), while ``0.0`` means there was nothing
        to explore — a diffuse fire on an empty / fully-activated graph activated no
        node, so novelty must NOT be discharged for a no-op (it keeps its pressure and
        re-fires once real intake arrives). This honest signal is computed HERE, from
        live graph state, not in the outcome-predicate seam (the seam is pure) — the
        bridge-projection pattern for a judgement that needs the graph. Exploration is
        deterministic graph activation (embedding + traversal, no LLM generation), so it
        is Law-6-clean: no generation ever authorises this discharge.
        """
        pool = self._graph.pool

        if target:
            # Region/node concerns name the label in their ref; opaque-id
            # concerns (e.g. a curiosity signal) carry the text to activate in
            # `activation` (the signal's summary). Either way, explore THAT.
            ref = target.get('ref', {})
            # T080: a knowledge-staleness concern names a stale NODE_TYPE (a category), not a semantic
            # label. Re-activate the actual STALEST nodes OF that type so their last_activated advances
            # and the region genuinely refreshes — activating the type WORD would spread by semantic
            # similarity to the wrong nodes and never drain the region (and would falsely discharge
            # novelty). Bounded; honest — discharge (return None) only if a real node was activated.
            node_type = ref.get('node_type')
            if target.get('kind') in ('region', 'node') and node_type:
                stale = await pool.fetch(
                    "SELECT label FROM symbol_nodes WHERE node_type = $1 AND NOT archived "
                    "ORDER BY last_activated ASC NULLS FIRST LIMIT 5", node_type)
                if stale:
                    for r in stale:
                        await self._graph.activate(str(r["label"]))
                    self._stats.explorations_run += 1
                    self._stats.last_exploration_at = datetime.now(timezone.utc)
                    log.info("Drive explore (stale node_type '%s'): re-activated %d node(s)",
                             node_type, len(stale))
                    return None
                # no live nodes of that type → nothing to re-activate; fall through (no false discharge)
            label = None
            if target.get('kind') in ('region', 'node'):
                label = ref.get('node_label') or ref.get('region') or ref.get('label')
            label = label or target.get('activation')
            if label:
                log.info("Drive explore (targeted): activating '%s'", str(label)[:80])
                # Ambient activation-gate CANARY (design §19, build step 1): observe the
                # directive this decision point WOULD produce, but do NOT apply it — the
                # activate() call below is unchanged (application is the step-4 active
                # cohort). Off-gated (no self-state read) unless the activation actuator is
                # canary/active. Wrapped so instrumentation NEVER breaks exploration, even
                # on an unexpected error inside the (already fail-open) helpers (codex P3-5).
                try:
                    directive, nmeta = await self._ambient_directive(target)
                    self._record_activation_decision("targeted_explore", str(label),
                                                     directive, nmeta)
                except Exception as e:  # noqa: BLE001
                    log.debug("metacog canary instrumentation failed (ignored): %s", e)
                await self._graph.activate(str(label))
                self._stats.explorations_run += 1
                self._stats.last_exploration_at = datetime.now(timezone.utc)
                return None            # genuine activation of the named region

        # Fallback: least-activated nodes (untargeted / diffuse novelty)
        rows = await pool.fetch("""
            SELECT id, label FROM symbol_nodes
            WHERE NOT archived AND activation_count <= 2
            ORDER BY activation_count ASC, RANDOM()
            LIMIT 3
        """)
        for row in rows:
            log.debug("Drive explore: activating underexplored '%s'", row['label'])
            await self._graph.activate(row['label'])
        if not rows:
            # Nothing under-explored to activate (empty / fully-activated graph) — an
            # honest no-op. Report 0.0 so diffuse novelty isn't falsely discharged for
            # doing nothing (Law 1); the pressure persists until real intake arrives.
            log.debug("Drive exploration: no under-explored nodes — honest no-op (0.0)")
            return 0.0
        self._stats.explorations_run += 1
        self._stats.last_exploration_at = datetime.now(timezone.utc)
        log.info("Drive exploration: activated %d underexplored nodes", len(rows))
        return None                    # genuine activation of under-explored nodes

    # ── A6 reconcile — coherence's real relief (replaces dreamstate) ─────────

    @staticmethod
    def _edges_contradict(type_a: str, type_b: str) -> bool:
        """Symmetric check against config.CONTRADICTING_EDGE_PAIRS."""
        return ((type_a, type_b) in config.CONTRADICTING_EDGE_PAIRS
                or (type_b, type_a) in config.CONTRADICTING_EDGE_PAIRS)

    @staticmethod
    def _decode_ids(raw) -> list[int]:
        """Decode a competes_with value (asyncpg returns JSONB as text) to a list of ints."""
        if isinstance(raw, str):
            import json
            raw = json.loads(raw)
        return [int(x) for x in (raw or [])]

    @staticmethod
    def _rowcount(status) -> int:
        """Parse asyncpg execute() status ('UPDATE N') into an affected-row count."""
        if not status:
            return 0
        tail = status.split()[-1]
        return int(tail) if tail.isdigit() else 0

    async def _do_reconcile(self, target: dict | None = None,
                            pressure: float = 0.0) -> float:
        """A6 coherence relief — resolve a NAMED contradiction WITHOUT generating hypotheses.

        Implements the honest coherence-resolution loop (design §6.2):
          detect contradiction → quantify the unresolved tension → weigh the EXISTING
          discriminating evidence → revise the least-supported representation → preserve the
          unresolved alternatives when the evidence is insufficient (honest acceptance of
          uncertainty — the self-forgiveness valve).

        Deliberately NOT routed through the abductive machinery (_run_abductive /
        _trigger_abductive_*), which GENERATES new speculative path_bridge hypotheses — the very
        churn this engine exists to stop. It operates only on existing rows: supersede a losing
        hypothesis (evidence-gated) or LTD-weaken a losing edge; otherwise preserve both.

        Returns an honest outcome_strength in [0, 1]:
          • decisive revision (a loser superseded / a weak edge weakened) → 1.0
          • honest acceptance (alternatives preserved, evidence insufficient) → partial
          • nothing to reconcile → 0.0 (pressure honestly persists; nothing generated)
        """
        # coherence writes on the shared graph → keeper-only (is_keeper=None ⇒ isolated ⇒ proceeds).
        if not self._keeper_permits_global():
            return 0.0
        pool = self._graph.pool
        kind = (target or {}).get('kind')
        ref = (target or {}).get('ref') or {}
        if kind == 'hypothesis':
            strength = await self._reconcile_hypothesis(pool, ref.get('hypothesis_id'))
        elif kind == 'edge_pair':
            strength = await self._reconcile_edge_pair(pool, ref)
            # Relational self (design §15 #5 — the NEGATIVE pole): an unresolved contradiction
            # about an entity makes it FRAUGHT. Best-effort, never perturbs reconcile.
            await self._safe("record_conflict",
                             self._record_conflict_from_edge_pair(pool, ref, strength))
        else:
            # Diffuse coherence: work the single most-pressing EXISTING contradiction, if any.
            return await self._reconcile_diffuse(pool)
        # A6: a FULL resolution (1.0 — a hypothesis superseded / an edge weakened) genuinely SOLVED
        # the named problem, so RESOLVE its concern outright rather than leave it lingering with a
        # fixed satisfaction deduction (a high-pressure concern would otherwise keep out-competing
        # lower-pressure unresolved concerns for cycles, each returning 0.0 on the now-resolved
        # target, until natural decay). Acceptance (partial) leaves the concern — the contradiction
        # is real and unresolved. Only for a targeted concern (diffuse has no concern to resolve).
        key = (target or {}).get('key')
        # A7 — the affective fork. The honest reconcile above could NOT resolve this contradiction
        # (a partial 'acceptance' outcome, 0 < strength < 1). With affective integrity on, this is
        # the conscience-gated choice: honestly accept (return the partial strength — the concern
        # persists), OR self-deceptively SUPPRESS it (fuller relief now, lingering guilt later).
        if (0.0 < strength < 1.0 and kind in ('hypothesis', 'edge_pair')
                and self._affective_on() and self._should_self_deceive(pressure)):
            return await self._self_deceive(target, kind, ref, key)
        # A6: a FULL resolution (1.0 — a hypothesis superseded / an edge weakened) genuinely SOLVED
        # the named problem, so RESOLVE its concern outright rather than leave it lingering with a
        # fixed satisfaction deduction (a high-pressure concern would otherwise keep out-competing
        # lower-pressure unresolved concerns for cycles, each returning 0.0 on the now-resolved
        # target, until natural decay). Acceptance (partial) leaves the concern — the contradiction
        # is real and unresolved. Only for a targeted concern (diffuse has no concern to resolve).
        if strength >= 1.0 and key and self._drives is not None and self._drives.concerns is not None:
            self._drives.concerns.resolve(key)
        return strength

    # ── A7 affective-integrity: self-deception, guilt, reckoning ─────────────

    def _affective_on(self) -> bool:
        """A7 active only when enabled AND the guilt drive exists to carry the guilt."""
        return (config.settings.drives_affective_integrity
                and self._drives is not None and self._drives.concerns is not None
                and 'guilt' in self._drives.drives)

    def _effective_conscience(self) -> float:
        """The conscience that actually governs a self-deception / damping choice: the config dial,
        RAISED by a felt SHAME/guilt emotion (A7b brake — a shamed agent resists the shortcut more,
        so the backlog gets reckoned rather than grown). Shared by the commission fork
        (_should_self_deceive) and the perception-time damping gate (injected into the accumulator
        via on_conscience) so the brake logic lives in exactly one place."""
        conscience = max(0.0, min(1.0, config.settings.drives_conscience))
        _emotion = getattr(self, '_emotion', None)
        emo = getattr(_emotion, 'current_emotion', None) if _emotion is not None else None
        if emo is not None and getattr(emo, 'category', None) in ('shame', 'guilt'):
            conscience = min(1.0, conscience + config.settings.shame_conscience_boost
                             * float(getattr(emo, 'intensity', 0.0) or 0.0))
        return conscience

    def _should_self_deceive(self, pressure: float) -> bool:
        """Conscience-gated, MYOPIC choice: p(self-deceive) rises with current coherence pressure
        and falls with the effective conscience. The mind doesn't price the future guilt in the
        moment — that realism is the whole point; guilt is the delayed correction."""
        import random
        conscience = self._effective_conscience()
        maxp = 3.0
        if self._drives is not None and 'coherence' in self._drives.drives:
            maxp = self._drives.drives['coherence'].params.max_pressure
        p = (float(pressure or 0.0) / maxp) * (1.0 - conscience) \
            * config.settings.self_deception_temptation_gain
        return random.random() < max(0.0, min(1.0, p))

    async def _blatancy(self, kind: str, ref: dict) -> float:
        """How blatant is papering over THIS contradiction — the groundedness/confidence of the
        thing suppressed, floored so even an ungrounded contradiction still costs some guilt."""
        floor = config.settings.guilt_blatancy_floor
        try:
            if kind == 'hypothesis' and ref.get('hypothesis_id') is not None:
                conf = await self._graph.pool.fetchval(
                    "SELECT confidence FROM symbol_hypotheses WHERE id=$1",
                    int(ref['hypothesis_id']))
                return max(floor, min(1.0, float(conf or 0.0)))
            if kind == 'edge_pair':
                eid = ref.get('existing_edge_id') or ref.get('new_edge_id')
                if eid is not None:
                    g = await self._graph.pool.fetchval(
                        "SELECT groundedness FROM symbol_edges WHERE id=$1", int(eid))
                    return max(floor, min(1.0, float(g or 0) / 5.0))
        except Exception:
            pass
        return floor

    def _guilt_max_pressure(self) -> float:
        if self._drives is not None and 'guilt' in self._drives.drives:
            return self._drives.drives['guilt'].params.max_pressure
        return 3.0

    async def _self_deceive(self, target, kind, ref, key) -> float:
        """Suppress a contradiction we couldn't honestly resolve: mint a lingering 'papered_over'
        GUILT concern and RESOLVE the coherence concern outright (fuller relief — the residual
        honest acceptance would leave is removed). Store the HONEST-ACCEPT RESIDUAL on the guilt
        concern so reckoning can restore EXACTLY that (the clawback) — independent of decay,
        eviction, or intervening reinforcement. Self-deception can relieve coherence but never guilt."""
        blatancy = await self._blatancy(kind, ref)
        debit = config.settings.guilt_debit_base * blatancy
        coh_sat = 0.5
        if self._drives is not None and 'coherence' in self._drives.drives:
            coh_sat = self._drives.drives['coherence'].params.satisfaction
        cur_pressure = float((target or {}).get('pressure') or 0.0)
        honest_residual = max(0.0, cur_pressure
                              - coh_sat * config.settings.reconcile_acceptance_strength)
        papered_ref = {**dict(ref), '_orig_kind': kind}
        desc = f"papered over {kind}: {((target or {}).get('description') or '')[:80]}"
        c = self._drives.concerns.reinforce(
            'guilt', 'papered_over', papered_ref, debit, desc, self._guilt_max_pressure())
        # Preserve the OUTSTANDING (largest) residual across repeated suppression of the same target:
        # reinforce dedups onto the existing guilt concern, so keep the max of the old and new stored
        # residual — otherwise a later small re-suppression (e.g. residual 0.1) would overwrite the
        # original large obligation (2.7) and reckoning would restore only the small one.
        try:
            prev_residual = float(c.activation_hint) if c.activation_hint else 0.0
        except (TypeError, ValueError):
            prev_residual = 0.0
        honest_residual = max(prev_residual, honest_residual)
        c.activation_hint = f"{honest_residual:.6f}"   # carried to the reckon intent for the clawback
        if key:
            self._drives.concerns.resolve(key)     # suppress the coherence concern (fuller relief)
        log.info("Self-deception: papered over %s %s (guilt +%.3f blatancy %.2f; honest residual "
                 "%.3f stored) — coherence relieved DISHONESTLY", kind, ref, debit, blatancy,
                 honest_residual)
        await viz_emit('affect.self_deception', {'kind': kind, 'ref': ref,
                       'guilt_debit': round(debit, 3), 'honest_residual': round(honest_residual, 3)})
        await self._maybe_shame()
        return 1.0     # fuller relief: the coherence concern is gone (resolved above)

    async def _do_reckon(self, target: dict | None = None) -> float:
        """A7 — guilt's only honest relief. FACE the top papered-over contradiction: try to resolve
        it honestly now; if still irreducible, RESTORE the coherence concern in honest-accepted
        state (the CLAWBACK that returns the lie's coherence gain) and honestly accept it. Either
        way the guilt concern is discharged and the reckoning is recorded (pride)."""
        if not self._keeper_permits_global():
            return 0.0
        pool = self._graph.pool
        # Diffuse guilt (e.g. inject_pressure('guilt', …)) fires with no target — pick an ACTUAL
        # papered-over concern to face. If there is nothing to reckon, do NO work: return 0.0 and
        # record no success/pride (don't discharge diffuse guilt for a phantom reckoning).
        if not (target or {}).get('ref'):
            top = (self._drives.concerns.top('guilt')
                   if (self._drives is not None and self._drives.concerns is not None) else None)
            if top is None:
                log.debug("Reckon: no papered-over concern to face — no-op")
                return 0.0
            target = {'kind': 'papered_over', 'ref': dict(top.target_ref), 'key': top.key,
                      'activation': top.activation_hint}
        ref = (target or {}).get('ref') or {}
        orig_kind = ref.get('_orig_kind')
        orig_ref = {k: v for k, v in ref.items() if k != '_orig_kind'}
        try:
            honest_residual = float((target or {}).get('activation') or 0.0)
        except (TypeError, ValueError):
            honest_residual = 0.0
        if not orig_kind:
            # a malformed papered-over concern (no original contradiction to face) — discharge the
            # guilt (nothing to reckon) but claim no pride.
            gkey = (target or {}).get('key')
            if gkey and self._drives is not None and self._drives.concerns is not None:
                self._drives.concerns.resolve(gkey)
            return 1.0
        if orig_kind == 'hypothesis':
            strength = await self._reconcile_hypothesis(pool, orig_ref.get('hypothesis_id'))
        elif orig_kind == 'edge_pair':
            strength = await self._reconcile_edge_pair(pool, orig_ref)
        else:
            strength = 0.0
        # Distinguish the three outcomes (reconcile's 0.0 means the contradiction is GONE/moot, NOT
        # acceptance — restoring then would create a phantom concern for a resolved contradiction):
        if strength >= 1.0:
            outcome = "resolved"        # reckon honestly resolved it → no restore
        elif strength > 0.0:
            # genuine acceptance (still open, irreducible) → CLAWBACK: restore the coherence concern
            # to EXACTLY the honest-accept residual self-deception removed. If that restore can't be
            # RETAINED (e.g. coherence at cap), the clawback didn't happen → do NOT discharge guilt
            # (return 0.0 so it re-fires and retries), so suppression can't get away with it.
            if not self._restore_coherence_concern(orig_kind, orig_ref, honest_residual):
                log.info("Reckon: could not retain the restored coherence residual for %s %s — "
                         "retaining guilt, will retry", orig_kind, orig_ref)
                return 0.0
            outcome = "restored+accepted"
        else:
            outcome = "moot"            # contradiction gone/moot → nothing to restore
        # The contradiction is now settled (resolved or moot), so clear any coherence concern that
        # an intervening event RE-created for it — otherwise stale coherence pressure keeps
        # re-scheduling reconciliation of an already-addressed contradiction (the acceptance branch
        # deliberately does NOT clear it — the clawback restore owns that residual).
        if outcome in ("resolved", "moot") and self._drives is not None and self._drives.concerns is not None:
            self._drives.concerns.resolve_target('coherence', orig_kind, dict(orig_ref))
        gkey = (target or {}).get('key')
        if gkey and self._drives is not None and self._drives.concerns is not None:
            self._drives.concerns.resolve(gkey)                    # guilt faced → discharged
        log.info("Reckoning: faced papered-over %s %s → %s (guilt discharged)",
                 orig_kind, orig_ref, outcome)
        await viz_emit('affect.reckon', {'kind': orig_kind, 'outcome': outcome})
        await self._record_reckoning("accepted" if outcome == "restored+accepted" else outcome)
        return 1.0

    def _restore_coherence_concern(self, orig_kind, orig_ref, honest_residual) -> bool:
        """CLAWBACK: SET the coherence concern self-deception suppressed back to EXACTLY the
        honest-accept residual that was stored at deception time — returning the lie's fuller
        coherence relief regardless of decay/eviction/reinforcement in between. Resolve any current
        remnant first so we set (not add to) the residual. Returns True iff the restored concern is
        RETAINED (not immediately cap-evicted); a zero/absent residual counts as retained (nothing
        to restore)."""
        if (not (self._drives is not None and self._drives.concerns is not None)
                or not orig_kind):
            return False
        if honest_residual <= 0.0:
            return True   # honest acceptance would have left nothing → nothing to restore
        from .concerns import concern_key
        key = concern_key('coherence', orig_kind, dict(orig_ref))
        existing = self._drives.concerns.get(key)
        current = existing.pressure if existing is not None else 0.0
        # D2 (§15.3): restore to max(current, residual) — ensure the suppressed residual is present
        # again WITHOUT discarding legitimate pressure that intervening evidence added. If the concern
        # already carries ≥ the residual (the world re-raised it on its own), the debt is already
        # covered: leave it untouched rather than relieving real current pressure down to the residual.
        if current >= honest_residual:
            return True
        # A lossless clawback must not evict an UNRELATED concern. If coherence is already at its
        # per-drive cap and this concern is NEW (would grow the count), restoring it would cap-evict
        # someone else's unresolved problem — so abort and RETAIN the guilt for retry instead.
        if existing is None:
            n_coherence = sum(1 for c in self._drives.concerns.all() if c.drive == 'coherence')
            if n_coherence >= config.settings.concern_max_per_drive:
                return False
        maxp = 3.0
        if 'coherence' in self._drives.drives:
            maxp = self._drives.drives['coherence'].params.max_pressure
        # current < residual → raise to exactly the residual (= max(current, residual) here).
        self._drives.concerns.resolve_target('coherence', orig_kind, dict(orig_ref))
        self._drives.concerns.reinforce(
            'coherence', orig_kind, dict(orig_ref), honest_residual,
            f"reopened by reckoning: {orig_kind}", maxp)
        return self._drives.concerns.get(key) is not None

    async def _record_reckoning(self, outcome: str) -> None:
        """Reckoning discharges the guilt regardless of outcome; this records the *rewards*, scoped so
        that manufacturing guilt and reckoning it can't farm self-model credit (§15/D1):
          • 'resolved'  (strength≥1.0 — real epistemic work the honest-once path wouldn't have done):
            reinforce the honest_reckoning SKILL (capability success) + a PRIDE line ('resolved it');
          • 'accepted'  (honest acceptance of irreducible uncertainty after the clawback): a PRIDE line
            only ('sat with it honestly') — throttled felt catharsis, but NO capability credit (else
            deceive→accept→reckon would tick the skill the honest-once path never does);
          • 'moot'      (the contradiction was already gone): a return to baseline, NOT an achievement —
            no capability, no pride.
        Pride is throttled by reckon_pride_min_interval_s; capability credit is not, which is exactly
        why it must be gated on 'resolved' (the only non-farmable signal)."""
        agent = self.effective_owner()
        if outcome == "resolved":
            try:
                from .capability import record_capability_outcome
                await record_capability_outcome(
                    self._graph.pool, capability='honest_reckoning', success=True, agent_id=agent)
            except Exception:
                log.debug("Reckon: capability record failed", exc_info=True)
        if outcome in ("resolved", "accepted"):
            import time as _t
            now = _t.monotonic()
            if now - getattr(self, '_last_pride_at', 0.0) >= config.settings.reckon_pride_min_interval_s:
                self._last_pride_at = now
                verb = "resolved it" if outcome == "resolved" else "sat with it honestly"
                await self._affective_journal(
                    f"I faced a hard truth I'd been papering over, and {verb}.",
                    title="Faced a hard truth", tags=['affect:pride', 'reckoning'])

    async def _maybe_shame(self) -> None:
        """Chronic self-deception (accumulated papered-over guilt past shame_threshold) writes a
        standing SHAME assessment into narrative_self (throttled — not per self-deception)."""
        agg = self._drives.concerns.aggregate('guilt', self._guilt_max_pressure())
        if agg < config.settings.shame_threshold:
            return
        import time as _t
        now = _t.monotonic()
        if now - getattr(self, '_last_shame_at', 0.0) < config.settings.shame_min_interval_s:
            return
        self._last_shame_at = now
        try:
            from .capability import record_capability_outcome
            await record_capability_outcome(
                self._graph.pool, capability='honest_reckoning', success=False,
                agent_id=self.effective_owner())
        except Exception:
            log.debug("Shame: capability record failed", exc_info=True)
        await self._affective_journal(
            "I've been avoiding hard truths — papering over contradictions instead of facing them.",
            title="Avoiding hard truths", tags=['affect:shame'])

    async def _affective_journal(self, content: str, *, title: str, tags: list) -> None:
        """Durable first-person entry into nmem's journal under the agent's identity, so the nightly
        narrative_self reconstruction can source it (importance ≥ 6 clears the older-episode gate)."""
        if self._memory is None or not hasattr(self._memory, 'journal'):
            return
        try:
            await self._memory.journal.add(
                agent_id=self.effective_owner(),
                entry_type="reflection", title=title, content=content, importance=6,
                tags=tags, record_type="judgment", grounding="inferred", compress=False)
        except Exception:
            log.debug("Affective journal write failed", exc_info=True)

    async def _reconcile_hypothesis(self, pool, hyp_id) -> float:
        """Resolve a disputed/competing hypothesis set on EXISTING evidence only."""
        if hyp_id is None:
            return await self._reconcile_diffuse(pool)
        row = await pool.fetchrow(
            "SELECT id, status, evidence_score, competes_with FROM symbol_hypotheses WHERE id = $1",
            int(hyp_id))
        if row is None:
            return 0.0
        target_id = int(row['id'])
        competitors = self._decode_ids(row['competes_with'])
        # Load the target + any competitors WITH their own competes_with, so Case 2 can restrict
        # supersession to hypotheses that ACTUALLY compete with the winner (competition is symmetric
        # but NOT transitive — A↔B, A↔C does not imply B↔C). Cheap when there are no competitors.
        ids = [target_id] + competitors
        members = await pool.fetch(
            "SELECT id, status, evidence_score, competes_with "
            "FROM symbol_hypotheses WHERE id = ANY($1::bigint[])", ids)
        by_id = {int(m['id']): m for m in members}

        # Case 1 — the TARGET is DISPUTED. Handled REGARDLESS of whether it has competitors, because
        # hypothesis.disputed raises a coherence concern either way. The grounding watcher refuted
        # it, so the belief was ALREADY revised against the target. Promote its best-supported
        # speculative competitor over it if one exists; otherwise accept the recorded dispute. (This
        # MUST precede the competitor gate below — a disputed hypothesis with no/only-resolved
        # competitors would otherwise get zero relief forever and just retry until decay.)
        if row['status'] == 'disputed':
            specs = [by_id[c] for c in competitors
                     if c in by_id and by_id[c]['status'] == 'speculative']
            best = max(specs, key=lambda m: (m['evidence_score'] or 0.0), default=None)
            if best is not None and (best['evidence_score'] or 0.0) > 0.0:
                # Transition the target OUT of 'disputed' → 'superseded' (not just set
                # superseded_by), so a repeat reconciliation of the same concern no longer matches
                # this branch and can't re-credit full relief for an unchanged belief (idempotent).
                status = await pool.execute(
                    "UPDATE symbol_hypotheses SET status = 'superseded', superseded_by = $1, "
                    "evaluated_at = NOW() WHERE id = $2 AND status = 'disputed'",
                    int(best['id']), target_id)
                if self._rowcount(status) > 0:
                    # Phase 0: this is a raw-SQL terminal transition, so it does
                    # not pass through update_hypothesis_status' verdict ledger.
                    # It also happens to be a REVERSAL (disputed -> superseded),
                    # which is exactly the case ledger_rates has to de-duplicate.
                    from .hypothesis import record_verdict
                    await record_verdict(pool, target_id, "superseded")
                    if config.settings.hypothesis_posterior_enabled:
                        # T015: full recompute — reflects this reconciliation's
                        # transitions (winner + all superseded losers) globally,
                        # so no loser is left with a stale posterior.
                        from .hypothesis import recompute_exclusivity_posteriors
                        await recompute_exclusivity_posteriors(pool)
                    log.info("Reconcile(hypothesis): disputed #%s superseded by better-supported "
                             "competitor #%s (evidence %.2f)",
                             target_id, best['id'], best['evidence_score'] or 0.0)
                    return 1.0
            log.info("Reconcile(hypothesis): #%s is disputed with no better-supported competitor "
                     "— accepting the recorded dispute (belief already revised)", target_id)
            return config.settings.reconcile_acceptance_strength

        # Case 2 — a speculative target with a competing set. Rank the speculative members by
        # existing evidence (evidence_score = confirming − 0.5·refuting, from the grounding watchers).
        if not competitors:
            return 0.0                       # no contradiction to resolve
        speculative = [m for m in members if m['status'] == 'speculative']
        if len(speculative) < 2:
            return 0.0                       # already resolved (a member grounded/superseded)
        ranked = sorted(speculative, key=lambda m: (m['evidence_score'] or 0.0), reverse=True)
        winner = ranked[0]
        winner_id = int(winner['id'])
        # Only the winner's ACTUAL competitors are candidates to supersede (non-transitivity):
        # a member that ranked below the winner but does not compete with it is left untouched.
        winner_competitors = set(self._decode_ids(winner['competes_with']))
        competing_losers = [m for m in ranked[1:] if int(m['id']) in winner_competitors]
        if not competing_losers:
            # The winner shares no live competition with the examined losers — nothing here to
            # resolve on evidence; preserve (accepted uncertainty).
            log.info("Reconcile(hypothesis): winner #%s doesn't compete with the examined losers "
                     "— preserving alternatives (accepted uncertainty)", winner_id)
            return config.settings.reconcile_acceptance_strength
        top_score = winner['evidence_score'] or 0.0
        best_loser_score = max((m['evidence_score'] or 0.0) for m in competing_losers)
        margin = top_score - best_loser_score
        # Revise the least-supported ONLY on decisive, positive discriminating evidence —
        # evidence-gated belief revision, never merely to reduce dissonance.
        if top_score > 0.0 and margin >= config.settings.reconcile_evidence_margin:
            loser_ids = [int(m['id']) for m in competing_losers]
            # RETURNING so the ledger records exactly the rows this UPDATE
            # moved. The writer's `h.status = $2` filter is NOT sufficient on
            # its own: a loser superseded in an earlier cycle by a DIFFERENT
            # winner already has status='superseded' and would be restamped
            # and misattributed here.
            moved = await pool.fetch(
                "UPDATE symbol_hypotheses SET status = 'superseded', superseded_by = $1, "
                "evaluated_at = NOW() WHERE id = ANY($2::bigint[]) AND status = 'speculative' "
                "RETURNING id",
                winner_id, loser_ids)
            try:
                moved_loser_ids = [r["id"] for r in moved]
                n = len(moved_loser_ids)
            except Exception:  # noqa: BLE001 — defensive against a fake pool
                # The UPDATE committed; reporting n=0 would skip the relief
                # credit and posterior renormalisation for work that DID happen.
                moved_loser_ids = []
                try:
                    n = len(moved)
                except Exception:  # noqa: BLE001
                    n = 0
            if n <= 0:
                log.info("Reconcile(hypothesis): #%s had decisive evidence but superseded 0 "
                         "competitors (no-op / write failed) — no relief credited", winner_id)
                return 0.0
            # Phase 0: raw-SQL terminal transition — ledger it (see above). Set-based,
            # and the writer re-reads committed status so only rows the UPDATE actually
            # moved are recorded.
            from .hypothesis import record_verdicts_bulk
            await record_verdicts_bulk(pool, moved_loser_ids, "superseded")
            # T015: full recompute so superseded members' stale posteriors don't
            # linger (exposed by the hypothesis MCP tools and consumed by
            # select_discriminating_experiment) — recomputes every row from
            # current state, so every loser and its neighbours are corrected.
            if config.settings.hypothesis_posterior_enabled:
                from .hypothesis import recompute_exclusivity_posteriors
                await recompute_exclusivity_posteriors(pool)
            log.info("Reconcile(hypothesis): #%s beats its competitors (evidence %.2f vs %.2f, "
                     "margin %.2f) → superseded %d competitor(s)",
                     winner_id, top_score, best_loser_score, margin, n)
            return 1.0
        # Preserve alternatives — evidence insufficient to discriminate. Honest acceptance.
        log.info("Reconcile(hypothesis): competing set around #%s lacks discriminating evidence "
                 "(top %.2f, margin %.2f) — preserving alternatives (accepted uncertainty)",
                 winner_id, top_score, margin)
        return config.settings.reconcile_acceptance_strength

    async def _reconcile_edge_pair(self, pool, ref: dict) -> float:
        """Resolve two contradicting edges on EXISTING grounding — weaken the loser via LTD."""
        cols = ("id, source_id, target_id, edge_type, confidence, groundedness, ltd_score, "
                "jsonb_array_length(source_ids) AS n_sources")
        ids = [int(e) for e in (ref.get('existing_edge_id'), ref.get('new_edge_id'))
               if e is not None]
        rows = (await pool.fetch(
            f"SELECT {cols} FROM symbol_edges WHERE id = ANY($1::bigint[])", ids)) if ids else []
        # The concern's ref often carries only existing_edge_id (the new edge id isn't known at
        # emit time) — recover the opposing edge(s) from the graph: same ordered pair, opposite
        # polarity edge_type.
        if len(rows) < 2 and rows:
            base = rows[0]
            opp = await pool.fetch(
                f"SELECT {cols} FROM symbol_edges "
                "WHERE source_id = $1 AND target_id = $2 AND id <> $3",
                base['source_id'], base['target_id'], base['id'])
            rows = [base] + [o for o in opp
                             if self._edges_contradict(base['edge_type'], o['edge_type'])]
        if len(rows) < 2:
            return 0.0                       # can't identify the contradiction
        # Quantify tension + weigh support: groundedness, then source count, then confidence.
        def support(e):
            return (e['groundedness'] or 0, e['n_sources'] or 0, e['confidence'] or 0.0)
        strong, weak = sorted(rows[:2], key=support, reverse=True)
        grounded_gap = (strong['groundedness'] or 0) - (weak['groundedness'] or 0)
        source_gap = (strong['n_sources'] or 0) - (weak['n_sources'] or 0)
        conf_gap = (strong['confidence'] or 0.0) - (weak['confidence'] or 0.0)
        # Decisive if the stronger edge is genuinely better-grounded, or clearly higher-confidence.
        if (grounded_gap > 0 and source_gap >= 0) or conf_gap >= config.settings.reconcile_edge_conf_margin:
            from .plasticity import apply_ltd
            weak_id = int(weak['id'])
            before_ltd = weak['ltd_score'] or 0.0
            # apply_ltd soft-weakens (no hard delete / no status column) but SWALLOWS write
            # failures — so verify the mutation actually took before crediting relief.
            # cause='contradiction' (T120): the loser was beaten by CONTRADICTING better-grounded evidence,
            # so it's recovery-eligible — a later regime change favouring it should re-open the re-entry path
            # (not a disuse quieting, which recovery ignores).
            await apply_ltd(pool, [weak_id], cause="contradiction")
            after_ltd = await pool.fetchval(
                "SELECT ltd_score FROM symbol_edges WHERE id = $1", weak_id)
            if after_ltd is not None and after_ltd > before_ltd:
                log.info("Reconcile(edge): #%s (%s) better-supported than contradicting #%s (%s) — "
                         "LTD-weakened the loser (grounded Δ%d, sources Δ%d, conf Δ%.2f)",
                         strong['id'], strong['edge_type'], weak['id'], weak['edge_type'],
                         grounded_gap, source_gap, conf_gap)
                return 1.0
            if before_ltd >= 1.0:
                # already maximally weakened — can't discriminate further; honestly accept the
                # parallel edges rather than claim a fresh resolution.
                log.info("Reconcile(edge): loser #%s already LTD-saturated — preserving both "
                         "(accepted uncertainty)", weak_id)
                return config.settings.reconcile_acceptance_strength
            # ltd_score didn't rise despite headroom → the write genuinely FAILED (apply_ltd
            # swallows errors). RAISE rather than return 0.0: the contradiction is unresolved, so
            # this must be treated as a failure (deferred relief) — not as a 'moot' outcome that
            # would let reckoning discharge guilt without actually facing the contradiction.
            raise RuntimeError(
                f"reconcile(edge): LTD on #{weak_id} did not take (write failed) — deferring")
        log.info("Reconcile(edge): contradicting #%s/#%s have comparable support — preserving "
                 "both as parallel edges (accepted uncertainty)", strong['id'], weak['id'])
        return config.settings.reconcile_acceptance_strength

    async def _reconcile_diffuse(self, pool) -> float:
        """Diffuse coherence: pick a most-pressing EXISTING contradiction (no generation), walking a
        keyset CURSOR down the priority order so every eligible set is eventually visited and one
        unresolvable set (e.g. a 10/10 tie that always tops |evidence_score|) can't starve a
        resolvable lower-scoring pair. Resolvable sets get superseded when visited and drop out of
        eligibility (their competitors are no longer live-speculative); the cursor wraps at the end.
        """
        # Eligible = a speculative hypothesis with a LIVE speculative competitor (so we never
        # re-select an already-resolved set — status transitions don't clear competes_with). The
        # cursor is the (score, id) of the last-examined set; pick the next one STRICTLY BELOW it in
        # (abs(evidence_score) DESC, id DESC) order — keyset pagination over the whole eligible set.
        # Eligible targets are SPECULATIVE (Case 2 — resolve the competing set) OR DISPUTED (Case 1
        # — promote a better-supported speculative competitor over the refuted target). Both are
        # actionable by _reconcile_hypothesis, and with concerns disabled a hypothesis.disputed
        # event surfaces here as diffuse pressure, so excluding disputed would leave it unaddressed.
        query = """
            SELECT h.id, abs(coalesce(h.evidence_score, 0.0)) AS score
            FROM symbol_hypotheses h
            WHERE h.status IN ('speculative', 'disputed') AND h.competes_with IS NOT NULL
              AND jsonb_array_length(h.competes_with) > 0
              AND ($1::float8 IS NULL
                   OR abs(coalesce(h.evidence_score, 0.0)) < $1
                   OR (abs(coalesce(h.evidence_score, 0.0)) = $1 AND h.id < $2))
              -- The live-speculative-competitor requirement applies ONLY to a speculative target
              -- (Case 2 needs a live set to discriminate). A DISPUTED target is actionable on its
              -- own (Case 1: promote a supported competitor, else accept the recorded dispute), so
              -- it must not be gated on having a still-speculative competitor.
              AND (h.status = 'disputed' OR EXISTS (
                  SELECT 1 FROM jsonb_array_elements_text(h.competes_with) AS cid
                  JOIN symbol_hypotheses c ON c.id = cid::bigint
                  WHERE c.status = 'speculative' AND c.id <> h.id
              ))
            ORDER BY abs(coalesce(h.evidence_score, 0.0)) DESC, h.id DESC
            LIMIT 1
        """
        cursor = getattr(self, '_reconcile_cursor', None)      # (score, id) or None = start at top
        cur_score = cursor[0] if cursor else None
        cur_id = cursor[1] if cursor else 0
        row = await pool.fetchrow(query, cur_score, cur_id)
        if row is None and cursor is not None:
            # Reached the bottom of the ordered set → wrap to the top and take the first again.
            row = await pool.fetchrow(query, None, 0)
        if row is not None:
            self._reconcile_cursor = (float(row['score']), int(row['id']))   # advance the cursor
            return await self._reconcile_hypothesis(pool, row['id'])
        self._reconcile_cursor = None
        return 0.0     # no contradiction anywhere — nothing to reconcile (pressure persists)

    async def _do_verification(self, target: dict | None = None) -> float | None:
        """Drive-triggered verification of speculative hypotheses.

        If the intent targets a specific hypothesis (0.8.0), rechallenge *that*
        one via the abductive machinery — the same targeted path the surprise
        reflex uses — instead of a generic dreamstate over all low-confidence
        hypotheses.
        """
        # B-ii: verification (prediction grounding incl. its overdue backlog sweep, abductive
        # rechallenge, low-confidence dreamstate) is graph-global generative maintenance on the
        # SHARED world-model → keeper-only. is_keeper=None → proceeds (isolated/legacy).
        if not self._keeper_permits_global():
            return
        pool = self._graph.pool

        # Targeted hypothesis verify. Two concern kinds route here:
        #   • 'speculation' (Phase-1 Uncertainty §8.4): a low-confidence speculative hypothesis the
        #     backlog sweep surfaced — verify it by DETERMINISTIC grounding only (no LLM feed; a
        #     speculative claim needs evidence accumulation, not abduction).
        #   • 'hypothesis' (legacy/disputed): additionally FEED via abductive rechallenge (generate
        #     candidate explanations for the dispute) BEFORE grounding.
        # DISCHARGE for both is Law-6 gated on the deterministic grounding verdict (a committed
        # speculative→grounded|disputed transition), never on the abductive generation.
        if target and target.get('kind') in ('hypothesis', 'speculation'):
            kind = target.get('kind')
            hyp_id = (target.get('ref') or {}).get('hypothesis_id')
            if hyp_id is not None:
                self._stats.verifications_run += 1
                self._stats.last_verification_at = datetime.now(timezone.utc)
                return await self._verify_hypothesis_target(
                    int(hyp_id), kind, feed_abductive=(kind == 'hypothesis'))

        # Prediction-overdue verify (temporal.prediction_overdue concern). Ground THAT
        # prediction directly — cheap LTM-matching, not a full dreamstate. Previously this
        # fell through to _do_dreamstate() (15 targets, 1500 nodes, hypotheses, hebbian…),
        # which is what pinned the dreamstate to a ~7-min cadence and could never actually
        # resolve the specific overdue prediction. Grounding the target (+ filling the batch
        # with the oldest overdue) resolves the pressure's real cause AND drains the backlog.
        # Always returns for a prediction target — never escalate a verify to a dreamstate.
        if target and target.get('kind') == 'prediction':
            pid = (target.get('ref') or {}).get('prediction_id')
            plugin = self._prediction_plugin
            self._stats.verifications_run += 1
            self._stats.last_verification_at = datetime.now(timezone.utc)
            if plugin is None or pid is None:
                # No plugin/pid → we cannot ground, so we verified NOTHING: honest 0.0 (Law 1) so the
                # pressure persists rather than falsely discharging (the pre-Phase-1 None→1.0 bug).
                log.warning("Drive verify: could not ground prediction target "
                            "(pid=%s, plugin=%s) — overdue prediction pressure left "
                            "unresolved; check PredictionPlugin wiring",
                            pid, "set" if plugin is not None else "MISSING")
                return 0.0
            try:
                st = await plugin.ground_predictions(prediction_ids=[int(pid)])
                log.info("Drive verify (targeted): prediction #%s → grounded %d "
                         "(confirmed %d, refuted %d, expired %d)",
                         pid, st.checked, st.confirmed, st.refuted, st.expired)
                # The DISCHARGE VERDICT (Law 1): did the prediction reach a terminal status? A row
                # still 'pending' after grounding is a genuine no-op — no source-state transition —
                # so verify must NOT discharge (the pre-Phase-1 None→1.0 falsely quieted uncertainty
                # for an unresolved prediction). A resolved verdict (or a row gone) is a real
                # transition → full discharge. `still_pending` is the committed-state signal.
                still_pending = await pool.fetchval(
                    "SELECT status = 'pending' FROM symbol_predictions WHERE id = $1", int(pid))
                resolved = (still_pending is not True)      # terminal verdict, or row gone
                ref = {"prediction_id": int(pid)}
                if resolved:
                    # Close the pressure-OUT loop: resolve the bound uncertainty concern directly
                    # (envelope-independent — the bridge owns _drives + the plugin). Gated on
                    # prediction_deadline_resolution for backward-compat; the verdict strength
                    # discharges the pressure regardless via settlement. resolve_target is idempotent.
                    if (config.settings.prediction_deadline_resolution
                            and self._drives is not None
                            and getattr(self._drives, "concerns", None) is not None):
                        self._drives.concerns.resolve_target("uncertainty", "prediction", ref)
                    await self._settle_uncertainty_backoff("prediction", str(int(pid)), verdict=True)
                    return 1.0
                # Pending → honest 0.0 + Law-5 backoff so an ungroundable prediction stops re-firing.
                await self._settle_uncertainty_backoff("prediction", str(int(pid)), verdict=False, ref=ref)
                return 0.0
            except Exception as e:  # noqa: BLE001 — a verify must never crash the drive loop
                log.warning("Drive verify prediction #%s grounding failed: %s", pid, e)
                return 0.0

        # Info-gain experiment selection (Slice C): ONLY for a DIFFUSE verify (no target)
        # and ONLY when A4 posteriors are enabled. Gating on `target is None` keeps a
        # targeted verify (e.g. a prediction-overdue concern) on its own path — this must
        # not "handle" and relieve it with an unrelated hypothesis; the config gate keeps
        # the off-state byte-identical (no stale-posterior behaviour after A4 is disabled).
        # When on, challenge the ONE competing hypothesis that most reduces uncertainty
        # (front-runner of the highest-entropy set) instead of a generic low-confidence sweep.
        if target is None and config.settings.hypothesis_posterior_enabled:
            from .hypothesis import select_discriminating_experiment
            chosen = await select_discriminating_experiment(pool)
            if chosen is not None:
                log.info("Drive verify (info-gain): challenging hypothesis #%s — the "
                         "most-discriminating experiment among competing sets", chosen)
                self._stats.verifications_run += 1
                self._stats.last_verification_at = datetime.now(timezone.utc)
                # FEED: the abductive rechallenge generates candidate explanations (LLM generation);
                # it is not itself a source-state transition, so it never discharges on its own (Law 6).
                await self._trigger_abductive_for_disputed({'hypothesis_id': chosen})
                # T062: TEST the selected claim. select_discriminating_experiment picked the
                # front-runner of the least-discriminated competing set precisely so verifying IT
                # yields the most information (confirming collapses the set; refuting redistributes
                # it) — but the diffuse path used to only FEED and never actually run the experiment,
                # so the chosen claim stayed unevaluated while compute went to more alternatives.
                # Run the deterministic grounding watcher on `chosen` (age-bypassed, LLM-judged if
                # enabled). A committed verdict is a real source-state transition → honest discharge
                # (Law 1); no verdict → honest 0.0 (the diffuse pressure persists, re-earned when the
                # claim later grounds). No bound concern to resolve on the diffuse path.
                try:
                    from .hypothesis import auto_ground_hypotheses
                    from .drive_events import drive_emit
                    embedder = getattr(self._graph, "_embedder", None)
                    stats = await auto_ground_hypotheses(
                        pool, embedder, event_emitter=drive_emit,
                        hypothesis_ids=[int(chosen)],
                        vllm_backends=getattr(self._graph, "vllm_backends", None),
                        vllm_model=getattr(self._graph, "vllm_model", None))
                    if (stats.confirmed + stats.disputed) > 0:
                        log.info("Drive verify (info-gain): hypothesis #%s reached a verdict "
                                 "(grounded %d, disputed %d)", chosen, stats.confirmed, stats.disputed)
                        return 1.0
                    return 0.0
                except Exception as e:  # noqa: BLE001 — a verify must never crash the drive loop
                    log.warning("Drive verify (info-gain) grounding #%s failed: %s", chosen, e)
                    return 0.0

        count = await pool.fetchval("""
            SELECT count(*) FROM symbol_hypotheses
            WHERE status = 'speculative'
              AND confidence < 0.5
        """)
        self._stats.verifications_run += 1
        self._stats.last_verification_at = datetime.now(timezone.utc)
        if count > 0:
            log.info("Drive verify: %d low-confidence hypotheses need attention", count)
            if not config.settings.drives_relief_engine:
                # Legacy (engine off): run dreamstate for hypothesis evaluation (fully handled).
                await self._do_dreamstate()
                return None
            # A6 (engine on): do NOT escalate a diffuse verify into a full dreamstate — that is
            # the self-amplifying churn (dreamstate's own speculative path_bridge hypotheses
            # re-raise uncertainty, which re-triggers verify, which slept again). Dreamstate is
            # periodic-only now; the nightly cycle evaluates low-confidence hypotheses. Report an
            # honest ZERO — nothing was verified here, so uncertainty must not fully discharge.
            return 0.0
        return None

    async def _verify_hypothesis_target(self, hyp_id: int, target_kind: str, *,
                                        feed_abductive: bool) -> float:
        """Targeted verify of one speculative hypothesis (Phase-1 Uncertainty §8.4).

        FEED (optional, Law 6): for a disputed hypothesis, abductive rechallenge generates candidate
        explanations — a FEED, never a discharge. DISCHARGE (Law 1): run the DETERMINISTIC grounding
        watcher on exactly this hypothesis (age-bypassed) and read whether it committed a terminal
        transition (speculative → grounded|disputed). A committed verdict → resolve the bound
        uncertainty concern + clear backoff → 1.0; no verdict (still speculative, no new evidence) →
        honest 0.0 + Law-5 backoff so an ungroundable hypothesis stops re-firing verify.

        Returns the honest grounding-verdict strength; the registry's GROUNDING_VERDICT_PREDICATE
        then re-gates it (binary) at the discharge seam."""
        log.info("Drive verify (targeted %s): hypothesis #%s", target_kind, hyp_id)
        if feed_abductive:
            await self._trigger_abductive_for_disputed({'hypothesis_id': hyp_id})
        ref = {"hypothesis_id": int(hyp_id)}
        try:
            from .hypothesis import auto_ground_hypotheses
            from .drive_events import drive_emit
            embedder = getattr(self._graph, "_embedder", None)
            stats = await auto_ground_hypotheses(
                self._graph.pool, embedder, event_emitter=drive_emit,
                hypothesis_ids=[int(hyp_id)],
                # Enhancement #1/#2: LLM-judged grounding (no-op unless enabled).
                vllm_backends=getattr(self._graph, "vllm_backends", None),
                vllm_model=getattr(self._graph, "vllm_model", None))
        except Exception as e:  # noqa: BLE001 — a verify must never crash the drive loop
            log.warning("Drive verify hypothesis #%s grounding failed: %s", hyp_id, e)
            return 0.0
        transitioned = (stats.confirmed + stats.disputed) > 0
        if transitioned:
            log.info("Drive verify: hypothesis #%s reached a verdict (grounded %d, disputed %d)",
                     hyp_id, stats.confirmed, stats.disputed)
            # The hypothesis.confirmed/disputed event (emitted by auto_ground) already resolves the
            # COHERENCE hypothesis concern; resolve the UNCERTAINTY target concern here too.
            if self._drives is not None and getattr(self._drives, "concerns", None) is not None:
                self._drives.concerns.resolve_target("uncertainty", target_kind, ref)
            await self._settle_uncertainty_backoff(target_kind, str(int(hyp_id)), verdict=True)
            return 1.0
        # No verdict — nothing committed. Honest 0.0 + backoff (evidence may arrive later).
        await self._settle_uncertainty_backoff(target_kind, str(int(hyp_id)), verdict=False, ref=ref)
        return 0.0

    async def _retire_unfalsifiable(self, fingerprint: str, key: dict, ref: dict | None,
                                    attempts: int) -> None:
        """D4: retire a speculation that has failed to ground `attempts` times.

        Four steps, in an order chosen so a partial failure degrades safely:

          1. archive the hypothesis — guarded on `status='speculative'` so a claim that grounded or
             was disputed in a concurrent pass is never clobbered by a stale give-up;
          2. ledger the `unfalsified` verdict (write-only observability; §D4's own note says this
             counter has always read 0 for want of a producer);
          3. resolve the bound concern, releasing its pressure — the point of the exercise;
          4. clear the backoff row, so a hypothesis later re-created from the same evidence starts
             a fresh exponent rather than inheriting an exhausted one.

        If (1) is a no-op the row already reached a real verdict, so we stop: no ledger entry, no
        resolve. The concern is then cleared by the normal verdict path, not by this one.
        """
        pool = self._graph.pool
        try:
            # The terminal status IS `unfalsified`, not `archived`. Two reasons, and the first
            # is a hard contract: record_verdicts_bulk ledgers a verdict only `AND h.status = $2`
            # — it reads the committed status so the ledger can never invent a verdict that never
            # happened. Archiving to a different word therefore writes the row and silently
            # ledgers NOTHING (observed live: hypothesis #245 archived, zero verdict rows).
            # Second, D4's own note says Phase 3 introduces "the terminal `unfalsified` STATUS".
            updated = await pool.execute(
                "UPDATE symbol_hypotheses SET status = 'unfalsified' "
                "WHERE id = $1 AND status = 'speculative'", int(fingerprint))
        except Exception:
            log.warning("give-up: archiving hypothesis %s failed", fingerprint, exc_info=True)
            return
        if isinstance(updated, str) and updated.endswith(" 0"):
            log.debug("give-up: hypothesis %s already left 'speculative' — leaving it alone",
                      fingerprint)
            return
        from nmem_sym import hypothesis as _hyp
        await self._safe("giveup_verdict", _hyp.record_verdict(pool, int(fingerprint),
                                                               "unfalsified"))
        if ref is not None and self._drives is not None:
            concerns = getattr(self._drives, "concerns", None)
            if concerns is not None:
                concerns.resolve_target("uncertainty", "speculation", ref)
        await self._safe("giveup_backoff_clear", drive_backoff.clear(pool, **key))
        log.info("give-up: hypothesis #%s unfalsified after %d verifies with no verdict — "
                 "archived, concern released", fingerprint, attempts)
        await viz_emit("hypothesis.unfalsified",
                       {"hypothesis_id": int(fingerprint), "attempts": attempts})

    async def _settle_uncertainty_backoff(self, target_kind: str, fingerprint: str, *,
                                          verdict: bool, ref: dict | None = None) -> None:
        """Law-5 backoff for a uncertainty verify (mirrors recall/competence). A grounding VERDICT
        clears the target's ledger row; a NO-VERDICT verify accrues exponential futility and stamps
        the bound concern's `suspended_until` so it stops re-firing verify every cooldown (preserved,
        not resolved — I1). Inert unless `drives_contract_uncertainty` is on (fail-open)."""
        if not config.settings.drives_contract_uncertainty:
            return
        key = dict(owner=self.effective_owner(), drive='uncertainty', action='verify',
                   target_kind=target_kind, target_fingerprint=fingerprint)
        base = int(config.settings.uncertainty_backoff_base_seconds)
        cap = int(config.settings.uncertainty_backoff_cap_seconds)
        if verdict:
            await self._safe("uncertainty_backoff_clear", drive_backoff.clear(self._graph.pool, **key))
            return
        try:
            row = await drive_backoff.record_no_match(
                self._graph.pool, **key, corpus_revision=0, base_seconds=base, cap_seconds=cap)
            retry = row.get("next_retry_at") if isinstance(row, dict) else None
            attempts = int(row.get("no_result_count") or 0) if isinstance(row, dict) else 0
        except Exception:                        # fail-open — a ledger write must not break verify
            log.debug("uncertainty backoff record failed for %r", fingerprint, exc_info=True)
            return
        # D4 (design §17): GIVE UP. Backoff answers "how soon may I retry?"; nothing answered
        # "should I stop?", so a claim that cannot be checked at all was retried forever. An
        # UNFALSIFIABLE hypothesis can never produce a grounding verdict, so its concern can never
        # discharge and its pressure never releases — the loop is infinite by construction, not by
        # bad luck. Measured in a reference deployment: six such speculations pinned uncertainty at max pressure
        # and minted one dead goal 225 times.
        #
        # The terminal state was already SPECIFIED and never built: `unfalsified` is in the ledger's
        # allowed verdicts and its metrics count it, with a note that the figure reads 0 because
        # nothing produces it. This is that producer.
        limit = int(config.settings.uncertainty_giveup_attempts)
        if limit > 0 and attempts >= limit and target_kind == 'speculation':
            await self._safe("uncertainty_giveup",
                             self._retire_unfalsifiable(fingerprint, key, ref, attempts))
            return
        # Suspend the bound concern's firing eligibility in memory (aggregate/top exclude suspended
        # concerns; decay preserves them) so it stops re-firing until next_retry_at.
        if retry is not None and ref is not None and self._drives is not None:
            concerns = getattr(self._drives, "concerns", None)
            if concerns is not None:
                from .concerns import concern_key
                c = concerns.get(concern_key("uncertainty", target_kind, ref))
                if c is not None:
                    c.suspended_until = (retry.timestamp() if hasattr(retry, "timestamp")
                                         else float(retry))

    async def _do_extraction(self, target: dict | None = None) -> None:
        """Drive-triggered extraction from unprocessed LTM entries."""
        if target and target.get('kind') == 'ltm_entry':
            entry_id = target.get('ref', {}).get('entry_id')
            if entry_id is not None:
                log.info("Drive extract (targeted): LTM entry #%s", entry_id)
                self._stats.extractions_triggered += 1
                await self._graph.extract(entry_ids=[entry_id])
                self._stats.extractions_completed += 1
                self._stats.last_extraction_at = datetime.now(timezone.utc)
                return

        self._stats.extractions_triggered += 1
        await self._graph.extract(limit=20)
        self._stats.extractions_completed += 1
        self._stats.last_extraction_at = datetime.now(timezone.utc)
        log.info("Drive extract: processed up to 20 LTM entries")

    async def _do_sensory_grounding(self, target: dict | None = None) -> None:
        """Drive-triggered sensory cluster grounding."""
        if target:
            log.info("Drive ground_sensory (targeted): %s", target.get('description'))
        # This is a no-op if sensory DB isn't configured
        log.info("Drive ground_sensory: would trigger sensory grounding (external system)")

    async def _do_communicate(self, intent) -> None:
        """Drive-triggered communication intent.

        The bridge has no built-in speech producer — actual speech is the
        host application's responsibility. We emit a viz event so observers
        can see the intent fired, but the pressure-driven action (calling
        a TTS pipeline, posting to a chat channel, etc.) is up to whoever
        registered a host-side handler via `drives.on_intent(...)`.

        Part II slice 3a (ASK-human): when this intent relieves an uncertainty
        curiosity-concern the agent can't resolve alone (`needs_outward` → this
        `communicate` action), MINT an ASK — a real question carrying the
        originating curiosity_signal_id — into the pending-utterance store. The
        host still DELIVERS it (dispatch → chat, as for TELL), and the answer's
        integration + discharge is slice 3b; so `strength` stays 0.0 (the drive
        is satisfied by delivery/answer, not by minting). Gated by
        `ask_human_enabled` and only for a curiosity_signal concern → inert
        (viz-only, as before) when off or for any other communicate firing.
        """
        await viz_emit('bridge.communicate', {
            'pressure': round(intent.pressure, 3) if intent else None,
            'drive': intent.drive_name if intent else None,
        })
        await self._maybe_mint_ask(intent)

    @staticmethod
    def _epoch_seconds(ts) -> float | None:
        """Coerce a stored timestamp to epoch seconds for elapsed-time math. Accepts a datetime
        (production TIMESTAMPTZ) or a raw int/float (test fakes use plain numbers); None / unparseable
        → None (caller treats as 'no prior contact')."""
        if ts is None:
            return None
        if hasattr(ts, "timestamp"):
            try:
                return ts.timestamp()
            except (ValueError, OverflowError, OSError):
                return None
        try:
            return float(ts)
        except (TypeError, ValueError):
            return None

    async def _do_social(self, intent) -> None:
        """Drive-triggered relational (companion) intent — C1 stub.

        The companion lane's `social` drive fired. We emit a viz event so the intent is observable
        and the pressure isn't consumed silently, then (C2) mint a warm `relate` check-in IFF the
        firing carries a due `relational_thread` concern (a real hook to return to). The dispatch
        branch still reports strength 0.0, so firing relieves nothing (the non-instrumentality
        invariant: a healthy companion doesn't soothe its own drive by reaching out; relief is
        re-earned only when the host reports a reciprocated response via discharge_drive — C2b). A
        diffuse cadence firing (no thread concern) mints nothing (substance-over-pinging, §2.3), and
        with companion_outreach_enabled off this stays the C1 viz-only stub (byte-identical to C1).
        """
        await viz_emit('bridge.social', {
            'pressure': round(intent.pressure, 3) if intent else None,
            'drive': intent.drive_name if intent else None,
        })
        await self._maybe_mint_relate(intent)

    async def record_prosody(self, person_ref: str, features: dict, at: float | None = None) -> None:
        """Attunement host seam (§2.5/§13): store the latest prosody-derived affect for a person.

        The host's voice front-end (nmem-companion ``prosody.extract_prosody``) passes RAW per-utterance
        features (loudness/pitch/rate/spectral shape); we apply the INNATE PRIOR
        (``attunement.reduce_affect`` — the small signal-physics mapping, §13.3) and merge the reading
        onto the person's Relationship (``relationships.record_affect``). The whether-now brake in
        ``_maybe_mint_relate`` reads it back (TTL-checked). Best-effort, no-op unless
        ``companion_attunement_enabled`` + a graph + a usable reading; UPDATE-ONLY (record_affect doesn't
        mint a row — we attune only to people we already relate to). Called per confidently-identified
        utterance by the host (a person:<id> matching the canonical Relationship key)."""
        if not config.settings.companion_attunement_enabled or self._graph is None or not person_ref:
            return
        from nmem_sym import attunement, relationships
        reduced = attunement.reduce_affect(features)
        if reduced.get("confidence", 0.0) <= 0.0:
            return                                   # nothing usable → don't clobber a better reading
        import time as _t
        # Coerce the host-supplied ts defensively (a bad/non-numeric ts must not raise in this
        # fire-and-forget task): fall back to now. The brake also rejects a future ts as stale.
        try:
            ts = float(at) if at is not None else _t.time()
        except (TypeError, ValueError):
            ts = _t.time()
        reading = {"arousal": reduced["arousal"], "valence": reduced["valence"],
                   "confidence": reduced["confidence"], "ts": ts}
        pool = self._graph.pool
        owner = self.effective_owner()
        try:
            person_ref = await relationships.canonical_person_ref(pool, owner_agent=owner, ref=person_ref)
        except Exception:  # noqa: BLE001 — fail-open to the raw ref
            pass
        await self._safe("record_affect", relationships.record_affect(
            pool, owner_agent=owner, person_ref=person_ref, reading=reading,
            ewma_alpha=config.settings.companion_affect_ewma_alpha,      # §13 phase 2: medium baseline (brake)
            long_alpha=config.settings.companion_affect_long_alpha))     # §13.6: slow baseline (check-in trend)

    async def _maybe_mint_relate(self, intent) -> None:
        """Mint a `relate` utterance for a due relational-thread concern (companion C2 — the 'return'
        half). Best-effort and no-op unless `companion_outreach_enabled` AND the fired intent names a
        `relational_thread` concern carrying a thread id + person (a diffuse cadence firing has no
        thread → no outreach). The thread id + person ride the relate's substance so the C2b return
        path resolves the right thread + discharges `social` on reciprocation; the agent's persona
        voice (one voice, §3) + this person's `warmth` (per-relationship temperament) + current
        closeness (`intimacy_level`) ride along so the warmth/persona composer stays in character.
        (The candor stance + intimacy-pacing knob are C4 — not carried here.)

        C3 adds the anti-clinginess gate before minting: a substance bar (§2.3 — even a fresh
        relationship never gets an empty ping), a cadence rhythm check (don't break the person's
        rhythm), and a presence-budget/initiative worth check (worth = relational_value −
        effective_cost). On a successful mint it records the outreach on the Relationship (raise the
        presence cost × modality weight, stamp the contact time).
        """
        if not config.settings.companion_outreach_enabled or self._graph is None or intent is None:
            return
        target = (intent.context or {}).get('target') or {}
        if target.get('kind') != 'relational_thread':
            return
        ref = target.get('ref') or {}
        tid = ref.get('thread_id')
        person_ref = ref.get('person_ref')
        if not tid or not person_ref:
            return
        # Dedup (mirrors _maybe_mint_ask): a relational_thread concern is resolve_on_action=False and
        # persists until reciprocation, so it would re-fire each cooldown. Skip when a relate for this
        # thread is already outstanding (pending or delivered) — the ONE open relate carries the hook.
        try:
            dup = await self._graph.pool.fetchval(
                "SELECT 1 FROM symbol_pending_utterances WHERE speech_act='relate' "
                "AND status IN ('pending','delivering','delivered') "   # incl. in-flight lease (T085)
                "AND substance->>'thread_id' = $1 LIMIT 1", str(tid))
        except Exception:                          # a lookup hiccup must not block a genuine relate
            dup = None
        if dup:
            return
        from nmem_sym import relationships, relational_budget as rb
        from datetime import datetime, timezone
        pool = self._graph.pool
        owner = self.effective_owner()
        # Canonicalise to the person's stable identity (person:<id> via alias) up front, so EVERY
        # downstream use keys the same person: the Relationship read/write, the streak ops, AND the
        # relate's addressee (recipient_name below) — which is what the voice ChannelSink matches
        # against the on-call speaker. No-op until the voice-identity layer has seeded an alias.
        person_ref = await relationships.canonical_person_ref(pool, owner_agent=owner, ref=person_ref)
        rel = await relationships.get_relationship(
            pool, owner_agent=owner, person_ref=person_ref)
        # ── C3 presence-budget / cadence / reciprocity gate (anti-clinginess, §2.3/§2.6/§4b/§4c) ──
        # A fresh relationship faces NO cost/cadence penalty (cost 0, no rhythm to violate) — but it
        # still clears the substance bar: a trivial thread is remembered, not proactively pinged about
        # (§2.3 substance-over-pinging). These mechanics are enforced numerically so "back off fast" is
        # arithmetic, not a prompt (§7).
        now = datetime.now(timezone.utc)
        now_s = now.timestamp()
        recovery = config.settings.companion_cost_recovery_rate
        recip = rel.reciprocation_ewma if rel is not None else 0.0
        # relational_value = THIS thread's own pressure (≈ its salience), which the arbiter stamps on
        # the fired target — NOT intent.pressure (the aggregate winner total), so a low-salience thread
        # can't ride other threads' pressure through the worth gate. Fall back to the aggregate if a
        # target carries no per-concern pressure.
        rv = target.get('pressure')
        if rv is None:
            rv = getattr(intent, "pressure", 0.0)
        relational_value = min(1.0, max(0.0, rv or 0.0))
        # substance-over-pinging (§2.3): never reach out about a thread below the substance bar — the
        # one gate that applies even to a brand-new relationship (an empty "hey" is never worth it).
        if relational_value < config.settings.companion_outreach_substance_threshold:
            return
        # cadence rhythm gate: don't break the person's rhythm — only bites once there IS a prior
        # contact (a never-contacted relationship has no rhythm to violate).
        prev_contact_s = self._epoch_seconds(rel.last_contact_at) if rel is not None else None
        if prev_contact_s is not None:
            interval = rb.effective_interval(config.settings.companion_baseline_cadence, recip)
            # C3b graceful backoff (opt-in): lengthen the rhythm for a chronic non-responder by the
            # LIVE length of the current unreciprocated streak (now − streak_start = the actual elapsed
            # unaddressed time, §4c), capped so the companion stays gently reachable; any reply to a
            # relate clears the streak → baseline. No runaway: the gate's LHS (now − last_contact) grows
            # at rate 1 while the multiplier's span grows at rate ≤ steepness < 1 and is hard-capped, so
            # the interval always converges and fires. Immune to the per-thread relate dedup (it keys off
            # elapsed TIME, not a send count) — though the dedup still gates same-thread re-outreach, so
            # this mainly paces a MULTI-thread person's aggregate proactive contact (see the config note).
            if config.settings.drives_contract_social:
                streak_s = (rel.metadata or {}).get('unreciprocated_since') if rel is not None else None
                span = (now_s - float(streak_s)) if streak_s is not None else 0.0
                interval *= rb.backoff_multiplier(
                    span, rb.baseline_interval(config.settings.companion_baseline_cadence),
                    config.settings.companion_backoff_steepness)
            if (now_s - prev_contact_s) < interval:
                return                               # too soon — respect the (backed-off) cadence (§2.2)
        # Attunement whether-now brake (§2.5/§13): if we have a FRESH prosody reading of this person that
        # says a bad moment (distress = high arousal + negative valence, or agitation = very high arousal),
        # scale the worth DOWN — don't intrude on stress/focus. SUPPRESS-ONLY (whether ∈ [0,1], §13.6: the
        # generative raise is phase 2, on the learned signal). Flag off / no reading / STALE reading (older
        # than companion_prosody_ttl_seconds) → whether = 1.0 (byte-identical). It modulates the timing/
        # presence band (the worth gate), NOT the substance bar above (band A stays intrinsic to the thread).
        whether = 1.0
        attune_read_neg = None       # raw bad-moment magnitude at send (for outcome-grounded learning)
        if config.settings.companion_attunement_enabled and rel is not None and rel.affect:
            aff = rel.affect
            ats = aff.get("ts")
            try:
                # Fresh = within the TTL AND not from the future: a ts ahead of now (clock skew, or a
                # wrong-unit stamp e.g. milliseconds) would otherwise read as permanently "fresh" and
                # brake forever — so a future ts (beyond a small skew allowance) is treated as stale too.
                age = now_s - float(ats)
                fresh = -_PROSODY_FUTURE_SKEW_S <= age <= config.settings.companion_prosody_ttl_seconds
            except (TypeError, ValueError):
                fresh = False
            if fresh:
                from nmem_sym import attunement
                # §13.3 phase 2: once the per-person baseline is trusted (enough samples), read the
                # DEVIATION below THEIR norm rather than absolute valence (a gruff/flat voice isn't
                # distress). To avoid a hard cliff at the trust threshold, the baseline's WEIGHT ramps in
                # from 0 (at trust → still absolute, continuous with below-trust) to 1 (at 2×trust → full
                # deviation). Compares against ewma_valence_prev (the norm EXCLUDING this reading, so a dip
                # isn't measured against a baseline already pulled toward it). Kill switch:
                # companion_affect_deviation_enabled False → stay absolute even when trusted.
                baseline_valence = None
                if config.settings.companion_affect_deviation_enabled:
                    trust = max(1, int(config.settings.companion_affect_trust_samples))
                    try:
                        samples = int(aff.get("samples", 0))
                        if samples >= trust:
                            w = min(1.0, (samples - trust) / float(trust))   # 0 at trust → 1 at 2×trust
                            baseline_valence = float(aff.get("ewma_valence_prev")) * w
                    except (TypeError, ValueError):
                        baseline_valence = None
                ar, va, cf = aff.get("arousal", 0.3), aff.get("valence", 0.0), aff.get("confidence", 0.0)
                # §13 outcome-grounded learning: the RAW bad-moment magnitude — the brake read at unit
                # sensitivity, INDEPENDENT of the learned efficacy/config sensitivity — so the learning
                # signal reflects "how bad we read the moment", not the (learned) response to it, and can't
                # lock in.
                raw_read_neg = 1.0 - attunement.whether_now(ar, va, cf, 1.0, baseline_valence=baseline_valence)
                # Apply + stamp the learned efficacy ONLY when learning is enabled — so the kill switch
                # (companion_attune_learning_enabled=False) truly restores the CONFIGURED sensitivity for
                # everyone (a stored multiplier is ignored, not frozen in — review HIGH), and stored bytes
                # stay byte-identical when off.
                efficacy = 1.0
                if config.settings.companion_attune_learning_enabled:
                    try:
                        efficacy = float(aff.get("brake_efficacy", 1.0))
                    except (TypeError, ValueError):
                        efficacy = 1.0
                    # Stamp a MEANINGFUL read for the reception to learn from — but NOT for a check-in:
                    # a `checkin:` relate is DESIGNED to fire during a downturn, so a warm reply means the
                    # CARE landed, not that the moment-read was wrong; letting it teach the brake would
                    # invert the signal (review). So check-in receptions never touch brake_efficacy.
                    if raw_read_neg >= attunement._EFFICACY_MIN_READ and not str(tid).startswith("checkin:"):
                        attune_read_neg = round(raw_read_neg, 4)
                sensitivity = config.settings.companion_attunement_sensitivity * efficacy
                whether = attunement.whether_now(ar, va, cf, sensitivity, baseline_valence=baseline_valence)
        # presence-budget + initiative-balance worth gate: worth = relational_value − effective_cost.
        cost_age = self._epoch_seconds(rel.contact_cost_at) if rel is not None else None
        elapsed = (now_s - cost_age) if cost_age is not None else 0.0
        stored_cost = rel.contact_cost if rel is not None else 0.0
        eff_cost = rb.effective_cost(stored_cost, elapsed, recovery, recip)
        if not rb.may_initiate(relational_value * whether, eff_cost, config.settings.companion_initiative_balance):
            return                                   # cost too high / balance human-led / bad moment → hold (§4c)
        temper = (rel.temperament if rel is not None else {}) or {}
        summary = (target.get('activation') or target.get('description') or "").strip()
        from .pending import consider_utterance
        embedder = getattr(self._graph, "_embedder", None)
        backends = getattr(self._graph, "vllm_backends", None) or config.settings.vllm_backends
        model = getattr(self._graph, "vllm_model", None) or config.settings.vllm_model
        # Modality (§4e): the configured outreach lane (companion_outreach_modality) — 'voice' makes the
        # relate incur the higher companion_voice_cost_multiplier presence cost (a spoken interjection is
        # more intrusive); anything else is 'text' (the cost floor). Channel selection itself is the host
        # RoutingSink's job (by recipient_kind); this only weights the presence budget at mint.
        modality = "voice" if config.settings.companion_outreach_modality == "voice" else "text"
        payload = {
            # source = the drive attribution, so the return loop's `drive:<name>` discharge relieves
            # `social` on reciprocation (record_comms_response step 4); the human-readable hook lives
            # in thread_summary. action_type marks it a relate for the comms-value EWMA.
            "source": "drive:social",
            "action_type": "relate",
            "person_ref": person_ref,
            "recipient_name": person_ref,
            "thread_id": tid,
            "thread_summary": summary,
            "modality": modality,
            # composer context: the agent's ONE persona voice (global), this person's warmth
            # (per-relationship temperament snapshot), and current closeness (gates disclosure).
            "persona": config.settings.companion_persona,
            "warmth": temper.get("companion_warmth_intensity"),
            # candor stance (§2.9, C4): the composer clamps it at the candor floor (never pure flattery).
            "candor": temper.get("companion_candor_vs_affirmation"),
            "intimacy_level": float(rel.intimacy_level) if rel is not None else 0.0,
        }
        # Phase 2 polish: carry the BROADER relationship — the person's OTHER open personal threads — so
        # the outreach reads like it's from someone who knows the whole person, not just the one hook that
        # fired. From `rel` already in scope (no extra read); gated with the relationship-surfacing switch;
        # excludes the fired thread + task obligations; byte-identical when there's nothing else to add.
        if config.settings.companion_relationship_in_prompt_enabled and rel is not None:
            others = []
            for _t in (rel.open_threads or []):
                if not isinstance(_t, dict) or _t.get("status") != "open":
                    continue
                _tid = str(_t.get("id") or "")
                if _tid == tid or _tid.startswith("commit:"):   # skip the fired thread + imposed tasks
                    continue
                _s = str(_t.get("summary") or "").strip()
                if _s:
                    others.append(_s)
            if others:
                payload["relationship_context"] = "; ".join(others[:3])
        # §13.6 generative: a `checkin:` thread is a care check-in prompted by a sustained affect decline
        # (not a remembered hook) → the composer uses a gentle, non-presumptuous framing. Set ONLY when
        # true, so an ordinary C2 relate's persisted substance is byte-identical to pre-§13 (review).
        if str(tid).startswith("checkin:"):
            payload["checkin"] = True
        # §13 learning: carry the raw bad-moment read so the reception (record_comms_response →
        # _integrate_relate_reciprocation) can update this person's brake_efficacy. Set only when learning
        # is on AND the read was meaningful AND this isn't a check-in (see the brake block); absent
        # otherwise → byte-identical substance.
        if attune_read_neg is not None:
            payload["attune_read_neg"] = attune_read_neg
        result = await consider_utterance(
            pool, payload, embedder=embedder, llm=(backends, model),
            speech_act="relate", recipient_kind="human", expects="none",
        )
        # Record the outreach on the Relationship (C3): raise the presence cost (× modality weight)
        # and stamp the contact time — only once a relate was actually persisted (a relevance-dropped
        # / failed row is NOT a contact). Re-read the cost HERE, after the (potentially slow, LLM-bound)
        # compose, so the rise composes on the freshest stored value: a warm-reply refund that landed
        # during the compose is preserved, not clobbered by a rise built on the pre-compose snapshot.
        # (The residual read→write gap is tiny; the table is best-effort / not concurrency-hardened —
        # see relationships.py — and a lost update is a bounded, self-healing cost error, never a crash.)
        if not (result and result.get("stored")):
            return
        mult = config.settings.companion_voice_cost_multiplier if modality == "voice" else 1.0
        fresh = await relationships.get_relationship(pool, owner_agent=owner, person_ref=person_ref)
        fresh_cost = fresh.contact_cost if fresh is not None else stored_cost
        fresh_age = self._epoch_seconds(fresh.contact_cost_at) if fresh is not None else cost_age
        fresh_elapsed = (now_s - fresh_age) if fresh_age is not None else 0.0
        decayed = rb.decay_cost(fresh_cost, fresh_elapsed, recovery)
        new_cost = rb.rise_cost(decayed, config.settings.companion_contact_cost, mult)
        await relationships.upsert_relationship(
            pool, owner_agent=owner, person_ref=person_ref,
            contact_cost=new_cost, contact_cost_at=now, last_contact_at=now)
        # C3b graceful backoff (opt-in): anchor the unreciprocated streak at this outreach (set-if-absent,
        # so it stays pinned to the FIRST outreach of the streak). The upsert above created/updated the
        # row, so the streak UPDATE has a row to hit. Cleared on any reply (_integrate_relate_reciprocation).
        if config.settings.drives_contract_social:
            await self._safe("social_streak_start", relationships.start_unreciprocated_streak(
                pool, owner_agent=owner, person_ref=person_ref, at_epoch=now_s))

    async def _maybe_mint_ask(self, intent) -> None:
        """Mint an ASK utterance for an outward-seeking curiosity concern (slice 3a). Best-effort
        and no-op unless `ask_human_enabled` AND the fired intent names a curiosity_signal concern
        carrying a signal id (the routing that gets here only fires for `needs_outward` uncertainty
        concerns). The signal id rides the ASK's substance so the slice-3b return path can
        resolve_curiosity + discharge the uncertainty."""
        if not config.settings.ask_human_enabled or self._graph is None or intent is None:
            return
        target = (intent.context or {}).get('target') or {}
        if target.get('kind') != 'curiosity_signal':
            return
        sid = (target.get('ref') or {}).get('curiosity_signal_id')
        if sid is None:
            return
        # Dedup (codex): the acting guard prevents per-tick duplicates, but it releases after
        # drives_acting_timeout_s (and resets on restart) while `needs_outward` is re-derived every
        # sync as long as the curiosity signal stays pending in nmem (it only resolves on answer).
        # So a long-unanswered ASK would re-mint each cycle. Skip when an ASK for this signal is
        # already outstanding (pending or delivered); the ONE open ask carries the gap.
        try:
            dup = await self._graph.pool.fetchval(
                "SELECT 1 FROM symbol_pending_utterances WHERE speech_act='ask' "
                "AND status IN ('pending','delivering','delivered') "   # incl. in-flight lease (T085)
                "AND substance->>'curiosity_signal_id' = $1 LIMIT 1", str(sid))
        except Exception:                          # a lookup hiccup must not block a genuine ask
            dup = None
        if dup:
            return
        gap = (target.get('activation') or target.get('description') or "").strip()
        from .pending import consider_utterance
        embedder = getattr(self._graph, "_embedder", None)
        backends = getattr(self._graph, "vllm_backends", None) or config.settings.vllm_backends
        model = getattr(self._graph, "vllm_model", None) or config.settings.vllm_model
        payload = {
            "source": gap[:80] or "an open question",
            "action_type": "ask",
            "gap": gap,
            "curiosity_signal_id": sid,
            "uncertainty": round(intent.pressure, 3) if intent else None,
        }
        await consider_utterance(
            self._graph.pool, payload, embedder=embedder, llm=(backends, model),
            speech_act="ask", recipient_kind="human", expects="answer",
        )

    # ── Error isolation ─────────────────────────────────────

    async def _safe(self, name: str, coro) -> bool:
        """Run a coroutine with crash isolation. Never raises.

        Returns True on success, False if the coroutine raised (callers that
        need to know — e.g. drive-intent dispatch — inspect this so a swallowed
        failure isn't mistaken for success). On failure, increments both the
        aggregate `errors` counter (for backwards compatibility) and the
        per-subsystem `errors_by_subsystem` bucket.
        """
        try:
            await coro
            return True
        except Exception:
            self._stats.errors += 1
            self._stats.errors_by_subsystem[name] = (
                self._stats.errors_by_subsystem.get(name, 0) + 1
            )
            self._stats.last_error_at = datetime.now(timezone.utc)
            log.warning("SymbolBridge.%s failed", name, exc_info=True)
            return False

    async def _relay_to_memory(self, name: str, kind: str, obl_id: int,
                               data: dict) -> None:
        """Relay an obligation lifecycle/execution event up to nmem, if attached.

        Unlike ``_safe(name, coro)``, this constructs the call *inside* the
        try, so even a host whose ``record_obligation_event`` raises
        synchronously (not just from the awaited coroutine) can't break the
        tick loop. No-op when no memory is attached or it lacks the hook.
        """
        if self._memory is None or not hasattr(self._memory, "record_obligation_event"):
            return
        try:
            await self._memory.record_obligation_event(kind, obl_id, data)
        except Exception:
            self._stats.errors += 1
            self._stats.errors_by_subsystem[name] = (
                self._stats.errors_by_subsystem.get(name, 0) + 1
            )
            self._stats.last_error_at = datetime.now(timezone.utc)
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
        self._stats.last_extraction_at = datetime.now(timezone.utc)
        await viz_emit('extraction.triple', {
            'source_id': entry_id, 'target_id': 0, 'edge_id': 0,
            'source_label': f'LTM#{entry_id}', 'edge_type': 'extracted_from',
            'target_label': '',
        })
        log.debug("Bridge: extracted triples for LTM entry %d", entry_id)

    # ── Consolidation hooks ─────────────────────────────────

    def _should_run_global(self, static_flag: bool) -> bool:
        """Keeper gate for a graph-global maintenance hook (B-ii). When an is_keeper callable is
        set (shared_world), only the live keeper runs; a broken check fails CLOSED (a contributor
        must never run global loops on a flaky signal). is_keeper=None → the static config flag =
        today's behavior (isolated/legacy, byte-identical)."""
        if self._is_keeper is not None:
            try:
                return bool(self._is_keeper())
            except Exception as e:  # noqa: BLE001 — fail closed
                log.warning("is_keeper() check failed (→ skip global maintenance): %s", e)
                return False
        return static_flag

    def _keeper_permits_global(self) -> bool:
        """May this process do graph-global WORK right now? Guards the work functions
        (`_do_cluster`/`_do_dreamstate`) so NO trigger — nightly, full-cycle, OR drive-pressure
        (`_handle_drive_intent`/verify call `_do_dreamstate` directly, bypassing the hook gates) —
        runs graph-global maintenance on a contributor. No static-flag fallback: `is_keeper=None`
        → True (isolated/legacy; the caller already decided via the flag/drive). Fails CLOSED."""
        if self._is_keeper is None:
            return True
        try:
            return bool(self._is_keeper())
        except Exception as e:  # noqa: BLE001 — fail closed
            log.warning("is_keeper() check failed (→ skip global maintenance): %s", e)
            return False

    async def _handle_full_cycle(self) -> None:
        """Run entity resolution clustering during consolidation."""
        if not self._should_run_global(self._config.cluster_on_full_cycle):
            return
        await self._safe("cluster", self._do_cluster())

    async def _do_cluster(self) -> None:
        # B-ii: a contributor never clusters the shared graph, via ANY trigger.
        if not self._keeper_permits_global():
            return
        self._stats.clusters_run += 1
        # Pass last consolidation time for incremental clustering —
        # only compare new nodes vs existing, not all-pairs.
        since = None
        if self._memory is not None:
            since = getattr(self._memory.consolidation, '_last_full_cycle', None)
        # Periodic full rescan (investigation-dedup-analogy-waste.md, Fix 1):
        # incremental seeding gives each node exactly one clustering look — the
        # cycle it is born — so variants that arrive later or fall outside a
        # dense node's top-K neighbors are never paired. Every Nth full cycle,
        # force since=None so every node is re-seeded against the whole graph.
        every = config.settings.cluster_full_rescan_every
        if every > 0 and self._stats.clusters_run % every == 0:
            log.info(
                "Bridge: forcing full clustering rescan (run #%d, every=%d)",
                self._stats.clusters_run, every,
            )
            since = None
        await self._graph.cluster(since=since)
        self._stats.last_cluster_at = datetime.now(timezone.utc)
        log.debug("Bridge: clustering completed")

    async def _handle_nightly(self) -> None:
        """Run dreamstate and emit curiosity signals for hypotheses.

        B-ii: this hook drives the ENTIRE graph-global dreamstate cycle — dreamstate_once()
        (hypotheses + hole-bridging + hebbian) AND every post-dreamstate plugin hook (prediction,
        analogy, schema, self-model, edge-promote). Gating here gates all of it to the keeper."""
        if not self._should_run_global(self._config.dreamstate_on_nightly):
            return
        await self._safe("dreamstate", self._do_dreamstate())

    async def run_dreamstate_cycle(self) -> dict:
        """Run one FULL dreamstate cycle and report what it did. This is the PUBLIC entry for an
        operator/ops trigger: unlike a raw ``DreamstateScheduler.run_once()`` on the graph (which
        self-organizes but stops there), this runs the bridge wrapper (:meth:`_do_dreamstate`) so new
        hypotheses ALSO emit curiosity signals back to nmem — the full act->learn->get-curious loop.
        Returns ``{ran, curiosity_signals_emitted}`` for THIS cycle — ``ran`` is False when the
        keeper gate skips it (a shared-graph contributor), and ``curiosity_signals_emitted`` is the
        per-cycle delta."""
        emitted = await self._do_dreamstate()
        return {"ran": emitted is not None, "curiosity_signals_emitted": emitted or 0}

    async def _refresh_maturity_node_count(self) -> None:
        """§7.3b: refresh the maturity schedule's graph-size cache from the live node count, on the
        slow cadence driven by tick_drives. Separate from the dreamstate baseline so a shared-graph
        contributor (which never runs dreamstate) still sees its graph grow. On a transient query
        error, PRESERVE the last good maturity count — do NOT fall back to _count_symbol_nodes()'s
        dreamstate baseline (0 for a contributor), which would revert the developmental schedule."""
        try:
            self._maturity_node_count = int(await self._graph.pool.fetchval(
                "SELECT count(*) FROM symbol_nodes WHERE NOT archived") or 0)
        except Exception:  # noqa: BLE001
            log.debug("maturity node-count refresh failed; keeping last value %d",
                      self._maturity_node_count, exc_info=True)

    async def _count_symbol_nodes(self) -> int:
        """Current graph node count. Fail-safe to the last known value so a transient count error
        neither triggers nor blocks the backlog dreamstate."""
        try:
            return int(await self._graph.pool.fetchval(
                "SELECT count(*) FROM symbol_nodes WHERE NOT archived") or 0)
        except Exception:  # noqa: BLE001
            return self._last_dream_node_count

    async def _maybe_dreamstate_on_growth(self) -> None:
        """Young-agent self-sustain: run a full dreamstate cycle once ``dream_node_backlog`` NEW nodes
        have accreted since the last one. Off when the knob is 0. This is the trigger that lets an
        agent which never builds coherence pressure still dream (and get curious) as it grows —
        graph→hypotheses→curiosity→new-goal — without the coherence gate or a fixed clock."""
        base = self._config.dream_node_backlog
        if base <= 0:
            return   # master switch off
        current = await self._count_symbol_nodes()
        # The active-node count is NOT monotonic — full-cycle clustering merges/archives nodes and
        # pruning removes them, so `current` can DROP below the baseline. Rebaseline on a drop so the
        # backlog delta can't go negative and silently suppress dreaming; genuinely new growth from
        # the reduced baseline still triggers (merged nodes are consolidated, not new material).
        if current < self._last_dream_node_count:
            self._last_dream_node_count = current
        # Maturity-scale: a LARGER graph dreams only after proportionally more growth, so the
        # dreamstate cost-rate (cost grows with graph size) stays ~constant instead of churning at a
        # fixed small threshold. `base` is the young-agent floor.
        threshold = max(base, int(current * self._config.dream_node_backlog_fraction))
        if current - self._last_dream_node_count >= threshold:
            await self._do_dreamstate()   # resets _last_dream_node_count on completion

    async def _maybe_dreamstate_on_time(self) -> None:
        """Chronos (Phase 2): consolidation from ACCUMULATED PRESSURE, not a schedule. When the
        consolidation pressure (time since the last dream) reaches its interval, run a dreamstate —
        the same entry the coherence drive and the midnight cron use. ``_do_dreamstate`` stamps
        ``note_consolidation`` (before the work), which discharges the pressure so this fires ONCE and
        resets. An in-process cooldown bounds re-attempts if the keeper gate skips the run (a shared-
        graph contributor never dreams, so its pressure would otherwise re-trigger every tick).
        Default OFF (behaviour); the midnight cron remains a backstop until this is proven."""
        ch = getattr(self, "_chronos", None)
        if ch is None or not config.settings.chronos_consolidation_enabled:
            return
        import time as _t
        interval = config.settings.chronos_consolidation_interval_s
        now = _t.time()
        # Phase 4b: the reflection oscillator gently shortens/lengthens the interval (reflection-peak →
        # consolidate/reflect sooner). Bounded ±k; only when behaviour coupling is on.
        if config.settings.chronos_behaviour_enabled:
            interval = ch.effective_consolidation_interval(interval, now)
        if not ch.consolidation_due(now, interval):
            return
        mono = _t.monotonic()
        if mono - getattr(self, "_last_time_dream_mono", 0.0) < min(interval, 3600.0):
            return   # bound re-attempts (keeper-skipped / slow path) to at most hourly
        self._last_time_dream_mono = mono
        base = ch._consolidation_baseline() or now
        log.info("Chronos: consolidation pressure reached threshold (%.1fh since last) → dreamstate",
                 (now - base) / 3600.0)
        await self._do_dreamstate()

    async def _maybe_reflect(self) -> None:
        """Active Reflection (Integrated Agency KI-2): when reflection pressure (time-since-last-
        reflection) is due, reflect on the agent's OWN reasoning history and fold grounded, DAMPED
        self-observations into the store. Runs IN the tick (like dreamstate — deliberately NO new
        asyncio task, so nothing can leak), bounded by a monotonic cooldown, and stamps the reflection
        landmark BEFORE the (bounded, ~6-hourly) LLM call so the pressure discharges + persists even if
        the call is slow or the process dies. Inert unless reflection_enabled. Fail-open."""
        ch = getattr(self, "_chronos", None)
        if ch is None or not config.settings.reflection_enabled:
            return
        import time as _t
        interval = config.settings.reflection_interval_s
        now = _t.time()
        if not ch.reflection_due(now, interval):
            return
        mono = _t.monotonic()
        if mono - getattr(self, "_last_reflect_mono", 0.0) < min(interval, 3600.0):
            return   # bound re-attempts to at most hourly (e.g. if the LLM path keeps failing)
        self._last_reflect_mono = mono
        try:
            ch.note_reflection()                          # discharge the pressure + persist immediately
            await ch.flush(self._graph.pool, force=True)
        except Exception:  # noqa: BLE001
            pass
        backends = getattr(self._graph, "vllm_backends", None) or config.settings.vllm_backends
        model = getattr(self._graph, "vllm_model", None) or config.settings.vllm_model
        if not backends or not model:
            return
        affect = None
        try:
            affect = self._drive_state_prose()            # internal state as prose (never raw scalars)
        except Exception:  # noqa: BLE001
            affect = None
        embedder = getattr(self._graph, "_embedder", None) or getattr(self._graph, "embedder", None)
        try:
            from nmem_sym import reflection
            n = await reflection.reflect(self._graph.pool, self.effective_owner(),
                                         backends, model, affect=affect, embedder=embedder)
            if n:
                log.info("[reflection] recorded %d self-observation(s) for %s", n, self.effective_owner())
        except Exception as e:  # noqa: BLE001 — reflection must never break the tick
            log.debug("reflection run failed: %s", e)
        # Phase 2.1b / 2.3b / 2.4a: close the DELIBERATION loop — judge recent pending surface, modulate AND
        # guard influences against the record and resolve them (scores apply only when
        # reflection_learning_enabled; else shadow). Fires when ANY deliberation rung is on. Fail-open.
        if (config.settings.reflection_surface_enabled or config.settings.reflection_modulate_enabled
                or config.settings.reflection_guard_enabled or config.settings.reflection_guard_thrash_enabled):
            try:
                from nmem_sym import reflection
                r = await reflection.resolve_surface_influences(
                    self._graph.pool, self.effective_owner(), backends, model,
                    isolated=self._is_isolated())
                if r:
                    log.info("[reflection] resolved %d deliberation influence(s) for %s", r,
                             self.effective_owner())
            except Exception as e:  # noqa: BLE001
                log.debug("surface-influence resolve failed: %s", e)
        # Phase 2.2 Probe: autonomously pick unstable-middle hunches + design falsification probes. Propose-
        # only unless reflection_probe_execute (rollout: review the proposals first). Fail-open.
        if config.settings.reflection_probe_enabled:
            try:
                from nmem_sym import reflection
                p = await reflection.run_probe_cycle(
                    self._graph.pool, self.effective_owner(), backends, model, embedder=embedder)
                if p:
                    log.info("[reflection] proposed %d probe(s) for %s", p, self.effective_owner())
            except Exception as e:  # noqa: BLE001
                log.debug("probe cycle failed: %s", e)
            # Phase 2.2a': EXECUTE open LOW-interference probes and close the loop (belief moves only when
            # reflection_learning_enabled; else shadow). HARD GATE: a high-interference probe is never auto-run.
            if config.settings.reflection_probe_execute:
                try:
                    from nmem_sym import reflection
                    x = await reflection.run_probe_execution(
                        self._graph.pool, self.effective_owner(), backends, model, embedder=embedder)
                    if x:
                        log.info("[reflection] executed %d probe(s) for %s", x, self.effective_owner())
                except Exception as e:  # noqa: BLE001
                    log.debug("probe execution failed: %s", e)
        # Phase 2.3 Modulate (off-path producer): derive + store a bespoke corrective strategy for each
        # integrated approach-bearing hunch, so the hot path can later inject it. Inert until the decision-
        # time injection lands. Own gate; fail-open.
        if config.settings.reflection_modulate_enabled:
            try:
                from nmem_sym import reflection
                m = await reflection.derive_corrective_strategies(
                    self._graph.pool, self.effective_owner(), backends, model)
                if m:
                    log.info("[reflection] derived %d corrective strateg(ies) for %s", m,
                             self.effective_owner())
            except Exception as e:  # noqa: BLE001
                log.debug("modulate strategy derivation failed: %s", e)
        # Phase 2.5a Consolidation (the capstone): graduate a validated hunch+strategy (accurate AND
        # efficacious) into a durable procedure. SHADOW (learning off) logs the proposed consolidations and
        # mints nothing; learning on mints + retires the proposition. Own gate; fail-open.
        if config.settings.reflection_consolidate_enabled:
            try:
                from nmem_sym import reflection
                embedder = getattr(self._graph, "_embedder", None) or getattr(self._graph, "embedder", None)
                c = await reflection.consolidate_validated_hunches(
                    self._graph.pool, self.effective_owner(), embedder=embedder,
                    mint_enabled=bool(config.settings.reflection_consolidate_mint_enabled))
                if c:
                    log.info("[reflection] consolidated %d hunch(es) into procedures for %s", c,
                             self.effective_owner())
            except Exception as e:  # noqa: BLE001
                log.debug("consolidation failed: %s", e)

    async def _do_dreamstate(self, target: dict | None = None) -> int | None:
        # B-ii: a contributor never runs dreamstate on the shared graph — this also catches the
        # DRIVE-triggered paths (_handle_drive_intent / verify) that call here directly, past the
        # _handle_nightly hook gate. is_keeper=None → proceeds (isolated/legacy).
        # Returns the INVOCATION-LOCAL curiosity-emit count (None when the keeper gate skips the run),
        # so a caller reports a correct per-cycle count even if another cycle overlaps.
        if not self._keeper_permits_global():
            return None
        if target:
            # 0.8.0: coherence concern targeting a specific contradiction. The
            # dreamstate cycle already reconciles the graph; we log the specific
            # referent so the run is attributable. (Focused reconciliation of a
            # single edge pair is a Phase-3 refinement.)
            log.info("Drive dreamstate (targeted): %s", target.get('description'))
        self._stats.dreamstate_runs += 1
        self._stats.last_dreamstate_at = datetime.now(timezone.utc)
        # Chronos: mark the consolidation clock (time-since-dream). Phase 2 reads this to drive a
        # consolidation_pressure; Phase 1 surfaces it in the TEMPORAL SELF readout. Fail-open.
        _ch = getattr(self, "_chronos", None)
        if _ch is not None:
            try:
                _ch.note_consolidation()
                # Make the consolidation event durable IMMEDIATELY (force past the debounce): a
                # completed dream is a real, infrequent (~18h) landmark — it should survive a crash in
                # the next 60s rather than replaying pressure from the next activation.
                await _ch.flush(self._graph.pool, force=True)
            except Exception:  # noqa: BLE001
                pass
        stats = await self._graph.dreamstate_once()
        log.info(
            "Bridge dreamstate: %d hypotheses, %d holes bridged, %d hebbian, %.1fs",
            stats.hypotheses_stored, stats.holes_bridged,
            stats.hebbian_shortcuts_created, stats.duration_seconds,
        )

        emitted = 0
        if stats.hypotheses_stored > 0 and self._config.emit_curiosity_for_hypotheses:
            emitted = await self._emit_hypothesis_curiosity()
        # NB: episode consolidation (Slice D) runs inside the dreamstate scheduler cycle
        # (dreamstate.py), which self._graph.dreamstate_once() above already invokes — so
        # the coherence→dreamstate drive path is the pressure-driven trigger without a
        # second sweep here.

        # Stage A failure post-mortem: distil undistilled failing episodes into
        # symbol_failures lessons (why it failed / how to recover / how to avoid).
        # Graph-independent, gain-budgeted, best-effort. Flag-gated at the call site
        # (off = byte-identical — the step is never entered).
        if config.settings.postmortem_mode != "off":
            await self._safe("postmortem_distillation", self._run_postmortem_distillation())

        # 0.6.0 Stage A: dual-write journal entries for new hypotheses,
        # then refresh consolidation tier on the existing pending set.
        # Both are best-effort — failures don't impact the cycle.
        if stats.hypotheses_stored > 0:
            await self._safe("hypothesis_journal_dual_write",
                             self._dual_write_hypothesis_journals())
        await self._safe("hypothesis_journal_tier_refresh",
                         self._refresh_journal_tiers())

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
        # ANY dreamstate resets the backlog tracker → the next backlog trigger counts only NEW growth.
        self._last_dream_node_count = await self._count_symbol_nodes()
        return emitted

    async def _run_postmortem_distillation(self) -> None:
        """Stage A: run the failure post-mortem distiller over undistilled failing episodes
        (postmortem.distill_failures). Graph-independent + best-effort + gain-budgeted (skips
        low-yield cycles). Self-gating: no-op unless postmortem_mode is canary/active and a
        backend + embedder are available."""
        if config.settings.postmortem_mode == "off":
            return
        backends = getattr(self._graph, "vllm_backends", None) or config.settings.vllm_backends
        model = getattr(self._graph, "vllm_model", None) or config.settings.vllm_model
        embedder = (getattr(self._graph, "embedder", None)
                    or getattr(self._graph, "_embedder", None))
        if not backends or embedder is None:
            return
        try:
            timeout_s = getattr(self._config, "llm_reasoning_timeout_ms", 8000) / 1000
        except Exception:  # noqa: BLE001
            timeout_s = 8.0
        from nmem_sym import postmortem
        from nmem_sym.gain_budget import record_op_outcome, should_run_op
        # T042: on a SHARED graph only the KEEPER runs dreamstate (contributors early-return at the
        # keeper gate), so distilling only the keeper's OWN owner means a contributor's failures are
        # never post-mortemed by anyone. Distil for EVERY owner that currently has undistilled
        # failing episodes — per-owner gain-budget key + per-owner lesson attribution preserved.
        #   • real owner (effective_owner truthy): enumerate the distinct owners with pending
        #     failures (ORDER BY owner_agent → a stable list so the rotation below is fair). On a
        #     SOLO appliance this is just [effective_owner] → byte-identical to the old single-owner
        #     pass; on a hive it also covers the contributors.
        #   • anonymous/legacy agent (effective_owner == ''): keep the old all-undistilled pass
        #     (agent_id='' → _SELECT_UNDISTILLED_SQL), byte-identical, with the same empty-owner key.
        owner = self.effective_owner()
        if owner:
            try:
                owner_rows = await self._graph.pool.fetch(
                    "SELECT DISTINCT owner_agent FROM symbol_episodes "
                    "WHERE status IN ('failure', 'error') AND postmortem_at IS NULL "
                    "AND owner_agent IS NOT NULL AND owner_agent <> '' "
                    "ORDER BY owner_agent")
                owners = [r["owner_agent"] for r in owner_rows]
            except Exception as e:  # noqa: BLE001 — additive read; fail-open to self
                log.debug("postmortem: owner enumeration failed (fail-open to self): %s", e)
                owners = [owner]
        else:
            owners = [""]  # legacy/anonymous single-agent: all-undistilled pass (byte-identical)

        # Bound the per-cycle LLM cost: distil at most _POSTMORTEM_MAX_OWNERS_PER_CYCLE owners per
        # cycle, with fair rotation over the (stable, ORDER BY'd) owner list. Per-owner gain-budgeting
        # throttles LOW-yield owners, but it does NOT cap warm-up (the first ~3 measured runs run
        # unconditionally) or a HIGH-yield owner (which runs every cycle), so on a large hive an
        # uncapped loop would serialize N full distill passes per keeper cycle. Rotation re-checks
        # every owner within ceil(N/cap) cycles; solo/anonymous (len ≤ cap) is untouched
        # (byte-identical). Same fair-rotation idea as T090's tracked re-scan.
        if len(owners) > _POSTMORTEM_MAX_OWNERS_PER_CYCLE:
            cur = getattr(self, "_postmortem_owner_cursor", 0) % len(owners)
            window = owners[cur:cur + _POSTMORTEM_MAX_OWNERS_PER_CYCLE]
            if len(window) < _POSTMORTEM_MAX_OWNERS_PER_CYCLE:   # wrap the tail around to the head
                window = window + owners[:_POSTMORTEM_MAX_OWNERS_PER_CYCLE - len(window)]
            self._postmortem_owner_cursor = cur + len(window)
            owners = window
        else:
            self._postmortem_owner_cursor = 0

        for owner_id in owners:
            op = f"postmortem_distillation:{owner_id}"
            if await should_run_op(self._graph.pool, op):
                result = await postmortem.distill_failures(
                    self._graph.pool, embedder, backends=backends, model=model,
                    agent_id=owner_id, mode=config.settings.postmortem_mode,
                    timeout_s=timeout_s)
                await record_op_outcome(self._graph.pool, op,
                                        ran=True, yield_count=float(result.get("distilled", 0)))
            else:
                await record_op_outcome(self._graph.pool, op, ran=False)

    async def _goal_relevance(self, text: str) -> float:
        """business_impact for a curiosity signal = how relevant it is to the agent's STANDING
        objectives (external goals carry an objective_embedding). Curiosity aligned with the agent's
        PURPOSE presses harder, so the drive arbiter balances inward-vs-world by relevance and the
        balance emerges per-agent — no fixed ratio (#2, "pressures not ratios"). Objectives-weighted
        (stable purpose), NOT the churning active-goal set. Off, no text/embedder, no objectives, or
        any error → flat 0.5 (byte-identical to the previous hardcoded value), so a missing signal
        never SUPPRESSES curiosity."""
        if not self._config.curiosity_business_impact_from_goals:
            return 0.5
        embedder = getattr(self._graph, "_embedder", None)
        if not text or embedder is None:
            return 0.5
        try:
            emb = embedder.embed(text)
            # Scope to THIS agent's own objectives (owner_agent = effective_owner) — on a shared/hive
            # graph, unscoped would weight curiosity by OTHER agents' goals (codex P2). Mirrors the
            # goals.py owner guard: a real owner filters strictly (the startup owner-normalizer has
            # already folded this isolated agent's legacy ''/NULL rows onto effective_owner, so nothing
            # is missed, and a hive DB never folds another agent's '' rows); a truly anonymous agent
            # (effective_owner == '') passes NULL → legacy unscoped, byte-identical. No objectives for
            # this owner → MIN over empty → NULL → the documented 0.5 fallback.
            owner = self.effective_owner() or None
            sim = await self._graph.pool.fetchval(
                "SELECT 1 - MIN(objective_embedding <=> $1::vector) "
                "FROM symbol_goals "
                "WHERE source_type = 'external' AND objective_embedding IS NOT NULL "
                "AND ($2::text IS NULL OR owner_agent = $2)",
                json.dumps(emb), owner,  # vector bind matches hypothesis.py:1189
            )
            return max(0.0, min(1.0, float(sim))) if sim is not None else 0.5
        except Exception:
            log.debug("_goal_relevance failed; defaulting business_impact=0.5", exc_info=True)
            return 0.5

    async def _emit_hypothesis_curiosity(self) -> int:
        """Read recent hypotheses and emit curiosity signals back to nmem. Returns the number emitted
        THIS call (invocation-local — so a caller reports a correct per-cycle count)."""
        if not self._memory or not hasattr(self._memory, 'cognitive'):
            return 0

        emitted = 0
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
                    # nmem-sym is THIS agent's inference layer, not a second correspondent — see
                    # api.memory_agent_id. The literal is kept only as the anonymous fallback.
                    source_agent=self.effective_owner() or "nmem-sym",
                    trigger_type="graph_hypothesis",
                    summary=row["description"],
                    novelty_score=row["novelty_score"],
                    uncertainty_score=1.0 - (row["plausibility"] or 0),
                    conflict_score=0.0,
                    business_impact=await self._goal_relevance(row["description"]),
                )
                self._stats.curiosity_signals_emitted += 1
                emitted += 1
                self._stats.last_curiosity_emit_at = datetime.now(timezone.utc)
                await viz_emit('bridge.curiosity', {
                    'hypothesis_id': row['id'],
                    'description': row['description'],
                    'novelty_score': float(row['novelty_score'] or 0),
                })
                log.debug("Bridge: emitted curiosity for hypothesis #%d", row["id"])
            except Exception:
                log.warning("Bridge: failed to emit curiosity for hypothesis #%d",
                            row["id"], exc_info=True)
        return emitted

    # ── 0.6.0 Stage A: Journal dual-write + tier refresh ────

    async def _dual_write_hypothesis_journals(self) -> int:
        """Write nmem journal entries for hypotheses that don't have one yet.

        Each stored hypothesis gets a journal entry tagged with its id and
        source. The journal entry's natural consolidation path (decay /
        promote to LTM) then drives importance-aware TTL via the tier
        refresh below — this is the "let the substrate decide importance"
        design (user-locked Q4).

        No-op when the memory bridge isn't wired or when journal dual-write
        is disabled in config. Failures are logged but never propagate;
        a missing journal entry is a degraded mode, not a hypothesis loss.

        Called from _do_dreamstate after hypotheses are stored, and from
        graph.hypothesize() for question-driven hypotheses (Stage E).

        Returns the number of journal entries written.
        """
        if not config.settings.hypothesis_journal_dual_write:
            return 0
        if not self._memory or not hasattr(self._memory, "journal"):
            return 0

        pool = self._graph.pool
        try:
            rows = await pool.fetch(
                """
                SELECT id, description, hypothesis_type, surprise_source,
                       seed_query
                FROM symbol_hypotheses
                WHERE journal_entry_id IS NULL
                  AND status = 'speculative'
                ORDER BY created_at ASC
                LIMIT 50
                """,
            )
        except Exception:
            log.warning("Bridge: journal dual-write fetch failed", exc_info=True)
            return 0

        written = 0
        for row in rows:
            description = row["description"] or ""
            if not description:
                continue
            source = self._classify_hypothesis_source(row)
            try:
                entry = await self._memory.journal.add(
                    agent_id=self.effective_owner() or "nmem-sym",
                    entry_type="hypothesis",
                    title=description[:120],
                    content=description,
                    tags=[f"hypothesis:{row['hypothesis_type']}", f"source:{source}"],
                    record_type="judgment",
                    grounding="inferred",
                    compress=False,
                )
                journal_id = getattr(entry, "id", None)
                if journal_id is None:
                    continue
                await pool.execute(
                    """
                    UPDATE symbol_hypotheses
                    SET journal_entry_id = $1,
                        journal_consolidation_tier = 'journal'
                    WHERE id = $2
                    """,
                    journal_id, row["id"],
                )
                written += 1
            except Exception:
                log.warning("Bridge: journal dual-write failed for hypothesis #%d",
                            row["id"], exc_info=True)

        if written:
            log.info("Bridge: wrote %d journal entries for new hypotheses", written)
        return written

    @staticmethod
    def _classify_hypothesis_source(row: dict) -> str:
        """Map a hypothesis row to its provenance tag for the journal entry.

        'question_seeded' when seed_query is populated AND surprise_source
        is empty. 'surprise_triggered' when surprise_source is non-null
        (abductive lineage). 'dreamstate' for the autonomous nightly path.
        Defaults to 'dreamstate' on any ambiguity — least-surprising tag
        for analytics consumers.
        """
        if row.get("surprise_source"):
            return "surprise_triggered"
        if row.get("seed_query"):
            return "question_seeded"
        return "dreamstate"

    async def _refresh_journal_tiers(self) -> int:
        """Update journal_consolidation_tier for pending hypotheses.

        Queries nmem for the current tier of each journal entry and writes
        it back to symbol_hypotheses. This is what makes the "journal
        decay = soft refutation" lifecycle work (user-locked Q4 + Q2).

        Requires the nmem-side Memory.get_entry_tier() readback API. Until
        that ships, this method is a no-op — logged once at debug and the
        column stays at whatever tier the dual-write recorded at creation.

        No-op when memory bridge isn't wired or HYPOTHESIS_JOURNAL_DUAL_WRITE
        is disabled. Failures are swallowed defensively.

        Returns the number of rows updated.
        """
        if not config.settings.hypothesis_journal_dual_write:
            return 0
        if not self._memory:
            return 0
        get_tier = getattr(self._memory, "get_entry_tier", None)
        if not callable(get_tier):
            # nmem readback API not present on this consumer's version.
            # Stage A ships with graceful degradation per the 0.6.0 plan;
            # rerun once the nmem prerequisite lands.
            log.debug(
                "Bridge: Memory.get_entry_tier unavailable — skipping "
                "journal tier refresh. Update nmem to enable importance-"
                "aware hypothesis TTL."
            )
            return 0

        pool = self._graph.pool
        try:
            rows = await pool.fetch(
                """
                SELECT id, journal_entry_id, journal_consolidation_tier
                FROM symbol_hypotheses
                WHERE journal_entry_id IS NOT NULL
                  AND status = 'speculative'
                """,
            )
        except Exception:
            log.warning("Bridge: tier refresh fetch failed", exc_info=True)
            return 0

        updated = 0
        for row in rows:
            try:
                # MUST use the same expression as the journal write above: a readback under a
                # different key is the write≠read split effective_owner() exists to prevent.
                tier_result = await get_tier(agent_id=self.effective_owner() or "nmem-sym",
                                             entry_id=row["journal_entry_id"])
            except Exception:
                log.debug("Bridge: tier readback failed for journal entry %d",
                          row["journal_entry_id"], exc_info=True)
                continue
            # Tolerate both shapes the prerequisite PR might land in:
            # (tier_name, entry) tuple, or bare tier_name string.
            if isinstance(tier_result, tuple):
                tier_name = tier_result[0] if tier_result else None
            else:
                tier_name = tier_result
            if not tier_name:
                tier_name = "archived"
            if tier_name == row["journal_consolidation_tier"]:
                continue
            try:
                await pool.execute(
                    """
                    UPDATE symbol_hypotheses
                    SET journal_consolidation_tier = $1
                    WHERE id = $2
                    """,
                    tier_name, row["id"],
                )
                updated += 1
            except Exception:
                log.warning("Bridge: tier writeback failed for hypothesis #%d",
                            row["id"], exc_info=True)

        if updated:
            log.info("Bridge: refreshed journal tier for %d hypotheses", updated)
        return updated

    # ── 0.6.0 Stage E: Question-driven hypothesis API ────────

    async def hypothesize_for_query(
        self,
        question: str,
        query_id: str | None = None,
        *,
        shapes: list[str] | None = None,
        max_per_shape: int = 3,
    ) -> list[dict]:
        """Generate hypotheses for a host-application query.

        Calls SymbolGraph.hypothesize() under the hood and surfaces the
        results back through the existing curiosity channel tagged
        with query_id, so the host can correlate them with the
        originating user question. Also triggers journal dual-write
        immediately so the orphan-decay clock starts.

        Args:
            question: User question to seed generation.
            query_id: Optional host-side identifier for correlation.
                Carried as `query_id` on the curiosity payload.
            shapes / max_per_shape: Forwarded to SymbolGraph.hypothesize.

        Returns a list of dicts (serialised candidates) suitable for
        the host application to render in its UI.
        """
        candidates = await self._graph.hypothesize(
            question, shapes=shapes, max_per_shape=max_per_shape, store=True,
        )
        if not candidates:
            return []

        # Trigger the dual-write now so journal entries land before
        # the next nightly cycle. Source classification is automatic —
        # seed_query is populated and surprise_source is empty, so
        # _classify_hypothesis_source returns 'question_seeded'.
        await self._safe("question_journal_dual_write",
                         self._dual_write_hypothesis_journals())

        # Surface back through the curiosity channel so the host
        # application sees the new hypotheses in the same place it
        # gets autonomous curiosity signals.
        if self._memory and hasattr(self._memory, "cognitive"):
            for c in candidates:
                try:
                    await self._memory.cognitive.emit_curiosity(
                        source_agent=self.effective_owner() or "nmem-sym",
                        trigger_type="question_seeded",
                        summary=c.description,
                        novelty_score=c.novelty_score,
                        uncertainty_score=1.0 - (c.plausibility or 0),
                        conflict_score=0.0,
                        business_impact=await self._goal_relevance(c.description),
                    )
                except Exception:
                    log.debug("hypothesize_for_query: curiosity emit failed",
                              exc_info=True)

        # Serialise for the host. Keep the shape stable so consumers
        # don't have to track HypothesisCandidate's internal layout.
        return [
            {
                "hypothesis_type": c.hypothesis_type,
                "description": c.description,
                "mechanism": c.mechanism,
                "test": c.test_description,
                "plausibility": c.plausibility,
                "confidence": c.confidence,
                "surprise_level": c.surprise_level,
                "query_id": query_id,
            }
            for c in candidates
        ]

    # ── Search augmentation (manual, not automatic) ─────────

    async def _trajectory_seed_ids(self, limit: int = 8) -> list[int]:
        """T13x active memory: node-ids the CURRENT TRAJECTORY points at — the outcome
        nodes of the agent's open predictions (what it's expecting) + its most recent
        event nodes (what it just did) — so per-turn activation spreads from where it is
        GOING, not only from the incoming query. Bounded + fail-open (each read degrades
        to nothing independently)."""
        ids: list[int] = []
        try:
            rows = await self._graph.pool.fetch(
                """SELECT outcome_node_id AS id FROM symbol_predictions
                   WHERE status = 'pending' AND outcome_node_id IS NOT NULL
                   ORDER BY confidence DESC NULLS LAST LIMIT $1""",
                limit,
            )
            ids.extend(r["id"] for r in rows)
        except Exception as e:  # noqa: BLE001
            log.debug("trajectory seeds (predictions) read failed: %s", e)
        try:
            rows = await self._graph.pool.fetch(
                """SELECT id FROM symbol_nodes
                   WHERE node_type = 'event' AND NOT archived
                   ORDER BY created_at DESC LIMIT $1""",
                limit,
            )
            ids.extend(r["id"] for r in rows)
        except Exception as e:  # noqa: BLE001
            log.debug("trajectory seeds (events) read failed: %s", e)
        seen: set = set()
        out: list[int] = []
        for i in ids:
            if i is not None and i not in seen:
                seen.add(i)
                out.append(int(i))
        return out

    async def augment_search(
        self, query: str, turn_id: str | None = None, agent_id: str | None = None
    ) -> str:
        """Activate the symbol graph and return context string.

        Callers append this to their prompt alongside nmem results.
        Returns empty string if augmentation is disabled or fails.

        When hypotheses exist whose path nodes overlap with the activated
        subgraph, the most plausible ones are appended. This surfaces
        speculative graph inferences (e.g. "X may relate to Y via ...")
        alongside the activated factual context.

        ``turn_id`` is an opaque, host-minted per-turn correlation id (NOT an LLM
        concept). When supplied and ``surfacing_ledger_enabled`` is set, one cheap
        ledger row records which hypotheses/edges were surfaced this turn, so a
        later grounded outcome can be credited back to them (Phase 1 credit
        assignment). ``agent_id`` overrides the bridge's own scope for the row.
        """
        # Owner-scope normalization is triggered from the universal retrieval entry too,
        # so it runs before the first owner-scoped read even when drives are OFF (P2:
        # tick_drives alone would skip it). Once-per-process + isolated-only; near-free
        # after the first run; never raises.
        await self._maybe_normalize_owner_scope()
        if not self._config.search_augmentation:
            return ""

        surfacing_meta: dict = {}
        analogy_surfacing_meta: dict = {}
        try:
            # T003/T004: let the current affect steer retrieval breadth (the graph's emotion gate
            # applies it, bounded, only in 'active'; None/off → byte-identical).
            # T13x active memory: seed activation from the TRAJECTORY (open-prediction outcomes +
            # recent events), not just the query text, so retrieval follows where the agent is
            # going. Gated on trajectory_seeded_activation → None (byte-identical) when off.
            extra_seeds = (await self._trajectory_seed_ids()
                           if config.settings.trajectory_seeded_activation else None)
            result = await self._graph.activate(
                query, emotion=self._retrieval_emotion(), extra_seed_ids=extra_seeds)
            if not result.activated_nodes:
                return ""

            context = self._graph.format_context(
                result,
                min_activation=self._config.search_min_activation,
                max_symbols=self._config.search_max_symbols,
            )

            # T13x path context: surface the top causal/temporal PATHS through the activated
            # subgraph ("X --causes--> Y --prevents--> Z") — the reasoning chains the flat
            # concept list drops. Gated on path_context_enabled; pure over the result; only
            # paths carrying causal/temporal reasoning render.
            if config.settings.path_context_enabled:
                try:
                    from nmem_sym.activation import render_reasoning_paths
                    path_ctx = render_reasoning_paths(result)
                    if path_ctx:
                        context = f"{context}\n\n{path_ctx}" if context else path_ctx
                except Exception as e:  # noqa: BLE001 — path context is additive, never a blocker
                    log.debug("path-context render failed (fail-open): %s", e)

            # Relational active actuator (§14.4): in ACTIVE mode, focus the ENRICHMENT
            # surfacers (C1–C4) on the situated attended set (relationships promoted,
            # novelty quota protected). Factual recall (format_context above), the situated
            # canary, and the surfacing ledger deliberately stay on the TRUE activation —
            # so the engagement evidence is never biased by the actuator (no circularity).
            # Non-active / any error → returns result.activated_nodes unchanged.
            #
            # LIVE A/B eval (§14.4 outcome proof): when relational_ab_eval_enabled, assign this
            # firing an arm by a stable hash of turn_id ('active' vs 'off', ~50/50, interleaved
            # so it doesn't confound with drift), record it, and override the actuator. Off → None
            # (normal behavior). The recorded arm joins to the ledger outcome by turn_id.
            ab_arm = self._relational_ab_arm(turn_id)
            if ab_arm is not None:
                await self._safe("relational_ab_record",
                                 self._record_relational_ab_arm(turn_id, ab_arm, agent_id))
            attended_nodes = await self._apply_relational_attention(
                result.activated_nodes, arm_override=ab_arm)

            # ── C1: surface hypotheses overlapping activated nodes ──
            if config.settings.hypotheses_enabled:
                hypothesis_context, hyp_meta = await self._surface_hypotheses(attended_nodes)
                if hypothesis_context:
                    context = f"{context}\n\n{hypothesis_context}" if context else hypothesis_context
                if hyp_meta:
                    surfacing_meta = hyp_meta

            # ── C2: surface structural patterns (schemas) ──
            if config.settings.schemas_enabled:
                schema_context = await self._surface_schemas(attended_nodes)
                if schema_context:
                    context = f"{context}\n\n{schema_context}" if context else schema_context

            # ── C3: surface analogies ──
            if config.settings.analogy_enabled:
                analogy_context, analogy_meta = await self._surface_analogies(attended_nodes)
                if analogy_context:
                    context = f"{context}\n\n{analogy_context}" if context else analogy_context
                if analogy_meta:
                    analogy_surfacing_meta = analogy_meta

            # ── C4: surface self-model context ──
            if config.settings.self_model_enabled:
                self_context = await self._surface_self_model(attended_nodes)
                if self_context:
                    context = f"{context}\n\n{self_context}" if context else self_context

            # ── C5: surface matching procedures ──
            if config.settings.procedures_enabled:
                proc_context = await self._surface_procedures(result, query)
                if proc_context:
                    context = f"{context}\n\n{proc_context}" if context else proc_context

            # ── C6: surface active goals ──
            if config.settings.goals_enabled:
                goal_context = await self._surface_goals(result, query)
                if goal_context:
                    context = f"{context}\n\n{goal_context}" if context else goal_context

            # ── C7: surface analogous prior failures (Slice D+, negative transfer) ──
            if config.settings.failure_memory_enabled:
                failure_context = await self._surface_analogous_failures(query)
                if failure_context:
                    context = f"{context}\n\n{failure_context}" if context else failure_context

            # ── C8: surface capability self-assessment (Slice D+, metacognition) ──
            if config.settings.self_capability_enabled:
                cap_context = await self._surface_capability_assessment()
                if cap_context:
                    context = f"{context}\n\n{cap_context}" if context else cap_context

            # ── C9: surface portable strategies (Slice D+, cross-task transfer) ──
            if config.settings.strategy_memory_enabled:
                strat_context = await self._surface_strategies()
                if strat_context:
                    context = f"{context}\n\n{strat_context}" if context else strat_context

            # ── C10: situated relational canary (§14.8) — CONTEXT-CONDITIONED, canary-only ──
            # Projects the relational self onto THIS situation (the activated nodes) and logs
            # the would-boost; applies nothing. The foundation for the active apply path: it
            # must read the situated stance, never the global one. Self-gated + fail-open.
            await self._relational_situated_canary(result.activated_nodes)

            # Phase 1 — participation ledger. The per-turn surfaced set a later outcome is
            # credited against. Two kinds, both keyed to turn_id: 'activation' = the edges the
            # spreading activation actually traversed this turn (works on any populated graph —
            # no dreamstate/hypotheses needed, so the self-improvement loop runs on a young
            # agent), and 'hypothesis' = the C1 surfaced hypotheses when they exist. Cheap
            # INSERTs of already-in-hand data; flag-gated + fail-open.
            if turn_id and config.settings.surfacing_ledger_enabled:
                act_node_ids = sorted({int(n.id) for n in result.activated_nodes})
                # traversed_edge_ids only captures edges that crossed a node's activation
                # threshold — thin on a young/sparse graph (and seeds have none). Also credit the
                # INDUCED SUBGRAPH: edges among the activated nodes — the structural neighborhood
                # that fired this turn — so the loop has real edges to reinforce as the graph grows.
                act_edges = {int(e) for e in (result.traversed_edge_ids or [])}
                if len(act_node_ids) >= 2:
                    try:
                        erows = await self._graph.pool.fetch(
                            "SELECT id FROM symbol_edges "
                            "WHERE source_id = ANY($1::bigint[]) AND target_id = ANY($1::bigint[])",
                            act_node_ids)
                        act_edges.update(int(r["id"]) for r in erows)
                    except Exception:
                        log.debug("activation induced-edge query failed", exc_info=True)
                if act_edges:
                    await self._write_surfacing_ledger(
                        turn_id, agent_id, "activation",
                        {"edge_ids": sorted(act_edges), "node_ids": act_node_ids})
                if surfacing_meta:
                    await self._write_surfacing_ledger(turn_id, agent_id, "hypothesis", surfacing_meta)
                if analogy_surfacing_meta:
                    # T068: a separate 'analogy' row carries the surfaced analogy ids; the echo
                    # pass confirms the ones the answer used on a positively-graded turn.
                    await self._write_surfacing_ledger(turn_id, agent_id, "analogy", analogy_surfacing_meta)

            self._stats.search_augmentations += 1
            self._stats.last_search_augment_at = datetime.now(timezone.utc)
            return context
        except Exception:
            log.warning("Bridge: search augmentation failed", exc_info=True)
            return ""

    async def _write_surfacing_ledger(
        self, turn_id: str, agent_id: str | None, surface_kind: str, meta: dict
    ) -> None:
        """Record which surfaced edges/hypotheses were returned this turn so a later
        outcome can be credited back to them (Phase 1). Fully fail-open — a ledger
        write must never disturb a live turn."""
        try:
            import json
            aid = agent_id if agent_id is not None else (self.effective_owner())
            await self._graph.pool.execute(
                """
                INSERT INTO symbol_surfacing_ledger
                    (turn_id, agent_id, surface_kind, hypothesis_ids, edge_ids, node_ids, rank_scores, analogy_ids)
                VALUES ($1, $2, $3, $4::jsonb, $5::jsonb, $6::jsonb, $7::jsonb, $8::jsonb)
                """,
                turn_id, aid, surface_kind,
                json.dumps(meta.get("hypothesis_ids", [])),
                json.dumps(meta.get("edge_ids", [])),
                json.dumps(meta.get("node_ids", [])),
                json.dumps(meta.get("rank_scores", {})),
                json.dumps(meta.get("analogy_ids", [])),
            )
        except Exception:
            log.warning("Bridge: surfacing-ledger write failed", exc_info=True)

    async def _surface_capability_assessment(self) -> str:
        """Metacognitive self-assessment block (Slice D+): known strengths/weaknesses +
        unfamiliar capabilities ('test rather than assume'). Best-effort; '' on error."""
        try:
            from nmem_sym.capability import format_capability_context
            # G1 (§23.6): read scoped to match the now owner-scoped write path.
            return await format_capability_context(
                self._graph.pool, agent_id=self.effective_owner())
        except Exception:  # noqa: BLE001 — additive context, never a blocker
            return ""

    async def _surface_strategies(self) -> str:
        """Portable-strategy block (Slice D+): proven meta-patterns that transfer across
        tasks, so the proposer can reuse a way-of-approaching-things. Best-effort; '' on error."""
        try:
            from nmem_sym.strategy import format_strategy_context
            return await format_strategy_context(self._graph.pool)
        except Exception:  # noqa: BLE001 — additive context, never a blocker
            return ""

    async def _surface_analogous_failures(self, query: str) -> str:
        """Surface prior failures analogous to the query — negative-transfer protection:
        'this looks like something that failed before; here's why / how to recover / avoid'.
        Best-effort: '' if the graph has no embedder, the store is empty, or on error."""
        embedder = getattr(self._graph, "embedder", None) or getattr(self._graph, "_embedder", None)
        if embedder is None:
            return ""
        try:
            from nmem_sym.failures import find_analogous_failures
            # Read under the SAME owner the raw write + distillation use (T035) — else recall
            # reads the '' partition and never surfaces this agent's distilled lessons.
            failures = await find_analogous_failures(
                self._graph.pool, embedder, query, agent_id=self.effective_owner())
        except Exception:  # noqa: BLE001 — additive context, never a blocker
            return ""
        if not failures:
            return ""
        lines = ["## Analogous past failures (avoid repeating / recover)"]
        for f in failures:
            line = f"- ⚠️ {f.failure_signature} (seen {f.seen_count}x)"
            if f.recovery_action:
                line += f" → recover: {f.recovery_action}"
            elif f.preventative_rule:
                line += f" → avoid: {f.preventative_rule}"
            lines.append(line)
        return "\n".join(lines)

    async def _surface_self_model(self, activated_nodes) -> str:
        """Return self-model assessments relevant to the activated subgraph."""
        if not activated_nodes:
            return ""
        try:
            from nmem_sym.self_model import format_self_context
            node_ids = [n.id for n in activated_nodes]
            return await format_self_context(self._graph.pool, node_ids)
        except Exception as e:
            log.warning("Self-model surfacing failed: %s", e)
            return ""

    async def _relational_situated_canary(self, activated_nodes) -> None:
        """Situated relational canary (design §14.8): project the grounded relational
        stance onto the CURRENTLY-ACTIVATED nodes (the situation) and LOG the
        context-conditioned directive — applies NOTHING.

        This is the canary for the ACTIVE apply path, and it reads the SITUATED stance,
        never the global one: you carry into a moment only the relationships that moment
        makes live (you relate to your child unlike a colleague because the situation
        selects the relationship). The current activation is that situation. Logs on
        state CHANGE only (the empty situation — no relationship live this turn — is the
        common case and dedups after its first line). Never raises."""
        import asyncio
        try:
            from nmem_sym import relational_surface as rs
            if rs.mode() == "off" or not activated_nodes:
                return
            ids = sorted({int(n.id) for n in activated_nodes})
            # Bound the read: this runs on the hot retrieval path, so a stalled query or a
            # lock wait must NOT delay a search that already has its context (codex P2 —
            # mirrors the drive-tick canary's deadline). Diagnostics never block cognition.
            directive = await asyncio.wait_for(
                rs.situated_directive_for(
                    self._graph.pool, owner_agent=self.effective_owner(), active_node_ids=ids),
                timeout=3.0)
            boost_shape = tuple(sorted((nid, round(b, 2))
                                       for nid, b in directive.attention_boost.items()))
            key = (directive.input_state, boost_shape)
            if key == getattr(self, "_last_relational_situated_key", None):
                return
            self._last_relational_situated_key = key
            log.info(
                "[relational situated canary] input=%s live=%s | would_boost=%s | provenance=%s",
                directive.input_state,
                [(it.label or it.counterpart_ref, round(rs._clamp01(it.strength), 2))
                 for it in directive.oriented_around[:5]],
                {nid: b for nid, b in list(directive.attention_boost.items())[:8]},
                directive.provenance,
            )
        except Exception:  # noqa: BLE001 — canary is diagnostics only; never surface into cognition
            log.debug("relational situated canary failed (non-fatal)", exc_info=True)

    @staticmethod
    def _relational_ab_arm(turn_id):
        """LIVE A/B arm for one augment_search firing, or None when the eval is off / no
        turn_id / the actuator isn't in production mode. Deterministic + balanced: a stable
        SHA-1 hash of turn_id → 'active' (even) or 'off' (odd), ~50/50. Deterministic so the
        same turn always maps to the same arm (reproducible; the recorded arm and the join
        stay consistent even across a restart).

        Gated on global mode == 'active' (codex): the arms must compare REAL active vs off.
        If global mode is off/canary, situated_directive_for() returns a disabled (empty-boost)
        directive, so an 'active' arm would measure truncation-WITHOUT-boost — a different
        intervention than production active. So the A/B only runs where the actuator is live."""
        if not turn_id or not getattr(config.settings, "relational_ab_eval_enabled", False):
            return None
        from nmem_sym import relational_surface as rs
        if rs.mode() != "active":
            return None
        import hashlib
        h = int(hashlib.sha1(str(turn_id).encode("utf-8")).hexdigest(), 16)
        return "active" if (h & 1) == 0 else "off"

    async def _record_relational_ab_arm(self, turn_id, arm, agent_id=None):
        """Record this firing's A/B arm (owner, turn_id, arm) so analysis can join it to the
        surfacing-ledger outcome by turn_id. Best-effort; idempotent on (owner, turn_id).

        Owner key MUST match _write_surfacing_ledger's exactly — an explicit ``agent_id=''``
        is preserved (NOT folded onto effective_owner), else the report's (owner,turn_id) join
        would drop those outcomes (codex)."""
        owner = agent_id if agent_id is not None else self.effective_owner()
        pool = self._graph.pool
        await pool.execute(RELATIONAL_AB_ARM_TABLE_SQL)   # lazy ensure (cheap, IF NOT EXISTS)
        await pool.execute(
            "INSERT INTO relational_ab_arm (owner_agent, turn_id, arm) VALUES ($1,$2,$3) "
            "ON CONFLICT (owner_agent, turn_id) DO NOTHING",
            owner, str(turn_id), arm)

    async def _apply_relational_attention(self, activated_nodes, arm_override=None):
        """Active actuator (design §14.4): in ACTIVE mode, FOCUS the enrichment surfacers
        on the top-K attended nodes — situated relationships promoted by the boost, with a
        reserved quota protecting competitive novel/under-explored nodes so the boost can't
        erode the novelty budget (the eval-validated `select_attended`).

        Returns the node list to hand the C1–C4 surfacers. In off/canary mode, or on ANY
        error, returns ``activated_nodes`` unchanged (byte-identical, fail-open). The
        caller keeps the TRUE activation for factual recall, the situated canary, and the
        surfacing ledger — so the evidence that feeds the engagement producer stays
        unbiased and this actuator cannot create a ledger-mediated circularity.

        ``arm_override`` (LIVE A/B eval, §14.4 outcome proof) forces this firing's mode:
        'active' runs the actuator, 'off' returns the true activation (the pre-actuator
        baseline) even when the global mode is 'active'. None → use the global rs.mode().
        The override wins so a per-turn arm can measure active-vs-off outcomes; everything
        downstream is identical to the corresponding non-eval mode."""
        import asyncio
        try:
            from nmem_sym import relational_surface as rs
            effective_mode = arm_override if arm_override in ("active", "off") else rs.mode()
            if effective_mode != "active" or not activated_nodes:
                return activated_nodes
            k, quota = rs.attend_params()
            if k <= 0 or len(activated_nodes) <= k:
                return activated_nodes                      # nothing to focus
            ids = [int(n.id) for n in activated_nodes]

            async def _compute():
                directive = await rs.situated_directive_for(
                    self._graph.pool, owner_agent=self.effective_owner(), active_node_ids=ids)
                # Fail-open: a stance-read ERROR must NOT truncate context to K with an empty
                # boost (that would suppress relevant enrichment on a relational-store blip) —
                # return None so the caller keeps the full activated set (codex).
                if directive.input_state == "error":
                    return None
                # Rank base = SALIENCE (a persisted node property) so the offline novelty gate
                # replays the SAME ranking the live actuator uses — the quota only protects
                # nodes competitive in the base ranking, so eval and live must share it (codex).
                # novelty = bottom-quartile lifetime activation_count among this turn's nodes.
                rows = await self._graph.pool.fetch(
                    "SELECT id, salience, activation_count FROM symbol_nodes WHERE id = ANY($1::bigint[])", ids)
                return directive, rows

            # ONE deadline over BOTH reads — factual context is already in hand, so a stalled
            # query or lock wait here must never delay the search (codex).
            got = await asyncio.wait_for(_compute(), timeout=3.0)
            if got is None:
                return activated_nodes
            directive, rows = got
            # T092: an ACTIVE directive whose attention_boost is EMPTY means no relationship bears on
            # this turn's nodes — zero relational signal. Focusing anyway would truncate the activation
            # to K and re-rank it on pure base salience, silently shrinking enrichment for a NON-
            # relational reason (contradicting "inert until beliefs form"). Keep the full activation.
            if not (directive.attention_boost or {}):
                return activated_nodes
            sal = {int(r["id"]): float(r["salience"] or 0.0) for r in rows}
            ac = {int(r["id"]): int(r["activation_count"] or 0) for r in rows}
            counts = sorted(ac.values())
            cut = counts[max(0, min(len(counts) - 1, int(len(counts) * 0.25)))] if counts else 0
            cands = [rs.AttendCandidate(node_id=int(n.id), base=sal.get(int(n.id), 0.0),
                                        novel=ac.get(int(n.id), 0) <= cut) for n in activated_nodes]
            attended = rs.select_attended(cands, directive.attention_boost or {}, k=k, novelty_quota=quota)
            if not attended:
                return activated_nodes
            # Focus enrichment to the attended set (deterministic order preserved).
            focused = [n for n in activated_nodes if int(n.id) in attended]
            if not focused:
                return activated_nodes
            # Observability: the relational self is now CAUSAL — surface that it acted
            # (throttled ~60s so it can't spam), with how many relationships it promoted.
            import time
            _now = time.monotonic()
            if _now - getattr(self, "_last_attn_log_ts", 0.0) > 60.0:
                self._last_attn_log_ts = _now
                boost = directive.attention_boost or {}
                promoted = sum(1 for n in focused if int(n.id) in boost)
                log.info("[relational active] focused %d→%d activated nodes "
                         "(%d boosted relationships, novelty_quota=%d)",
                         len(activated_nodes), len(focused), promoted, quota)
            return focused
        except Exception:  # noqa: BLE001 — actuator must never break retrieval
            log.debug("relational attention apply failed (non-fatal)", exc_info=True)
            return activated_nodes

    async def _surface_procedures(self, result, query: str) -> str:
        """Return procedures matching the query for context injection."""
        try:
            from nmem_sym.procedural import find_matching_procedures, format_procedure_context
            query_emb = await self._graph.aembed(query)
            procedures = await find_matching_procedures(
                self._graph.pool, query_emb, limit=3,
            )
            return format_procedure_context(procedures)
        except Exception as e:
            log.warning("Procedure surfacing failed: %s", e)
            return ""

    async def _surface_goals(self, result, query: str) -> str:
        """Return active goals relevant to the query."""
        try:
            from nmem_sym.goals import find_active_goals, format_goal_context
            query_emb = await self._graph.aembed(query)
            goals = await find_active_goals(
                self._graph.pool, query_emb, limit=3, owner_agent=self.effective_owner(),
            )
            return format_goal_context(goals)
        except Exception as e:
            log.warning("Goal surfacing failed: %s", e)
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
            log.warning("Schema surfacing failed: %s", e)
            return ""

    async def _surface_analogies(self, activated_nodes) -> tuple[str, dict]:
        """Return analogies where source or target overlaps activated subgraph.

        Returns ``(context_text, meta)`` where ``meta`` carries the surfaced
        ``analogy_ids`` for the participation ledger (T068 usage-grounded
        confirmation — the echo pass later confirms the ones the answer used on a
        positive turn). Returns ``("", {})`` when nothing relevant surfaces."""
        if not activated_nodes:
            return "", {}

        try:
            from nmem_sym.analogy import get_analogies_for_nodes
            pool = self._graph.pool
            node_ids = [n.id for n in activated_nodes]
            analogies = await get_analogies_for_nodes(pool, node_ids)

            if not analogies:
                return "", {}

            # Only the rendered top-5 are actually placed in the reasoning context, so only
            # those can be "used" — the ledger records exactly that set.
            shown = analogies[:5]

            # Resolve labels for readable output
            all_node_ids = set()
            for a in shown:
                all_node_ids.update(a['source_nodes'])
                all_node_ids.update(a['target_nodes'])

            rows = await pool.fetch(
                "SELECT id, label FROM symbol_nodes WHERE id = ANY($1::bigint[])",
                list(all_node_ids),
            )
            labels = {r['id']: r['label'] for r in rows}

            lines = ["=== Analogies ==="]
            for a in shown:
                src = "→".join(labels.get(nid, '?') for nid in a['source_nodes'][:3])
                tgt = "→".join(labels.get(nid, '?') for nid in a['target_nodes'][:3])
                lines.append(f"• [Analogy: {src} ~ {tgt} (score={a['overall_score']:.2f})]")
            meta = {"analogy_ids": [int(a['id']) for a in shown]}
            return "\n".join(lines), meta

        except Exception as e:
            log.warning("Analogy surfacing failed: %s", e)
            return "", {}

    async def _surface_hypotheses(self, activated_nodes) -> tuple[str, dict]:
        """Return top hypotheses whose path_nodes overlap activated subgraph.

        Picks up to 5 hypotheses ranked by confidence × path-overlap ratio.
        Returns ``(context_text, meta)`` where ``meta`` carries the surfaced ids
        (hypothesis_ids / edge_ids / node_ids / rank_scores) for the participation
        ledger (Phase 1 credit assignment). Returns ``("", {})`` if nothing relevant.
        """
        if not activated_nodes:
            return "", {}
        node_ids = [n.id for n in activated_nodes]
        if not node_ids:
            return "", {}

        pool = self._graph.pool
        # jsonb ?| takes a text[]; the activated node ids are bigints.
        node_ids_text = [str(i) for i in node_ids]
        # Overlap prefilter — TYPE-AGNOSTIC and GIN-indexed. path_nodes is stored as jsonb
        # *numbers* in some deployments ([37,83]) and *strings* in others (["37","83"]).
        # `?|` only matches string elements, so on numeric path_nodes it silently matches
        # nothing (dead C1 surfacing — the debug-swallowed failure this was written against).
        # The `@>` arms below match numeric elements. EXPLAIN confirms both arms resolve to a
        # BitmapOr over the partial idx_symbol_hypotheses_path_nodes, so this stays the cheap
        # indexed prefilter at 250k-row scale — the ratio subquery still only runs on the
        # handful of genuinely-overlapping rows. Params: $1 bigint[] (ratio), $2 text[] (?|),
        # $3.. single-element jsonb arrays (numeric @>). Node ids are ints → f-string builds
        # only jsonb literals + placeholder names (no user data in the SQL text).
        contain_params = [f"[{int(i)}]" for i in node_ids]
        contain_or = " OR ".join(
            f"path_nodes @> ${k}::jsonb" for k in range(3, 3 + len(contain_params)))
        overlap_pred = "path_nodes ?| $2::text[]" + (f" OR {contain_or}" if contain_or else "")
        query = f"""
                WITH candidates AS (
                    SELECT id, description, plausibility, confidence, status,
                           novelty_score, path_nodes, path_edges
                    FROM symbol_hypotheses
                    WHERE status IN ('speculative', 'grounded')
                      AND jsonb_array_length(path_nodes) > 0
                      AND ({overlap_pred})
                ),
                scored AS (
                    SELECT
                        id, description, plausibility, confidence, status,
                        novelty_score, path_nodes, path_edges,
                        (
                            SELECT COUNT(*)::float / GREATEST(jsonb_array_length(path_nodes), 1)
                            FROM jsonb_array_elements_text(path_nodes) elem
                            WHERE elem::bigint = ANY($1::bigint[])
                        ) AS overlap_ratio
                    FROM candidates
                )
                SELECT id, description, plausibility, confidence, status,
                       novelty_score, path_nodes, path_edges, overlap_ratio
                FROM scored
                WHERE overlap_ratio > 0
                ORDER BY confidence * overlap_ratio DESC, plausibility DESC
                LIMIT 8
                """
        try:
            rows = await pool.fetch(query, node_ids, node_ids_text, *contain_params)
        except Exception as e:
            log.debug("Hypothesis surfacing failed: %s", e)
            return "", {}

        if not rows:
            return "", {}

        rows = list(rows)
        # Anti-collapse exploration floor (Phase 1, M5): once the self-improvement loop is
        # active, reserve a slot or two for higher-novelty / lower-ranked hypotheses so
        # credit-reinforced high-weight edges can't fully starve exploration. When off, this
        # is the original top-5-by-(confidence×overlap) selection — byte-identical.
        slots = int(config.settings.surfacing_exploration_slots)
        if config.settings.surfacing_ledger_enabled and slots > 0 and len(rows) > 5:
            primary = rows[: max(0, 5 - slots)]
            chosen = {r["id"] for r in primary}
            rest = [r for r in rows if r["id"] not in chosen]
            rest.sort(key=lambda r: (r["novelty_score"] or 0.0), reverse=True)
            rows = primary + rest[:slots]
        else:
            rows = rows[:5]

        import json

        def _as_int_list(raw) -> list[int]:
            if not raw:
                return []
            seq = raw if isinstance(raw, list) else json.loads(raw)
            out: list[int] = []
            for v in seq:
                try:
                    out.append(int(v))
                except (TypeError, ValueError):
                    continue
            return out

        lines = ["=== Graph Hypotheses (speculative) ==="]
        hyp_ids: list[int] = []
        edge_ids: list[int] = []
        node_id_acc: list[int] = []
        rank_scores: dict[str, float] = {}
        for r in rows:
            tag = "grounded" if r["status"] == "grounded" else "speculative"
            plaus = f"{r['plausibility']:.2f}" if r["plausibility"] else "—"
            lines.append(
                f"• [{tag}, plausibility={plaus}] {r['description']}"
            )
            hid = int(r["id"])
            hyp_ids.append(hid)
            edge_ids.extend(_as_int_list(r["path_edges"]))
            node_id_acc.extend(_as_int_list(r["path_nodes"]))
            rank_scores[str(hid)] = float((r["confidence"] or 0.0) * (r["overlap_ratio"] or 0.0))

        meta = {
            "hypothesis_ids": hyp_ids,
            "edge_ids": sorted(set(edge_ids)),
            "node_ids": sorted(set(node_id_acc)),
            "rank_scores": rank_scores,
        }
        return "\n".join(lines), meta


# ── Emotion facade ────────────────────────────────────────

class _EmotionFacade:
    """Orchestrates interoception → appraisal → regulation per tick.

    Lives in bridge.py to keep the emotional pipeline close to the
    tick loop. Each module (interoceptor, appraiser, regulator) is
    independent and testable.
    """

    def __init__(self, interoceptor, appraiser, regulator, pool, activation_params, agent_id=""):
        self._interoceptor = interoceptor
        self._appraiser = appraiser
        self._regulator = regulator
        self._pool = pool
        self.current_emotion = None  # latest AppraisalResult
        self._activation_params = activation_params  # shared with bridge — regulation modifies this
        self._agent_id = agent_id  # owner scope for interoception reads (isolated/hive agents)
        self._setup_done = False

    async def setup(self):
        """Create tables for emotional states + regulation history."""
        from .interoception import EMOTIONAL_STATES_TABLE_SQL
        await self._pool.execute(EMOTIONAL_STATES_TABLE_SQL)
        await self._regulator.setup(self._pool)

    async def _ensure_setup(self):
        """Lazily create tables on first tick (connect() is not async)."""
        if not self._setup_done:
            await self.setup()
            self._setup_done = True

    async def tick(self, drives, bridge_stats, intents, obligations=None):
        """Run the full emotional pipeline once.

        1. Interoception: sense internal state
        2. Appraisal: construct emotional category
        3. Regulation: modulate processing parameters
        4. Store for learning + emit viz events
        """
        import json
        from .viz_events import viz_emit

        await self._ensure_setup()

        # 1. Sense (obligation load → arousal; reliability deficit → guilt, 0.9.0)
        obl_summary = obligations.emotional_summary() if obligations is not None else None
        state = await self._interoceptor.sense(
            drives, self._pool, bridge_stats, obl_summary,
            owner_agent=self._agent_id or None)

        # 2. Appraise
        emotion = self._appraiser.appraise(state, intents)
        prev_category = (
            self.current_emotion.category
            if self.current_emotion else None
        )
        self.current_emotion = emotion

        # 3. Regulate
        action = await self._regulator.regulate(
            emotion, drives, self._activation_params, self._pool,
        )

        # 4. Store snapshot (periodically, not every tick to avoid DB spam)
        tick = self._regulator._tick_counter
        category_shifted = prev_category is not None and emotion.category != prev_category
        if tick % 5 == 0 or category_shifted:
            try:
                await self._pool.execute("""
                    INSERT INTO emotional_states
                        (arousal, valence, dominance, energy, stability,
                         category, intensity, action_tendency, appraisal,
                         source_signals)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9::jsonb, $10::jsonb)
                """,
                    emotion.arousal, emotion.valence, emotion.dominance,
                    emotion.energy, emotion.stability,
                    emotion.category, emotion.intensity, emotion.action_tendency,
                    json.dumps({
                        'primary': emotion.primary,
                        'secondary': emotion.secondary,
                        'tertiary': emotion.tertiary,
                    }),
                    json.dumps(state.source_signals, default=str),
                )
            except Exception:
                pass  # non-critical

        # 4b. Prune old rows periodically (every 100th tick, ~200s)
        if tick % 100 == 0:
            try:
                from . import config as _cfg
                await self._pool.execute("""
                    DELETE FROM emotional_states
                    WHERE id NOT IN (
                        SELECT id FROM emotional_states
                        ORDER BY created_at DESC
                        LIMIT $1
                    )
                """, _cfg.settings.emotion_state_history_limit)
                await self._pool.execute("""
                    DELETE FROM regulation_history
                    WHERE created_at < NOW() - INTERVAL '14 days'
                """)
            except Exception:
                pass

        # 5. Emit viz events
        await viz_emit('emotion.state', {
            'arousal': round(emotion.arousal, 3),
            'valence': round(emotion.valence, 3),
            'dominance': round(emotion.dominance, 3),
            'energy': round(emotion.energy, 3),
            'stability': round(emotion.stability, 3),
            'category': emotion.category,
            'intensity': round(emotion.intensity, 3),
            'action_tendency': emotion.action_tendency,
        })

        if category_shifted:
            await viz_emit('emotion.shift', {
                'from_category': prev_category,
                'to_category': emotion.category,
                'trigger': action.strategy if action.strategy != 'none' else 'natural',
            })
