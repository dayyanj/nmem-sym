"""
Prediction Plugin — Causal-Forward Activation for Action Outcome Projection

Optional extension to nmem-sym. Traverses causal edges in the knowledge graph
to project outcomes of actions, stores predictions, validates them against
observed outcomes during dreamstate, and applies LTP/LTD to make the system
self-improving.

Plugin architecture: imports from nmem-sym but nmem-sym never imports from
this module. Enabling/disabling is a config flag, not a code change.

Usage:
    predictor = PredictionPlugin(graph)
    await predictor.setup()  # creates table if needed

    result = await predictor.predict("prescribe metformin for Patient Tom")
    for risk in result.risks:
        print(f"  Risk: {risk.label} (confidence={risk.confidence:.2f})")

    # Counterfactual
    baseline = await predictor.predict_baseline("Patient Tom current state")
    delta = predictor.compare(result, baseline)
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

import asyncpg
import httpx

from nmem_sym import config
from nmem_sym.viz_events import viz_emit, viz_llm, viz_record_usage, REGION_PREFRONTAL, REGION_PARIETAL
from nmem_sym.activation import (
    ActivatedNode,
    ActivationParams,
    spread_activation,
)
from nmem_sym.plasticity import apply_ltp, apply_ltd
from nmem_sym.action_models import dims_for as _action_dims

if TYPE_CHECKING:
    from nmem_sym.api import SymbolGraph
    from nmem_sym.bridge import SymbolBridge

log = logging.getLogger(__name__)


def _naive(dt):
    """Strip tzinfo from an aware datetime so it compares against nmem's naive
    TIMESTAMP columns (nmem_long_term_memory.created_at). asyncpg rejects a
    naive-vs-aware comparison, and symbol_* tables are TIMESTAMPTZ (aware) while
    nmem's LTM is TIMESTAMP (naive) — see nmem's 0.9.2 fix for the same class.
    Leaves naive datetimes, strings (test mocks), and None untouched."""
    return dt.replace(tzinfo=None) if getattr(dt, "tzinfo", None) is not None else dt


def _as_list(raw) -> list:
    """Coerce a JSONB column (already-decoded list, JSON string, or None) to a list.
    Mirrors the inline `raw if isinstance(raw, list) else json.loads(raw) …` idiom used
    throughout the grounding path."""
    if isinstance(raw, list):
        return raw
    if raw:
        try:
            return json.loads(raw)
        except (TypeError, json.JSONDecodeError):
            return []
    return []


def _cosine(a: list[float], b: list[float]) -> float:
    """Plain cosine similarity between two embedding vectors (a handful of calls per
    online resolve — no numpy dependency needed on this path)."""
    import math
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


# ── Constants ──────────────────────────────────────────────

CAUSAL_EDGE_TYPES = frozenset({
    "causes", "prevents", "increases_risk", "decreases_risk",
    "triggers", "resolves", "temporal_after",
})

DEFAULT_CLASSIFICATION_MAP: dict[str, str] = {
    "causes": "effect",
    "triggers": "effect",
    "increases_risk": "risk",
    "prevents": "benefit",
    "resolves": "benefit",
    "decreases_risk": "protective",
    "temporal_after": "sequela",
}

PREDICTION_PARAMS = ActivationParams(
    max_hops=config.PREDICTION_MAX_HOPS,
    decay_factor=config.PREDICTION_DECAY_FACTOR,
    max_activated_nodes=config.PREDICTION_MAX_NODES,
    timeout_ms=config.PREDICTION_TIMEOUT_MS,
    threshold_scale=config.PREDICTION_THRESHOLD_SCALE,
    edge_type_filter=CAUSAL_EDGE_TYPES,
)

EXPLORATION_PREDICTION_PARAMS = ActivationParams(
    max_hops=5,
    decay_factor=0.8,
    max_activated_nodes=50,
    timeout_ms=500,
    threshold_scale=0.5,
    edge_type_filter=CAUSAL_EDGE_TYPES,
)


# ── Data classes ───────────────────────────────────────────

@dataclass
class PredictionConfig:
    """All prediction behaviours individually tunable."""
    params: ActivationParams = field(default_factory=lambda: PREDICTION_PARAMS)
    classification_map: dict[str, str] = field(
        default_factory=lambda: dict(DEFAULT_CLASSIFICATION_MAP),
    )
    dreamstate_enabled: bool = config.settings.prediction_dreamstate_enabled
    max_recent_actions: int = config.PREDICTION_MAX_RECENT_ACTIONS
    action_lookback_hours: int = config.PREDICTION_ACTION_LOOKBACK_HOURS
    grounding_lookback_hours: int = config.PREDICTION_GROUNDING_LOOKBACK_HOURS
    grounding_llm_enabled: bool = config.settings.prediction_grounding_llm_enabled
    min_confidence_to_store: float = config.settings.prediction_min_confidence_to_store
    uncertain_threshold: float = config.PREDICTION_UNCERTAIN_THRESHOLD
    # Novelty gate: skip re-deriving predictions for actions with open pending predictions.
    novelty_gate_enabled: bool = config.settings.prediction_novelty_gate_enabled
    # Adaptive depth (R1)
    adaptive_depth: bool = config.settings.prediction_adaptive_depth
    coarse_max_hops: int = config.PREDICTION_COARSE_MAX_HOPS
    coarse_max_nodes: int = config.PREDICTION_COARSE_MAX_NODES
    coarse_timeout_ms: int = config.PREDICTION_COARSE_TIMEOUT_MS
    ambiguity_threshold: float = config.PREDICTION_AMBIGUITY_THRESHOLD
    risk_triggers_deep: bool = config.PREDICTION_RISK_TRIGGERS_DEEP
    # Deliberation (R2)
    deliberation_ttl_hours: int = config.PREDICTION_DELIBERATION_TTL_HOURS
    # Imagination (R4)
    imagine_limit: int = config.PREDICTION_IMAGINE_LIMIT
    imagine_min_causal_edges: int = config.PREDICTION_IMAGINE_MIN_CAUSAL_EDGES
    imagine_max_activation_count: int = config.PREDICTION_IMAGINE_MAX_ACTIVATION_COUNT
    # Causal reasoning (LLM-mediated)
    llm_reasoning_enabled: bool = config.settings.prediction_llm_reasoning_enabled
    llm_reasoning_threshold: float = config.settings.prediction_llm_reasoning_threshold
    llm_reasoning_timeout_ms: int = config.settings.prediction_llm_reasoning_timeout_ms
    confounder_detection: bool = config.settings.prediction_confounder_detection


@dataclass
class PredictedOutcome:
    """A single predicted outcome from causal-forward activation."""
    node_id: int
    label: str
    node_type: str
    outcome_type: str           # 'benefit', 'risk', 'effect', 'protective', 'sequela'
    confidence: float
    path_reliability: float     # mean LTP score along causal path
    activation_strength: float  # raw activation at outcome node
    causal_chain: list[str]     # edge types along the path
    path_labels: list[str]      # node labels along the path
    path_node_ids: list[int]    # node IDs along the causal path
    path_edge_ids: list[int]    # edge IDs along the causal path (for LTP/LTD)
    uncertain: bool             # True if path_reliability < threshold
    is_cascade: bool = False    # True if reached at hop >= 2
    # T118: raw (pre-schema-boost) confidence. `confidence` above may be lifted in-memory when the causal
    # chain matches a confirmed schema (sharper in-turn ranking/risk/gating), but the RAW value is what
    # gets persisted — so schema confidence (the mean of its instances' confidence) can't feed itself.
    # None → never boosted; storage falls back to `confidence`.
    base_confidence: float | None = None


@dataclass
class PredictionResult:
    """Categorised outcomes from a prediction pass."""
    action: str
    benefits: list[PredictedOutcome] = field(default_factory=list)
    effects: list[PredictedOutcome] = field(default_factory=list)
    risks: list[PredictedOutcome] = field(default_factory=list)
    protective: list[PredictedOutcome] = field(default_factory=list)
    cascades: list[PredictedOutcome] = field(default_factory=list)
    elapsed_ms: float = 0.0
    seeds_found: int = 0
    nodes_activated: int = 0
    depth_mode: str = "full"  # "coarse" | "full" | "adaptive_coarse" | "adaptive_deep"
    causal_reasoning: CausalReasoning | None = None  # populated by predict_causal()

    @property
    def all_outcomes(self) -> list[PredictedOutcome]:
        return self.benefits + self.effects + self.risks + self.protective + self.cascades

    @property
    def outcome_node_ids(self) -> set[int]:
        return {o.node_id for o in self.all_outcomes}


@dataclass
class CausalReasoning:
    """LLM-mediated causal analysis of graph-retrieved predictions."""
    confounders_identified: list[dict] = field(default_factory=list)
    conditional_edges: list[dict] = field(default_factory=list)
    adjusted_outcomes: list[dict] = field(default_factory=list)
    reasoning: str = ""
    elapsed_ms: float = 0.0


@dataclass
class PredictionDelta:
    """Diff between with-action and baseline predictions."""
    caused_by_action: list[PredictedOutcome] = field(default_factory=list)
    prevented_by_action: list[PredictedOutcome] = field(default_factory=list)
    unchanged: list[PredictedOutcome] = field(default_factory=list)


@dataclass
class GroundingStats:
    """Results from a prediction grounding pass."""
    checked: int = 0
    confirmed: int = 0
    refuted: int = 0
    expired: int = 0
    ltp_applied: int = 0
    ltd_applied: int = 0
    # R3: Retrospective→Prospective coupling signals
    confirmed_outcome_node_ids: list[int] = field(default_factory=list)
    confirmed_causal_paths: list[list[int]] = field(default_factory=list)
    refuted_action_descriptions: list[str] = field(default_factory=list)


@dataclass
class Deliberation:
    """Cross-turn deliberation state (R2)."""
    id: str  # UUID as string
    predictions: list[PredictionResult] = field(default_factory=list)
    actions_considered: list[str] = field(default_factory=list)
    started_at: datetime | None = None
    status: str = "open"  # "open" | "resolved"
    chosen_action: str | None = None


# ── Schema ─────────────────────────────────────────────────

PREDICTIONS_SCHEMA = """\
CREATE TABLE IF NOT EXISTS symbol_predictions (
    id                  BIGSERIAL PRIMARY KEY,

    -- What action was projected
    action_description  TEXT NOT NULL,
    action_embedding    vector(384),

    -- What outcome was predicted
    outcome_node_id     BIGINT REFERENCES symbol_nodes(id),
    outcome_label       TEXT NOT NULL,
    outcome_type        TEXT NOT NULL,

    -- The causal path from action to outcome
    causal_path_nodes   JSONB NOT NULL DEFAULT '[]',
    causal_path_edges   JSONB NOT NULL DEFAULT '[]',
    causal_chain        JSONB NOT NULL DEFAULT '[]',

    -- Confidence
    activation_strength FLOAT NOT NULL,
    path_reliability    FLOAT NOT NULL,
    confidence          FLOAT NOT NULL,

    -- Lifecycle
    status              TEXT NOT NULL DEFAULT 'pending',
    confirmed_by        JSONB,
    source              TEXT NOT NULL DEFAULT 'deliberative',
    deliberation_id     UUID,

    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    resolved_at         TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_predictions_status
    ON symbol_predictions (status);
CREATE INDEX IF NOT EXISTS idx_predictions_outcome
    ON symbol_predictions (outcome_node_id);
CREATE INDEX IF NOT EXISTS idx_predictions_created
    ON symbol_predictions (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_predictions_deliberation
    ON symbol_predictions (deliberation_id) WHERE deliberation_id IS NOT NULL;
"""


# ── Helpers ────────────────────────────────────────────────

def _collect_path_edges(
    node: ActivatedNode,
    nodes_by_id: dict[int, ActivatedNode],
) -> tuple[list[int], list[str], list[str]]:
    """Walk a node's path and collect edge IDs, edge types, and labels.

    Returns (edge_ids, edge_types, path_labels).
    """
    edge_ids: list[int] = []
    edge_types: list[str] = []
    path_labels: list[str] = []

    for nid in node.path:
        n = nodes_by_id.get(nid)
        path_labels.append(n.label if n else f"#{nid}")
        if n and n.edges_in:
            for e in n.edges_in:
                eid = e.get("edge_id")
                if eid and eid not in edge_ids:
                    edge_ids.append(eid)
                    edge_types.append(e.get("edge_type", "unknown"))

    return edge_ids, edge_types, path_labels


async def _compute_path_reliability(
    pool: asyncpg.Pool,
    edge_ids: list[int],
) -> float:
    """Mean LTP score of edges along a causal path."""
    if not edge_ids:
        return 0.0
    rows = await pool.fetch(
        "SELECT ltp_score FROM symbol_edges WHERE id = ANY($1)",
        edge_ids,
    )
    if not rows:
        return 0.0
    return sum(r["ltp_score"] for r in rows) / len(rows)


async def _active_schema_patterns(pool: asyncpg.Pool) -> dict:
    """T118 (the 3rd advertised schema use): map an active, sufficiently-confident schema's edge-type
    SEQUENCE → its confidence, for the prediction-confidence boost. Exact-sequence keyed (a tuple of edge
    types), mirroring how schemas are induced/keyed. Returns {} unless the boost AND schemas are enabled,
    and is fail-open ({} on any error) — the boost is an enhancement, never load-bearing."""
    if not (config.settings.schema_prediction_boost_enabled and config.settings.schemas_enabled):
        return {}
    try:
        rows = await pool.fetch(
            # instance_count filter mirrors get_active_schemas/find_schema_gaps (parity: never boost on an
            # under-supported schema if a demotion/decay path is ever added). ORDER BY confidence DESC LIMIT
            # bounds the per-pass fetch (a DoS guard; active-schema counts are modest, so this keeps the
            # strongest patterns if the set ever grows large).
            "SELECT edge_pattern, confidence FROM symbol_schemas "
            "WHERE status = 'active' AND confidence >= $1 AND instance_count >= $2 "
            "ORDER BY confidence DESC LIMIT 500",
            float(config.settings.schema_min_confidence),
            int(config.settings.schema_min_instances),
        )
    except Exception as e:  # noqa: BLE001 — the boost must never break prediction
        log.debug("schema-boost: schema fetch failed (fail-open): %s", e)
        return {}
    out: dict[tuple, float] = {}
    for r in rows:
        pat = r["edge_pattern"]
        if isinstance(pat, str):
            try:
                pat = json.loads(pat)
            except Exception:  # noqa: BLE001
                continue
        if isinstance(pat, list) and pat:
            key = tuple(str(x) for x in pat)
            out[key] = max(out.get(key, 0.0), float(r["confidence"] or 0.0))  # strongest schema for a pattern
    return out


def _schema_boosted_confidence(conf: float, schema_conf: float) -> float:
    """T118: interpolate a schema-matched prediction's confidence toward certainty, scaled by the schema's
    own confidence and bounded at 1.0 — conf + (1-conf)*weight*schema_conf. Weak matches gain more (they
    have headroom); already-strong ones barely move; the boost alone never reaches 1.0."""
    w = float(config.settings.schema_prediction_boost_weight)
    return conf + (1.0 - conf) * w * schema_conf


def _maybe_schema_boost(base_conf: float, edge_types: list, schema_patterns: dict,
                        min_conf: float = 0.0) -> float:
    """T118: return base_conf lifted iff its exact edge-type sequence matches a schema in schema_patterns
    ({} → no-op). The match key is tuple(edge_types) — exact ordered sequence, mirroring schema keying.

    Only outcomes at/above ``min_conf`` (the store threshold) are boosted: a sub-store-threshold prediction
    is never persisted, so amplifying it into risk-ranking / LLM-gating would let it drive decisions with no
    grounding accountability (review F1). The boost thus only SHARPENS ranking among trackable predictions."""
    if base_conf < min_conf:
        return base_conf
    if schema_patterns:
        schema_conf = schema_patterns.get(tuple(edge_types))
        if schema_conf is not None:
            return round(_schema_boosted_confidence(base_conf, schema_conf), 4)
    return base_conf


def _classify_node(
    node: ActivatedNode,
    classification_map: dict[str, str],
) -> str:
    """Classify a node by the edge type that reached it."""
    if not node.edges_in:
        return "effect"
    # Use the last (most recent) incoming edge type
    last_edge_type = node.edges_in[-1].get("edge_type", "")
    return classification_map.get(last_edge_type, "effect")


# ── Plugin ─────────────────────────────────────────────────

class PredictionPlugin:
    """Optional prediction extension for nmem-sym.

    Usage::

        predictor = PredictionPlugin(graph)
        await predictor.setup()

        result = await predictor.predict("prescribe metformin")
        for risk in result.risks:
            print(f"  Risk: {risk.label} (confidence={risk.confidence:.2f})")

        # Counterfactual
        baseline = await predictor.predict_baseline("Patient Tom current state")
        delta = predictor.compare(result, baseline)

        # Dreamstate integration
        predictor.register_dreamstate(bridge)
    """

    def __init__(
        self,
        graph: SymbolGraph,
        config: PredictionConfig | None = None,
    ):
        self._graph = graph
        self._config = config or PredictionConfig()

    @property
    def pool(self) -> asyncpg.Pool:
        return self._graph.pool

    # ── Setup ──────────────────────────────────────────────

    async def setup(self) -> None:
        """Create symbol_predictions table if it doesn't exist."""
        await self.pool.execute(PREDICTIONS_SCHEMA)
        # T13x Phase-2: the specialized per-action-type Beta priors (idempotent).
        from nmem_sym.action_models import ACTION_PRIORS_SCHEMA
        await self.pool.execute(ACTION_PRIORS_SCHEMA)
        log.info("Prediction plugin: schema ready")

    # ── Core prediction ────────────────────────────────────

    async def predict(
        self,
        action: str,
        params: ActivationParams | None = None,
        store: bool = False,
        source: str = "deliberative",
        deliberation_id: str | None = None,
    ) -> PredictionResult:
        """Run causal-forward activation for an action.

        When adaptive_depth is enabled (default) and no explicit params are
        provided, runs a two-phase coarse→deep scan inspired by human
        prefrontal planning:
          Phase 1 (coarse): shallow, fast scan (2 hops, ~50ms)
          Decision gate: if risks found or ambiguity is high → Phase 2
          Phase 2 (deep): full-depth scan (4 hops, ~200ms)

        Args:
            action: Natural language description of the action.
            params: Override activation params (bypasses adaptive depth).
            store: If True, persist predictions to symbol_predictions table.
            source: 'deliberative' | 'reflective' | 'retrospective' | 'imaginative'.
            deliberation_id: Link this prediction to a cross-turn deliberation.
        """
        t0 = time.monotonic()
        embedding = self._graph.embedder.embed(action)

        # Adaptive depth: coarse scan first, deep only if needed
        if params is None and self._config.adaptive_depth:
            coarse_params = ActivationParams(
                max_hops=self._config.coarse_max_hops,
                decay_factor=self._config.params.decay_factor,
                max_activated_nodes=self._config.coarse_max_nodes,
                timeout_ms=self._config.coarse_timeout_ms,
                threshold_scale=self._config.params.threshold_scale,
                edge_type_filter=CAUSAL_EDGE_TYPES,
            )
            coarse_result = await self._run_activation_pass(
                action, embedding, coarse_params, t0,
            )

            # Decision gate: do we need to go deeper?
            needs_deep = self._needs_deep_scan(coarse_result)

            if needs_deep:
                # Re-run with full depth
                result = await self._run_activation_pass(
                    action, embedding, self._config.params, t0,
                )
                result.depth_mode = "adaptive_deep"
                log.info("Adaptive depth: coarse found %s → deep scan (%d outcomes)",
                         "risks" if coarse_result.risks else "ambiguity",
                         len(result.all_outcomes))
            else:
                result = coarse_result
                result.depth_mode = "adaptive_coarse"
        else:
            p = params or self._config.params
            result = await self._run_activation_pass(action, embedding, p, t0)
            result.depth_mode = "full"

        if store:
            await self.store_predictions(
                result, embedding, source=source,
                deliberation_id=deliberation_id,
            )

        await viz_emit("prediction.made", {
            "count": len(result.all_outcomes), "horizon": result.depth_mode,
        })
        return result

    def _needs_deep_scan(self, coarse: PredictionResult) -> bool:
        """Decision gate: should we escalate from coarse to deep scan?

        Triggers deep scan if:
        1. Any risks were found (configurable)
        2. Ambiguity ratio exceeds threshold (too many uncertain outcomes)
        3. No outcomes at all (coarse scan was too shallow)
        """
        if not coarse.all_outcomes:
            return True  # nothing found at shallow depth — go deeper

        if self._config.risk_triggers_deep and coarse.risks:
            return True

        uncertain_count = sum(1 for o in coarse.all_outcomes if o.uncertain)
        total = len(coarse.all_outcomes)
        ambiguity = uncertain_count / total if total > 0 else 0
        return ambiguity > self._config.ambiguity_threshold

    async def _run_activation_pass(
        self,
        action: str,
        embedding: list[float],
        params: ActivationParams,
        t0: float,
    ) -> PredictionResult:
        """Run a single activation pass and classify outcomes.

        Internal method shared by adaptive and non-adaptive paths.
        """
        activation = await spread_activation(
            self.pool, embedding, action,
            params=params,
            skip_plasticity=True,
        )

        if not activation.activated_nodes:
            return PredictionResult(
                action=action,
                elapsed_ms=(time.monotonic() - t0) * 1000,
                seeds_found=len(activation.seed_nodes),
                nodes_activated=0,
            )

        nodes_by_id = {n.id: n for n in activation.activated_nodes}
        outcomes: list[PredictedOutcome] = []
        schema_patterns = await _active_schema_patterns(self.pool)   # T118: {} unless enabled

        for node in activation.activated_nodes:
            if node.hop == 0:
                continue

            edge_ids, edge_types, path_labels = _collect_path_edges(
                node, nodes_by_id,
            )
            reliability = await _compute_path_reliability(self.pool, edge_ids)
            outcome_type = _classify_node(node, self._config.classification_map)
            confidence = node.activation * reliability if reliability > 0 else node.activation * 0.1
            base_conf = round(confidence, 4)
            # T118: if this causal chain's edge sequence matches a confirmed schema, sharpen the outcome's
            # confidence IN-MEMORY (used for ranking/risk/LLM-gating below). base_confidence keeps the RAW
            # value, which is what store_predictions persists — so schema confidence can't feed itself.
            boosted = _maybe_schema_boost(base_conf, edge_types, schema_patterns,
                                          self._config.min_confidence_to_store)

            outcomes.append(PredictedOutcome(
                node_id=node.id,
                label=node.label,
                node_type=node.node_type,
                outcome_type=outcome_type,
                confidence=boosted,
                path_reliability=round(reliability, 4),
                activation_strength=round(node.activation, 4),
                causal_chain=edge_types,
                path_labels=path_labels,
                path_node_ids=list(node.path),
                path_edge_ids=edge_ids,
                uncertain=reliability < self._config.uncertain_threshold,
                is_cascade=node.hop >= 2,
                base_confidence=base_conf,
            ))

        result = PredictionResult(
            action=action,
            elapsed_ms=round((time.monotonic() - t0) * 1000, 1),
            seeds_found=len(activation.seed_nodes),
            nodes_activated=activation.total_nodes,
        )

        for o in sorted(outcomes, key=lambda x: -x.confidence):
            if o.outcome_type == "benefit":
                result.benefits.append(o)
            elif o.outcome_type == "risk":
                result.risks.append(o)
            elif o.outcome_type == "protective":
                result.protective.append(o)
            elif o.outcome_type == "sequela":
                result.cascades.append(o)
            else:
                result.effects.append(o)

        return result

    # ── Baseline & counterfactual ──────────────────────────

    async def predict_baseline(self, context: str) -> PredictionResult:
        """Run causal-forward activation from context without an action.

        Returns the "what happens without intervention" baseline.
        """
        return await self.predict(context, store=False, source="baseline")

    @staticmethod
    def compare(
        with_action: PredictionResult,
        baseline: PredictionResult,
    ) -> PredictionDelta:
        """Diff two prediction results to find marginal impact of an action.

        Outcomes are matched by node_id. An outcome present in with_action
        but not baseline is caused by the action. An outcome in baseline but
        not with_action is prevented by it.
        """
        action_ids = with_action.outcome_node_ids
        baseline_ids = baseline.outcome_node_ids

        caused_ids = action_ids - baseline_ids
        prevented_ids = baseline_ids - action_ids
        unchanged_ids = action_ids & baseline_ids

        delta = PredictionDelta()
        for o in with_action.all_outcomes:
            if o.node_id in caused_ids:
                delta.caused_by_action.append(o)
            elif o.node_id in unchanged_ids:
                delta.unchanged.append(o)
        for o in baseline.all_outcomes:
            if o.node_id in prevented_ids:
                delta.prevented_by_action.append(o)

        return delta

    # ── Causal reasoning (LLM-mediated) ──────────────────────

    CAUSAL_REASONING_PROMPT = """\
You are a causal reasoning engine analyzing a knowledge graph. Given a causal \
subgraph retrieved for a proposed action, determine whether predicted outcomes \
are genuinely caused by the action or might be spurious correlations.

Action: {action}
Mode: {mode}

Retrieved causal subgraph (each edge has reliability scores from observed data):
{subgraph}

Known confounder annotations (edges flagged by structural analysis):
{confounders}

For each predicted outcome, evaluate:
1. Is this a genuine causal effect, or could a confounder explain it?
2. Are there conditions under which this causal link holds or breaks?
3. What is the adjusted confidence after accounting for confounders and conditions?

Return a JSON object with this exact structure:
{{
  "confounders": [
    {{"label": "...", "affects": ["outcome1", "outcome2"], "explanation": "..."}}
  ],
  "conditional_edges": [
    {{"from_label": "...", "to_label": "...", "condition": "...", "condition_likely_met": true}}
  ],
  "adjusted_outcomes": [
    {{"label": "...", "original_confidence": 0.7, "adjusted_confidence": 0.3, "reason": "..."}}
  ],
  "reasoning": "Brief overall causal analysis..."
}}

Return ONLY valid JSON."""

    CAUSAL_REASONING_SCHEMA = {
        "type": "object",
        "properties": {
            "confounders": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "label": {"type": "string"},
                        "affects": {"type": "array", "items": {"type": "string"}},
                        "explanation": {"type": "string"},
                    },
                    "required": ["label", "affects", "explanation"],
                },
            },
            "conditional_edges": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "from_label": {"type": "string"},
                        "to_label": {"type": "string"},
                        "condition": {"type": "string"},
                        "condition_likely_met": {"type": "boolean"},
                    },
                    "required": ["from_label", "to_label", "condition", "condition_likely_met"],
                },
            },
            "adjusted_outcomes": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "label": {"type": "string"},
                        "original_confidence": {"type": "number"},
                        "adjusted_confidence": {"type": "number"},
                        "reason": {"type": "string"},
                    },
                    "required": ["label", "original_confidence", "adjusted_confidence", "reason"],
                },
            },
            "reasoning": {"type": "string"},
        },
        "required": ["confounders", "conditional_edges", "adjusted_outcomes", "reasoning"],
    }

    GROUNDING_JUDGE_PROMPT = """\
You are grounding a past prediction against what actually happened, using only \
the agent's memory entries recorded AFTER the prediction was made.

PREDICTION
  Action taken:      {action}
  Predicted outcome: {outcome}

MEMORY ENTRIES recorded after the prediction (most relevant first):
{evidence}

Judge, from the memory ONLY, whether the predicted outcome actually occurred:
- "confirmed": the memory shows the predicted outcome did happen.
- "refuted":   the memory shows the action happened but the outcome did NOT \
(or the opposite occurred).
- "unknown":   the memory does not clearly establish either way.

Be strict — only "confirmed"/"refuted" when the memory clearly supports it."""

    GROUNDING_JUDGE_SCHEMA = {
        "type": "object",
        "properties": {
            "verdict": {"type": "string", "enum": ["confirmed", "refuted", "unknown"]},
            "reason": {"type": "string"},
        },
        "required": ["verdict", "reason"],
    }

    async def _llm_judge_grounding(
        self, action_description: str, outcome_label: str, candidates: list[dict],
    ) -> str | None:
        """Ask the LLM whether a predicted outcome occurred, given candidate
        memory entries. Returns "confirmed" / "refuted" / "unknown", or None on
        failure (caller falls back to embedding-only grounding).
        """
        # Prefer the backends the graph was actually constructed with — a host
        # configures them via SymbolGraph(vllm_backends=...), which does NOT
        # populate the env-derived config.settings.vllm_backends global.
        backends = self._graph.vllm_backends or config.settings.vllm_backends
        model = self._graph.vllm_model or config.settings.vllm_model
        if not backends or not candidates:
            return None
        evidence = "\n".join(
            f"- {str(c.get('content', ''))[:300]}" for c in candidates
        )
        prompt = self.GROUNDING_JUDGE_PROMPT.format(
            action=action_description, outcome=outcome_label, evidence=evidence,
        )
        try:
            async with httpx.AsyncClient() as client:
                async with viz_llm("prediction", REGION_PREFRONTAL, model=model):
                    resp = await client.post(
                        f"{backends[0]}/chat/completions",
                        json={
                            "model": model,
                            "messages": [{"role": "user", "content": prompt}],
                            "temperature": 0.1,
                            "max_tokens": 200,
                            "chat_template_kwargs": {"enable_thinking": False},
                            "response_format": {
                                "type": "json_schema",
                                "json_schema": {
                                    "name": "grounding_judgment",
                                    "schema": self.GROUNDING_JUDGE_SCHEMA,
                                },
                            },
                        },
                        timeout=self._config.llm_reasoning_timeout_ms / 1000,
                    )
                    resp.raise_for_status()
                    await viz_record_usage(resp.json().get("usage"), model=model)
            content = resp.json()["choices"][0]["message"].get("content", "").strip()
            # Strip markdown fences if the model wrapped the JSON despite the
            # response_format (mirrors _run_causal_reasoning's defensive parse).
            if content.startswith("```"):
                content = content.strip("`")
                if content.startswith("json"):
                    content = content[4:]
            verdict = json.loads(content).get("verdict")
            return verdict if verdict in ("confirmed", "refuted", "unknown") else None
        except Exception as e:
            log.warning("LLM grounding judge failed: %s", e)
            return None

    async def predict_causal(
        self,
        action: str,
        mode: str = "observe",
        llm_reasoning: bool | None = None,
        store: bool = False,
        source: str = "deliberative",
        deliberation_id: str | None = None,
    ) -> PredictionResult:
        """Two-phase causal prediction: graph retrieval + optional LLM reasoning.

        Phase 1 (graph, ~50-200ms): Spreading activation with causal edge filter.
            When mode="do", applies Pearl's do-operator (cuts incoming edges to
            seed nodes, removing confounding paths).

        Phase 2 (LLM, ~2-5s, optional): LLM reasons over the retrieved causal
            subgraph to identify confounders, evaluate conditions, and adjust
            confidence scores.

        Args:
            action: Natural language description of the proposed action.
            mode: "observe" = standard activation. "do" = interventional.
            llm_reasoning: Override for LLM reasoning. None = use config default.
            store: Persist predictions to DB.
            source: Prediction source tag.
            deliberation_id: Link to cross-turn deliberation.
        """
        # Phase 1: Graph retrieval with optional do-operator
        interventional = mode == "do"
        params = ActivationParams(
            max_hops=self._config.params.max_hops,
            decay_factor=self._config.params.decay_factor,
            max_activated_nodes=self._config.params.max_activated_nodes,
            timeout_ms=self._config.params.timeout_ms,
            threshold_scale=self._config.params.threshold_scale,
            edge_type_filter=CAUSAL_EDGE_TYPES,
            do_operator=interventional,      # T018: mode="do" → true Pearl do(X) isolation
        )

        result = await self.predict(
            action, params=params, store=store,
            source=source, deliberation_id=deliberation_id,
        )

        # Phase 2: LLM causal reasoning (optional)
        use_llm = llm_reasoning if llm_reasoning is not None else self._config.llm_reasoning_enabled
        if use_llm and result.risks:
            max_risk_conf = max((r.confidence for r in result.risks), default=0)
            if max_risk_conf >= self._config.llm_reasoning_threshold:
                reasoning = await self._run_causal_reasoning(action, mode, result)
                result.causal_reasoning = reasoning

        _effect = None
        if result.risks:
            _effect = max(result.risks, key=lambda r: r.confidence).label
        elif result.all_outcomes:
            _effect = result.all_outcomes[0].label
        await viz_emit("prediction.causal", {
            "cause": action[:300], "effect": (_effect[:300] if _effect else None),
        })
        return result

    async def _run_causal_reasoning(
        self,
        action: str,
        mode: str,
        result: PredictionResult,
    ) -> CausalReasoning:
        """Call LLM to reason over the causal subgraph."""
        t0 = time.monotonic()

        # Build subgraph summary
        subgraph_lines = []
        all_edge_ids: set[int] = set()
        for outcome in result.all_outcomes:
            chain = " → ".join(outcome.causal_chain) if outcome.causal_chain else "direct"
            path = " → ".join(outcome.path_labels) if outcome.path_labels else outcome.label
            subgraph_lines.append(
                f"- [{outcome.label}] ({outcome.outcome_type}) "
                f"confidence={outcome.confidence:.3f} "
                f"reliability={outcome.path_reliability:.3f} "
                f"via {chain} | path: {path}"
                f"{' [UNCERTAIN]' if outcome.uncertain else ''}"
            )
            all_edge_ids.update(outcome.path_edge_ids)

        # Fetch confounder annotations from edge metadata
        confounder_lines = []
        if all_edge_ids:
            try:
                rows = await self.pool.fetch(
                    """
                    SELECT id, metadata->>'confounder_labels' AS confounder_labels,
                           metadata->>'conditions' AS conditions,
                           metadata->>'mechanism' AS mechanism
                    FROM symbol_edges
                    WHERE id = ANY($1)
                      AND (metadata->>'confounder_checked' = 'true'
                           OR metadata->>'conditions' IS NOT NULL)
                    """,
                    list(all_edge_ids),
                )
                for row in rows:
                    parts = []
                    if row["confounder_labels"]:
                        parts.append(f"confounders: {row['confounder_labels']}")
                    if row["conditions"]:
                        parts.append(f"conditions: {row['conditions']}")
                    if row["mechanism"]:
                        parts.append(f"mechanism: {row['mechanism']}")
                    if parts:
                        confounder_lines.append(f"  Edge #{row['id']}: {', '.join(parts)}")
            except Exception as e:
                log.warning("Failed to fetch edge metadata for causal reasoning: %s", e)

        # Call LLM. Prefer the graph's configured backends — a host sets them via
        # SymbolGraph(vllm_backends=...), which does NOT populate the env-derived
        # config.settings.vllm_backends global, so relying on that silently disables
        # causal reasoning.
        backends = self._graph.vllm_backends or config.settings.vllm_backends
        model = self._graph.vllm_model or config.settings.vllm_model
        if not backends:
            log.warning("No vLLM backends configured — skipping causal reasoning")
            return CausalReasoning(elapsed_ms=(time.monotonic() - t0) * 1000)

        prompt = self.CAUSAL_REASONING_PROMPT.format(
            action=action,
            mode=f"{'interventional (do-operator applied)' if mode == 'do' else 'observational'}",
            subgraph="\n".join(subgraph_lines) or "(no outcomes)",
            confounders="\n".join(confounder_lines) or "(none annotated)",
        )

        try:
            async with httpx.AsyncClient() as client:
                async with viz_llm("causal", REGION_PARIETAL, model=model):
                    resp = await client.post(
                        f"{backends[0]}/chat/completions",
                        json={
                            "model": model,
                            "messages": [{"role": "user", "content": prompt}],
                            "temperature": 0.2,
                            "max_tokens": config.settings.prediction_max_tokens,
                            "chat_template_kwargs": {"enable_thinking": False},
                            "response_format": {
                                "type": "json_schema",
                                "json_schema": {
                                    "name": "causal_reasoning",
                                    "schema": self.CAUSAL_REASONING_SCHEMA,
                                },
                            },
                        },
                        timeout=self._config.llm_reasoning_timeout_ms / 1000,
                    )
                    resp.raise_for_status()
                    await viz_record_usage(resp.json().get("usage"), model=model)
        except Exception as e:
            log.warning("Causal reasoning LLM call failed: %s", e)
            return CausalReasoning(elapsed_ms=(time.monotonic() - t0) * 1000)

        elapsed = (time.monotonic() - t0) * 1000
        raw = resp.json()["choices"][0]["message"].get("content", "")

        # Parse response
        text = raw.strip()
        if text.startswith("```"):
            lines = text.split("\n")
            text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            log.warning("Causal reasoning JSON parse failed: %s", e)
            return CausalReasoning(elapsed_ms=elapsed)

        reasoning = CausalReasoning(
            confounders_identified=data.get("confounders", []),
            conditional_edges=data.get("conditional_edges", []),
            adjusted_outcomes=data.get("adjusted_outcomes", []),
            reasoning=data.get("reasoning", ""),
            elapsed_ms=round(elapsed, 1),
        )

        log.info(
            "Causal reasoning: %d confounders, %d conditional edges, "
            "%d adjusted outcomes (%.1fms)",
            len(reasoning.confounders_identified),
            len(reasoning.conditional_edges),
            len(reasoning.adjusted_outcomes),
            reasoning.elapsed_ms,
        )
        return reasoning

    # ── Storage ────────────────────────────────────────────

    async def store_predictions(
        self,
        result: PredictionResult,
        action_embedding: list[float],
        source: str = "deliberative",
        deliberation_id: str | None = None,
    ) -> list[int]:
        """Persist prediction outcomes to symbol_predictions table.

        Only stores outcomes above min_confidence_to_store threshold.
        Returns list of inserted row IDs.
        """
        ids: list[int] = []
        threshold = self._config.min_confidence_to_store

        # Novelty backstop: never store a second OPEN prediction for the same
        # (action, outcome_node) — catches anything past the target-selection gate
        # (and dupes within this batch). Fail-open on query error.
        existing_pending: set = set()
        if self._config.novelty_gate_enabled:
            try:
                rows = await self.pool.fetch(
                    "SELECT outcome_node_id FROM symbol_predictions "
                    "WHERE action_description = $1 AND status = 'pending'",
                    result.action,
                )
                existing_pending = {
                    r["outcome_node_id"] for r in rows
                    if r["outcome_node_id"] is not None
                }
            except Exception as e:
                log.warning("store_predictions novelty check failed (fail-open): %s", e)

        for outcome in result.all_outcomes:
            # T118: persist the RAW (pre-schema-boost) confidence, and gate on it too — the boost is an
            # in-turn ranking/decision aid only, and persisting it would let schema confidence (the mean of
            # its instances) feed itself. Falls back to `confidence` for outcomes built without a raw value.
            raw_conf = outcome.base_confidence if outcome.base_confidence is not None else outcome.confidence
            if raw_conf < threshold:
                continue
            # Dedup only on a real node id — a NULL outcome_node_id is not a reliable
            # identity, so never let one collapse genuinely distinct outcomes.
            if outcome.node_id is not None and outcome.node_id in existing_pending:
                continue  # already an open pending prediction for this (action, outcome node)
            try:
                # Estimate expected resolution time from causal chain length.
                # Short chains (1-2 hops) resolve faster than long ones.
                # Base: 24h per hop, scaled by PREDICTION_DEADLINE_FACTOR.
                chain_len = max(len(outcome.causal_chain), 1)
                hours_per_hop = 24 * config.settings.prediction_deadline_factor
                expected_by = datetime.utcnow() + timedelta(
                    hours=chain_len * hours_per_hop,
                )

                row = await self.pool.fetchrow(
                    """
                    INSERT INTO symbol_predictions
                        (action_description, action_embedding, outcome_node_id,
                         outcome_label, outcome_type, causal_path_nodes,
                         causal_path_edges, causal_chain, activation_strength,
                         path_reliability, confidence, source, deliberation_id,
                         expected_by)
                    VALUES ($1, $2::vector, $3, $4, $5, $6::jsonb, $7::jsonb,
                            $8::jsonb, $9, $10, $11, $12, $13, $14)
                    ON CONFLICT DO NOTHING
                    RETURNING id
                    """,
                    result.action,
                    json.dumps(action_embedding),
                    outcome.node_id,
                    outcome.label,
                    outcome.outcome_type,
                    json.dumps(outcome.path_node_ids),
                    json.dumps(outcome.path_edge_ids),
                    json.dumps(outcome.causal_chain),
                    outcome.activation_strength,
                    outcome.path_reliability,
                    raw_conf,
                    source,
                    uuid.UUID(deliberation_id) if deliberation_id else None,
                    expected_by,
                )
                # ON CONFLICT DO NOTHING returns no row when a concurrent worker (the
                # two services share this table) already inserted this (action,
                # outcome_node) — an atomic race backstop once the partial unique index
                # exists; a no-op before then, with the SELECT precheck carrying dedup.
                if row is not None:
                    ids.append(row["id"])
                # Guard against duplicate outcome nodes within this same batch too.
                if outcome.node_id is not None:
                    existing_pending.add(outcome.node_id)
            except Exception as e:
                log.warning("Failed to store prediction: %s", e)

        if ids:
            log.info("Stored %d predictions for action: %s", len(ids), result.action[:80])
        return ids

    async def prediction_stats(self) -> dict:
        """Return prediction metrics: total, by status, hit rate."""
        rows = await self.pool.fetch(
            "SELECT status, COUNT(*) as cnt FROM symbol_predictions GROUP BY status"
        )
        by_status = {r["status"]: r["cnt"] for r in rows}
        total = sum(by_status.values())
        confirmed = by_status.get("confirmed", 0)
        resolved = confirmed + by_status.get("refuted", 0) + by_status.get("expired", 0)
        return {
            "total": total,
            "by_status": by_status,
            "hit_rate": round(confirmed / resolved, 3) if resolved > 0 else 0,
        }

    # ── Dreamstate integration ─────────────────────────────

    def register_dreamstate(self, bridge: SymbolBridge) -> None:
        """Register prediction hooks in dreamstate cycle.

        R3 ordering: grounding runs FIRST so its signals feed into
        exploration (retrospective→prospective coupling). Imagination
        runs last, gated on grounding having confirmed predictions.
        """
        # Back-reference so the bridge's drive-verify path can ground a specific overdue
        # prediction directly (targeted, cheap) instead of firing a whole dreamstate.
        bridge._prediction_plugin = self
        # Grounding is the RETROSPECTIVE read-side pass — it resolves predictions already made
        # against observed outcomes (and feeds the drive-verify path). It always runs; it does not
        # generate new predictions. Confounder detection is analysis OVER grounding results, so it
        # rides with grounding too.
        bridge.register_post_dreamstate(
            "prediction_ground", self._dreamstate_ground,
        )
        bridge.register_post_dreamstate(
            "prediction_confounders", self._dreamstate_detect_confounders,
            depends_on="prediction_ground",
        )
        # Explore + imagine GENERATE new predictions during dreamstate — gated by dreamstate_enabled
        # (config.settings.prediction_dreamstate_enabled, default True). Before T100 this flag was
        # inert (the generation hooks registered unconditionally); honor it HERE so both wiring paths
        # that call register_dreamstate — AgentRuntime._wire_prediction and mcp_integration — respect
        # it. Off = keep grounding (resolve outstanding predictions) but stop background generation.
        # imagine depends_on explore, so the two are gated together (no dangling dependency when off).
        if self._config.dreamstate_enabled:
            bridge.register_post_dreamstate(
                "prediction_explore", self._dreamstate_explore,
                depends_on="prediction_ground",
            )
            bridge.register_post_dreamstate(
                "prediction_imagine", self._dreamstate_imagine,
                depends_on="prediction_explore",
            )
            log.info("Prediction plugin: registered dreamstate hooks "
                     "(ground → explore → imagine + confounders)")
        else:
            log.info("Prediction plugin: registered grounding + confounders only "
                     "(prediction_dreamstate_enabled=False — background generation off)")

    async def _dreamstate_ground(self) -> GroundingStats:
        """Ground previous predictions against observed outcomes.

        Returns GroundingStats with R3 coupling signals for the
        exploration phase that follows.
        """
        stats = await self.ground_predictions()
        # Store grounding results for the coupled exploration phase
        self._last_grounding = stats
        log.info(
            "Prediction grounding: %d checked, %d confirmed, %d refuted, %d expired",
            stats.checked, stats.confirmed, stats.refuted, stats.expired,
        )
        return stats

    async def _dreamstate_explore(self) -> None:
        """Explore predicted outcomes for recent actions.

        R3: Also runs retrospective exploration from grounding signals —
        confirmed outcomes get forward projection ("what happens after
        the confirmed consequence?"), refuted actions get re-prediction
        with boosted depth ("what actually happened instead?").
        """
        # Standard reflective exploration
        results = await self.explore_recent_actions()
        total = sum(len(r.all_outcomes) for r in results)

        # R3: Retrospective exploration from grounding signals
        retro_results: list[PredictionResult] = []
        grounding = getattr(self, "_last_grounding", None)
        if grounding:
            retro_results = await self._explore_from_grounding(grounding)

        retro_total = sum(len(r.all_outcomes) for r in retro_results)
        log.info(
            "Prediction exploration: %d reflective → %d outcomes, "
            "%d retrospective → %d outcomes",
            len(results), total, len(retro_results), retro_total,
        )

    async def _dreamstate_imagine(self) -> None:
        """Explore outcomes of never-taken actions (R4).

        Budget-aware: only runs if grounding confirmed at least one
        prediction, meaning the graph has reliable causal paths worth
        exploring further.
        """
        grounding = getattr(self, "_last_grounding", None)
        if not grounding or grounding.confirmed == 0:
            log.info("Prediction imagination: skipped (no confirmed predictions)")
            return

        results = await self.imagine_unexplored()
        total = sum(len(r.all_outcomes) for r in results)
        log.info(
            "Prediction imagination: %d unexplored actions → %d outcomes",
            len(results), total,
        )

    # ── Novelty gate (skip re-deriving open questions) ──────

    async def _pending_action_descriptions(self) -> set[str]:
        """Actions that already have an OPEN pending prediction — the novelty gate.

        Re-deriving a prediction whose action is still pending is wasted compute: it's a
        question the system already asked and cannot yet answer. Once grounding resolves
        those predictions (→ no longer ``pending``), the action becomes genuinely
        re-predictable (we actually learned the outcome). Returns an empty set — fail-open,
        never block exploration — on error or when the gate is disabled.

        NOTE: this gate is deliberately COARSE — it blocks an action while ANY of its
        predictions are still pending, so a genuinely new outcome for that action waits
        until the existing ones resolve (a bounded delay, not permanent suppression). Finer
        ``(action, outcome_node)`` dedup happens at store time. Callers MUST pass the exact
        string that will be stored as ``action_description`` so the membership test holds.
        """
        if not self._config.novelty_gate_enabled:
            return set()
        try:
            rows = await self.pool.fetch(
                "SELECT DISTINCT action_description FROM symbol_predictions "
                "WHERE status = 'pending'"
            )
            return {r["action_description"] for r in rows}
        except Exception as e:
            log.warning("Novelty gate: failed to load pending actions (fail-open): %s", e)
            return set()

    # ── Confounder detection (dreamstate) ───────────────────

    async def _dreamstate_detect_confounders(self) -> int:
        """Detect potential confounder patterns in the causal graph.

        Finds triangle patterns A→B, A→C, B→C where A is a common cause
        of both B and C — making the B→C edge potentially spurious.
        Marks B→C edge metadata with confounder_node_ids.

        Returns the number of edges marked.
        """
        try:
            rows = await self.pool.fetch(
                """
                SELECT
                    bc.id AS edge_id,
                    a.id AS confounder_id,
                    a.label AS confounder_label,
                    b.label AS source_label,
                    c.label AS target_label
                FROM symbol_edges bc
                JOIN symbol_edges ab ON ab.target_id = bc.source_id
                JOIN symbol_edges ac ON ac.source_id = ab.source_id
                    AND ac.target_id = bc.target_id
                JOIN symbol_nodes a ON a.id = ab.source_id
                JOIN symbol_nodes b ON b.id = bc.source_id
                JOIN symbol_nodes c ON c.id = bc.target_id
                WHERE bc.edge_type = ANY($1)
                  AND ab.edge_type = ANY($1)
                  AND ac.edge_type = ANY($1)
                  AND NOT a.archived AND NOT b.archived AND NOT c.archived
                  AND bc.metadata->>'confounder_checked' IS NULL
                LIMIT 50
                """,
                list(CAUSAL_EDGE_TYPES),
            )
        except Exception as e:
            log.warning("Confounder detection query failed: %s", e)
            return 0

        if not rows:
            log.info("Confounder detection: no unchecked causal triangles found")
            return 0

        # Group confounders by edge
        edge_confounders: dict[int, list[dict]] = {}
        for row in rows:
            eid = row["edge_id"]
            edge_confounders.setdefault(eid, []).append({
                "node_id": row["confounder_id"],
                "label": row["confounder_label"],
            })

        marked = 0
        for edge_id, confounders in edge_confounders.items():
            try:
                await self.pool.execute(
                    """
                    UPDATE symbol_edges
                    SET metadata = metadata || $2::jsonb
                    WHERE id = $1
                    """,
                    edge_id,
                    json.dumps({
                        "confounder_checked": True,
                        "confounder_node_ids": [c["node_id"] for c in confounders],
                        "confounder_labels": [c["label"] for c in confounders],
                    }),
                )
                marked += 1
            except Exception as e:
                log.warning("Failed to mark confounder on edge %d: %s", edge_id, e)

        log.info(
            "Confounder detection: marked %d edges with potential confounders",
            marked,
        )
        return marked

    # ── R3: Retrospective exploration ─────────────────────

    async def _explore_from_grounding(
        self,
        grounding: GroundingStats,
    ) -> list[PredictionResult]:
        """Run forward projections from grounding signals.

        For confirmed outcomes: "what happens AFTER the confirmed consequence?"
        For refuted actions: re-predict with deeper params.
        """
        pending_actions = await self._pending_action_descriptions()
        results: list[PredictionResult] = []

        # Forward from confirmed outcome nodes
        for node_id in grounding.confirmed_outcome_node_ids[:5]:
            try:
                # Get the node's label for embedding
                label = await self.pool.fetchval(
                    "SELECT label FROM symbol_nodes WHERE id = $1", node_id,
                )
                if not label:
                    continue
                action = f"consequence of confirmed outcome: {label}"
                if action in pending_actions:
                    continue  # novelty gate: open pending prediction already exists
                result = await self.predict(
                    action,
                    params=EXPLORATION_PREDICTION_PARAMS,
                    store=True,
                    source="retrospective",
                )
                if result.all_outcomes:
                    results.append(result)
            except Exception as e:
                log.warning("Retrospective forward exploration failed for node %d: %s",
                            node_id, e)

        # Re-predict refuted actions with deeper params
        deep_params = ActivationParams(
            max_hops=self._config.params.max_hops + 1,
            decay_factor=self._config.params.decay_factor,
            max_activated_nodes=self._config.params.max_activated_nodes + 20,
            timeout_ms=self._config.params.timeout_ms * 2,
            threshold_scale=self._config.params.threshold_scale * 0.8,
            edge_type_filter=CAUSAL_EDGE_TYPES,
        )
        for action_desc in grounding.refuted_action_descriptions[:3]:
            if action_desc in pending_actions:
                continue  # novelty gate: open pending prediction already exists
            try:
                result = await self.predict(
                    action_desc,
                    params=deep_params,
                    store=True,
                    source="retrospective",
                )
                if result.all_outcomes:
                    results.append(result)
            except Exception as e:
                log.warning("Retrospective re-prediction failed: %s", e)

        return results

    # ── R4: Unexperienced state exploration ────────────────

    async def imagine_unexplored(
        self,
        limit: int | None = None,
        min_outgoing_causal: int | None = None,
        max_activation_count: int | None = None,
    ) -> list[PredictionResult]:
        """Predict outcomes of actions the agent has NEVER taken.

        Finds nodes in the graph with outgoing causal edges but low
        activation counts — actions that exist in the knowledge base
        but have rarely or never been explored. Runs predictions from
        each, storing results with source='imaginative'.

        This is counterfactual imagination: "what WOULD happen if we
        did something we've never tried?"
        """
        _limit = limit or self._config.imagine_limit
        _min_causal = min_outgoing_causal or self._config.imagine_min_causal_edges
        _max_act = max_activation_count or self._config.imagine_max_activation_count

        # Find unexplored causal source nodes
        try:
            rows = await self.pool.fetch(
                """
                SELECT n.id, n.label, n.node_type, n.activation_count,
                       COUNT(e.id) AS causal_edge_count
                FROM symbol_nodes n
                JOIN symbol_edges e ON e.source_id = n.id
                WHERE NOT n.archived
                  AND n.activation_count <= $1
                  AND e.edge_type = ANY($2)
                GROUP BY n.id, n.label, n.node_type, n.activation_count
                HAVING COUNT(e.id) >= $3
                ORDER BY n.activation_count ASC, COUNT(e.id) DESC
                LIMIT $4
                """,
                _max_act,
                list(CAUSAL_EDGE_TYPES),
                _min_causal,
                _limit,
            )
        except Exception as e:
            log.warning("Failed to find unexplored causal nodes: %s", e)
            return []

        pending_actions = await self._pending_action_descriptions()
        results: list[PredictionResult] = []
        skipped = 0
        for row in rows:
            action = f"hypothetical action: {row['label']}"
            if action in pending_actions:
                skipped += 1  # novelty gate: this action already has an open pending prediction
                continue
            try:
                result = await self.predict(
                    action,
                    params=EXPLORATION_PREDICTION_PARAMS,
                    store=True,
                    source="imaginative",
                )
                if result.all_outcomes:
                    results.append(result)
                    log.info(
                        "Imagined [%s] (activated %d times, %d causal edges): %d outcomes",
                        row["label"], row["activation_count"],
                        row["causal_edge_count"], len(result.all_outcomes),
                    )
            except Exception as e:
                log.warning("Imagination failed for node %d (%s): %s",
                            row["id"], row["label"], e)

        if skipped:
            log.info("Imagination: skipped %d action(s) with open pending predictions "
                     "(novelty gate)", skipped)
        return results

    # ── Standard reflective exploration ────────────────────

    async def explore_recent_actions(self) -> list[PredictionResult]:
        """Find recent actions from nmem LTM and run predictions for each.

        Called during dreamstate. Uses deeper exploration params.
        """
        lookback = self._config.action_lookback_hours
        limit = self._config.max_recent_actions

        try:
            rows = await self.pool.fetch(
                """
                SELECT id, content
                FROM nmem_long_term_memory
                WHERE created_at > NOW() - make_interval(hours => $1)
                ORDER BY created_at DESC
                LIMIT $2
                """,
                lookback,
                limit,
            )
        except Exception as e:
            log.warning("Failed to query recent actions: %s", e)
            return []

        pending_actions = await self._pending_action_descriptions()
        results: list[PredictionResult] = []
        for row in rows:
            content = row["content"]
            if not content or len(content) < 10:
                continue
            action = content[:500]
            if action in pending_actions:
                continue  # novelty gate: already an open pending prediction for this action
            try:
                result = await self.predict(
                    action,
                    params=EXPLORATION_PREDICTION_PARAMS,
                    store=True,
                    source="reflective",
                )
                if result.all_outcomes:
                    results.append(result)
            except Exception as e:
                log.warning("Prediction exploration failed for LTM #%d: %s", row["id"], e)

        return results

    # ── Grounding (with LTD fix + R3 signals) ──────────────

    async def ground_predictions(
        self,
        lookback_hours: int | None = None,
        prediction_ids: list[int] | None = None,
    ) -> GroundingStats:
        """Check pending predictions against recent nmem entries.

        For each pending prediction older than 24h:
        - Search LTM for entries matching the predicted outcome
        - If found: confirm + apply LTP to causal path edges
        - If not found after grounding window: check for contradicting
          evidence → refute + apply LTD, or expire

        ``prediction_ids`` (drive-verify path): guarantee those specific predictions are in
        this batch — ordered FIRST and exempt from the 24h age gate (an overdue-prediction
        verify intent targets exactly these) — then fill the rest of the batch with the oldest
        overdue pending. Lets a targeted verify resolve its own driver *and* keep draining the
        backlog in one cheap grounding pass (no full dreamstate).

        Returns GroundingStats with R3 coupling signals.
        """
        max_age = lookback_hours or self._config.grounding_lookback_hours
        stats = GroundingStats()

        try:
            # T017/PRED-002 batch fairness: now that a future-deadline row is preserved past its
            # created_at TTL (it must not resolve early), it would otherwise sort oldest-first and
            # monopolise every LIMIT-100 pass, starving newer already-eligible predictions.
            # Prioritise rows by ACTUAL resolution eligibility — the SAME flag- and grace-aware
            # expression the resolution gate uses below (deadline passed + grace, or deadline-less &
            # TTL-aged; flag off → TTL only) — so the eligible backlog always drains first and
            # neither future-deadline, within-grace, nor younger deadline-less rows can starve it.
            # Not-yet-eligible rows still fill leftover slots (confirm-checked, never resolved early).
            grace_h = config.settings.prediction_deadline_grace_hours
            _dl = config.settings.prediction_deadline_resolution
            if prediction_ids:
                if _dl:
                    _elig = ("((expected_by IS NOT NULL AND expected_by < NOW() - make_interval(hours => $2))"
                             " OR (expected_by IS NULL AND created_at < NOW() - make_interval(hours => $3)))")
                    _params = [prediction_ids, grace_h, max_age]
                else:
                    _elig = "(created_at < NOW() - make_interval(hours => $2))"
                    _params = [prediction_ids, max_age]
                predictions = await self.pool.fetch(
                    f"""
                    SELECT id, action_description, outcome_label, outcome_node_id,
                           causal_chain, causal_path_edges, causal_path_nodes,
                           confidence, created_at
                    FROM symbol_predictions
                    WHERE status = 'pending'
                      AND (id = ANY($1::bigint[])
                           OR created_at < NOW() - INTERVAL '24 hours')
                    ORDER BY (id = ANY($1::bigint[])) DESC,
                             array_position($1::bigint[], id),
                             {_elig} DESC,
                             created_at ASC
                    LIMIT 100
                    """,
                    *_params,
                )
            else:
                if _dl:
                    _elig = ("((expected_by IS NOT NULL AND expected_by < NOW() - make_interval(hours => $1))"
                             " OR (expected_by IS NULL AND created_at < NOW() - make_interval(hours => $2)))")
                    _params = [grace_h, max_age]
                else:
                    _elig = "(created_at < NOW() - make_interval(hours => $1))"
                    _params = [max_age]
                predictions = await self.pool.fetch(
                    f"""
                    SELECT id, action_description, outcome_label, outcome_node_id,
                           causal_chain, causal_path_edges, causal_path_nodes,
                           confidence, created_at
                    FROM symbol_predictions
                    WHERE status = 'pending'
                      AND created_at < NOW() - INTERVAL '24 hours'
                    ORDER BY {_elig} DESC, created_at ASC
                    LIMIT 100
                    """,
                    *_params,
                )
        except Exception as e:
            log.warning("Failed to fetch pending predictions: %s", e)
            return stats

        if not predictions:
            return stats

        embedder = self._graph.embedder

        for pred in predictions:
            stats.checked += 1
            try:
                outcome_emb = embedder.embed(pred["outcome_label"])

                # `confirming` = LTM entries that confirm the predicted outcome.
                # Left None until resolved so we can fall back to embedding-only
                # grounding when LLM grounding is off OR the LLM judge fails.
                confirming = None
                # T016: the LLM judge's tri-state verdict, hoisted so the refute-vs-expire branch
                # below can honour an explicit "refuted" (authoritative → LTD) and treat "unknown"
                # as a genuine non-resolution. None = judge off / no candidates / error → the branch
                # falls back to the embedding action-mention heuristic.
                verdict = None
                if self._config.grounding_llm_enabled:
                    # Gather broader candidate memories (abstract predicted
                    # outcome labels rarely clear the strict embedding gate) and
                    # let the LLM judge whether the outcome actually occurred.
                    candidates = await self.pool.fetch(
                        """
                        SELECT id, content,
                               1 - (embedding <=> $1::vector) AS similarity
                        FROM nmem_long_term_memory
                        WHERE created_at > $2
                          AND embedding IS NOT NULL
                          AND 1 - (embedding <=> $1::vector) > $3
                        ORDER BY similarity DESC
                        LIMIT 6
                        """,
                        json.dumps(outcome_emb),
                        # naive LTM.created_at vs aware pred.created_at → strip tz.
                        _naive(pred["created_at"]),
                        config.settings.prediction_grounding_llm_candidate_similarity,
                    )
                    if candidates:
                        verdict = await self._llm_judge_grounding(
                            pred["action_description"], pred["outcome_label"],
                            [dict(c) for c in candidates],
                        )
                    if verdict is not None:
                        await viz_emit("prediction.grounded", {"id": pred["id"], "verdict": verdict})
                    if verdict == "confirmed":
                        confirming = candidates
                    elif verdict in ("refuted", "unknown"):
                        # Trust the LLM's "no": skip confirmation and let the
                        # expiry/refute branch below handle it.
                        confirming = []
                    # verdict is None (no candidates or LLM error) → leave
                    # `confirming` None so we fall back to embedding grounding.

                if confirming is None:
                    # Embedding-only confirming search (default path + fallback)
                    confirming = await self.pool.fetch(
                        f"""
                        SELECT id, content,
                               1 - (embedding <=> $1::vector) AS similarity
                        FROM nmem_long_term_memory
                        WHERE created_at > $2
                          AND embedding IS NOT NULL
                          AND 1 - (embedding <=> $1::vector) > {config.settings.prediction_grounding_similarity}
                        ORDER BY similarity DESC
                        LIMIT 3
                        """,
                        json.dumps(outcome_emb),
                        # naive LTM.created_at vs aware pred.created_at → strip tz.
                        _naive(pred["created_at"]),
                    )

                raw_edges = pred["causal_path_edges"]
                path_edges = (
                    raw_edges if isinstance(raw_edges, list)
                    else json.loads(raw_edges) if raw_edges
                    else []
                )

                if confirming:
                    # Confirmed — LTP + R3 coupling signals
                    entry_ids = [r["id"] for r in confirming]
                    # Transition-guarded (AND status='pending' … RETURNING): the online
                    # resolver (resolve_against_outcome) and a concurrent drive-verify can
                    # both target the same row, so an unguarded UPDATE would re-apply LTP on
                    # an already-confirmed prediction (plasticity corruption). Only the pass
                    # that wins the pending→confirmed transition applies plasticity.
                    transitioned = await self.pool.fetchval(
                        """
                        UPDATE symbol_predictions
                        SET status = 'confirmed',
                            confirmed_by = $2::jsonb,
                            resolved_at = NOW()
                        WHERE id = $1 AND status = 'pending'
                        RETURNING id
                        """,
                        pred["id"],
                        json.dumps(entry_ids),
                    )
                    if transitioned is None:
                        continue  # already resolved by a concurrent pass — no double plasticity
                    stats.confirmed += 1

                    if path_edges:
                        await apply_ltp(self.pool, path_edges)
                        stats.ltp_applied += len(path_edges)

                        # Somatic marker: tag edges with positive outcome signal
                        if config.settings.self_model_somatic_markers:
                            await _update_somatic_markers(self.pool, path_edges, outcome=1.0)

                    # R3: Record coupling signals
                    if pred["outcome_node_id"]:
                        stats.confirmed_outcome_node_ids.append(pred["outcome_node_id"])
                    stats.confirmed_causal_paths.append(path_edges)

                    # Thread the temporal chain as a byproduct of confirmation (flag-gated,
                    # fail-open) — action-concept → outcome, stamped with the verdict. Covers
                    # BOTH retrospective (reflective) and online (action) predictions.
                    await self._thread_temporal_link(pred, verdict="confirmed")

                    log.info(
                        "Prediction #%d confirmed: %s (by LTM entries %s)",
                        pred["id"], pred["outcome_label"], entry_ids,
                    )
                else:
                    # Check if resolution-eligible. Legacy: created_at older than max_age
                    # (grounding_lookback_hours). Deadline-resolution (opt-in): ALSO eligible once
                    # `expected_by` has passed (+ grace) — so an overdue prediction resolves on its
                    # deadline instead of lingering until created_at+TTL (which leaves its uncertainty
                    # concern undischargeable). created_at TTL stays as the fallback for deadline-less
                    # predictions. Same refute-vs-expire branch below either way.
                    if config.settings.prediction_deadline_resolution:
                        # T017/PRED-002: a prediction WITH a deadline resolves on `expected_by`
                        # (+ grace) — the created_at TTL arm must be guarded `expected_by IS NULL`
                        # so it applies ONLY to deadline-less rows. Without the guard the OR fired
                        # the age arm regardless of the deadline, so a slow effect due at 96h could
                        # expire/LTD at created_at+max_age (e.g. 49h) — penalised before its own
                        # expected time.
                        age_check = await self.pool.fetchval(
                            """
                            SELECT (expected_by IS NOT NULL
                                    AND expected_by < NOW() - make_interval(hours => $1))
                                OR (expected_by IS NULL
                                    AND created_at < NOW() - make_interval(hours => $2))
                            FROM symbol_predictions WHERE id = $3
                            """,
                            config.settings.prediction_deadline_grace_hours,
                            max_age,
                            pred["id"],
                        )
                    else:
                        age_check = await self.pool.fetchval(
                            """
                            SELECT created_at < NOW() - make_interval(hours => $1)
                            FROM symbol_predictions WHERE id = $2
                            """,
                            max_age,
                            pred["id"],
                        )
                    if age_check:
                        # Refute vs expire. T016/PRED-001: an explicit LLM "refuted" is
                        # AUTHORITATIVE — the judge saw the action happen and the predicted outcome
                        # NOT occur (or the opposite) → refute + LTD. Pre-fix this verdict was
                        # discarded and re-derived from action-embedding-similarity + age, usually
                        # landing as `expired` with NO negative learning. An "unknown" verdict is a
                        # genuine non-resolution → expire; we do NOT let the weak action-mention
                        # heuristic manufacture a refutation from a mere topical mention (the inverse
                        # PRED-001 failure). Only when the judge did NOT decide (verdict is None:
                        # grounding-LLM off / no candidates / judge error) do we fall back to that
                        # embedding signal.
                        should_refute = False
                        if verdict == "refuted":
                            should_refute = True
                        elif verdict is None:
                            # Fallback heuristic: LTM mentions the action but not the outcome.
                            action_emb = embedder.embed(pred["action_description"])
                            action_mentioned = await self.pool.fetchval(
                                """
                                SELECT COUNT(*) FROM nmem_long_term_memory
                                WHERE created_at > $2
                                  AND embedding IS NOT NULL
                                  AND 1 - (embedding <=> $1::vector) > 0.6
                                """,
                                json.dumps(action_emb),
                                # naive LTM.created_at vs aware pred.created_at → strip tz.
                                _naive(pred["created_at"]),
                            )
                            should_refute = bool(action_mentioned and action_mentioned > 0)

                        if should_refute:
                            # Transition-guarded (see the confirm branch): only the pass that
                            # wins pending→refuted applies LTD, so an online/dreamstate race
                            # can't double-weaken the path.
                            transitioned = await self.pool.fetchval(
                                """
                                UPDATE symbol_predictions
                                SET status = 'refuted', resolved_at = NOW()
                                WHERE id = $1 AND status = 'pending'
                                RETURNING id
                                """,
                                pred["id"],
                            )
                            if transitioned is None:
                                continue  # already resolved by a concurrent pass — no double LTD
                            stats.refuted += 1

                            # Apply LTD to weaken the causal path — the prediction was REFUTED, so this
                            # path was falsified (contradiction, recovery-eligible), not merely unused. (T120)
                            if path_edges:
                                await apply_ltd(self.pool, path_edges, cause="contradiction")
                                stats.ltd_applied += len(path_edges)

                                # Somatic marker: tag edges with negative outcome signal
                                if config.settings.self_model_somatic_markers:
                                    await _update_somatic_markers(self.pool, path_edges, outcome=-1.0)

                            # R3: Record for retrospective re-prediction
                            stats.refuted_action_descriptions.append(
                                pred["action_description"]
                            )

                            log.info(
                                "Prediction #%d refuted: %s (%s)",
                                pred["id"], pred["outcome_label"],
                                "LLM judge" if verdict == "refuted"
                                else "action observed, outcome absent",
                            )

                            # 0.6.0 Stage C: emit prediction.failed so the
                            # bridge's surprise handler can route this into
                            # an abductive hypothesis ("why did the
                            # predicted outcome not occur?"). Fire-and-
                            # forget — the prediction refutation has
                            # already succeeded, the abductive trigger is
                            # decorative if it fails.
                            from nmem_sym.drive_events import drive_emit
                            await drive_emit("prediction.failed", {
                                "prediction_id": pred["id"],
                                "outcome_label": pred["outcome_label"],
                                "action_description": pred["action_description"],
                            })
                        else:
                            # Unknown judgment, or no fallback evidence → expire.
                            # Transition-guarded so a concurrent online confirm/refute isn't
                            # clobbered back to 'expired' (no plasticity here, but it would
                            # lose a real resolution).
                            expired = await self.pool.fetchval(
                                """
                                UPDATE symbol_predictions
                                SET status = 'expired', resolved_at = NOW()
                                WHERE id = $1 AND status = 'pending'
                                RETURNING id
                                """,
                                pred["id"],
                            )
                            if expired is not None:
                                stats.expired += 1

            except Exception as e:
                log.warning("Grounding failed for prediction #%d: %s", pred["id"], e)

        return stats

    # ── Online action prediction (forward model at dispatch time) ──

    async def predict_online_action(
        self, action: str, *, action_type: str | None = None, action_key: str | None = None,
    ) -> int:
        """Emit a forward prediction at the MOMENT an action is dispatched.

        The online counterpart to the retrospective dreamstate producers
        (explore_recent_actions / imagine / retrospective): those hindcast in sleep;
        this fires *before* the outcome, tagged source='action'. Returns the number of
        predictions stored (0 = abstained/nothing cleared the floor). Fail-open.

        Two producers:
          * SPECIALIZED (action_specialized_models + a recognized action_type/key): a
            learned Beta prior per (action_type, action_key, dim). Confidence is the
            posterior mean — independent of causal-graph reliability — so it clears the
            store floor where the graph-reuse tier collapses. Abstains on a cold / on-the-
            fence prior (predict-when-confident); the prior still learns via observe().
          * GRAPH-REUSE (fallback): predict_causal over the causal graph. Graph-only (LLM
            off → stays on the ~50-200ms path). DORMANT on a low-reliability graph.
        """
        # RECOGNIZED type (not mere truthiness) → specialized; else fall through to the
        # causal tier, so an unknown action_type is never silently dropped (codex P2 #1).
        if config.settings.action_specialized_models and _action_dims(action_type):
            return await self._predict_specialized(action, action_type, action_key or "")
        result = await self.predict_causal(
            action, mode="observe", llm_reasoning=False,
            store=True, source="action",
        )
        return len(result.all_outcomes)

    async def _predict_specialized(self, action: str, action_type: str, action_key: str) -> int:
        """Store one specialized prediction PER dim the action type tracks (a message predicts
        both 'reply' and 'latency'), each from its learned prior, or skips a dim whose
        forecaster abstains (cold / on the fence / too variable). Each row is a source='action'
        symbol_prediction with confidence = the forecaster's confidence and the forecast stashed
        in activation_params (dim + predicted target) so resolve can score it. No causal path —
        these are frequency anchors, not graph inferences. Novelty-gated per (action, type, key,
        DIM). Returns the number of rows stored."""
        from nmem_sym import action_models as am
        stored = 0
        for dim in am.dims_for(action_type):
            try:
                if dim == "latency":
                    lf = await am.forecast_latency(self.pool, action_type, action_key)
                    if lf is None:
                        continue
                    label, conf = lf.label, lf.confidence
                    params = {"specialized": True, "action_type": action_type,
                              "action_key": action_key, "dim": "latency",
                              "predicted_bucket": lf.bucket, "mean": lf.mean, "n": lf.n}
                elif dim in am._CATEGORICAL_VOCAB:
                    cf = await am.forecast_categorical(self.pool, action_type, action_key, dim)
                    if cf is None:
                        continue
                    label, conf = cf.label, cf.confidence
                    params = {"specialized": True, "action_type": action_type,
                              "action_key": action_key, "dim": dim,
                              "predicted_bucket": cf.bucket, "n": cf.n}
                else:
                    fc = await am.forecast(self.pool, action_type, action_key, dim)
                    if fc is None:
                        continue
                    label, conf = fc.label, fc.confidence
                    params = {"specialized": True, "action_type": action_type,
                              "action_key": action_key, "dim": dim,
                              "predicted": fc.predicted, "n": fc.n}
                # Novelty gate per (action, type, key, DIM) — one open forecast per dim, so a
                # recurring action can't pile up rows one outcome would score at once (P2 #3).
                # SELECT-then-INSERT is not atomic against a concurrent identical dispatch (rare;
                # a duplicate pending row would score twice — bounded, self-averaging) — accepted,
                # same as the binary gate, rather than an expression unique index on JSONB fields.
                exists = await self.pool.fetchval(
                    "SELECT 1 FROM symbol_predictions WHERE action_description = $1 "
                    "AND source = 'action' AND status = 'pending' "
                    "AND activation_params->>'specialized' = 'true' "
                    "AND activation_params->>'action_type' = $2 "
                    "AND activation_params->>'action_key' = $3 "
                    "AND activation_params->>'dim' = $4 LIMIT 1",
                    action, action_type, action_key, dim,
                )
                if exists:
                    continue
                await self.pool.execute(
                    """
                    INSERT INTO symbol_predictions
                        (action_description, outcome_label, outcome_type, activation_strength,
                         path_reliability, confidence, source, expected_by, activation_params)
                    VALUES ($1, $2, $3, $4, $4, $4, 'action', NOW() + INTERVAL '24 hours', $5::jsonb)
                    """,
                    action, label, dim, conf, json.dumps(params),
                )
                stored += 1
            except Exception as e:  # noqa: BLE001 — a store hiccup never blocks a dispatch
                log.warning("specialized prediction store failed (fail-open) dim=%s: %s", dim, e)
        if stored:
            await viz_emit("prediction.made", {"count": stored, "horizon": "action_prior"})
        return stored

    async def _resolve_specialized(
        self, action: str, action_type: str, action_key: str, success: bool,
        outcome_text: str, stats: GroundingStats, latency_s: float | None = None,
        assessment: dict | None = None, responded: bool | None = None,
    ) -> None:
        """``success`` = the binary reply/success hit (a message's = the recipient ENGAGED);
        ``responded`` = a real response actually arrived. They differ for a message: a reply
        assessed 'ignored' engaged=False but DID respond — its latency/valence/tone are real and
        must train (codex P2 #2), and a genuine no-response must never confirm a categorical
        forecast off a fallback assessment (codex P2 #1). So latency + categorical dims gate on
        `responded`; only the binary reply dim gates on `success`. `responded` defaults to
        `success` (tool/pursuit have no such dims).

        observe-always + score, across every dim the action type tracks. (1) Fold the
        outcome into each dim's prior (binary success/reply → Beta; latency → running mean/std,
        only when a response arrived) so the priors learn even while the forecaster abstains.
        (2) Score each stored specialized prediction by its dim: a binary dim by predicted mode
        vs actual; a latency dim by predicted bucket vs the actual latency's bucket (or refuted
        if no response came). No plasticity. Fail-open.

        observe is per-resolve-call by design (observe-always). It is NOT deduped against a
        double-resolve of the SAME outcome — the hooks fire resolve once per real outcome and a
        frequency prior is robust to a rare +1 (accepted, codex P2 #2)."""
        from nmem_sym import action_models as am
        _responded = success if responded is None else bool(responded)

        def _actual_bucket(d: str) -> str | None:
            """The observed bucket for a categorical dim from the reply assessment, or None
            (no assessment / out-of-vocab / a value the judge didn't provide)."""
            if not assessment:
                return None
            if d == "valence":
                v = assessment.get("valence")
                return am.valence_bucket(float(v)) if isinstance(v, (int, float)) else None
            return am.normalize_bucket(d, str(assessment.get(d) or ""))

        for dim in am.dims_for(action_type):
            if dim == "latency":
                if _responded and latency_s is not None:
                    await am.observe_latency(self.pool, action_type, action_key, latency_s)
            elif dim in am._CATEGORICAL_VOCAB:
                if _responded:                       # a real response (even 'ignored') is assessable
                    b = _actual_bucket(dim)
                    if b is not None:
                        await am.observe_categorical(self.pool, action_type, action_key, dim, b)
            else:
                await am.observe(self.pool, action_type, action_key, dim, success)
        try:
            # Scope by (type, key) — a tool and a message sharing an action string aren't
            # cross-resolved; each dim's single open forecast is scored once (codex P2 #3).
            rows = await self.pool.fetch(
                """
                SELECT id, activation_params FROM symbol_predictions
                WHERE action_description = $1 AND source = 'action' AND status = 'pending'
                  AND activation_params->>'specialized' = 'true'
                  AND activation_params->>'action_type' = $2
                  AND activation_params->>'action_key' = $3
                ORDER BY created_at DESC LIMIT 5
                """,
                action, action_type, action_key,
            )
        except Exception as e:  # noqa: BLE001
            log.debug("specialized resolve fetch failed (fail-open): %s", e)
            return
        for r in rows:
            stats.checked += 1
            try:
                ap = r["activation_params"]
                ap = ap if isinstance(ap, dict) else json.loads(ap or "{}")
                dim = ap.get("dim")
                if dim == "latency":
                    if not _responded:
                        verdict = "refuted"      # no response → the timing forecast didn't hold
                        why = outcome_text or "no response"
                    elif latency_s is None:
                        continue                 # replied but timing unknown → leave pending
                    else:
                        actual = am._latency_bucket(float(latency_s))
                        verdict = "confirmed" if ap.get("predicted_bucket") == actual else "refuted"
                        why = f"responded {actual} ({float(latency_s):.0f}s)"
                    detail = ap.get("predicted_bucket")
                elif dim in am._CATEGORICAL_VOCAB:
                    if not _responded:
                        verdict = "refuted"      # no response → the forecast didn't hold
                        why = outcome_text or "no response"
                    else:
                        actual = _actual_bucket(dim)
                        if actual is None:
                            continue             # replied but not assessable → leave pending
                        verdict = "confirmed" if ap.get("predicted_bucket") == actual else "refuted"
                        why = f"{dim}: {actual}"
                    detail = ap.get("predicted_bucket")
                else:
                    detail = bool(ap.get("predicted"))
                    verdict = "confirmed" if detail == bool(success) else "refuted"
                    why = outcome_text
                # Store the "why" so the wake can render a refuted forecast WITH its reason.
                updated = await self.pool.fetchval(
                    "UPDATE symbol_predictions SET status=$2, resolved_at=NOW(), "
                    "resolved_outcome=$3 WHERE id=$1 AND status='pending' RETURNING id",
                    r["id"], verdict, (why or "")[:500],
                )
                if updated is None:
                    continue
                if verdict == "confirmed":
                    stats.confirmed += 1
                else:
                    stats.refuted += 1
                await viz_emit("prediction.grounded", {"id": r["id"], "verdict": verdict})
                log.info("Specialized prediction #%d %s (%s/%s dim=%s predicted=%s)",
                         r["id"], verdict, action_type, action_key, dim, detail)
            except Exception as e:  # noqa: BLE001
                log.warning("specialized resolve failed for pred #%s: %s", r["id"], e)

    async def resolve_against_outcome(
        self,
        action: str,
        outcome_text: str,
        *,
        success: bool,
        max_outcomes: int = 5,
        action_type: str | None = None,
        action_key: str | None = None,
        latency_s: float | None = None,
        assessment: dict | None = None,
        responded: bool | None = None,
    ) -> GroundingStats:
        """Immediately resolve the OPEN predictions for `action` against its now-known,
        authoritative outcome — the online counterpart to dreamstate ground_predictions.
        ``latency_s`` (message path): the response latency, folded into the 'latency' dim.
        ``assessment`` (message path): {valence: -1..1, engagement: str, tone: str} from the
        reply judge, folded into the categorical valence/engagement/tone dims.

        Specialized route (action_specialized_models + recognized action_type): observe the
        outcome into the Beta prior (ALWAYS — learning happens even when we abstained from
        predicting) and score any stored specialized prediction (predicted mode == actual →
        confirmed, else refuted). `success` carries the dim-appropriate boolean (tool/pursuit
        = succeeded; message = replied). No plasticity — these are frequency anchors, not
        causal paths. Returns after the specialized path (the causal grounding below is for
        the graph-reuse tier only).

        Keyed by (action_description, source='action') — no id plumbing across the async
        dispatch/response gap, and scoped to THIS producer's own rows so it never consumes
        a dreamstate 'reflective' prediction that happens to share the action text (those
        stay for dreamstate grounding). Reuses the SAME LLM grounding judge, feeding the
        real outcome text (not an LTM search) as the single evidence item; falls back to
        embedding similarity when the judge is off/unavailable. Confirms/refutes exactly
        as the dreamstate branch does (LTP/LTD + somatic markers + the flag-gated temporal
        link). An 'unknown' verdict is a genuine non-resolution → left pending for
        dreamstate. Fail-open: never raises into a dispatch/response path.

        Non-atomicity note: the status flip and the plasticity write are separate
        statements (as in the dreamstate path — apply_ltp owns its own connection). The
        order is deliberate — flip status FIRST, then apply plasticity — so a failure
        between them yields under-reinforcement (benign, a lost increment), never
        double-reinforcement (corruption). The transition guard makes a retry a no-op.
        """
        stats = GroundingStats()

        # Specialized route (RECOGNIZED type, not mere truthiness): learn the prior (always)
        # + score the stored forecast. Unrecognized types fall through to the causal tier.
        if config.settings.action_specialized_models and _action_dims(action_type):
            await self._resolve_specialized(action, action_type, action_key or "",
                                            success, outcome_text, stats, latency_s, assessment,
                                            responded)
            return stats

        try:
            rows = await self.pool.fetch(
                """
                SELECT id, action_description, outcome_label, outcome_type,
                       outcome_node_id, causal_path_nodes, causal_path_edges, confidence
                FROM symbol_predictions
                WHERE action_description = $1 AND status = 'pending'
                  AND source = 'action'
                ORDER BY confidence DESC
                LIMIT $2
                """,
                action, max_outcomes,
            )
        except Exception as e:
            log.warning("resolve_against_outcome fetch failed (fail-open): %s", e)
            return stats
        if not rows:
            return stats

        # Give the judge the authoritative ok-flag alongside the free-text outcome — a
        # terse outcome (e.g. a stack trace) plus "action FAILED" is a cleaner signal than
        # either alone. This is the only use of `success`: no hard-coded confirm/refute
        # heuristic derives from it (that would manufacture the vacuous signal we want to
        # avoid) — the judge decides.
        evidence_text = (
            f"[action {'succeeded' if success else 'FAILED'}] {outcome_text}".strip()
        )
        embedder = self._graph.embedder

        for pred in rows:
            stats.checked += 1
            try:
                verdict = None
                if self._config.grounding_llm_enabled and outcome_text:
                    verdict = await self._llm_judge_grounding(
                        pred["action_description"], pred["outcome_label"],
                        [{"content": evidence_text}],
                    )
                if verdict is not None:
                    await viz_emit("prediction.grounded",
                                   {"id": pred["id"], "verdict": verdict})
                if verdict is None and outcome_text:
                    # Embedding fallback: does the authoritative outcome match the
                    # predicted outcome? A low similarity is 'unknown' (leave pending),
                    # NOT a refutation — only the judge refutes, mirroring dreamstate.
                    sim = _cosine(embedder.embed(outcome_text),
                                  embedder.embed(pred["outcome_label"]))
                    if sim >= config.settings.prediction_grounding_similarity:
                        verdict = "confirmed"

                path_edges = _as_list(pred["causal_path_edges"])
                if verdict == "confirmed":
                    updated = await self.pool.fetchval(
                        "UPDATE symbol_predictions SET status='confirmed', "
                        "resolved_at=NOW(), resolved_outcome=$2 "
                        "WHERE id=$1 AND status='pending' RETURNING id",
                        pred["id"], (outcome_text or "")[:500],
                    )
                    if updated is None:
                        continue  # a concurrent worker already resolved it — no double LTP
                    stats.confirmed += 1
                    if path_edges:
                        await apply_ltp(self.pool, path_edges)
                        stats.ltp_applied += len(path_edges)
                        if config.settings.self_model_somatic_markers:
                            await _update_somatic_markers(self.pool, path_edges, outcome=1.0)
                    if pred["outcome_node_id"]:
                        stats.confirmed_outcome_node_ids.append(pred["outcome_node_id"])
                    stats.confirmed_causal_paths.append(path_edges)
                    await self._thread_temporal_link(pred, verdict="confirmed")
                    log.info("Online prediction #%d confirmed: %s",
                             pred["id"], pred["outcome_label"])
                elif verdict == "refuted":
                    updated = await self.pool.fetchval(
                        "UPDATE symbol_predictions SET status='refuted', "
                        "resolved_at=NOW(), resolved_outcome=$2 "
                        "WHERE id=$1 AND status='pending' RETURNING id",
                        pred["id"], (outcome_text or "")[:500],
                    )
                    if updated is None:
                        continue
                    stats.refuted += 1
                    if path_edges:
                        # Refuted → the causal path was falsified: LTD as contradiction
                        # (recovery-eligible), matching the dreamstate branch (T120).
                        await apply_ltd(self.pool, path_edges, cause="contradiction")
                        stats.ltd_applied += len(path_edges)
                        if config.settings.self_model_somatic_markers:
                            await _update_somatic_markers(self.pool, path_edges, outcome=-1.0)
                    stats.refuted_action_descriptions.append(pred["action_description"])
                    log.info("Online prediction #%d refuted: %s",
                             pred["id"], pred["outcome_label"])
                # unknown / None → leave pending; dreamstate grounding will resolve it
            except Exception as e:
                log.warning("resolve_against_outcome failed for pred #%s: %s",
                            pred["id"], e)
        return stats

    async def _thread_temporal_link(self, pred, *, verdict: str) -> None:
        """Thread a temporal_after edge action-concept → outcome as a byproduct of a
        confirmed prediction, so the temporal chain grows and every link carries the
        verdict. A DERIVED edge — empty source_ids + a `provenance` metadata tag —
        mirroring create_hebbian_shortcut (plasticity.py). Flag-gated, idempotent
        (ON CONFLICT DO NOTHING preserves any plasticity-owned weight), and fail-open:
        a chain-write failure must never unwind a real confirmation.

        `pred` must carry `causal_path_nodes` and `outcome_node_id` (both grounding
        SELECTs include them). The action end is the seed node — the first node on the
        causal path.
        """
        if not config.settings.temporal_edge_writing:
            return
        try:
            outcome_node_id = pred["outcome_node_id"]
            path_nodes = _as_list(pred["causal_path_nodes"])
            if outcome_node_id is None or not path_nodes:
                return
            action_node_id = path_nodes[0]
            if action_node_id == outcome_node_id:
                return
            conf = float(pred["confidence"] or 0.5)
            await self.pool.execute(
                """
                INSERT INTO symbol_edges (source_id, target_id, edge_type, weight,
                                          confidence, groundedness, source_ids, metadata)
                VALUES ($1, $2, 'temporal_after', $3, $3, 1, '[]'::jsonb, $4::jsonb)
                ON CONFLICT (source_id, target_id, edge_type) DO NOTHING
                """,
                action_node_id, outcome_node_id, conf,
                json.dumps({
                    "provenance": "prediction_resolution",
                    "prediction_id": pred["id"],
                    "verdict": verdict,
                }),
            )
            await viz_emit("edge.added", {
                "source_id": action_node_id, "target_id": outcome_node_id,
                "edge_type": "temporal_after",
            })
        except Exception as e:
            log.warning("temporal link write failed (fail-open) for pred #%s: %s",
                        pred["id"], e)

    # ── R2: Cross-turn deliberation ────────────────────────

    async def begin_deliberation(self) -> str:
        """Start a new cross-turn deliberation. Returns a UUID string."""
        return str(uuid.uuid4())

    async def resume_deliberation(self, deliberation_id: str) -> Deliberation:
        """Load all predictions linked to a deliberation.

        Returns a Deliberation with all predictions grouped by action,
        including any grounding that has occurred since predictions were made.
        """
        try:
            rows = await self.pool.fetch(
                """
                SELECT action_description, outcome_label, outcome_type,
                       confidence, path_reliability, status, created_at
                FROM symbol_predictions
                WHERE deliberation_id = $1
                ORDER BY created_at ASC
                """,
                uuid.UUID(deliberation_id),
            )
        except Exception as e:
            log.warning("Failed to load deliberation %s: %s", deliberation_id, e)
            rows = []

        actions = list(dict.fromkeys(r["action_description"] for r in rows))
        started = rows[0]["created_at"] if rows else None

        return Deliberation(
            id=deliberation_id,
            actions_considered=actions,
            started_at=started,
            status="open",
        )

    async def close_deliberation(
        self,
        deliberation_id: str,
        chosen_action: str,
    ) -> int:
        """Mark a deliberation as resolved with the chosen action.

        Updates all predictions in this deliberation. Returns count updated.
        """
        try:
            result = await self.pool.execute(
                """
                UPDATE symbol_predictions
                SET source = CASE
                    WHEN action_description = $2 THEN 'deliberative_chosen'
                    ELSE 'deliberative_rejected'
                END
                WHERE deliberation_id = $1
                """,
                uuid.UUID(deliberation_id),
                chosen_action,
            )
            count = int(result.split()[-1]) if result else 0
            log.info(
                "Deliberation %s closed: chose '%s' (%d predictions updated)",
                deliberation_id[:8], chosen_action[:50], count,
            )
            return count
        except Exception as e:
            log.warning("Failed to close deliberation %s: %s", deliberation_id, e)
            return 0


# ── Formatting ─────────────────────────────────────────────

def format_prediction(result: PredictionResult) -> str:
    """Pretty-print a prediction result for diagnostics."""
    lines = [
        f"\n{'='*60}",
        f'Prediction: "{result.action}"',
        f"{'='*60}",
        f"Seeds: {result.seeds_found}, Activated: {result.nodes_activated}, "
        f"Time: {result.elapsed_ms:.1f}ms",
    ]

    categories = [
        ("Benefits", result.benefits),
        ("Effects", result.effects),
        ("Risks", result.risks),
        ("Protective", result.protective),
        ("Cascades", result.cascades),
    ]

    for name, outcomes in categories:
        if not outcomes:
            continue
        lines.append(f"\n  {name}:")
        for o in outcomes:
            uncertain = " [UNCERTAIN]" if o.uncertain else ""
            chain = " → ".join(o.causal_chain) if o.causal_chain else "direct"
            lines.append(
                f"    [{o.label}] ({o.node_type}) "
                f"confidence={o.confidence:.3f} "
                f"reliability={o.path_reliability:.3f} "
                f"via {chain}{uncertain}"
            )

    return "\n".join(lines)


# ── Somatic markers ──────────────────────────────────────────


async def _update_somatic_markers(
    pool,
    edge_ids: list[int],
    outcome: float,
    alpha: float = 0.2,
):
    """EWMA update of somatic markers on edges.

    marker = α * outcome + (1-α) * marker

    Args:
        pool: Database connection pool.
        edge_ids: Edges to update.
        outcome: +1.0 for confirmed prediction, -1.0 for refuted.
        alpha: Learning rate (default 0.2 — gentle adaptation).
    """
    if not edge_ids:
        return

    await pool.execute(
        """
        UPDATE symbol_edges
        SET somatic_marker = LEAST(1.0, GREATEST(-1.0,
            $2::float * $3::float + (1.0 - $2::float) * somatic_marker
        ))
        WHERE id = ANY($1::bigint[])
        """,
        edge_ids,
        alpha,
        outcome,
    )
