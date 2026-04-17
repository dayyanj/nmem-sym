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
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import asyncpg

from nmem_sym import config
from nmem_sym.activation import (
    ActivatedNode,
    ActivationParams,
    spread_activation,
)
from nmem_sym.plasticity import apply_ltp

if TYPE_CHECKING:
    from nmem_sym.api import SymbolGraph
    from nmem_sym.bridge import SymbolBridge

log = logging.getLogger(__name__)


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
    dreamstate_enabled: bool = config.PREDICTION_DREAMSTATE_ENABLED
    max_recent_actions: int = config.PREDICTION_MAX_RECENT_ACTIONS
    action_lookback_hours: int = config.PREDICTION_ACTION_LOOKBACK_HOURS
    grounding_lookback_hours: int = config.PREDICTION_GROUNDING_LOOKBACK_HOURS
    min_confidence_to_store: float = config.PREDICTION_MIN_CONFIDENCE_TO_STORE
    uncertain_threshold: float = config.PREDICTION_UNCERTAIN_THRESHOLD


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

    @property
    def all_outcomes(self) -> list[PredictedOutcome]:
        return self.benefits + self.effects + self.risks + self.protective + self.cascades

    @property
    def outcome_node_ids(self) -> set[int]:
        return {o.node_id for o in self.all_outcomes}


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

    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    resolved_at         TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_predictions_status
    ON symbol_predictions (status);
CREATE INDEX IF NOT EXISTS idx_predictions_outcome
    ON symbol_predictions (outcome_node_id);
CREATE INDEX IF NOT EXISTS idx_predictions_created
    ON symbol_predictions (created_at DESC);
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
        log.info("Prediction plugin: schema ready")

    # ── Core prediction ────────────────────────────────────

    async def predict(
        self,
        action: str,
        params: ActivationParams | None = None,
        store: bool = False,
        source: str = "deliberative",
    ) -> PredictionResult:
        """Run causal-forward activation for an action.

        Args:
            action: Natural language description of the action.
            params: Override activation params (default: PREDICTION_PARAMS).
            store: If True, persist predictions to symbol_predictions table.
            source: 'deliberative' (on-demand) or 'reflective' (dreamstate).

        Returns:
            PredictionResult with categorised outcomes.
        """
        t0 = time.monotonic()
        p = params or self._config.params

        # Step 1: Embed action
        embedding = self._graph.embedder.encode(action).tolist()

        # Step 2: Causal-forward activation (skip plasticity — speculative)
        activation = await spread_activation(
            self.pool, embedding, action,
            params=p,
            skip_plasticity=True,
        )

        if not activation.activated_nodes:
            return PredictionResult(
                action=action,
                elapsed_ms=(time.monotonic() - t0) * 1000,
                seeds_found=len(activation.seed_nodes),
                nodes_activated=0,
            )

        # Step 3: Build lookup and classify each non-seed node
        nodes_by_id = {n.id: n for n in activation.activated_nodes}
        outcomes: list[PredictedOutcome] = []

        for node in activation.activated_nodes:
            if node.hop == 0:
                continue  # seeds are inputs, not outcomes

            # Collect path edges
            edge_ids, edge_types, path_labels = _collect_path_edges(
                node, nodes_by_id,
            )

            # Compute path reliability (mean LTP)
            reliability = await _compute_path_reliability(self.pool, edge_ids)

            # Classify
            outcome_type = _classify_node(node, self._config.classification_map)

            # Confidence = activation × reliability
            confidence = node.activation * reliability if reliability > 0 else node.activation * 0.1

            outcomes.append(PredictedOutcome(
                node_id=node.id,
                label=node.label,
                node_type=node.node_type,
                outcome_type=outcome_type,
                confidence=round(confidence, 4),
                path_reliability=round(reliability, 4),
                activation_strength=round(node.activation, 4),
                causal_chain=edge_types,
                path_labels=path_labels,
                path_node_ids=list(node.path),
                path_edge_ids=edge_ids,
                uncertain=reliability < self._config.uncertain_threshold,
                is_cascade=node.hop >= 2,
            ))

        # Step 4: Sort into categories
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

        # Step 5: Optionally store
        if store:
            await self.store_predictions(result, embedding, source=source)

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

    # ── Storage ────────────────────────────────────────────

    async def store_predictions(
        self,
        result: PredictionResult,
        action_embedding: list[float],
        source: str = "deliberative",
    ) -> list[int]:
        """Persist prediction outcomes to symbol_predictions table.

        Only stores outcomes above min_confidence_to_store threshold.
        Returns list of inserted row IDs.
        """
        ids: list[int] = []
        threshold = self._config.min_confidence_to_store

        for outcome in result.all_outcomes:
            if outcome.confidence < threshold:
                continue
            try:
                row = await self.pool.fetchrow(
                    """
                    INSERT INTO symbol_predictions
                        (action_description, action_embedding, outcome_node_id,
                         outcome_label, outcome_type, causal_path_nodes,
                         causal_path_edges, causal_chain, activation_strength,
                         path_reliability, confidence, source)
                    VALUES ($1, $2::vector, $3, $4, $5, $6::jsonb, $7::jsonb,
                            $8::jsonb, $9, $10, $11, $12)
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
                    outcome.confidence,
                    source,
                )
                ids.append(row["id"])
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
        """Register prediction exploration + grounding as dreamstate steps."""
        bridge.register_post_dreamstate(
            "prediction_explore", self._dreamstate_explore,
        )
        bridge.register_post_dreamstate(
            "prediction_ground", self._dreamstate_ground,
        )
        log.info("Prediction plugin: registered dreamstate hooks")

    async def _dreamstate_explore(self) -> None:
        """Explore predicted outcomes for recent actions."""
        results = await self.explore_recent_actions()
        total = sum(len(r.all_outcomes) for r in results)
        log.info(
            "Prediction exploration: %d actions → %d outcomes",
            len(results), total,
        )

    async def _dreamstate_ground(self) -> None:
        """Ground previous predictions against observed outcomes."""
        stats = await self.ground_predictions()
        log.info(
            "Prediction grounding: %d checked, %d confirmed, %d expired",
            stats.checked, stats.confirmed, stats.expired,
        )

    async def explore_recent_actions(self) -> list[PredictionResult]:
        """Find recent actions from nmem LTM and run predictions for each.

        Called during dreamstate. Uses deeper exploration params.
        """
        lookback = self._config.action_lookback_hours
        limit = self._config.max_recent_actions

        # Query recent LTM entries that look like actions/events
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

        results: list[PredictionResult] = []
        for row in rows:
            content = row["content"]
            if not content or len(content) < 10:
                continue
            try:
                result = await self.predict(
                    content[:500],  # cap length for embedding
                    params=EXPLORATION_PREDICTION_PARAMS,
                    store=True,
                    source="reflective",
                )
                if result.all_outcomes:
                    results.append(result)
            except Exception as e:
                log.warning("Prediction exploration failed for LTM #%d: %s", row["id"], e)

        return results

    async def ground_predictions(
        self,
        lookback_hours: int | None = None,
    ) -> GroundingStats:
        """Check pending predictions against recent nmem entries.

        For each pending prediction older than 24h:
        - Search LTM for entries matching the predicted outcome
        - If found: confirm + apply LTP to causal path edges
        - If not found and older than grounding_lookback_hours: expire

        Returns grounding statistics.
        """
        max_age = lookback_hours or self._config.grounding_lookback_hours
        stats = GroundingStats()

        # Fetch pending predictions older than 24h
        try:
            predictions = await self.pool.fetch(
                """
                SELECT id, outcome_label, outcome_node_id, causal_chain,
                       causal_path_edges, created_at
                FROM symbol_predictions
                WHERE status = 'pending'
                  AND created_at < NOW() - INTERVAL '24 hours'
                ORDER BY created_at ASC
                LIMIT 100
                """,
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
                # Embed the predicted outcome label
                outcome_emb = embedder.encode(pred["outcome_label"]).tolist()

                # Search for confirming LTM entries created after the prediction
                confirming = await self.pool.fetch(
                    """
                    SELECT id, content,
                           1 - (embedding <=> $1::vector) AS similarity
                    FROM nmem_long_term_memory
                    WHERE created_at > $2
                      AND embedding IS NOT NULL
                      AND 1 - (embedding <=> $1::vector) > 0.7
                    ORDER BY similarity DESC
                    LIMIT 3
                    """,
                    json.dumps(outcome_emb),
                    pred["created_at"],
                )

                if confirming:
                    # Confirmed — update status and apply LTP
                    entry_ids = [r["id"] for r in confirming]
                    await self.pool.execute(
                        """
                        UPDATE symbol_predictions
                        SET status = 'confirmed',
                            confirmed_by = $2::jsonb,
                            resolved_at = NOW()
                        WHERE id = $1
                        """,
                        pred["id"],
                        json.dumps(entry_ids),
                    )
                    stats.confirmed += 1

                    # Apply LTP to causal path edges
                    # asyncpg returns JSONB as parsed Python objects
                    raw_edges = pred["causal_path_edges"]
                    path_edges = (
                        raw_edges if isinstance(raw_edges, list)
                        else json.loads(raw_edges) if raw_edges
                        else []
                    )
                    if path_edges:
                        await apply_ltp(self.pool, path_edges)
                        stats.ltp_applied += len(path_edges)

                    log.info(
                        "Prediction #%d confirmed: %s (by LTM entries %s)",
                        pred["id"], pred["outcome_label"], entry_ids,
                    )
                else:
                    # Check if expired (older than grounding window)
                    age_check = await self.pool.fetchval(
                        """
                        SELECT created_at < NOW() - make_interval(hours => $1)
                        FROM symbol_predictions WHERE id = $2
                        """,
                        max_age,
                        pred["id"],
                    )
                    if age_check:
                        await self.pool.execute(
                            """
                            UPDATE symbol_predictions
                            SET status = 'expired', resolved_at = NOW()
                            WHERE id = $1
                            """,
                            pred["id"],
                        )
                        stats.expired += 1

            except Exception as e:
                log.warning("Grounding failed for prediction #%d: %s", pred["id"], e)

        return stats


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
