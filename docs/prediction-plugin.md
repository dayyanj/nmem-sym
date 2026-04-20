# Predictive Reasoning: Action Outcome Projection via Causal Graph Traversal

A design for extending nmem-sym with forward-looking causal inference — predicting what happens next, not just what connections exist.

## The Gap

nmem-sym answers "what's connected to X?" The hypothesis system answers "what hidden connections might exist?" Both look backward or sideways — finding patterns in what has already happened.

But agents making decisions need to look forward: "if I take action X, what outcomes should I expect?" This is the prediction gap. An LLM can guess at consequences, but it does so from training data, not from the agent's accumulated experience. The knowledge graph already contains the causal structure to answer this question — causal edge types (`causes`, `triggers`, `increases_risk`, `prevents`, `resolves`, `decreases_risk`) encode exactly the relationships needed for forward projection. The neural gating (LTP/LTD, myelination) encodes which causal paths are empirically reliable.

The system already has 60% of the machinery. This document designs the remaining 40%.

## Design Principles

1. **Plugin, not core.** Prediction is an optional extension. Agents that don't need it never load it. Enabling/disabling is a config flag, not a code change.
2. **No core modifications beyond one infrastructure change.** The only change to existing nmem-sym code is adding an `edge_type_filter` parameter to `ActivationParams` — a generally useful capability that prediction happens to need.
3. **Crash-safe, like the bridge.** Prediction failures never propagate to nmem or nmem-sym. Every operation is wrapped in error isolation.
4. **Self-improving.** The system gets better at predicting over time via the same LTP/LTD plasticity that already exists. No new learning infrastructure needed.

## Architecture

```
                    ┌──────────────┐
                    │   Agent      │
                    └──────┬───────┘
                           │ predict("prescribe Drug X")
          ┌────────────────┼────────────────┐
          ▼                ▼                ▼
     ┌─────────┐    ┌────────────┐   ┌──────────────┐
     │  nmem   │◄──►│SymbolBridge│──►│  nmem-sym    │
     └─────────┘    └────────────┘   └──────┬───────┘
                                            │
                                     ┌──────┴───────┐
                                     │ Prediction   │ ← new, optional
                                     │ Plugin       │
                                     └──────────────┘
```

The plugin imports from nmem-sym but nmem-sym does not import from the plugin. Same relationship as SymbolBridge → nmem-sym: consumer, not dependency.

## Core Mechanism: Causal-Forward Activation

### Infrastructure Change: Edge Type Filter

The single change to existing code. `ActivationParams` gains an optional field:

```python
@dataclass(frozen=True)
class ActivationParams:
    # ... existing fields ...
    edge_type_filter: frozenset[str] | None = None  # NEW: restrict traversal to these edge types
```

When set, `get_outgoing_edges()` adds a `WHERE e.edge_type = ANY($2)` clause. When `None` (the default), all edge types are traversed — existing behaviour is unchanged.

This is useful beyond prediction. "Show me only temporal relationships" or "traverse only structural edges" become possible for any caller.

### Prediction Activation Parameters

```python
CAUSAL_EDGE_TYPES = frozenset({
    "causes", "prevents", "increases_risk", "decreases_risk",
    "triggers", "resolves", "temporal_after",
})

PREDICTION_PARAMS = ActivationParams(
    max_hops=4,              # deeper than query mode — causal chains are longer
    decay_factor=0.7,        # less aggressive decay — want to see distant consequences
    max_activated_nodes=30,  # fewer than query — predictions should be focused
    timeout_ms=200,          # slightly more generous than query mode's 100ms
    threshold_scale=0.7,     # more permissive — we want to surface risks, not hide them
    edge_type_filter=CAUSAL_EDGE_TYPES,
)
```

The key difference from `QUERY_PARAMS`: the edge type filter restricts traversal to causal and forward-temporal edges. Structural edges (`part_of`, `instance_of`) and observation edges (`observed_by`, `reported_by`) are excluded. The activation only follows paths that represent cause-and-effect chains.

### How a Prediction Works

```
Agent: predict("prescribe metformin for Patient Tom")

Step 1: Embed the action description
        → query_embedding via all-MiniLM-L6-v2

Step 2: Find seed nodes
        → [Metformin] (similarity: 0.92), [Patient Tom] (similarity: 0.87)

Step 3: Causal-forward activation from seeds
        → Only traverses: causes, triggers, prevents, resolves,
          increases_risk, decreases_risk, temporal_after

Step 4: Classify reached nodes by edge type
        [Metformin] ──causes──►        [GI Distress]        → effect
        [Metformin] ──treats──►        [T2 Diabetes]        → benefit  (via domain edge)
        [Metformin] ──increases_risk──►[Lactic Acidosis]    → risk
        [GI Distress] ──triggers──►    [Non-compliance]     → cascade (hop 2)
        [Metformin] ──decreases_risk──►[Cardiovascular]     → protective

Step 5: Return PredictionResult
        benefits:   [{node: T2 Diabetes, confidence: 0.85, path: [...]}]
        effects:    [{node: GI Distress, confidence: 0.72, path: [...]}]
        risks:      [{node: Lactic Acidosis, confidence: 0.41, path: [...]}]
        cascades:   [{node: Non-compliance, confidence: 0.31, via: GI Distress}]
        protective: [{node: Cardiovascular, confidence: 0.38, path: [...]}]
```

## Outcome Classification

The edge types traversed to reach a node determine its classification:

| Edge type traversed | Classification | Meaning |
|---|---|---|
| `causes`, `triggers` | **Effect** | Direct consequence of the action |
| `increases_risk` | **Risk** | Elevated probability of a negative outcome |
| `prevents`, `resolves` | **Benefit** | The action prevents or resolves a condition |
| `decreases_risk` | **Protective** | The action reduces probability of a bad outcome |
| `temporal_after` | **Sequela** | A follow-on event in time |

Multi-hop paths combine classifications. A path `causes → increases_risk` produces: "Effect A (direct), which increases risk of B (cascade)." The terminal node carries the final classification; intermediate nodes are annotated in the causal chain.

Domain-specific edge types (e.g., `treats`, `prescribed_for` in healthcare) would need explicit registration with the plugin's classification map:

```python
CLASSIFICATION_MAP = {
    # Default causal edges
    "causes": "effect",
    "triggers": "effect",
    "increases_risk": "risk",
    "prevents": "benefit",
    "resolves": "benefit",
    "decreases_risk": "protective",
    "temporal_after": "sequela",
    # Domain extensions registered by caller
}
```

## Confidence Model

The default activation decay (`parent_activation × edge_weight × decay_factor^hop`) is a reasonable first approximation, but for predictions we want confidence to also reflect empirical reliability — how often this causal path has been confirmed in the past.

### LTP-Weighted Prediction Confidence

```
prediction_confidence = activation_strength × path_reliability

path_reliability = mean(ltp_score for each edge in path)
```

A prediction through myelinated edges (LTP ≥ 0.8) gets near-full confidence — the system has seen this causal chain confirmed repeatedly. A prediction through fresh, unvalidated edges gets heavily discounted — the causal link is speculative.

This naturally separates high-confidence predictions ("we've seen Drug X cause Side Effect A in 12 past cases") from speculative ones ("Drug X might interact with Drug Y based on a single observed co-occurrence").

### Uncertainty Flag

Predictions where `path_reliability < 0.3` are flagged as `uncertain`. They still appear in results but are clearly marked — the causal chain exists in the graph but has never been empirically confirmed. Useful for risk identification ("we can't rule this out") but shouldn't drive confident action.

## When Predictions Activate

Three modes, in order of implementation priority.

### Mode 1: Deliberative (On-Demand)

**Trigger:** Agent explicitly calls `predictor.predict(action_description)`.

This is the MVP. The agent is making a decision and wants to know the projected consequences. Synchronous, bounded (~200ms), returns immediately.

```python
predictor = PredictionPlugin(graph)
result = await predictor.predict("prescribe metformin for Patient Tom")

for outcome in result.risks:
    print(f"  Risk: {outcome.label} (confidence: {outcome.confidence:.2f})")
```

**When to use:** Before taking actions with consequences. The agent (or its orchestrator) decides when to consult the predictor. This is analogous to a human doctor checking a drug interaction database before writing a prescription.

**Cost:** One activation pass. At ~200ms, this is cheap enough to run before every significant action without noticeable latency.

### Mode 2: Reflective (Dreamstate Integration)

**Trigger:** During the nightly dreamstate cycle, after the existing hypothesis generation step.

This is where the system becomes self-improving. Instead of only exploring "what connections exist," dreamstate also explores "what might happen next given recent activity."

#### How It Works

The plugin registers as an optional dreamstate step via `SymbolBridge`:

```python
class PredictionBridgeConfig:
    explore_during_dreamstate: bool = True
    max_recent_actions: int = 10
    action_lookback_hours: int = 24
    grounding_lookback_hours: int = 48
```

**Dreamstate prediction cycle:**

```
Step 1: Find recent actions
        Query nmem for LTM entries from last 24h tagged as actions/events/decisions

Step 2: Run causal-forward activation for each
        Use PREDICTION_PARAMS with EXPLORATION overrides (deeper, more permissive)

Step 3: Store predictions
        Insert into symbol_predictions with status='pending'

Step 4: Ground previous predictions  ← THIS IS THE KEY STEP
        For predictions older than 24h:
        - Search nmem for LTM entries matching the predicted outcome
        - If found: status → 'confirmed', apply LTP to the causal path
        - If contradicted: status → 'refuted', apply LTD to the causal path
        - If nothing found after 48h: status → 'expired' (no signal either way)
```

Step 4 is the feedback loop that makes the system self-improving. The existing LTP/LTD plasticity machinery handles the learning — no new infrastructure needed. Over time:

- **Reliable causal paths get myelinated.** "Drug X → Side Effect A" confirmed 5 times → edges get LTP → path becomes myelinated → future predictions through this path are high-confidence and fast.
- **Unreliable causal paths fade.** "Drug Y → Condition Z" predicted 3 times, never confirmed → edges get LTD → path weight drops → future predictions through this path are low-confidence or suppressed entirely.
- **Novel causal paths emerge from Hebbian learning.** If "prescribe Drug X" and "Side Effect A" consistently co-activate during prediction + grounding, the system creates a Hebbian shortcut — a direct edge that makes future predictions near-instant.

#### Integration Point in Dreamstate

The prediction step slots in after hypothesis generation (Step 5) and before Hebbian pass (Step 7) in the existing `_run_cycle()`:

```
Existing dreamstate cycle:
1. Compute budget
2. Select targets
3. Explore from targets
4. Detect structural holes
5. Generate hypotheses
6. Hypothesize holes
──── prediction plugin inserts here ────
6a. Run prediction exploration (optional)
6b. Ground previous predictions (optional)
────────────────────────────────────────
7. Hebbian pass
8. Salience decay
9. Archive stale hypotheses
```

The plugin doesn't modify `_run_cycle()`. Instead, it registers its steps through the bridge's consolidation hooks, which run after the core dreamstate cycle. This keeps the plugin fully decoupled.

#### Budget Awareness

Prediction exploration respects the existing diminishing returns logic. If the core dreamstate cycle produced zero material actions, the prediction step also reduces its budget. If predictions are consistently expiring without confirmation, the step backs off.

### Mode 3: Reactive (Curiosity-Triggered)

**Trigger:** nmem's curiosity engine detects an anomaly.

**Deferred to a later phase.** The idea: when nmem detects an expectation violation ("treatment should have worked but didn't"), the prediction plugin runs a forward projection: "given that the expected outcome didn't happen, what might happen next?"

This requires nmem to emit a curiosity signal type that the prediction plugin listens for — the reverse of the existing `emit_curiosity_for_hypotheses` flow. The bridge currently only pushes from nmem-sym → nmem. A pull/listen channel from nmem → nmem-sym would be a new integration pattern.

Not needed for the first version. Modes 1 and 2 cover the primary use cases. Mode 3 becomes valuable only after the causal graph has enough myelinated paths to produce useful reactive predictions.

## Storage

Predictions get their own table, separate from `symbol_hypotheses`.

### Why Not Extend symbol_hypotheses?

Hypotheses and predictions are semantically different:

| | Hypothesis | Prediction |
|---|---|---|
| **Question** | "Does a hidden connection exist?" | "What happens if I do X?" |
| **Direction** | Lateral (connecting existing facts) | Forward (projecting future states) |
| **Lifecycle** | Speculative → grounded/disputed (evidence-based) | Pending → confirmed/refuted/expired (outcome-based) |
| **Trigger** | Graph exploration | Agent action intent |
| **Grounding** | "Was the connection real?" | "Did the outcome occur?" |
| **TTL** | 30 days (then archived) | 48h (then expired if unresolved) |

Mixing them in one table would require status field overloading, complex queries, and semantic confusion. Separate tables keep both clean.

### Schema

```sql
CREATE TABLE IF NOT EXISTS symbol_predictions (
    id                  BIGSERIAL PRIMARY KEY,

    -- What action was projected
    action_description  TEXT NOT NULL,
    action_embedding    vector(384),        -- for finding similar past predictions

    -- What outcome was predicted
    outcome_node_id     BIGINT REFERENCES symbol_nodes(id),
    outcome_label       TEXT NOT NULL,
    outcome_type        TEXT NOT NULL,       -- 'benefit', 'risk', 'effect', 'protective', 'sequela'

    -- The causal path from action to outcome
    causal_path_nodes   JSONB NOT NULL DEFAULT '[]',   -- [node_id, ...]
    causal_path_edges   JSONB NOT NULL DEFAULT '[]',   -- [edge_id, ...]
    causal_chain        JSONB NOT NULL DEFAULT '[]',   -- [edge_type, ...] human-readable

    -- Confidence
    activation_strength FLOAT NOT NULL,     -- raw activation at outcome node
    path_reliability    FLOAT NOT NULL,     -- mean LTP score along causal path
    confidence          FLOAT NOT NULL,     -- activation_strength × path_reliability

    -- Lifecycle
    status              TEXT NOT NULL DEFAULT 'pending',  -- pending | confirmed | refuted | expired
    confirmed_by        JSONB,              -- nmem LTM entry IDs that confirmed/refuted
    source              TEXT NOT NULL DEFAULT 'deliberative', -- 'deliberative' | 'reflective'

    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    resolved_at         TIMESTAMPTZ
);

-- Indexes
CREATE INDEX IF NOT EXISTS idx_predictions_status ON symbol_predictions (status);
CREATE INDEX IF NOT EXISTS idx_predictions_outcome ON symbol_predictions (outcome_node_id);
CREATE INDEX IF NOT EXISTS idx_predictions_created ON symbol_predictions (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_predictions_embedding ON symbol_predictions
    USING ivfflat (action_embedding vector_cosine_ops) WITH (lists = 20);
```

The `action_embedding` index enables "have we predicted outcomes for similar actions before?" — useful for both deduplication and for surfacing past prediction accuracy when the same type of action is considered again.

## Counterfactual Extension

Once `predict(action)` exists, counterfactuals are a thin wrapper:

```python
# "What if I prescribe Drug X?"
with_action = await predictor.predict("prescribe Drug X for Patient Tom")

# "What happens if I don't?"
baseline = await predictor.predict_baseline(context="Patient Tom current state")

# The delta is the predicted impact of the action
delta = predictor.compare(with_action, baseline)
# → Drug X adds: [GI Distress (effect), T2 Diabetes control (benefit)]
# → Drug X removes: [Uncontrolled glucose (risk that baseline predicts)]
```

`predict_baseline()` runs the same causal activation from the patient/context nodes without injecting the action. The `compare()` method diffs the two result sets — outcomes present in `with_action` but not `baseline` are caused by the action; outcomes present in `baseline` but not `with_action` are prevented by it.

This is cheap — two activation passes (~400ms total) — and directly answers the decision question: "what's the marginal impact of this action?"

## Action Space Considerations

If an agent must choose between N candidate actions:

| N | Time (sequential) | Feasibility |
|---|---|---|
| 5 | ~1 second | Real-time, no problem |
| 20 | ~4 seconds | Acceptable for deliberative decisions |
| 50 | ~10 seconds | Background evaluation, report results |
| 100+ | ~20+ seconds | Dreamstate scenario planning only |

For large action spaces, a two-stage approach:

1. **Pre-filter (cheap):** Embed each candidate action, check if seed nodes exist in the graph. Actions with no graph representation produce no predictions — skip them.
2. **Full prediction (expensive):** Only run causal-forward activation for candidates that have graph coverage.

Parallelisation is also possible — activation passes are independent and the database handles concurrent reads.

## Plugin API Surface

```python
class PredictionPlugin:
    """Optional prediction extension for nmem-sym.

    Usage:
        predictor = PredictionPlugin(graph, config=PredictionConfig())
        await predictor.setup()  # creates table if needed

        # On-demand prediction
        result = await predictor.predict("prescribe metformin")

        # Counterfactual
        baseline = await predictor.predict_baseline("Patient Tom current state")
        delta = predictor.compare(result, baseline)

        # Dreamstate integration (via bridge)
        predictor.register_dreamstate(bridge)
    """

    def __init__(self, graph: SymbolGraph, config: PredictionConfig | None = None): ...

    async def setup(self) -> None:
        """Create symbol_predictions table if it doesn't exist."""

    async def predict(self, action: str) -> PredictionResult:
        """Run causal-forward activation for an action. Returns categorised outcomes."""

    async def predict_baseline(self, context: str) -> PredictionResult:
        """Run causal-forward activation from context without an action node."""

    def compare(self, with_action: PredictionResult, baseline: PredictionResult) -> PredictionDelta:
        """Diff two prediction results to find the marginal impact of an action."""

    async def ground_predictions(self, lookback_hours: int = 48) -> GroundingStats:
        """Check pending predictions against recent nmem entries. Apply LTP/LTD."""

    def register_dreamstate(self, bridge: SymbolBridge) -> None:
        """Register prediction exploration + grounding as optional dreamstate steps."""


@dataclass
class PredictionConfig:
    params: ActivationParams = PREDICTION_PARAMS
    classification_map: dict[str, str] = field(default_factory=lambda: DEFAULT_CLASSIFICATION_MAP)
    dreamstate_enabled: bool = True
    max_recent_actions: int = 10
    action_lookback_hours: int = 24
    grounding_lookback_hours: int = 48
    min_confidence_to_store: float = 0.1
    uncertain_threshold: float = 0.3


@dataclass
class PredictedOutcome:
    node_id: int
    label: str
    node_type: str
    outcome_type: str          # 'benefit', 'risk', 'effect', 'protective', 'sequela'
    confidence: float
    path_reliability: float
    activation_strength: float
    causal_chain: list[str]    # edge types along the path
    path_labels: list[str]     # node labels along the path
    uncertain: bool            # True if path_reliability < threshold


@dataclass
class PredictionResult:
    action: str
    benefits: list[PredictedOutcome]
    effects: list[PredictedOutcome]
    risks: list[PredictedOutcome]
    protective: list[PredictedOutcome]
    cascades: list[PredictedOutcome]  # multi-hop consequences
    elapsed_ms: float
    seeds_found: int
    nodes_activated: int


@dataclass
class PredictionDelta:
    caused_by_action: list[PredictedOutcome]     # in with_action, not in baseline
    prevented_by_action: list[PredictedOutcome]   # in baseline, not in with_action
    unchanged: list[PredictedOutcome]             # in both
```

## Implementation Phases

| Phase | What | Activates when | Effort | Depends on |
|---|---|---|---|---|
| **0** | `edge_type_filter` on `ActivationParams` | N/A (infrastructure) | Tiny | Nothing |
| **1** | `PredictionPlugin.predict()` — on-demand | Agent calls it | Small | Phase 0 |
| **2** | `symbol_predictions` table + outcome classification | With Phase 1 | Small | Phase 0 |
| **3** | Dreamstate prediction exploration | Nightly, automatic | Medium | Phases 1-2 |
| **4** | Dreamstate grounding + LTP/LTD feedback loop | Nightly, automatic | Medium | Phase 3 |
| **5** | Counterfactual comparison | Agent calls it | Small | Phase 1 |
| **6** | Curiosity-triggered reactive prediction | Anomaly detection | Larger | Phases 1-4 + nmem hook |

**MVP: Phases 0-2.** An agent can ask "what happens if I do X?" and get categorised, confidence-scored predictions from the knowledge graph. ~1-2 days of implementation.

**Self-improving: Phases 3-4.** The system autonomously validates its predictions against observed outcomes and strengthens/weakens causal paths accordingly. This is the architectural differentiator — predictions that improve with use. ~2-3 days.

**Full: Phases 0-6.** Complete predictive reasoning with counterfactuals and reactive anomaly-driven prediction. ~1-2 weeks.

## Neuroscience-Inspired Refinements (v2)

Four refinements inspired by human predictive reasoning neuroscience, each mapping to a documented brain system:

### R1: Adaptive Depth (Coarse-to-Detailed Planning)

**Brain parallel:** Humans trade off between coarse and detailed planning depending on cost and horizon. They don't exhaustively simulate everything.

**Implementation:** `predict()` now runs a two-phase scan when `adaptive_depth=True` (default):
1. Phase 1 (coarse): `max_hops=2`, `max_nodes=15`, `timeout=100ms` — quick shallow scan
2. Decision gate: if risks found OR ambiguity ratio > threshold → Phase 2
3. Phase 2 (deep): full `max_hops=4`, `max_nodes=30`, `timeout=200ms`

`PredictionResult.depth_mode` reports which path was taken: `"adaptive_coarse"` or `"adaptive_deep"`.

### R2: Cross-Turn Deliberation (Working Memory Persistence)

**Brain parallel:** Prefrontal cortex holds problems across time, not just within a single reasoning episode.

**Implementation:** `begin_deliberation() → UUID`, then `predict(deliberation_id=...)` links predictions across agent turns. `resume_deliberation(id)` loads full history. `close_deliberation(id, chosen_action)` marks resolution.

Schema: `deliberation_id UUID` column on `symbol_predictions`.

### R3: Retrospective→Prospective Coupling (Replay Integration)

**Brain parallel:** Hippocampal backward replay and forward simulation interact within the same consolidation session. Past memories influence future projections.

**Implementation:** Dreamstate hooks now run in dependency order: ground → explore → imagine.
- Grounding runs first and produces coupling signals: `confirmed_outcome_node_ids`, `refuted_action_descriptions`
- Exploration uses these signals for retrospective projections:
  - Confirmed outcomes → forward projection ("what happens AFTER the confirmed consequence?")
  - Refuted actions → re-prediction with boosted depth ("why was this wrong?")
- Results stored with `source="retrospective"`

Bridge change: `register_post_dreamstate()` gains `depends_on` for topological hook ordering.

### R4: Unexperienced State Exploration (Counterfactual Imagination)

**Brain parallel:** MEG studies show replay about states never visited — the brain imagines outcomes of actions it has never taken.

**Implementation:** `imagine_unexplored()` finds graph nodes with outgoing causal edges but low activation counts — actions that exist in the knowledge base but have never been explored. Runs predictions from each, stores with `source="imaginative"`.

Budget-aware: only runs during dreamstate if grounding confirmed at least one prediction (the graph has reliable causal paths worth exploring further).

### LTD Fix: Refuted Prediction Weakening

`ground_predictions()` now applies LTD (Long-Term Depression) to causal path edges when predictions are refuted. Previously only LTP was applied for confirmations. Refutation is detected when the action was observed in LTM but the predicted outcome was absent.

## Phase 3: True Causal Reasoning (do-operator + LLM-mediated analysis)

The prediction plugin's v1 and v2 refinements do pattern matching over causal edges — following paths labeled "causes" via spreading activation. This is **associative retrieval**, not causal inference. It cannot distinguish:

- **Intervention from observation** — Pearl's rung 1 vs rung 2
- **Genuine causation from confounding** — A→B might be spurious because C→A and C→B
- **Conditional causation** — A causes B only when D is present

Phase 3 closes these gaps with three additions:

### Pearl's do-operator

`ActivationParams` gains `interventional: bool = False`. When `True`, `spread_activation()` implements Pearl's do(X) by removing seeds that are targets of other seeds from the frontier. This severs incoming causal edges to the intervention node, preventing confounders (common causes of both the action and outcome) from propagating through the intervention.

```python
# Observation mode (default): "what correlates with prescribing metformin?"
result = await graph.predict_causal("prescribe metformin", mode="observe")

# Intervention mode (do-operator): "what does prescribing metformin CAUSE?"
result = await graph.predict_causal("prescribe metformin", mode="do")
```

In observation mode, if "Obesity" appears as a seed alongside "Metformin" (via embedding similarity to "prescribe metformin for obese patient"), the prediction includes outcomes of obesity too (e.g., "Heart Disease"). In intervention mode, if "Obesity" is a target of another seed edge, it's removed from the frontier — only direct downstream effects of the intervention propagate.

### Causal Edge Metadata

Triple extraction is enhanced to capture causal metadata on edges:

- **conditions**: list of circumstances under which the causal link holds (e.g., `["renal impairment", "high dose"]`)
- **mechanism**: brief description of the causal mechanism (e.g., `"accumulation due to reduced clearance"`)
- **causal_strength**: `"strong"` | `"moderate"` | `"weak"`

This metadata is stored in the existing `metadata` JSONB column on `symbol_edges` — no schema migration needed. The extraction prompt appends a causal addendum when causal edge types are present in the edge type set.

### Confounder Detection (Dreamstate)

A new dreamstate hook `_dreamstate_detect_confounders()` finds triangle patterns in the graph: A→B, A→C, B→C where A is a common cause of both B and C — making the B→C edge potentially spurious. Detected edges are marked with `confounder_node_ids` and `confounder_labels` in their metadata.

This runs after grounding in the dreamstate cycle and is idempotent (each edge is only checked once via a `confounder_checked` flag).

### LLM-Mediated Causal Reasoning

`predict_causal()` adds an optional second phase: after graph retrieval (~50-200ms), an LLM reasons over the causal subgraph (~2-5s) to:

1. **Identify confounders** — outcomes that might be explained by a common cause
2. **Evaluate conditions** — whether conditional causal links are active in the current context
3. **Adjust confidence** — lower confidence for confounded or conditional edges
4. **Provide reasoning** — free-text causal analysis

The LLM phase is gated: it only runs when `llm_reasoning=True` AND the prediction contains risks above a configurable threshold. This means the fast graph-only path handles dreamstate exploration (high volume, low stakes), while the LLM path handles deliberative predictions (low volume, high stakes).

```python
# Fast graph-only (dreamstate/bulk): ~50-200ms
result = await predictor.predict("prescribe metformin")

# Full causal reasoning (deliberative): ~2-5s
result = await predictor.predict_causal(
    "prescribe metformin for Patient Tom",
    mode="do",
    llm_reasoning=True,
)
# result.causal_reasoning contains:
#   confounders_identified, conditional_edges, adjusted_outcomes, reasoning
```

The LLM receives the causal subgraph as structured triples with confidence scores and confounder annotations from edge metadata. It uses structured output (`response_format` with `json_schema`) for reliable parsing.

### Two Speed Tiers

| Tier | Method | Speed | Use case |
|------|--------|-------|----------|
| Fast | `predict()` | ~50-200ms | Dreamstate exploration, bulk screening |
| Full | `predict_causal(mode="do", llm_reasoning=True)` | ~2-5s | Deliberative decisions, risk assessment |

Both tiers use the same graph infrastructure. The fast tier is the existing v1/v2 code. The full tier adds the do-operator and LLM reasoning on top.

## Why This Matters

Any agent can ask an LLM "what might happen if I do X?" The LLM will produce a plausible-sounding answer from its training data. But:

- It can't learn from *this agent's* past predictions
- It can't weight causal chains by empirical reliability
- It can't tell you "this exact causal path has been confirmed 12 times" vs. "this is a guess"
- It can't autonomously improve its predictions overnight

A knowledge graph with causal edges, LTP/LTD plasticity, and a dreamstate grounding loop can do all four. The predictions get better the longer the system runs, because the neural gating is doing empirical causal inference — not from training data, but from the agent's own observed experience.

This is the difference between "an LLM that guesses at consequences" and "a system that learns which consequences actually happen."
