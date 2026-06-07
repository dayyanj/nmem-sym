# Activation Engine

Spreading activation with threshold-gated neural traversal. The system's core reasoning mechanism -- given a query, finds relevant nodes via embedding similarity, then traverses edges with decaying signal strength. Hub nodes require stronger signals to fire, mimicking biological neural gating.

## Modules

| Module | Purpose |
|--------|---------|
| `activation.py` | Seed selection via vector similarity, spreading activation traversal with somatic marker modulation, dead-end detection, plasticity recording, observer protocol for self-model |
| `config.py` | Tunable parameters: hops, decay, thresholds, timeout, exploration overrides |

## Data Flow

```
Natural language query
    |
    v
[embedder] ── encode query ──> 384-dim vector
    |
    v
[find_seed_nodes()] ── pgvector HNSW search ──> top-K seed nodes
    |                   weighted by groundedness
    |                   filtered by min_similarity
    v
[spread_activation()] ── hop-by-hop traversal
    |
    |   For each hop:
    |     1. Get outgoing edges (myelinated first)
    |     2. Compute signal = parent_activation × edge_weight × decay
    |     3. Somatic marker modulation (Damasio)
    |     4. Compare signal vs node firing_threshold
    |     5. Fire node if signal exceeds threshold
    |     6. Record plasticity data (traversals, coactivations)
    |     7. Detect dead-ends for self-observation
    |
    v
ActivationResult
    |
    ├── seeds: initial seed nodes with similarity scores
    ├── activated_nodes: all nodes that fired (sorted by activation)
    ├── traversed_edge_ids: for LTP/LTD feedback
    ├── timing_ms: total elapsed time
    └── budget_exhausted: hit node/time limit?
```

## Pre-configured Parameter Sets

| Preset | max_hops | decay | max_nodes | timeout_ms | threshold_scale | Use case |
|--------|----------|-------|-----------|------------|-----------------|----------|
| `QUERY_PARAMS` | 3 | 0.6 | 50 | 100 | 1.0 | Real-time query augmentation |
| `EXPLORATION_PARAMS` | 5 | 0.8 | 100 | 10,000 | 0.5 | Dreamstate deep exploration |

## Key Classes

**ActivationParams** -- tunable parameters for a single traversal:
- `max_hops`, `decay_factor`, `max_activated_nodes`, `timeout_ms`
- `seed_top_k`, `min_seed_similarity`, `threshold_scale`
- `edge_type_filter`: restrict traversal to specific edge types (e.g., causal only)
- `interventional`: Pearl's do-operator -- severs incoming edges to seed nodes

**ActivatedNode** -- a node that fired during traversal:
- `id`, `label`, `node_type`, `activation` (signal strength), `hop`, `path`, `edges_in`

**ActivationResult** -- full traversal output:
- `seeds`, `activated_nodes`, `traversed_edge_ids`, `timing_ms`, `hop_depth`, `budget_exhausted`

## Somatic Markers (Damasio's Hypothesis)

Edges carry a `somatic_marker` float (-1 to +1) that modulates signal strength during traversal. Positive markers amplify signals (this path led to good outcomes); negative markers dampen them (this path led to bad outcomes). Updated via EWMA when prediction outcomes are observed.

## Interventional Mode (Pearl's do-operator)

When `interventional=True`, the activation engine severs all incoming edges to seed nodes before traversal. This eliminates confounding paths -- you see only what the seed node *causes*, not what co-occurs with it. Used by the prediction plugin for causal reasoning.

## Links to Other Components

- **bridge.py** (Symbol Bridge): `augment_search()` calls `spread_activation()` on every query
- **prediction.py** (Prediction): uses causal-filtered activation with `edge_type_filter`
- **plasticity.py** (Plasticity): traversed edges receive LTP/LTD based on usefulness
- **self_model.py** (Self-Model): `ActivationObserver` protocol captures traces for self-observation
- **dreamstate.py** (Dreamstate): exploration mode uses `EXPLORATION_PARAMS` for deep traversal
- **goals.py** (Goals): goal decomposition uses causal-filtered activation

## Database Tables

| Table | Purpose |
|-------|---------|
| `symbol_nodes` | Nodes with embedding (vector 384), groundedness, salience, firing_threshold |
| `symbol_edges` | Typed edges with weight, LTP/LTD scores, somatic markers, myelination flag |
| `activation_traces` | Recorded traces for self-model analysis |

## Key Config

```
MAX_ACTIVATED_NODES = 50
MAX_HOPS = 3
TIMEOUT_MS = 100
DECAY_FACTOR = 0.6
SEED_TOP_K = 10
MIN_SEED_SIMILARITY = 0.05
EXPLORATION_MAX_HOPS = 5
EXPLORATION_DECAY_FACTOR = 0.8
EXPLORATION_MAX_NODES = 100
EXPLORATION_TIMEOUT_MS = 10000
EXPLORATION_THRESHOLD_SCALE = 0.5
```
