# Self-Model

The system observes its own behavior and builds a persistent model of its capabilities and limitations. One fixed level of meta-cognition: the observer observes the system, but nothing observes the observer.

## Modules

| Module | Purpose |
|--------|---------|
| `self_model.py` | Cognitive self-observation: analyze activation traces, discover capabilities/limitations, track trends, compute coverage, store snapshots |
| `self_model_types.py` | Protocols and data classes: ActivationObserver, TraceCollector, HopSignalTrace, DeadEndNode, ActivationTrace, AgentProfile |

## Observation Protocol

```
During activation, the observer captures:
    |
    ├── on_edge_signal(source, target, signal, edge_type)
    |       Records signal strength at each edge
    |
    ├── on_node_evaluated(node_id, signal, threshold, fired)
    |       Records whether each node passed its threshold
    |
    ├── on_dead_end(node_id, label, outgoing_count, sub_threshold_count)
    |       Nodes that fired but had no children fire
    |       These reveal graph boundaries and knowledge gaps
    |
    └── on_hop_complete(hop, nodes_fired, nodes_evaluated)
            Aggregate statistics per hop level

TraceCollector builds an ActivationTrace:
    query, traces (per-node), dead_ends, path_diversity (Shannon entropy)
    hops_reached, total_nodes_evaluated, total_edges_evaluated
```

## Self-Assessment Types

The self-model creates and maintains nodes of these types:

| Node Type | Purpose |
|-----------|---------|
| `self_capability` | Domain-level strength (e.g., "strong at medication interaction reasoning") |
| `self_limitation` | Domain-level weakness (e.g., "weak at temporal sequence reasoning") |
| `self_observation` | Freeform introspection (e.g., "activation frequently dead-ends in 'equipment' subgraph") |
| `self_state` | Aggregate counter (e.g., "total dead-ends this session: 47") |
| `self_trend` | Directional change (e.g., "medication domain improving: dead-end rate dropped 30%") |
| `self_coverage` | Knowledge density (e.g., "patient_data region: 94 nodes, 3.2 avg groundedness") |

## Edge Types

Self-model nodes connect to the main graph via dedicated edge types:
- `self_observes`: observation points to observed node
- `self_promoted_to`: observation promoted to capability/limitation
- `self_capable_of`, `self_limited_by`: assessments link to domain nodes
- `self_learned_from`, `self_improves_at`, `self_degrades_at`: trend edges
- `self_uncertain_of`, `self_covers`: coverage/uncertainty edges

## Dead-End Analysis

Dead-ends are the most informative signal for self-observation:
- A node that fires but none of its children fire → knowledge boundary
- Clustered dead-ends in a domain → systematic weakness
- Declining dead-end rate in a domain → improving capability

## Context Surfacing

During `augment_search()`, self-model context is injected (C4):
- Capabilities relevant to the activated subgraph
- Limitations that may affect answer quality
- Formatted as LLM-readable warnings/confidence modifiers

## Snapshot Lifecycle

One snapshot per dreamstate cycle:
- `snapshot_data`: full trace statistics
- `capabilities`: discovered strengths
- `limitations`: discovered weaknesses
- `observations`: raw observations from the cycle

Old self-assessments fade naturally via salience decay -- no explicit pruning needed.

## Links to Other Components

- **activation.py** (Activation): `ActivationObserver` protocol captures traces during spread
- **dreamstate.py** (Dreamstate): self-model updates run during each cycle
- **bridge.py** (Bridge): self-model context surfaced in search augmentation (C4)
- **drives.py** (Drives): `self_model.capability_discovered` and `self_model.limitation_discovered` events adjust competence pressure
- **concerns.py** (Concerns, 0.8.0): `analyze_concern_neglect` flags a specific concern reinforced often but never acted on; the reflect loop boosts it so it can win the arbiter — the object-level analogue of per-drive neglect. See [cognitive-drives.md](../cognitive-drives.md).
- **interoception.py** (Interoception): dead-end rate and myelination ratio feed into 5D state

## Database Tables

| Table | Purpose |
|-------|---------|
| `self_model_snapshots` | snapshot_data, capabilities, limitations, observations (one per dreamstate cycle) |
| `symbol_nodes` | self-model nodes stored with node_type `self_capability`, `self_limitation`, etc. |
| `symbol_edges` | self-model edges (self_observes, self_capable_of, etc.) |
| `activation_traces` | query_text, trace_data (JSONB), path_diversity, dead_end_count, hops_reached |

## Key Config

```
NMEM_SYM_SELF_MODEL_ENABLED = 0|1
```
