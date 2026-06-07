# Nodes and Edges

The symbol graph is the foundational data structure of nmem-sym. Everything else -- activation, plasticity, dreamstate, prediction, schemas -- operates on this graph. Understanding what a node holds and how edges connect them is prerequisite to understanding any other component.

## What is a Node?

A node (`symbol_nodes`) represents a discrete concept extracted from memory. It is the symbolic representation of something the system has encountered: a person, a drug, a disease, an event, a property, a point in time.

Nodes are **not hand-crafted**. They emerge from LLM-extracted triples when memory entries are processed. The extraction prompt asks the LLM to identify entities and assign each a canonical label and a type.

### Node Types

Every node has a `node_type` that classifies what kind of thing it represents:

| Type | Meaning | Examples |
|------|---------|----------|
| `entity` | A concrete, nameable thing | "Metformin", "Patient Tom", "Building 7" |
| `concept` | An abstract idea or category | "Type 2 Diabetes", "Inflammation", "Risk" |
| `event` | Something that happened at a point in time | "Friday Discharge", "Code Review", "Surgery" |
| `property` | An attribute or measurable quality | "Blood Pressure", "Dosage", "Severity" |
| `agent` | An actor that observes, reports, or acts | "Dr. Chen", "Nurse Station", "CI Pipeline" |
| `temporal` | A time reference or temporal marker | "Q3 2025", "Post-op Day 2", "Before Admission" |

The self-model subsystem adds its own nodes to the same graph (with edge types like `self_observes`, `self_capable_of`), so the system's knowledge about itself lives alongside its knowledge about the world.

### Anatomy of a Node

Every node carries these fields:

```
symbol_nodes
├── Identity
│   ├── label              "Metformin"              -- canonical human-readable name
│   ├── node_type          "entity"                 -- one of the six types above
│   └── normalized_label   "metformin"              -- lowercase/stripped, used for dedup
│
├── Embedding
│   └── embedding          vector(384)              -- all-MiniLM-L6-v2 encoding of the label
│                                                   -- used for seed selection via HNSW similarity search
│
├── Provenance
│   ├── groundedness       3                        -- how many memory entries mention this node
│   └── source_ids         [{"tier":"ltm","id":42}] -- which nmem entries support its existence
│
├── Activation Dynamics
│   ├── salience           0.85                     -- decays over time, boosted on access
│   ├── activation_count   12                       -- total times this node fired in queries
│   ├── last_activated     2026-04-20T14:30:00Z     -- for recency weighting
│   └── firing_threshold   0.3                      -- signal strength required to fire this node
│                                                   -- auto-scaled by degree: hub nodes need stronger signal
│
├── Lifecycle
│   ├── archived           false                    -- faded nodes are archived, not deleted
│   ├── created_at         ...
│   └── updated_at         ...
│
└── Metadata
    └── metadata           {}                       -- extensible JSONB: aliases, domain codes, etc.
```

**Key design points:**

- **Groundedness** counts how many independent memory entries support a node's existence. A node mentioned by one entry is speculative; one grounded by ten entries is well-established. Seed selection weights by groundedness.
- **Salience** decays during dreamstate cycles (multiplied by `SALIENCE_DECAY_FACTOR` each cycle). Nodes that are never re-activated fade toward the floor and eventually get archived. This is the system's forgetting mechanism.
- **Firing threshold** is auto-scaled by node degree (number of edges). Hub nodes with many connections require a stronger incoming signal to fire, preventing highly-connected nodes from dominating every query. This mimics biological neural gating.
- **Deduplication** uses `(normalized_label, node_type)` as a unique key. If the same concept is extracted from multiple memory entries, the existing node's groundedness and source_ids are updated rather than creating a duplicate.

## What is an Edge?

An edge (`symbol_edges`) is a typed, directional relationship between two nodes. Edges are the paths that spreading activation traverses. They carry their own dynamics -- weight, plasticity scores, temporal validity -- making them far more than simple pointers.

### Edge Types

Edge types are caller-configurable. The library ships a generic set covering four categories:

| Category | Edge Types | Meaning |
|----------|-----------|---------|
| **Temporal** | `temporal_before`, `temporal_after`, `concurrent_with`, `supersedes`, `preceded_by` | When things happen relative to each other |
| **Structural** | `instance_of`, `part_of`, `subtype_of`, `related_to`, `correlates_with`, `contradicts` | How things relate taxonomically or structurally |
| **Causal** | `causes`, `prevents`, `increases_risk`, `decreases_risk`, `triggers`, `resolves` | Why things happen -- the backbone of prediction |
| **Agent/Observation** | `observed_by`, `reported_by`, `confirmed_by`, `disputed_by` | Who said what -- provenance for trust |
| **Self-Model** | `self_observes`, `self_capable_of`, `self_limited_by`, `self_learned_from`, etc. | The system's knowledge about its own capabilities |
| **Procedural/Goal** | `compiled_from`, `applies_to`, `achieves`, `sub_goal_of`, `resolves_goal`, `triggers_goal` | Reasoning patterns and objective tracking |

Domain-specific types (e.g., `treats`, `prescribed_for` for healthcare) are added by the caller via `SymbolGraph(edge_types={...})`.

### Anatomy of an Edge

```
symbol_edges
├── Relationship
│   ├── source_id          42                       -- the node this edge originates from
│   ├── target_id          87                       -- the node this edge points to
│   └── edge_type          "causes"                 -- one of the configured edge types
│
├── Activation Dynamics
│   ├── weight             0.7                      -- base signal multiplier during traversal (0.0-1.0)
│   ├── ltp_score          0.6                      -- long-term potentiation: strengthens with use
│   ├── ltd_score          0.1                      -- long-term depression: weakens with disuse
│   └── myelinated         true                     -- fast-path flag: myelinated edges are traversed first
│
├── Provenance
│   ├── confidence         0.85                     -- LLM extraction confidence
│   ├── source_ids         [{"tier":"ltm","id":42}] -- which memory entries support this relationship
│   └── groundedness       2                        -- count of supporting entries
│
├── Temporal Validity
│   ├── valid_from         2026-01-15T00:00:00Z     -- NULL = always true
│   └── valid_until        NULL                     -- NULL = still true
│
├── Traversal Stats
│   ├── last_traversed     2026-04-20T14:30:00Z
│   └── traversal_count    8
│
├── Somatic Marker
│   └── somatic_marker     0.3                      -- outcome tag from past predictions
│                                                   -- positive = past successes amplify signal
│                                                   -- negative = past failures dampen signal
│
└── Metadata
    └── metadata           {}                       -- causal metadata (conditions, mechanism, strength)
```

**Key design points:**

- **Weight** is the base signal multiplier. During activation, the signal arriving at a node via an edge is `parent_activation * edge_weight * decay_factor`. Higher weight = stronger signal propagation.
- **LTP/LTD** (Long-Term Potentiation / Long-Term Depression) are borrowed from neuroscience. When an edge participates in a useful activation (confirmed prediction, productive query), its LTP score increases. When an edge is traversed but leads nowhere useful, its LTD score increases and effective weight decreases. This is how the graph learns which paths are reliable.
- **Myelination** happens when an edge's LTP score crosses the threshold (default 0.8). Myelinated edges are prioritized during traversal -- they are the "fast paths" the system has learned through experience.
- **Somatic markers** (Damasio's somatic marker hypothesis) tag edges with the emotional valence of past outcomes. An edge that led to a confirmed prediction gets a positive marker; one that led to a refuted prediction gets a negative marker. During activation, somatic markers modulate signal strength, biasing traversal toward historically productive paths.
- **Temporal validity** allows edges to represent relationships that are only true during a specific time window (e.g., "Patient Tom was on Metformin from January to March").
- **Deduplication** uses `(source_id, target_id, edge_type)` as a unique key. If the same relationship is extracted from multiple memory entries, the existing edge's groundedness and confidence are updated.

## How Nodes and Edges Are Created

Nodes and edges are not manually defined. They are extracted from nmem memory entries by an LLM:

```
nmem LTM entry (unstructured text)
    |
    v
[extract.py] -- LLM prompt asks for structured triples
    |
    v
Triple: { subject: {label, type}, edge_type, object: {label, type}, confidence }
    |
    v
[graph.py] -- upsert_node() for subject and object
           -- upsert_edge() for the relationship
           -- update_firing_thresholds() to rebalance hub nodes
```

Each triple produces two nodes (subject and object) and one edge. If the nodes already exist (matched by normalized label + type), their groundedness is incremented and the new source is appended. The same applies to edges.

Causal edge types (`causes`, `prevents`, `increases_risk`, etc.) carry additional extraction metadata: conditions under which the relationship holds, the mechanism, and the causal strength (`strong` / `moderate` / `weak`). This metadata is stored in the edge's `metadata` JSONB field and is used by the prediction engine.

## How Nodes and Edges Are Used

The graph is not a static knowledge base. It is a dynamic substrate that every subsystem reads and writes:

| Subsystem | Reads | Writes |
|-----------|-------|--------|
| **Activation** | Seed nodes via embedding similarity, edges for traversal | activation_count, last_activated on fired nodes |
| **Plasticity** | LTP/LTD scores, traversal counts | Weight adjustments, myelination flags, Hebbian shortcuts |
| **Dreamstate** | Low-salience nodes, structural holes | salience decay, new hypotheses, archive flags |
| **Prediction** | Causal edges for forward projection | somatic markers on edges, prediction records |
| **Schemas** | Edge-type sequences across paths | Promoted schema records |
| **Analogy** | Subgraph structure matching | Analogy records linking disjoint regions |
| **Self-Model** | Activation traces, dead-end data | Self-model nodes and edges in the same graph |
| **Procedures** | Recurring edge-type patterns in traces | Compiled procedure records |
| **Goals** | Graph neighbors for decomposition | Goal nodes, sub_goal_of edges |

## Supporting Tables

Beyond the core node/edge pair, the schema includes several tables that record derived state:

| Table | Purpose |
|-------|---------|
| `symbol_coactivations` | Hebbian learning: tracks node pairs that fire together, enabling shortcut edge creation |
| `symbol_hypotheses` | Generated hypotheses from dreamstate exploration, with novelty and plausibility scores |
| `symbol_predictions` | Causal-forward projections with status tracking (pending/confirmed/refuted) |
| `symbol_extraction_log` | Tracks which LTM entries have been processed to prevent re-extraction |
| `symbol_schemas` | Abstract edge patterns promoted from recurring instances |
| `symbol_analogies` | Structural matches across disjoint graph regions |
| `symbol_procedures` | Compiled reasoning patterns from successful activation traces |
| `symbol_goals` | Objective decomposition with impasse detection |
| `self_model_snapshots` | Time-series of system self-observation data |
| `activation_traces` | Per-activation reasoning path data for self-model analysis |
| `emotional_states` | Continuous affective state snapshots |
| `regulation_history` | Emotion regulation strategy effectiveness tracking |
| `drive_history` | Time-series of drive pressures for attention pattern analysis |
