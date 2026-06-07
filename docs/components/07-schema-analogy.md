# Schema Induction & Analogy

Two complementary systems: schema induction discovers recurring structural patterns in the graph (e.g., "X causes Y which triggers Z" appears 12 times); the analogy engine then finds cross-domain parallels where different concepts fill the same schema roles.

## Modules

| Module | Purpose |
|--------|---------|
| `schema_induction.py` | Extract recurring edge-type sequences from hypotheses and predictions, promote to named schemas, detect partial matches (gaps) for targeted exploration |
| `analogy.py` | Find structurally similar subgraphs across disjoint graph regions. Score by structural, semantic, and weight alignment |

## Schema Induction Pipeline

```
Hypotheses + Confirmed Predictions
    |
    ├── 1. EXTRACT PATTERNS
    |       From hypotheses: path_nodes + path_edges → resolve types
    |       From predictions: causal_chain edge types
    |       Group by (edge_types, node_types)
    |       Filter: min 2 edges, max SCHEMA_MAX_PATTERN_LENGTH
    |
    ├── 2. PROMOTE PATTERNS
    |       UPSERT into symbol_schemas
    |       Merge instances via JSONB aggregation
    |       Update confidence via Bayesian running mean
    |       Emit schema.promoted viz events
    |
    └── 3. FIND GAPS (partial matches)
            Look for chains with first edge but missing last edge
            These are incomplete instantiations of known patterns
            Emit schema.gap_found → targeted exploration
```

## Analogy Engine

```
Schema with 2+ disjoint instance groups
    |
    ├── find_analogies_for_schema()
    |       Find pairs of instances that share schema structure
    |       but occupy different graph regions
    |
    ├── Score each pair:
    |       structural_score: 1.0 (exact schema match by definition)
    |       semantic_score: embedding cosine similarity of aligned node pairs
    |       weight_score: edge weight alignment between instances
    |       overall_score: 0.4×struct + 0.4×semantic + 0.2×weight
    |
    └── store_analogy()
            Persist to symbol_analogies table
            Emit analogy.found viz event
```

## Example

```
Schema: "X causes Y triggers Z" (discovered in 8 instances)

Instance A: "dehydration causes electrolyte_imbalance triggers cardiac_arrhythmia"
Instance B: "sleep_deprivation causes cognitive_impairment triggers medication_error"

Analogy: dehydration ~ sleep_deprivation, electrolyte_imbalance ~ cognitive_impairment
  structural_score: 1.0 (same schema)
  semantic_score: 0.45 (different domains)
  weight_score: 0.72 (similar edge weights)
  overall_score: 0.72
```

## Context Surfacing

During `augment_search()`, the bridge surfaces:
- **Schemas**: patterns whose instances overlap the activated subgraph
- **Analogies**: cross-domain parallels where source or target overlaps activated nodes

Both are formatted as LLM-readable context sections.

## Links to Other Components

- **dreamstate.py** (Dreamstate): schema induction runs as post-dreamstate hook
- **analogy.py** depends on schema_induction (registered with `depends_on="schema_induction"`)
- **bridge.py** (Bridge): surfaces schemas and analogies in search augmentation (C2, C3)
- **hypothesis.py** (Hypotheses): hypothesis paths are a primary source for pattern extraction
- **prediction.py** (Prediction): confirmed prediction chains are the other source

## Database Tables

| Table | Purpose |
|-------|---------|
| `symbol_schemas` | name, edge_pattern (JSONB), role_types, pattern_length, instance_count, confidence, instance_ids (capped at 100) |
| `symbol_analogies` | schema_id, source/target nodes and edges, alignment (JSONB map), structural/semantic/weight/overall scores, status |

## Key Config

```
NMEM_SYM_SCHEMAS_ENABLED = 0|1
NMEM_SYM_ANALOGY_ENABLED = 0|1
SCHEMA_MAX_PATTERN_LENGTH = (configurable)
```
