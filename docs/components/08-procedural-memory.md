# Procedural Memory

Compiles recurring successful reasoning patterns into reusable procedures. When the system solves a problem the same way three times, it crystallizes that approach into a named, retrievable skill with preconditions and expected outcomes.

## Modules

| Module | Purpose |
|--------|---------|
| `procedural.py` | Procedure compilation from activation traces and confirmed predictions, LLM-enriched descriptions, precondition extraction, composability chains, coverage gap detection |

## Compilation Pipeline

```
Three compilation sources:
    |
    ├── 1. ACTIVATION TRACES
    |       Scan traces for recurring edge-type sequences
    |       Group by (edge_type_sequence, node_type_sequence)
    |       Filter: min occurrences threshold
    |
    ├── 2. CONFIRMED PREDICTIONS
    |       Causal chains that were confirmed by observed outcomes
    |       Already have edge_types and node_types
    |       High-confidence source (verified by reality)
    |
    └── 3. SCHEMA-GUIDED
            Schemas with confirmed prediction instances
            Combine structural pattern + empirical validation

For each pattern group:
    |
    ├── Compile into Procedure:
    |       name, description
    |       edge_type_sequence, node_type_sequence
    |       preconditions (structural analysis of entry points)
    |       expected_outcome (terminal node type/label)
    |       source_trace_ids, source_prediction_ids, source_schema_id
    |
    ├── Optional: LLM enrichment (vLLM call)
    |       Generates semantic description
    |       Trigger summary (when to use this procedure)
    |       Expected outcome in natural language
    |
    └── Plasticity: LTP/LTD + myelination
            success_count / trial_count tracking
            Myelinated procedures retrieved first
```

## Composability (E4)

Procedures link into chains via temporal co-occurrence:

```
"diagnose" procedure often followed by "treat" → prerequisite edge
"treat" procedure often followed by "monitor" → prerequisite edge

Result: diagnose → treat → monitor chain
Depth-tracked to prevent infinite chaining
```

## Coverage Gap Detection (E5)

Identifies graph regions rich in causal edges but lacking compiled procedures:

```
For each node_type with high causal density:
    Count causal edges (causes, triggers, prevents, etc.)
    Count procedures covering that region
    If causal_edges > threshold AND procedures == 0:
        Emit drive event: competence +0.15, novelty +0.1
        → System autonomously explores to fill the gap
```

## Procedure Lifecycle

```
compiled → active → myelinated (high LTP)
                  → deprecated (high LTD)
```

## Context Surfacing

During `augment_search()`, the bridge:
1. Encodes the query as an embedding
2. Finds procedures whose `trigger_embedding` matches
3. Formats top 3 as LLM-readable context (name, description, preconditions, expected outcome)

## Links to Other Components

- **dreamstate.py** (Dreamstate): compilation runs as post-dreamstate hook
- **activation.py** (Activation): traces are the primary compilation source
- **prediction.py** (Prediction): confirmed predictions are a high-confidence source
- **schema_induction.py** (Schemas): schema-guided compilation combines structure + evidence
- **bridge.py** (Bridge): procedures surfaced in search augmentation (C5)
- **goals.py** (Goals): goal decomposition matches procedures to sub-goals
- **drives.py** (Drives): coverage gaps emit competence/novelty pressure

## Database Tables

| Table | Purpose |
|-------|---------|
| `symbol_procedures` | name, description, trigger_embedding (vector 384), edge/node_type_sequence, preconditions, expected_outcome, success/trial counts, ltp/ltd_score, myelinated, source IDs |

## Key Config

```
NMEM_SYM_PROCEDURES_ENABLED = 0|1
```
