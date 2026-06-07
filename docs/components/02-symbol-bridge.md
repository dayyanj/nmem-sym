# Symbol Bridge

The ONLY coupling point between nmem (Layer 2: Memory) and nmem-sym (Layer 3: Reasoning). Neither system depends on the bridge. All operations are crash-safe -- bridge failures never propagate to nmem.

## Modules

| Module | Purpose |
|--------|---------|
| `bridge.py` | Adapter between nmem MemorySystem and SymbolGraph. Registers lifecycle hooks, orchestrates search augmentation, manages drives/emotion/temporal subsystems |
| `extract.py` | LLM-based triple extraction from nmem LTM entries. Round-robin across vLLM backends. Produces (subject, edge_type, object) triples with confidence and causal metadata |
| `cluster.py` | Entity resolution: embedding-based dedup with merge (>0.90) and alias (>0.80) thresholds. HNSW-accelerated O(N log N) |
| `graph.py` | Core graph operations: node/edge upsert, statistics, threshold computation |
| `sensory_context.py` | Optional read-only query to nmem-sym-sensor DB for grounded sensory descriptions |

## Data Flow

```
nmem MemorySystem
    |
    |  .on("ltm.saved")          .consolidation hooks
    |  (if extract_on_ltm_saved)  (cluster, dreamstate)
    v
SymbolBridge.connect(mem)
    |
    ├── _handle_ltm_saved() ──> extract triples ──> graph
    ├── _handle_full_cycle() ──> run_clustering() ──> merge/alias
    ├── _handle_nightly() ──> dreamstate + post-dreamstate plugins
    |
    ├── augment_search(query) ──> activate + surface context
    |       |
    |       ├── C1: hypotheses (overlapping path_nodes)
    |       ├── C2: schemas (overlapping instances)
    |       ├── C3: analogies (source/target overlap)
    |       ├── C4: self-model (capabilities/limitations)
    |       ├── C5: procedures (embedding match)
    |       └── C6: goals (active, relevant)
    |
    ├── tick_drives(dt) ──> temporal → drives → emotion pipeline
    ├── feed_event(event) ──> drive pressure + temporal tracking
    └── inject_pressure(drive, amount) ──> human-directed attention
```

## Safety Properties

- **No import-time coupling**: nmem imported only under `TYPE_CHECKING`
- **Duck-typing**: accepts any object with `.on()`, `.consolidation`, `.cognitive`
- **Double error boundary**: `_safe()` wraps all coroutines; nmem also catches handler errors
- **Fail-open**: `augment_search()` returns empty string on any failure
- **All behaviors individually toggleable** via `BridgeConfig`

## BridgeConfig

| Field | Default | Purpose |
|-------|---------|---------|
| `extract_on_ltm_saved` | False | Auto-extract when nmem saves LTM entries |
| `cluster_on_full_cycle` | True | Run entity resolution each consolidation cycle |
| `dreamstate_on_nightly` | True | Explore the graph overnight |
| `emit_curiosity_for_hypotheses` | True | Feed hypotheses back to nmem as curiosity signals |
| `curiosity_min_confidence` | 0.3 | Minimum confidence to emit curiosity |
| `search_augmentation` | True | Enrich search results with symbol context |
| `search_max_symbols` | 8 | Max activated nodes in context |
| `search_min_activation` | 0.10 | Activation threshold for context inclusion |

## Plugin Hook System

Optional plugins register post-dreamstate hooks with dependency ordering:

```python
bridge.register_post_dreamstate("prediction_grounding", grounding_fn)
bridge.register_post_dreamstate("schema_induction", schema_fn)
bridge.register_post_dreamstate("analogy", analogy_fn, depends_on="schema_induction")
```

Hooks run in topological order. Unmet dependencies log a warning and run anyway.

## Links to Other Components

- **api.py** (SymbolGraph): bridge holds a reference to the graph for all operations
- **drives.py** (Drives): bridge initializes and ticks the drive accumulator
- **interoception.py / appraisal.py / regulation.py** (Emotion): bridge orchestrates the emotional pipeline via `_EmotionFacade`
- **temporal.py** (Temporal): bridge ticks temporal awareness before drives
- **prediction.py** (Prediction): registers as post-dreamstate hook
- **schema_induction.py / analogy.py** (Schemas): surfaced in search augmentation
- **sensory_context.py** (Sensory): optional enrichment of activated nodes with sensory descriptions

## BridgeStats (Observability)

| Counter | Purpose |
|---------|---------|
| `extractions_triggered` / `completed` | LTM extraction lifecycle |
| `clusters_run` | Entity resolution passes |
| `dreamstate_runs` | Dreamstate cycles executed |
| `curiosity_signals_emitted` | Hypotheses fed back to nmem |
| `search_augmentations` | Successful search enrichments |
| `predictions_explored` / `grounded` | Prediction lifecycle |
| `errors` | Any `_safe()` caught failures |

## Key Config

```
NMEM_SYM_DB_DSN = (PostgreSQL connection)
NMEM_SYM_VLLM_0, _1, _2, ... = (vLLM backend endpoints)
NMEM_SYM_VLLM_MODEL = (model name)
NMEM_SYM_EMBED_MODEL = all-MiniLM-L6-v2
MERGE_THRESHOLD = 0.90
ALIAS_THRESHOLD = 0.80
```
