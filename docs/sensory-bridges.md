# Sensory Bridges

Three bridges connect nmem-sym-sensor (perceptual memory) to nmem-sym (symbolic knowledge) and nmem (episodic memory). Each is independently configurable and defaults to disabled.

## Bridge 1: Sensory → Symbol Node Creation

**Problem**: When a sensory cluster stabilizes (e.g., 20+ observations of "red oval"), it can only link to *existing* symbol nodes. If no matching symbol exists, grounding fails silently.

**Solution**: Optionally create new symbol nodes from mature sensory clusters.

**How it works**: In `nmem-sym-sensor/bridge.py`, `ground_clusters_by_label()` now checks if no matching symbol node exists AND the cluster is mature enough (configurable observations + coherence thresholds). If so, it creates a new symbol node with:
- Label derived from cluster member descriptions (shape + color)
- Embedding from the cluster's text description
- Source reference: `{"tier": "sensory", "cluster_id": N, "modality": "visual"}`
- Node type: `entity`

The ON CONFLICT behavior merges with any existing node sharing the same normalized label + type — so if the LLM later extracts "red oval" from text, the sensory-created node gets reinforced rather than duplicated.

**Configuration**:
```bash
export NMEM_SENSOR_CREATE_SYMBOLS=1              # enable (default: off)
export NMEM_SENSOR_CREATE_MIN_OBS=20             # minimum observations
export NMEM_SENSOR_CREATE_MIN_COHERENCE=0.7      # minimum cluster coherence
```

**File**: `nmem-sym-sensor/src/nmem_sym_sensor/bridge.py`

## Bridge 2: Sensory Context Injection

**Problem**: When the LLM reasons about "cup", it only sees semantic relationships (cup→related_to→drink). It has no perceptual grounding — it can't "see" what a cup looks like.

**Solution**: Enrich symbol node activations with sensory descriptions from grounded clusters.

**How it works**: `nmem-sym/sensory_context.py` provides `get_sensory_context(symbol_node_id)` which queries the sensory DB for grounded clusters. The `SymbolGraph.enrich_with_sensory()` method appends sensory context to the LLM's context string:

```
[Sensory Context]
Sensory context for 'cup':
  (prototype) shape: cylinder
  color: brown
  texture: smooth
  [visual, 234 observations, coherence=0.89]
```

The module is read-only (no writes to either DB), lazy-connecting (first call only), and silent on failure.

**Configuration**:
```bash
export NMEM_SYM_SENSORY_CONTEXT_ENABLED=1                # enable (default: off)
export NMEM_SYM_SENSORY_DB_DSN=postgresql://...   # sensory DB connection
```

**Files**: `nmem-sym/src/nmem_sym/sensory_context.py`, `nmem-sym/src/nmem_sym/api.py`

## Bridge 3: STT → nmem Journal

**Problem**: When the system hears "this is a red ball", the speech only feeds co-occurrence statistics. It doesn't become a *memory* — it can't be consolidated, promoted, or recalled.

**Solution**: Write speech-extracted labels to nmem's journal table.

**How it works**: `NmemWriteAdapter` implements the `nmem_write_fn` callback interface expected by `create_text_callback()`. It writes to `nmem_journal_entries` with:
- `agent_id`: "sensory" (configurable)
- `entry_type`: "observation"
- `record_type`: "observation"
- `grounding`: "inferred" (not yet validated)
- `importance`: mapped from STT confidence (1-10 scale, naming events +2)
- `tags`: ["sensory", "stt", event_type]

These journal entries flow through nmem's standard pipeline: consolidation → LTM promotion → nmem-sym triple extraction.

**Configuration**:
```bash
export NMEM_SENSOR_NMEM_ENABLED=1                # enable (default: off)
export NMEM_SENSOR_NMEM_DB_DSN=postgresql://...   # nmem DB connection
export NMEM_SENSOR_NMEM_AGENT_ID=sensory          # journal agent ID
```

**File**: `nmem-sym-sensor/src/nmem_sym_sensor/nmem_adapter.py`

## Complete Data Flow

```
See red ball (sensory)
    ↓ iconic buffer → short-term → long-term → clustering → stable cluster
    ↓
    ├── Bridge 1 ──→ "red oval" symbol node created in nmem-sym
    │                       ↑
Hear "ball" (speech)        │
    ↓                       │
    ├── Bridge 3 ──→ journal entry "Sensory: ball" ──→ LTM ──→ "ball" symbol
    │                                                            ↓
    │                                               nmem-sym triple extraction
    │                                                            ↓
LLM reasons about "ball" ←── Bridge 2 ←── "looks like: red, oval, smooth"
```

## Benchmark Safety

All three bridges default to OFF. The running benchmark has none of these env vars set. Even after code updates and benchmark restart, no behavior changes unless explicitly enabled.
