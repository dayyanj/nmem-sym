# Configuration

nmem-sym is configured via `SymbolGraph()` parameters or environment variables. There is no config file — all settings are explicit.

## Configuration sources

Priority (highest wins):

1. **`SymbolGraph()` constructor**: `SymbolGraph(db_dsn="...", domain="healthcare")`
2. **Environment variables**: `NMEM_SYM_DB_DSN=...`

## Required settings

### Database

```python
SymbolGraph(db_dsn="postgresql://user:pass@localhost:5432/mydb")
```

Or via environment:
```bash
export NMEM_SYM_DB_DSN="postgresql://user:pass@localhost:5432/mydb"
```

Must be PostgreSQL with pgvector. nmem-sym uses the same database as nmem — the `symbol_*` tables coexist with `nmem_*` tables.

### LLM backend

At least one vLLM (or OpenAI-compatible) backend is required for triple extraction:

```python
SymbolGraph(
    vllm_backends=["http://localhost:8000/v1"],
    vllm_model="Qwen/Qwen3-14B-AWQ",
)
```

Or via environment:
```bash
export NMEM_SYM_VLLM_0="http://localhost:8000/v1"
export NMEM_SYM_VLLM_MODEL="Qwen/Qwen3-14B-AWQ"
```

For parallel extraction, add up to 3 backends:
```bash
export NMEM_SYM_VLLM_0="http://gpu1:8100/v1"
export NMEM_SYM_VLLM_1="http://gpu2:8001/v1"
export NMEM_SYM_VLLM_2="http://gpu2:8002/v1"
```

Extraction round-robins across backends automatically.

## Optional settings

### Domain and edge types

```python
SymbolGraph(
    domain="healthcare",  # Injected into extraction prompt
    edge_types={"treats", "diagnosed_with", "prescribed_for"},  # Merged with defaults
)
```

`domain` is a string hint that improves extraction quality. The LLM sees "Domain context: healthcare" in its prompt.

`edge_types` extends the 21 built-in generic types. The extractor validates that every triple uses an allowed type.

### Embedding model

```python
SymbolGraph(embed_model="sentence-transformers/all-MiniLM-L6-v2")
```

Default: `all-MiniLM-L6-v2` (384 dimensions). Must match the dimensions in the `symbol_nodes` table schema. If you change this, you need to regenerate all node embeddings.

## Environment variable reference

| Variable | Default | Description |
|----------|---------|-------------|
| `NMEM_SYM_DB_DSN` | — | PostgreSQL connection string |
| `NMEM_SYM_VLLM_0` | — | First vLLM backend URL |
| `NMEM_SYM_VLLM_1` | — | Second vLLM backend (optional) |
| `NMEM_SYM_VLLM_N` | — | N-th backend — auto-discovered sequentially |
| `NMEM_SYM_VLLM_MODEL` | — | Model name on vLLM backends |
| `NMEM_SYM_EMBED_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |

### Cognitive drives, emotion & concerns

All off by default. Emotion requires drives; concerns require drives; the
curiosity loop and persistence require concerns.

| Variable | Default | Description |
|----------|---------|-------------|
| `NMEM_SYM_DRIVES_ENABLED` | `0` | Homeostatic drive system (state-driven triggers) |
| `NMEM_SYM_EMOTION_ENABLED` | `0` | Interoception + appraisal + regulation (requires drives) |
| `NMEM_SYM_COMMUNICATION_DRIVE` | `0` | Add the communication drive (needs nmem-sym-sensor) |
| `NMEM_SYM_CONCERNS_ENABLED` | `0` | Per-problem "Concerns" layer (0.8.0; requires drives) |
| `NMEM_SYM_CONCERN_FLOOR` | `0.05` | Evict a concern below this pressure |
| `NMEM_SYM_CONCERN_MAX_PER_DRIVE` | `50` | Cap concerns per drive; lowest evicted on overflow |
| `NMEM_SYM_CONCERN_DECAY` | `0.003` | Per-second concern pressure decay |
| `NMEM_SYM_CURIOSITY_CONCERNS` | `0` | Mirror nmem pending curiosity signals into concerns |
| `NMEM_SYM_CURIOSITY_MIN_COMPOSITE` | `0.5` | Only mirror signals at/above this composite score |
| `NMEM_SYM_CURIOSITY_SCALE` | `1.0` | composite_score → concern pressure multiplier |
| `NMEM_SYM_CURIOSITY_SYNC_INTERVAL` | `30.0` | Min seconds between curiosity→concern syncs |
| `NMEM_SYM_CURIOSITY_SYNC_LIMIT` | `20` | Max pending signals pulled per sync |
| `NMEM_SYM_CONCERN_PERSISTENCE` | `0` | Persist native concerns to `symbol_concerns` across restarts |
| `NMEM_SYM_CONCERN_PERSIST_INTERVAL` | `60.0` | Min seconds between debounced concern flushes |
| `NMEM_SYM_CONCERN_NEGLECT_MIN_REINFORCED` | `8` | Reinforcements before a never-acted concern is "neglected" |
| `NMEM_SYM_CONCERN_NEGLECT_MIN_AGE_S` | `300.0` | Minimum concern age (s) to qualify as neglected |
| `NMEM_SYM_CONCERN_NEGLECT_BOOST` | `0.2` | Pressure boost applied to a neglected concern |

## Activation tuning

These are module-level constants in `nmem_sym.config`. Override by importing and modifying before use, or submit a PR to make them configurable:

| Constant | Default | Description |
|----------|---------|-------------|
| `MAX_ACTIVATED_NODES` | 50 | Hard ceiling per query |
| `MAX_HOPS` | 3 | Maximum traversal depth |
| `TIMEOUT_MS` | 100 | Time budget (ms) |
| `DECAY_FACTOR` | 0.6 | Signal decay per hop |
| `SEED_TOP_K` | 10 | Seed nodes from vector search |
| `MIN_SEED_SIMILARITY` | 0.05 | Minimum similarity for seed inclusion |
| `MERGE_THRESHOLD` | 0.90 | Clustering: merge above this |
| `ALIAS_THRESHOLD` | 0.80 | Clustering: alias edge above this |
