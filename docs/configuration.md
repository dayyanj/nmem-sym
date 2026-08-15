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

### Extrinsic motivation: Obligations (0.9.0)

The first extrinsic driver — deadline-driven commitments to external requestors,
competing with the intrinsic drives via a meta-arbiter. Requires
`DRIVES_ENABLED=1`; all off by default.

| Variable | Default | Description |
|----------|---------|-------------|
| `NMEM_SYM_OBLIGATIONS_ENABLED` | `0` | Enable the obligation ledger + meta-arbiter |
| `NMEM_SYM_EXTRINSIC_WEIGHT` | `1.0` | Meta-arbiter weight: obligation vs intrinsic pressure |
| `NMEM_SYM_OBLIGATION_BASE_PRESSURE` | `1.0` | Base obligation pressure (× authority × urgency × reliability) |
| `NMEM_SYM_OBLIGATION_MAX_PRESSURE` | `3.0` | Cap on obligation pressure |
| `NMEM_SYM_OBLIGATION_TAU_HOURS` | `48.0` | Pressure-curve time constant: `urgency = exp(−remaining/τ)` |
| `NMEM_SYM_OBLIGATION_CRITICAL` | `0.9` | At/above this pressure an obligation preempts the intrinsic drives |
| `NMEM_SYM_OBLIGATION_GRACE_HOURS` | `24.0` | Grace window after a missed deadline before breach |
| `NMEM_SYM_OBLIGATION_ACTION_COOLDOWN_S` | `60.0` | Min seconds between actions on the same obligation |
| `NMEM_SYM_OBLIGATION_IMPASSE_BOOST` | `0.3` | Extra pressure when the linked goal is in impasse |
| `NMEM_SYM_OBLIGATION_PERSISTENCE` | `0` | Persist requestors + obligations across restart |
| `NMEM_SYM_OBLIGATION_PERSIST_INTERVAL` | `60.0` | Min seconds between debounced obligation flushes |

**Temperament** — personality as configuration. A preset seeds the four axes;
individual vars override.

| Variable | Default | Description |
|----------|---------|-------------|
| `NMEM_SYM_TEMPERAMENT` | `conscientious` | `detached` / `conscientious` / `anxious_pleaser` / `burnout_prone` |
| `NMEM_SYM_CONSCIENTIOUSNESS` | `0.8` | 0–1: how strongly reliability modulates pressure |
| `NMEM_SYM_FAILURE_VALENCE_COST` | `0.3` | 0–1: how much a miss hurts (guilt) |
| `NMEM_SYM_FAILURE_DRIVE` | `0.3` | −1..+1: over-compensate(+) vs withdraw(−) on failure |
| `NMEM_SYM_SELF_CARE_FLOOR` | `0.4` | 0–1: attention the meta-arbiter reserves for intrinsic drives |
| `NMEM_SYM_EMOTION_AROUSAL_WEIGHT_OBLIGATION` | `0.2` | Obligation load → arousal weight |
| `NMEM_SYM_EMOTION_VALENCE_WEIGHT_GUILT` | `0.5` | Reliability-deficit → guilt (valence) weight |
| `NMEM_SYM_RELIABILITY_CONCERN_THRESHOLD` | `0.6` | Below this fulfil-rate, self-model flags low reliability |
| `NMEM_SYM_RELIABILITY_MIN_OBSERVATIONS` | `3` | Min resolved obligations before the reliability check applies |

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
