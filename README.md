# nmem-sym

**Symbolic Cognition**: associative reasoning layer for AI agents.

nmem-sym extracts a typed knowledge graph from memory entries, then uses spreading activation to surface connections the LLM would not find from unstructured context alone. It is a companion to [nmem](https://github.com/dayyanj/nmem) — Layer 3 (reasoning) alongside Layer 2 (memory).

## When you need this

nmem gives agents persistent memory. But some questions require **connecting** facts, not just retrieving them:

- "How has the treatment protocol changed over the last 6 months?" (temporal reasoning)
- "What patterns do you see across all four teams?" (cross-agent synthesis)
- "What if Drug A and Drug B interact through a shared pathway?" (creative inference)

nmem-sym pre-computes these connections as a typed graph and injects them into the LLM's context when relevant.

## Features

- **Triple extraction** — LLM reads memory entries and produces typed triples, round-robin across multiple vLLM backends
- **Spreading activation** — threshold-gated neural traversal with groundedness-weighted seed selection
- **Entity resolution** — embedding-based clustering with merge (>0.90) and alias (>0.80) thresholds
- **Graph plasticity** — LTP/LTD feedback loops, myelinated fast paths, Hebbian shortcut creation
- **Hypothesis generation** — three-stage cascade (novelty → filter → plausibility) for creative inference
- **Dreamstate cycle** — autonomous O(log N) exploration, structural hole detection, salience decay
- **nmem bridge** — crash-safe adapter that hooks into nmem's consolidation lifecycle, with curiosity feedback loop
- **Domain-agnostic** — supply your own edge types and domain hint for any domain

## Quickstart (5 minutes)

### 1. Install

```bash
pip install nmem-sym
```

Requires PostgreSQL with pgvector. nmem-sym uses the same database as nmem.

### 2. Create the schema

```bash
psql -U your_user -d your_db -f $(python -c "import nmem_sym; print(nmem_sym.__file__.replace('__init__.py', 'schema.sql'))")
```

### 3. Extract, cluster, activate

```python
from nmem_sym import SymbolGraph

# Define domain-specific edge types (optional — generic defaults included)
ECOMMERCE_TYPES = {"sells", "priced_at", "category_of", "ships_to", "reviewed_by"}

async with SymbolGraph(
    db_dsn="postgresql://user:pass@localhost:5432/mydb",
    domain="e-commerce",
    edge_types=ECOMMERCE_TYPES,
    vllm_backends=["http://localhost:8000/v1"],
    vllm_model="Qwen/Qwen3-14B-AWQ",
) as g:
    # Extract triples from nmem LTM entries
    await g.extract(limit=500)

    # Merge near-duplicate nodes, create alias edges
    await g.cluster()

    # Activate the graph for a query
    result = await g.activate("return policy for electronics")

    # Get filtered context string for LLM injection
    context = g.format_context(result)
    print(context)
```

### 4. Connect to nmem (optional)

```python
from nmem_sym import SymbolBridge, BridgeConfig

bridge = SymbolBridge(graph, BridgeConfig(
    extract_on_ltm_saved=True,      # auto-extract when nmem saves LTM entries
    cluster_on_full_cycle=True,      # cluster every consolidation cycle
    dreamstate_on_nightly=True,      # explore the graph overnight
    emit_curiosity_for_hypotheses=True,  # feed hypotheses back to nmem
))
bridge.connect(mem)  # registers hooks into nmem's lifecycle
```

The bridge is crash-safe — failures are logged, never propagated to nmem.

## Configuration

All settings are passed to `SymbolGraph()` or set via environment variables:

| Parameter | Env var | Description |
|-----------|---------|-------------|
| `db_dsn` | `NMEM_SYM_DB_DSN` | PostgreSQL connection string (required) |
| `vllm_backends` | `NMEM_SYM_VLLM_0`, `_1`, `_2`, ... | vLLM endpoints for triple extraction (round-robin, auto-discovered) |
| `vllm_model` | `NMEM_SYM_VLLM_MODEL` | Model name on the vLLM backend |
| `embed_model` | `NMEM_SYM_EMBED_MODEL` | Sentence-transformers model (default: all-MiniLM-L6-v2) |
| `domain` | — | Domain hint for extraction prompt (e.g., "healthcare", "e-commerce") |
| `edge_types` | — | Domain-specific edge types (merged with built-in generic types) |

### Built-in edge types

21 generic types that work across any domain:

- **Temporal**: `temporal_before`, `temporal_after`, `concurrent_with`, `supersedes`, `preceded_by`
- **Structural**: `instance_of`, `part_of`, `subtype_of`, `related_to`, `correlates_with`, `contradicts`
- **Causal**: `causes`, `prevents`, `increases_risk`, `decreases_risk`, `triggers`, `resolves`
- **Agent**: `observed_by`, `reported_by`, `confirmed_by`, `disputed_by`

Add domain-specific types via `edge_types={"sells", "prescribed_for", ...}`.

## CLI

Each module is runnable standalone for prototyping:

```bash
# Extract triples (round-robin across backends)
python -m nmem_sym.extract --all --domain "healthcare" --db-dsn "postgresql://..."

# Run spreading activation (query mode or exploration mode)
python -m nmem_sym.activation "metformin safety" --db-dsn "postgresql://..."
python -m nmem_sym.activation "metformin safety" --explore --db-dsn "postgresql://..."

# Entity resolution clustering
python -m nmem_sym.cluster --dry-run --db-dsn "postgresql://..."
```

## Architecture

```
┌─────────────────────────────────────────────────┐
│                 Agent / Application               │
└───────────────────────┬─────────────────────────┘
                        │
          ┌─────────────┼──────────────┐
          ▼             ▼              ▼
    ┌──────────┐  ┌──────────┐  ┌──────────────┐
    │   LLM    │  │   nmem   │  │   nmem-sym   │
    │          │  │ (memory) │  │  (reasoning)  │
    │ pattern  │  │          │  │              │
    │ matching │  │ storage  │◄─┤ graph        │
    │ language │  │ retrieval│  │ traversal    │
    │ gen.     │  │ grounding│──► activation    │
    └──────────┘  └──────────┘  └──────────────┘
     Layer 1       Layer 2        Layer 3
```

nmem-sym enriches nmem search results silently. Agents never interact with it directly — they just get better context when the graph has pre-computed relevant connections.

## How it works

1. **Extract**: An LLM reads nmem memory entries and produces `(subject, edge_type, object)` triples with confidence scores
2. **Build graph**: Triples become nodes and typed edges in PostgreSQL (with pgvector embeddings)
3. **Cluster**: Near-duplicate nodes are merged (>0.90 similarity) or linked (>0.80)
4. **Activate**: Given a query, find matching nodes via embedding similarity, then traverse edges with threshold-gated spreading activation. Hub nodes require stronger signals to fire (neural gating model)
5. **Learn**: Edges strengthen when results are used (LTP), weaken when unused (LTD), and get myelinated when frequently useful
6. **Dream**: Overnight, the dreamstate explores under-visited graph regions, detects structural holes, and generates hypotheses
7. **Bridge**: Hypotheses flow back to nmem as curiosity signals for belief revision grounding

## Benchmark results

Tested on the [nmem healthcare benchmark](https://github.com/dayyanj/nmem-bench) (180-day hospital ward simulation, 4 agents, 391 LTM entries):

| Category | Without symbols | With symbols | Delta |
|----------|----------------|--------------|-------|
| Temporal reasoning | 75% | 75% | +0% |
| Cross-agent synthesis | 53-80% | 60-100% | +7% |
| Key win: Friday discharge pattern | 0% | 100% | +100% |

Graph: 408 nodes, 1,131 edges. Activation latency: 1-15ms. See [full benchmark results](docs/benchmark-results.md).

## Documentation

- [Quickstart](docs/quickstart.md) — step-by-step setup guide
- [Configuration](docs/configuration.md) — all settings and tuning parameters
- [Benchmark Results](docs/benchmark-results.md) — detailed findings with per-question analysis
- [Symbolic Cognition Design](docs/symbolic-cognition.md) — three-layer model, neural gating, diagnostician example
- [Adversarial Critique](docs/symbolic-cognition-critique.md) — 10-point critical analysis of every major claim

## License

Business Source License. See [LICENSE](LICENSE) for details.
