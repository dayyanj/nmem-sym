# Quickstart

Get nmem-sym running with your data in under 10 minutes.

## Prerequisites

- Python 3.11+
- PostgreSQL 16+ with [pgvector](https://github.com/pgvector/pgvector) extension
- An OpenAI-compatible LLM backend (vLLM, Ollama, etc.) for triple extraction
- A sentence-transformers embedding model (downloaded automatically)

If you're already running nmem with PostgreSQL, you have everything you need.

## 1. Install

```bash
pip install nmem-sym
```

Or install from source:

```bash
git clone <repo-url> nmem-sym
cd nmem-sym
pip install -e ".[dev]"
```

## 2. Create the schema

nmem-sym stores its graph in three tables alongside your existing nmem tables. They don't conflict.

```bash
# Find the schema file
SCHEMA=$(python -c "import nmem_sym; print(nmem_sym.__file__.replace('__init__.py', 'schema.sql'))")

# Apply it
psql -U your_user -d your_db -f "$SCHEMA"
```

This creates:
- `symbol_nodes` — entities, concepts, events with embeddings and activation metadata
- `symbol_edges` — typed relationships with LTP/LTD scores and myelination flags
- `symbol_hypotheses` — generated hypotheses for evaluation (future use)

## 3. Configure

Set environment variables or pass directly to `SymbolGraph()`:

```bash
# Required
export NMEM_SYM_DB_DSN="postgresql://user:pass@localhost:5432/mydb"

# At least one vLLM backend for triple extraction
export NMEM_SYM_VLLM_0="http://localhost:8000/v1"
export NMEM_SYM_VLLM_MODEL="Qwen/Qwen3-14B-AWQ"

# Optional: additional backends for parallel extraction
export NMEM_SYM_VLLM_1="http://gpu-server:8001/v1"
export NMEM_SYM_VLLM_2="http://gpu-server:8002/v1"
```

## 4. Extract triples

### From Python

```python
from nmem_sym import SymbolGraph

# Define your domain's edge types
MY_TYPES = {"sells", "priced_at", "category_of"}

async with SymbolGraph(
    domain="e-commerce",
    edge_types=MY_TYPES,
) as g:
    # Extract from all nmem LTM entries
    await g.extract(limit=500)

    # Check the graph
    stats = await g.stats()
    print(f"{stats['nodes']} nodes, {stats['edges']} edges")
```

### From CLI

```bash
python -m nmem_sym.extract --all --domain "e-commerce"
```

Extraction processes entries in parallel across your vLLM backends (round-robin). With 3 backends, expect ~30 entries/minute.

## 5. Entity resolution

Merge near-duplicate nodes and create alias edges for related concepts:

```python
async with SymbolGraph() as g:
    # Preview what would happen
    await g.cluster(dry_run=True)

    # Run for real
    await g.cluster()
```

Two thresholds:
- **>0.90 similarity**: Same entity, different labels → merged (e.g., "Metformin" and "metformin HCl")
- **0.80–0.90 similarity**: Related but distinct → linked with `related_to` edge (e.g., "Metformin" and "Metformin XR")

## 6. Activate and use

```python
async with SymbolGraph(domain="e-commerce", edge_types=MY_TYPES) as g:
    # Run spreading activation for a query
    result = await g.activate("return policy for electronics")

    # Get filtered context for LLM injection
    context = g.format_context(result)
    # Returns something like:
    # [Symbol Graph — Associated Concepts]
    # - 30-day return window (concept) (relationship: correlates_with)
    # - Electronics category (concept) (relationship: instance_of)

    # For debugging: see the full activation trace
    print(g.format_debug(result))
```

### Integrating with nmem search

The typical pattern: search nmem first, then augment with symbols.

```python
# 1. Search nmem as usual
results = await mem.search(agent_id="support", query="return policy")

# 2. Activate the symbol graph
activation = await graph.activate("return policy")
symbol_context = graph.format_context(activation)

# 3. Combine and send to LLM
full_context = nmem_context + "\n\n" + symbol_context
answer = await llm.complete(question, context=full_context)
```

## Edge types

The library includes 21 generic edge types. Add domain-specific types to get better extraction:

```python
# Healthcare
HEALTHCARE = {"treats", "diagnosed_with", "prescribed_for", "contraindicates", "interacts_with"}

# E-commerce
ECOMMERCE = {"sells", "priced_at", "category_of", "ships_to", "reviewed_by", "bundled_with"}

# Legal
LEGAL = {"governs", "amends", "supersedes", "applies_to", "exempts", "requires"}

# DevOps
DEVOPS = {"depends_on", "deploys_to", "monitors", "alerts_on", "owned_by", "blocks"}
```

These are merged with the built-in types — you don't lose the generic ones.

## Tuning

### Activation parameters

Adjust in `config.py` or override via environment:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `MAX_ACTIVATED_NODES` | 50 | Hard ceiling on activated nodes per query |
| `MAX_HOPS` | 3 | Maximum graph traversal depth |
| `TIMEOUT_MS` | 100 | Activation time budget in milliseconds |
| `DECAY_FACTOR` | 0.6 | Signal strength reduction per hop |
| `SEED_TOP_K` | 10 | Number of initial seed nodes from vector search |

### Extraction quality

- **Model size matters**: 14B produces decent triples for most domains. Complex multi-entity relationships may need 30B+.
- **Thinking mode off**: Structured JSON extraction is faster and equally accurate without chain-of-thought. Set `enable_thinking: False` (this is the default).
- **Temperature 0.3**: Low enough for consistent JSON, high enough for varied edge types.
- **Domain hint**: Providing `domain="healthcare"` noticeably improves extraction quality by focusing the LLM on domain-relevant relationships.

### When NOT to inject symbols

Symbols help when the LLM needs multi-hop connections. They hurt when the answer is already in the nmem results and the query is about a specific case. Future versions will include confidence-gated injection, but for now:

- High-confidence specific nmem results → skip symbols
- Scattered low-confidence results → use symbols
- Temporal/cross-entity pattern questions → use symbols
- Questions about a named specific entity/case → skip symbols
