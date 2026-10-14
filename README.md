# nmem-sym

> ⚠️ **Experimental — under active development.** This project is mid-build: APIs, schemas, and behaviour may change without notice, and it is not yet recommended for production use.
>
> 🔒 **Do not share sensitive information** (passwords, financial or health details, anything confidential) with an agent built on this stack. Long-term recall is **not yet partitioned by person** — see [Privacy & confidentiality](#privacy--confidentiality-known-limitation).

**Symbolic Cognition**: associative reasoning layer for AI agents.

**Status: experimental — under active development.** The reasoning graph, world-model, and drives→goals→pursuit agency surface are evolving and may still change. See the [changelog](CHANGELOG.md). Multi-agent note: goal-agency is owner-scoped, but the rest of the agency surface is not yet — run one agent per graph for now (see the changelog's multi-agent note).

nmem-sym extracts a typed knowledge graph from memory entries, then uses spreading activation to surface connections the LLM would not find from unstructured context alone. It is a companion to [nmem](https://github.com/dayyanj/nmem) — Layer 3 (reasoning) alongside Layer 2 (memory).

## When you need this

nmem gives agents persistent memory. But some questions require **connecting** facts, not just retrieving them:

- "How has the treatment protocol changed over the last 6 months?" (temporal reasoning)
- "What patterns do you see across all four teams?" (cross-agent synthesis)
- "What if Drug A and Drug B interact through a shared pathway?" (creative inference)

nmem-sym pre-computes these connections as a typed graph and injects them into the LLM's context when relevant.

## Features

### Core graph

- **Triple extraction** — LLM reads memory entries and produces typed triples (with optional causal metadata: conditions, mechanism, causal strength), round-robin across multiple vLLM backends
- **Spreading activation** — threshold-gated neural traversal with groundedness-weighted seed selection, edge-type filtering, and interventional mode (Pearl's do-operator)
- **Entity resolution** — embedding-based clustering with merge (>0.90) and alias (>0.80) thresholds
- **Graph plasticity** — LTP/LTD feedback loops, myelinated fast paths, Hebbian shortcut creation, somatic markers on edges

### Reasoning

- **Hypothesis generation** — three-stage cascade (novelty → filter → plausibility) for creative inference
- **Prediction plugin** — causal-forward activation projects outcomes of proposed actions. Adaptive depth (coarse→deep scan), LTP-weighted confidence scoring, self-improving via dreamstate grounding (confirmed predictions strengthen edges, refuted ones weaken them)
- **Causal reasoning** — two-phase prediction: graph retrieval (~200ms) + optional LLM-mediated causal analysis (~2-5s). Pearl's do-operator severs confounding paths. Confounder triangle detection during dreamstate. Structured output for adjusted confidence scores
- **Counterfactual comparison** — `predict_baseline()` + `compare()` to find marginal impact of an action vs. doing nothing
- **Cross-turn deliberation** — persistent deliberation sessions that span multiple agent turns, linking predictions to a decision lifecycle

### Procedural memory

- **Procedure compilation** — dreamstate scans activation traces for recurring patterns, cross-references with confirmed predictions, and compiles verified patterns into reusable procedures with LTP/LTD plasticity and myelination
- **LLM-enriched descriptions** — optional vLLM call generates semantic descriptions, trigger summaries, and expected outcomes (dramatically improves retrieval quality over raw query centroids)
- **Precondition extraction** — structural analysis of trace entry points determines required graph state for procedure applicability
- **Composability** — prerequisite detection via temporal co-occurrence links procedures into chains (e.g., "diagnose → treat → monitor"). Depth-tracked to prevent infinite chaining
- **Coverage gap detection** — identifies graph regions with causal density but no compiled procedures, emitting drive events that direct autonomous exploration toward skill gaps

### Autonomous cognition

- **Dreamstate cycle** — autonomous O(log N) exploration, structural hole detection, salience decay, plus plugin hooks for prediction grounding, procedure compilation, confounder detection, coverage analysis, and imagination of unexplored actions
- **Drive system** — five homeostatic drives (coherence, novelty, uncertainty, competence, integration) that accumulate pressure from events and decay when satisfied. Winner-take-all arbiter triggers actions (dreamstate, explore, verify, extract, ground). External pressure injection for human-directed goals
- **Emotional architecture** — interoception → appraisal → regulation pipeline modulates processing parameters based on internal state
- **Schema induction** — discovers recurring structural patterns in the graph
- **Analogy engine** — finds cross-domain structural parallels
- **Self-model** — observes own performance, discovers capabilities and limitations

### Infrastructure

- **nmem bridge** — crash-safe adapter that hooks into nmem's consolidation lifecycle, with curiosity feedback loop, search augmentation (hypotheses, schemas, analogies, procedures, goals, self-model context), and post-dreamstate plugin hook system with dependency ordering
- **Domain-agnostic** — supply your own edge types and domain hint for any domain
- **Visualization events** — all subsystems emit structured viz events for real-time brain display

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

### 5. Predict outcomes before acting (optional)

```python
from nmem_sym import PredictionPlugin

predictor = PredictionPlugin(graph)
await predictor.setup()

# What happens if we prescribe metformin?
result = await predictor.predict("prescribe metformin for Patient Tom")
for risk in result.risks:
    print(f"  Risk: {risk.label} (confidence={risk.confidence:.2f})")

# Counterfactual: what happens without intervention?
baseline = await predictor.predict_baseline("Patient Tom current state")
delta = predictor.compare(result, baseline)
for o in delta.caused_by_action:
    print(f"  Caused by action: {o.label}")

# Interventional mode (Pearl's do-operator, cuts confounding paths)
causal = await predictor.predict_causal(
    "prescribe metformin for Patient Tom",
    mode="do",            # interventional, not observational
    llm_reasoning=True,   # invoke LLM for confounder analysis
)
if causal.causal_reasoning:
    print(causal.causal_reasoning.reasoning)
```

### 6. Wire into dreamstate for self-improving predictions

```python
# Predictions are grounded against observed outcomes during dreamstate.
# Confirmed predictions strengthen causal paths (LTP).
# Refuted predictions weaken them (LTD).
# The system gets better at predicting over time.
predictor.register_dreamstate(bridge)
```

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
┌─────────────────────────────────────────────────────┐
│                  Agent / Application                  │
└─────────────────────────┬───────────────────────────┘
                          │
            ┌─────────────┼──────────────┐
            ▼             ▼              ▼
      ┌──────────┐  ┌──────────┐  ┌───────────────────────────────┐
      │   LLM    │  │   nmem   │  │          nmem-sym              │
      │          │  │ (memory) │  │                                │
      │ language │  │          │  │  graph ─── activation          │
      │ proc.    │  │ storage  │◄─┤  extraction  spreading        │
      │          │  │ retrieval│  │                                │
      │          │  │ grounding│──► prediction ── procedures       │
      │          │  │          │  │  causal        composable      │
      │          │  │          │  │  reasoning     skill library   │
      │          │  │          │  │                                │
      │          │  │          │  │  drives ───── dreamstate       │
      │          │  │          │  │  homeostatic   consolidation   │
      │          │  │          │  │  motivation    + exploration   │
      └──────────┘  └──────────┘  └───────────────────────────────┘
       Layer 1       Layer 2              Layer 3
```

nmem-sym enriches nmem search results silently. Agents never interact with it directly — they just get better context when the graph has pre-computed relevant connections. The prediction plugin and procedural memory can also be used directly for deliberative decision-making.

## How it works

1. **Extract**: An LLM reads nmem memory entries and produces `(subject, edge_type, object)` triples with confidence scores and optional causal metadata
2. **Build graph**: Triples become nodes and typed edges in PostgreSQL (with pgvector embeddings)
3. **Cluster**: Near-duplicate nodes are merged (>0.90 similarity) or linked (>0.80)
4. **Activate**: Given a query, find matching nodes via embedding similarity, then traverse edges with threshold-gated spreading activation. Hub nodes require stronger signals to fire (neural gating model)
5. **Predict**: Before taking action, traverse causal edges forward to project outcomes (benefits, risks, cascades). Optionally apply Pearl's do-operator to cut confounding paths, or invoke LLM for deeper causal reasoning
6. **Learn**: Edges strengthen when results are used (LTP), weaken when unused (LTD), and get myelinated when frequently useful. Confirmed predictions strengthen causal paths; refuted ones weaken them
7. **Compile**: Recurring successful activation patterns are compiled into reusable procedures with preconditions, expected outcomes, and composability chains
8. **Dream**: The dreamstate explores under-visited graph regions, detects structural holes, generates hypotheses, grounds past predictions, detects confounders, compiles procedures, identifies coverage gaps, and imagines outcomes of never-taken actions
9. **Drive**: Five homeostatic drives accumulate pressure from events. When pressure exceeds threshold, the system acts autonomously — exploring, consolidating, or verifying based on which need is most urgent
10. **Bridge**: Hypotheses, procedures, schemas, and analogies flow back to nmem as enriched context for agent decisions

## Benchmark results

Tested on the [nmem healthcare benchmark](https://github.com/dayyanj/nmem-bench) (180-day hospital ward simulation, 4 agents, 391 LTM entries):

| Category | Without symbols | With symbols | Delta |
|----------|----------------|--------------|-------|
| Temporal reasoning | 75% | 75% | +0% |
| Cross-agent synthesis | 53-80% | 60-100% | +7% |
| Key win: Friday discharge pattern | 0% | 100% | +100% |

Graph: 408 nodes, 1,131 edges. Activation latency: 1-15ms. See [full benchmark results](docs/benchmark-results.md).

## Privacy & confidentiality (known limitation)

**Do not share sensitive information with an agent built on this stack while it is experimental.**

An agent distils what it learns from conversations into shared long-term memory and its reasoning
graph, and surfaces that back into later turns. This cross-conversation recall is deliberate — it is
what lets an agent stay useful over time — but it is **not yet partitioned by person**. If more than
one human talks to the same agent, content from one person's conversation can surface in another
person's session through general recall (memory search and the ambient context the agent assembles
each turn). The memory stores carry no per-person access boundary today.

Practical guidance while this is experimental:

- Don't tell an agent passwords, API keys, financial or health details, or anything you would not
  want repeated.
- Don't rely on confidentiality between different people who share one agent — treat anything you
  say as potentially visible to any other user of that same agent.
- Running **one agent per person** avoids the cross-person exposure entirely (there is no second
  person to surface content to); this is the same guidance as the multi-agent note above.

This is a known gap. A fix has been designed and reviewed but is not yet implemented; person-scoped
general recall is tracked for a future release.

## Documentation

- [Quickstart](docs/quickstart.md) — step-by-step setup guide
- [Configuration](docs/configuration.md) — all settings and tuning parameters
- [Benchmark Results](docs/benchmark-results.md) — detailed findings with per-question analysis
- [Prediction Plugin](docs/prediction-plugin.md) — causal-forward activation, do-operator, LLM reasoning, dreamstate integration
- [Symbolic Cognition Design](docs/symbolic-cognition.md) — three-layer model, neural gating, diagnostician example
- [Adversarial Critique](docs/symbolic-cognition-critique.md) — 10-point critical analysis of every major claim

## The nmem suite

nmem-sym is one library in a family of composable, framework-agnostic cognitive layers for AI agents. Each is standalone — mix in only the ones you need.

| Repo | Layer | What it does |
|------|-------|--------------|
| [nmem](https://github.com/dayyanj/nmem) | Memory | Hierarchical, self-refining cognitive memory — 6 tiers + a consolidation engine |
| [nmem-sym](https://github.com/dayyanj/nmem-sym) | Reasoning | Symbolic cognition — typed knowledge graph, spreading activation, drives, prediction |
| [nmem-sym-sensor](https://github.com/dayyanj/nmem-sym-sensor) | Perception | Sensory memory — unlabeled visual/audio primitives clustered into grounded concepts |
| [nmem-identity](https://github.com/dayyanj/nmem-identity) | Perception | Self-supervised person identity (voice + face) — learns who it's talking to, no manual tagging |
| [nmem-act](https://github.com/dayyanj/nmem-act) | Action | Typed action/outcome contract + tiered autonomy gate — act to learn, safely |
| [nmem-sandbox](https://github.com/dayyanj/nmem-sandbox) | Action | LLM-agnostic computer-use sandbox — a headless desktop a vision model drives |
| [nmem-exchange](https://github.com/dayyanj/nmem-exchange) | Comms | End-to-end-secured message bus — agents talk without sharing memory |
| [nmem-immune](https://github.com/dayyanj/nmem-immune) | Integrity | Memory immune system — poisoning detection, drift, quarantine |
| [nmem-viz](https://github.com/dayyanj/nmem-viz) | Tooling | Real-time 3D "brain" visualization of any nmem agent |

**Just want to run one?** [**nmem-studio**](https://hub.docker.com/r/dayyanj/nmem-studio) is the pull-and-run appliance — a single Docker image that stands up one fully-configured agent from a web wizard (memory + reasoning, plus optional identity and embodied perception), no config files by hand.

## License

Business Source License. See [LICENSE](LICENSE) for details.
