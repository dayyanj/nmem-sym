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

## Enabling "desire to communicate" in production

The desire-to-communicate pipeline (endogenous surprise → candidate utterance →
recipient-scored → delivered into a live channel) is **entirely flag-gated and off by
default**. Bring it up in dependency order:

| Step | Flag(s) | Notes |
|---|---|---|
| 1 · Generate surprise | `NMEM_SYM_OUTCOME_SURPRISE=1` | Requires the host to call `record_action_outcome` (DJ-AI dual-writes it). Baselines need ≥`OUTCOME_SURPRISE_MIN_SAMPLES` per `(source, action_type)` before anything fires. |
| 2 · Store utterances | `NMEM_SYM_PENDING_UTTERANCES=1` | Wires the `outcome.surprising` consumer. Register a recipient from the host (`recipients.register_recipient`) or seed one via `NMEM_SYM_RECIPIENT_ID` / `_NAME` / `_INTERESTS` / `_INTERRUPT_COST`. |
| 3 · Deliver | host-side (DJ-AI `proactive_comms.enabled: true`) + a live channel | The host calls `dispatch_pending_utterances` on presence; delivery gate is `worth = magnitude·relevance·(1 + BOOST·ctx_sim) − interrupt_cost ≥ PENDING_UTTERANCE_WORTH_THRESHOLD`. |

**Optional refinements** (each additive; off by default, fall back to the base behaviour):

- `NMEM_SYM_PENDING_UTTERANCE_LLM_PHRASING=1` — natural LLM phrasing (falls back to the deterministic template on any failure).
- `NMEM_SYM_PENDING_UTTERANCE_EMBEDDING_RELEVANCE=1` — semantic relevance instead of token overlap. **⚠️ Tuning:** cosine scores an on-topic hit far lower (~0.3–0.6) than token overlap (~1.0), so `magnitude·relevance` drops below `interrupt_cost`; lower `NMEM_SYM_RECIPIENT_INTERRUPT_COST` (~0.2) and/or `NMEM_SYM_PENDING_UTTERANCE_MIN_RELEVANCE` when you enable it, or nothing gets delivered.
- `NMEM_SYM_PENDING_UTTERANCE_CONTEXT_BOOST` — opportune-recall boost for on-topic utterances (default `1.0`; **`0` disables the whole embed + cosine path**, so no embeddings are stored or matched).

**Decay** (`NMEM_SYM_RETENTION_PENDING_UTTERANCE_TTL_DAYS` / `_DELIVERED_TTL_DAYS`) runs automatically as part of the dreamstate retention cycle once `NMEM_SYM_RETENTION_ENABLED` (on by default) and `NMEM_SYM_PENDING_UTTERANCES` are set.

See `docs/design/desire-to-communicate.md` (private) for the narrative design.

## Complete environment variable reference

Derived from `src/nmem_sym/config.py`, which is the **authoritative source** — every flag
there carries an inline comment stating its purpose and default. Precedence: `SymbolGraph()`
constructor kwargs (where applicable) > environment variable > built-in default. Purposes
below are the first sentence of each flag's `config.py` comment; read the source for full
detail. Regenerate this reference after adding flags with
`python scripts/gen_config_reference.py src/nmem_sym/config.py`.

> `NMEM_SYM_VLLM_0` … `NMEM_SYM_VLLM_N` (the round-robin backend pool) and
> `NMEM_SYM_VLLM_MODEL` are covered under **Required settings › LLM backend** above.


### Core & tracing

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_DB_DSN` | `(unset)` | str | Database — must be set by caller or env |
| `NMEM_SYM_VLLM_MODEL` | `""` (empty) | str | — |
| `NMEM_SYM_EMBED_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | str | Embedding |
| `NMEM_SYM_SEED_CANDIDATE_MULT` | `5` | int | find_seed_nodes pulls top_k * SEED_CANDIDATE_MULT nearest neighbours via the ANN index (HNSW), then re-ranks that pool by the groundedness-weighted score. |
| `NMEM_SYM_TRACE_PERSIST` | `1` | bool | Activation trace persistence When enabled, graph.activate() attaches a TraceCollector observer to the spreading-activation run, then writes the full trace (path diversity, dead ends,… |
| `NMEM_SYM_TRACE_SAMPLE_RATE` | `1.0` | float | — |

### Retention / pruning (nightly, see dreamstate.run_retention)

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_RETENTION_ENABLED` | `1` | bool | The generative cycle (hypotheses, causal predictions, analogies, coactivations) grows unbounded without this. |
| `NMEM_SYM_RETENTION_BATCH` | `5000` | int | — |
| `NMEM_SYM_RETENTION_SPECULATIVE_TTL_DAYS` | `21` | int | Hypotheses: keep grounded knowledge long; expire raw speculation and already-superseded/disputed rows sooner. |
| `NMEM_SYM_RETENTION_SUPERSEDED_TTL_DAYS` | `14` | int | — |
| `NMEM_SYM_RETENTION_GROUNDED_TTL_DAYS` | `90` | int | — |
| `NMEM_SYM_RETENTION_PREDICTION_RESOLVED_TTL_DAYS` | `21` | int | Predictions: drop resolved (outcome known) after a TTL, and pending rows whose own deadline (expected_by) has passed unresolved plus a grace period. |
| `NMEM_SYM_RETENTION_PREDICTION_PENDING_GRACE_DAYS` | `7` | int | — |
| `NMEM_SYM_RETENTION_PREDICTION_PENDING_TTL_DAYS` | `30` | int | — |
| `NMEM_SYM_RETENTION_ANALOGY_TTL_DAYS` | `21` | int | Analogies: all sit at 'candidate' until (rarely) confirmed; expire old candidates. |
| `NMEM_SYM_RETENTION_COACT_STALE_DAYS` | `30` | int | Coactivations below the hebbian shortcut threshold that haven't fired recently will never create an edge — safe to drop. |
| `NMEM_SYM_RETENTION_PENDING_UTTERANCE_TTL_DAYS` | `14` | int | Pending utterances (desire-to-communicate): an undelivered candidate past this TTL was never worth saying at the right moment → flipped to 'dropped' (shorter, like the orphan- hypoth… |
| `NMEM_SYM_RETENTION_PENDING_UTTERANCE_DELIVERED_TTL_DAYS` | `30` | int | — |
| `NMEM_SYM_HYPOTHESIS_MIN_HOPS` | `3` | int | Hypothesis generation Hypothesis generator (rewritten in 0.5.1) Raised the hop floor from 2 → 3 because 2 hops mathematically guarantees "A and B share a common neighbour" which is t… |
| `NMEM_SYM_HYPOTHESIS_AUTO_GROUND` | `1` | bool | 0.5.4 — Hypothesis grounding feedback loop. |
| `NMEM_SYM_HYPOTHESIS_POSTERIOR` | `0` | bool | A4 — joint hypothesis posterior. |
| `NMEM_SYM_HYPOTHESIS_POSTERIOR_TEMPERATURE` | `1.0` | float | Softmax temperature for the posterior (>0; higher = flatter distribution). |
| `NMEM_SYM_HYPOTHESIS_GROUNDING_SIMILARITY` | `0.6` | float | Cosine similarity threshold for matching pending hypotheses to LTM entries. |
| `NMEM_SYM_HYPOTHESIS_GROUNDING_MIN_AGE_HOURS` | `24` | int | Minimum age before a hypothesis is considered for auto-grounding. |
| `NMEM_SYM_HYPOTHESIS_GROUNDING_TTL_HOURS` | `168` | int | Maximum age before a hypothesis is considered "stale" for grounding purposes — it still survives until TTL archival at 30 days, but the grounder stops searching for evidence past thi… |
| `NMEM_SYM_HYPOTHESIS_HUB_DEGREE_PERCENTILE` | `99` | int | Hub-degree filter for hypothesis path generation (D2's experiment-node case). |
| `NMEM_SYM_HYPOTHESIS_HUB_MIN_GRAPH_SIZE` | `200` | int | Below this node count the hub filter is skipped — on tiny graphs every node looks like a hub. |
| `NMEM_SYM_HYPOTHESIS_JOURNAL_DUAL_WRITE` | `1` | bool | 0.6.0 — hypothesis architecture. |
| `NMEM_SYM_HYPOTHESIS_ORPHAN_TTL_DAYS` | `3` | int | Days a journal-orphaned hypothesis (journal entry decayed without reaching LTM, evidence_score still zero) survives before being archived. |
| `NMEM_SYM_HYPOTHESIS_EVIDENCE_THRESHOLD` | `3` | int | Closed-loop evidence accumulation thresholds. |
| `NMEM_SYM_HYPOTHESIS_REFUTATION_THRESHOLD` | `3` | int | — |
| `NMEM_SYM_HYPOTHESIS_ABDUCTIVE_ENABLED` | `1` | bool | 0.6.0 Stage C — surprise triggers + abductive shape. |
| `NMEM_SYM_HYPOTHESIS_ABDUCTIVE_MAX_PER_HOUR` | `20` | int | Per-event-source rate limit to prevent a storm of failed predictions from spawning thousands of abductive hypotheses. |
| `NMEM_SYM_HYPOTHESIS_ABDUCTIVE_MAX_HYPOTHESES` | `5` | int | Max candidate causes returned by one abductive pass. |
| `NMEM_SYM_HYPOTHESIS_MECHANISTIC_ENABLED` | `1` | bool | 0.6.0 Stage D — other hypothesis shapes. |
| `NMEM_SYM_HYPOTHESIS_COUNTERFACTUAL_ENABLED` | `0` | bool | — |
| `NMEM_SYM_HYPOTHESIS_EXCEPTION_ENABLED` | `1` | bool | — |
| `NMEM_SYM_HYPOTHESIS_ANALOGICAL_COMPLETION_ENABLED` | `1` | bool | — |
| `NMEM_SYM_HYPOTHESIS_COMPETITION_ENABLED` | `1` | bool | 0.6.0 Stage F — competition / supersession. |
| `NMEM_SYM_HYPOTHESIS_COMPETITION_JACCARD` | `0.7` | float | — |
| `NMEM_SYM_PREDICTION_LLM_REASONING` | `0` | bool | Causal reasoning (LLM-mediated) |
| `NMEM_SYM_PREDICTION_LLM_REASONING_THRESHOLD` | `0.5` | float | — |
| `NMEM_SYM_PREDICTION_LLM_REASONING_TIMEOUT_MS` | `5000` | int | — |
| `NMEM_SYM_PREDICTION_CONFOUNDER_DETECTION` | `1` | bool | — |
| `NMEM_SYM_PREDICTION_GROUNDING_SIMILARITY` | `0.6` | float | Cosine similarity threshold for prediction outcome grounding. |
| `NMEM_SYM_PREDICTION_GROUNDING_LLM` | `0` | bool | LLM-judged grounding. Abstract predicted outcome labels ("Severity 7/10") rarely clear the embedding-similarity gate against concretely-worded memory entries, so pure vector matching… |
| `NMEM_SYM_PREDICTION_GROUNDING_LLM_CANDIDATE_SIMILARITY` | `0.25` | float | — |

### Sensory context injection

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_SENSORY_DB_DSN` | `(unset)` | str | When set, nmem-sym can enrich symbol node activations with sensory descriptions (what a concept looks/sounds like). |
| `NMEM_SYM_SENSORY_CONTEXT` | `0` | bool | Enable sensory context injection during activation. |

### Drive system (intrinsic motivation)

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_DRIVES_ENABLED` | `0` | bool | Replaces scheduled triggers with homeostatic pressure accumulation. |
| `NMEM_SYM_DRIVES_WAKE_MODE` | `timer` | str | Pressure-driven heartbeat — how the driver loop decides WHEN to evaluate. |
| `NMEM_SYM_DRIVES_HONEST_DISCHARGE` | `0` | bool | A1 — honest, outcome-gated discharge. |
| `NMEM_SYM_DRIVES_CREATE_GOALS` | `0` | bool | A5 — revive drives -> goals. |

### A2 — utility-weighted plasticity

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_UTILITY_PLASTICITY` | `0` | bool | When on, achieving a goal reinforces the procedures that achieved it by the ACHIEVED UTILITY (the goal's progress) — not just by prediction-correctness: each such procedure gets a su… |
| `NMEM_SYM_UTILITY_REWARD_ALPHA` | `0.3` | float | EWMA smoothing for the procedure reward signal (0..1; higher = faster tracking). |
| `NMEM_SYM_CONSOLIDATION_ENABLED` | `0` | bool | Episode consolidation (Slice D). |
| `NMEM_SYM_FAILURE_MEMORY` | `0` | bool | Structured failure memory (Slice D+). |
| `NMEM_SYM_COMMUNICATION_DRIVE` | `0` | bool | Communication drive: intrinsic motivation to express grounded concepts Only meaningful when nmem-sym-sensor is connected and has learned sound units. |

### Outcome surprise (endogenous prediction-error on actions)

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_OUTCOME_SURPRISE` | `0` | bool | The "something worth saying" generator (see docs/design/desire-to-communicate.md). |
| `NMEM_SYM_OUTCOME_SURPRISE_ALPHA` | `0.3` | float | EWMA smoothing for the expectation + surprise-magnitude baselines (0..1; higher = faster tracking, shorter memory of "what I expected here"). |
| `NMEM_SYM_OUTCOME_SURPRISE_MIN_SAMPLES` | `3` | int | Minimum prior observations for a (source, action_type) key before it can fire — an expectation formed from <N samples is noise, not a prediction worth being surprised against. |
| `NMEM_SYM_OUTCOME_SURPRISE_FLOOR` | `0.15` | float | Absolute magnitude floor: a gap smaller than this never fires, however collapsed the key's variance (mirrors appraisal.py's 0.15 arousal-deviation floor). |
| `NMEM_SYM_OUTCOME_SURPRISE_Z` | `2.0` | float | Per-key z-threshold: the gap must exceed this many times the key's own running mean surprise magnitude to fire — "surprising FOR THIS drive/action", not a global constant. |

### Pending utterances (the "worth saying" CONSUMER)

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_PENDING_UTTERANCES` | `0` | bool | Stage ② of desire-to-communicate: turn an endogenous `outcome.surprising` event into a stored CANDIDATE UTTERANCE — the thing the system has decided is worth saying, held until the r… |
| `NMEM_SYM_PENDING_UTTERANCE_MIN_RELEVANCE` | `0.0` | float | Minimum relevance for a surprise to be worth storing as an utterance. |
| `NMEM_SYM_PENDING_UTTERANCE_LLM_PHRASING` | `0` | bool | LLM phrasing: when on AND an LLM (backends+model) is available, render_utterance rephrases the candidate utterance naturally via one short vLLM call; any failure / empty backends → t… |
| `NMEM_SYM_PENDING_UTTERANCE_LLM_TIMEOUT_MS` | `4000` | int | — |

### Recipient model ("model of the other" — relevance_to_you)

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_RECIPIENT_ID` | `""` (empty) | str | The pending-utterance consumer scores each surprise's relevance to a RECIPIENT: who they are, what they care about (interests), and the cost of interrupting them. |
| `NMEM_SYM_RECIPIENT_NAME` | `""` (empty) | str | — |
| `NMEM_SYM_RECIPIENT_INTERESTS` | `""` (empty) | list | — |
| `NMEM_SYM_RECIPIENT_INTERRUPT_COST` | `0.5` | float | Cost of interrupting this recipient (0..1) — used by the social-cost "don't cry wolf" gate at delivery time (worth_contacting = magnitude·relevance − interrupt_cost). |
| `NMEM_SYM_PENDING_UTTERANCE_EMBEDDING_RELEVANCE` | `0` | bool | Embedding relevance: when on AND an embedder is injected, recipients.relevance scores semantic cosine similarity between a recipient's interests and the surprise subject, instead of… |

### Utterance dispatch (deliver at the opportune moment — Stages ③+④)

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_PENDING_UTTERANCE_WORTH_THRESHOLD` | `0.0` | float | The host calls dispatch_pending(pool, deliver) — typically when a recipient becomes reachable (e.g. |
| `NMEM_SYM_PENDING_DISPATCH_BATCH` | `20` | int | Max pending utterances considered per dispatch call. |
| `NMEM_SYM_PENDING_UTTERANCE_CONTEXT_BOOST` | `1.0` | float | Opportune-recall context boost: when dispatch is given the live conversation topic (+ an embedder), an on-topic utterance's worth is scaled by (1 + BOOST·ctx_sim), ctx_sim∈[0,1] cosi… |

### Recall drive (amplifies nmem's autonomous retrieve)

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_RECALL_DRIVE` | `0` | bool | When enabled, a 'recall' drive competes in the meta-arbiter; on firing it reaches back into the connected nmem via request_surface() to proactively surface relevant memory/skills. |
| `NMEM_SYM_RECALL_AGENT_ID` | `default` | str | Agent id used for the surface request (nmem retrieval is per-agent; the symbolic substrate is agent-agnostic, so a single configured id is used). |

### Per-problem pressure ("Concerns", 0.8.0)

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_CONCERNS_ENABLED` | `0` | bool | Decompose global drive pressure into object-bound concerns so a specific festering problem can dominate and get a *targeted* action, while diffuse background pressure still behaves a… |
| `NMEM_SYM_CONCERN_FLOOR` | `0.05` | float | Concerns below this pressure are evicted (the problem stopped mattering). |
| `NMEM_SYM_CONCERN_MAX_PER_DRIVE` | `50` | int | Max concerns retained per drive; lowest-pressure evicted on overflow. |
| `NMEM_SYM_CONCERN_DECAY` | `0.003` | float | Per-second decay applied to every concern each tick. |
| `NMEM_SYM_CURIOSITY_CONCERNS` | `0` | bool | Mirror nmem's pending curiosity signals into concerns (Phase 2). |
| `NMEM_SYM_CURIOSITY_MIN_COMPOSITE` | `0.5` | float | Only signals at/above this composite_score are mirrored (skip trivia). |
| `NMEM_SYM_CURIOSITY_SCALE` | `1.0` | float | Multiplier from a signal's composite_score (0-1) to concern pressure. |
| `NMEM_SYM_CURIOSITY_SYNC_INTERVAL` | `30.0` | float | Minimum seconds between curiosity→concern syncs (the sync polls nmem's DB). |
| `NMEM_SYM_CURIOSITY_SYNC_LIMIT` | `20` | int | Max pending signals pulled per sync. |
| `NMEM_SYM_CONCERN_PERSISTENCE` | `0` | bool | Persist native concerns to symbol_concerns so a festering problem survives a restart (rumination). |
| `NMEM_SYM_CONCERN_PERSIST_INTERVAL` | `60.0` | float | Minimum seconds between debounced concern flushes (concerns mutate every tick, so per-mutation writes would be far too chatty). |
| `NMEM_SYM_CONCERN_NEGLECT_MIN_REINFORCED` | `8` | int | Per-concern neglect (self-model #4): a concern reinforced this many times but never acted on, older than this many seconds, is flagged neglected and boosted so it can eventually win… |
| `NMEM_SYM_CONCERN_NEGLECT_MIN_AGE_S` | `300.0` | float | — |
| `NMEM_SYM_CONCERN_NEGLECT_BOOST` | `0.2` | float | — |

### Extrinsic motivation: Obligations (0.9.0)

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_OBLIGATIONS_ENABLED` | `0` | bool | The first EXTRINSIC driver: commitments to external requestors, with deadline-driven pressure that competes with the intrinsic drives via a meta-arbiter. |
| `NMEM_SYM_EXTRINSIC_WEIGHT` | `1.0` | float | Meta-arbiter weight for obligation pressure vs intrinsic drive pressure. |
| `NMEM_SYM_OBLIGATION_BASE_PRESSURE` | `1.0` | float | Base obligation pressure (scaled by authority × urgency × reliability). |
| `NMEM_SYM_OBLIGATION_MAX_PRESSURE` | `3.0` | float | — |
| `NMEM_SYM_OBLIGATION_TAU_HOURS` | `48.0` | float | Pressure-curve time constant (hours): urgency = exp(-remaining/τ). |
| `NMEM_SYM_OBLIGATION_CRITICAL` | `0.9` | float | An obligation at/above this pressure preempts intrinsic drives entirely. |
| `NMEM_SYM_OBLIGATION_GRACE_HOURS` | `24.0` | float | Grace window (hours) after a missed deadline before it breaches. |
| `NMEM_SYM_OBLIGATION_ACTION_COOLDOWN_S` | `60.0` | float | Minimum seconds between actions on the *same* obligation (so a winning obligation doesn't re-fire every tick while its goal is still in progress). |
| `NMEM_SYM_OBLIGATION_PERSISTENCE` | `0` | bool | Persist requestors + obligations so commitments survive a restart. |
| `NMEM_SYM_OBLIGATION_PERSIST_INTERVAL` | `60.0` | float | Minimum seconds between debounced obligation flushes. |
| `NMEM_SYM_OBLIGATION_IMPASSE_BOOST` | `0.3` | float | Extra pressure multiplier when an obligation's goal is stuck in impasse ("I can't make progress on something I owe" → stress). |
| `NMEM_SYM_RELIABILITY_CONCERN_THRESHOLD` | `0.6` | float | Self-model reliability dimension (0.9.0): below this aggregate fulfil-rate, and with at least this many resolved obligations, the system observes itself as becoming unreliable. |
| `NMEM_SYM_RELIABILITY_MIN_OBSERVATIONS` | `3` | int | — |

### Temperament (personality axes)

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_TEMPERAMENT` | `conscientious` | str | — |
| `NMEM_SYM_CONSCIENTIOUSNESS` | `~0.5 (temperament base)` | float | 0..1: how strongly reliability history modulates obligation pressure at all. |
| `NMEM_SYM_FAILURE_VALENCE_COST` | `~0.5 (temperament base)` | float | 0..1: how much a missed obligation hurts (negative valence / shame). |
| `NMEM_SYM_FAILURE_DRIVE` | `~0.5 (temperament base)` | float | -1..+1: response to accumulated failure — overcompensate(+) vs withdraw(-). |
| `NMEM_SYM_SELF_CARE_FLOOR` | `~0.5 (temperament base)` | float | 0..1: share of attention the meta-arbiter must reserve for intrinsic drives. |

### Hypothesis surfacing (search augmentation C1)

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_HYPOTHESES_ENABLED` | `1` | bool | Appends speculative/grounded graph hypotheses whose path_nodes overlap the activated subgraph. |

### Schema induction

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_SCHEMAS_ENABLED` | `0` | bool | Discovers recurring edge patterns and promotes them to abstract templates. |
| `NMEM_SYM_SCHEMA_MIN_INSTANCES` | `5` | int | — |
| `NMEM_SYM_SCHEMA_MIN_CONFIDENCE` | `0.3` | float | — |
| `NMEM_SYM_SCHEMA_MAX_PATTERN_LENGTH` | `5` | int | — |
| `NMEM_SYM_SCHEMA_MAX_PATTERNS_PER_CYCLE` | `20` | int | — |

### Analogy engine

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_ANALOGY_ENABLED` | `0` | bool | Finds structurally similar subgraphs across disjoint graph regions. |
| `NMEM_SYM_ANALOGY_MIN_SCORE` | `0.6` | float | — |
| `NMEM_SYM_ANALOGY_MAX_PER_CYCLE` | `10` | int | — |

### Self-model (cognitive self-observation)

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_SELF_MODEL_ENABLED` | `0` | bool | The system observes its own behavior and builds a persistent capability model. |
| `NMEM_SYM_SELF_MODEL_MIN_EVIDENCE` | `5` | int | — |
| `NMEM_SYM_SELF_MODEL_PROMOTE_COUNT` | `3` | int | — |
| `NMEM_SYM_SELF_MODEL_CAPABILITY_THRESHOLD` | `0.7` | float | — |
| `NMEM_SYM_SELF_MODEL_LIMITATION_THRESHOLD` | `0.3` | float | — |
| `NMEM_SYM_SELF_MODEL_TREND_WINDOW` | `5` | int | — |
| `NMEM_SYM_SELF_MODEL_CONCEPT_CLUSTERS` | `1` | bool | 0.5.2 — Concept-cluster aggregation path in derive_assessments. |
| `NMEM_SYM_SELF_MODEL_CLUSTER_CUTOFF` | `0.3` | float | Cosine-distance cutoff for scipy hierarchical agglomerative clustering. |
| `NMEM_SYM_SELF_MODEL_CLUSTER_MIN_SIZE` | `3` | int | Minimum nodes per cluster — singleton or near-singleton clusters defeat the point (you get per-node assessments which is what the node-type path already produced). |
| `NMEM_SYM_SELF_MODEL_CLUSTER_MIN_OUTCOME_NODES` | `20` | int | 0.5.5: concept-cluster aggregation needs an input set to cluster. |
| `NMEM_SYM_SELF_MODEL_CLUSTER_FALLBACK_TOP_N` | `200` | int | Fallback corpus size — top N most-grounded nodes used when the primary source is too sparse. |
| `NMEM_SYM_SELF_MODEL_PATH_OBSERVATION` | `0` | bool | Deep metacognitive capabilities (each independently opt-in): |
| `NMEM_SYM_SELF_MODEL_SOMATIC_MARKERS` | `0` | bool | — |
| `NMEM_SYM_SELF_MODEL_GAP_AWARENESS` | `0` | bool | — |
| `NMEM_SYM_SELF_MODEL_ATTENTION_PATTERNS` | `0` | bool | — |
| `NMEM_SYM_SELF_MODEL_AGENT_PERCEPTION` | `0` | bool | — |
| `NMEM_SYM_SELF_MODEL_COUNTERFACTUAL` | `0` | bool | — |
| `NMEM_SYM_SELF_MODEL_CAUSAL_SELF` | `0` | bool | — |

### Procedural memory

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_PROCEDURES_ENABLED` | `0` | bool | Observes successful multi-step reasoning patterns and compiles them into reusable procedures (like SOAR's chunking). |
| `NMEM_SYM_PROCEDURE_MIN_INSTANCES` | `3` | int | — |
| `NMEM_SYM_PROCEDURE_MIN_CONFIDENCE` | `0.3` | float | — |
| `NMEM_SYM_PROCEDURE_MAX_PER_CYCLE` | `10` | int | — |
| `NMEM_SYM_PROCEDURE_TRACE_LOOKBACK_HOURS` | `48` | int | — |
| `NMEM_SYM_PROCEDURE_SIMILARITY_THRESHOLD` | `0.5` | float | — |
| `NMEM_SYM_PROCEDURE_LLM_ENRICHMENT` | `0` | bool | — |
| `NMEM_SYM_PROCEDURE_LLM_TIMEOUT_MS` | `5000` | int | — |
| `NMEM_SYM_PROCEDURE_MAX_DEPTH` | `3` | int | — |
| `NMEM_SYM_PROCEDURE_COVERAGE_GAP_MIN_EDGES` | `5` | int | — |

### Temporal awareness

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_TEMPORAL_AWARENESS_ENABLED` | `0` | bool | Makes time a first-class pressure source. |
| `NMEM_SYM_TEMPORAL_CHECK_INTERVAL_S` | `30` | float | — |
| `NMEM_SYM_TEMPORAL_SILENCE_WINDOW_S` | `300` | float | — |
| `NMEM_SYM_TEMPORAL_SILENCE_THRESHOLD` | `0.5` | float | — |
| `NMEM_SYM_TEMPORAL_STALENESS_HOURS` | `48` | int | — |
| `NMEM_SYM_TEMPORAL_STALENESS_MIN_GROUNDEDNESS` | `3` | int | — |
| `NMEM_SYM_TEMPORAL_BACKLOG_PRESSURE` | `0.01` | float | — |
| `NMEM_SYM_PREDICTION_DEADLINE_FACTOR` | `2.0` | float | Prediction expected_by deadline factor. |

### Goal-directed reasoning

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_GOALS_ENABLED` | `0` | bool | Decomposes objectives into sub-goals using the graph, tracks progress, detects impasses (like SOAR), and resolves them. |
| `NMEM_SYM_GOAL_MAX_DEPTH` | `4` | int | — |
| `NMEM_SYM_GOAL_IMPASSE_THRESHOLD` | `3` | int | — |
| `NMEM_SYM_GOAL_PRIORITY_ABANDON_THRESHOLD` | `0.2` | float | — |
| `NMEM_SYM_GOAL_MAX_SUB_GOALS` | `6` | int | — |
| `NMEM_SYM_GOAL_DECOMP_MIN_SIMILARITY` | `0.4` | float | — |

### Emotional architecture

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_EMOTION_ENABLED` | `0` | bool | Synthesizes internal signals (drives, self-model, somatic markers) into continuous affective state, constructs emotional categories, and modulates processing parameters. |
| `NMEM_SYM_EMOTION_AROUSAL_WEIGHT_DRIVES` | `0.3` | float | — |
| `NMEM_SYM_EMOTION_AROUSAL_WEIGHT_ERRORS` | `0.2` | float | — |
| `NMEM_SYM_EMOTION_AROUSAL_WEIGHT_DEAD_ENDS` | `0.15` | float | — |
| `NMEM_SYM_EMOTION_AROUSAL_WEIGHT_INSTABILITY` | `0.35` | float | — |
| `NMEM_SYM_EMOTION_AROUSAL_WEIGHT_OBLIGATION` | `0.2` | float | 0.9.0: obligation load raises arousal; the reliability deficit feeds valence as guilt (further scaled by temperament conscientiousness × failure_valence_cost). |
| `NMEM_SYM_EMOTION_VALENCE_WEIGHT_GUILT` | `0.5` | float | — |
| `NMEM_SYM_EMOTION_INERTIA` | `0.8` | float | — |
| `NMEM_SYM_EMOTION_REGULATION_LEARNING` | `1` | bool | — |
| `NMEM_SYM_EMOTION_STATE_HISTORY` | `1000` | int | — |

### Edge types

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_EXTRACTION_BIAS_CAUSAL` | `1` | bool | Extraction-time prompt biasing (0.5.0) When EXTRACTION_BIAS_CAUSAL is true, the LLM is given a preference order putting causal/mechanism types ahead of associative ones, and `related… |
| `NMEM_SYM_EXTRACTION_REQUIRE_MECHANISM` | `1` | bool | When true, a triple proposing a causal edge type without a non-empty `mechanism` field is downgraded to `correlates_with` at parse time. |
| `NMEM_SYM_EXTRACTION_PASS2_ENRICH` | `0` | bool | Optional pass-2 enrichment that revisits `related_to` triples and tries to upgrade them to causal/mechanism types via a focused LLM call. |
| `NMEM_SYM_EXTRACT_MAX_PARALLEL` | `8` | int | Cap on concurrent LLM calls inside extract_triples_llm. |
| `NMEM_SYM_EXTRACT_MAX_TOKENS` | `2048` | int | LLM max_tokens budgets. Previously hard-coded — large source content (long-form articles, multi-paragraph LTM entries) overflowed the 2048 ceiling, truncating the JSON response mid-t… |
| `NMEM_SYM_EXTRACT_ENRICH_MAX_TOKENS` | `256` | int | Pass-2 enrichment (single-edge upgrade query) — intentionally small. |
| `NMEM_SYM_PREDICTION_MAX_TOKENS` | `2048` | int | — |
| `NMEM_SYM_HYPOTHESIS_PLAUSIBILITY_MAX_TOKENS` | `512` | int | Hypothesis-shape LLM budgets. |
| `NMEM_SYM_HYPOTHESIS_ABDUCTIVE_MAX_TOKENS` | `1024` | int | — |
| `NMEM_SYM_HYPOTHESIS_SHAPE_MAX_TOKENS` | `512` | int | — |
| `NMEM_SYM_PROCEDURAL_ENRICH_MAX_TOKENS` | `512` | int | — |
| `NMEM_SYM_EXTRACT_MULTI_TURN_ENABLED` | `0` | bool | 0.7.0 Stage B — multi-turn extraction. |
| `NMEM_SYM_EXTRACT_CHUNK_THRESHOLD_CHARS` | `6000` | int | Content shorter than this stays single-shot even when multi-turn is enabled. |
| `NMEM_SYM_EXTRACT_CHUNK_MAX_CHARS` | `3000` | int | Target chars per chunk. Paragraphs are grouped greedily until the next paragraph would exceed this. |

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
