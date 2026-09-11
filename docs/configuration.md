# Configuration

nmem-sym is the symbolic cognition substrate. It has a large surface — 209 env-tunable flags
across drives, hypotheses, predictions, obligations, self-model, and more — but **every flag
is optional and off/inert by default** unless noted. This document is the complete reference
plus recipes for common setups.

## How configuration works

All env-tunable settings live on one `pydantic-settings` model, `SymSettings`, in
[src/nmem_sym/config.py](../src/nmem_sym/config.py), exposed as a singleton:

```python
from nmem_sym import config
if config.settings.drives_enabled:
    ...
```

- **One canonical name per flag.** The env var is always `NMEM_SYM_` + the field name
  upper-cased — e.g. `hypothesis_min_hops` ⇄ `NMEM_SYM_HYPOTHESIS_MIN_HOPS`. There are **no
  aliases**; rename the field and the env var moves with it.
- **Precedence:** process environment variables override the built-in defaults; unknown
  `NMEM_SYM_*` vars are ignored (`extra="ignore"`). There is no config file.
- **Booleans** accept `1/0`, `true/false`, `yes/no`, `on/off` (case-insensitive); an invalid
  value raises at startup, so prefer `1`/`0`.
- **Two list flags** are comma-separated: `NMEM_SYM_RECIPIENT_INTERESTS="ai,bugs,code"`.
- **The vLLM backend pool is discovered from indexed vars** `NMEM_SYM_VLLM_0`,
  `NMEM_SYM_VLLM_1`, … (not a single JSON list) — see **Required settings › LLM backend**.
- **Temperament axes seed from a preset.** `NMEM_SYM_TEMPERAMENT` (default `conscientious`)
  seeds `conscientiousness`, `failure_valence_cost`, `failure_drive`, `self_care_floor`; set
  any of those four env vars to override that axis individually.
- **Not env-configurable:** engine constants (activation/plasticity/exploration defaults) and
  the edge-type sets are module-level constants in `config.py` — edit the code to change them.
- **`SymbolGraph()` / `BridgeConfig` still override** the corresponding flags at construction
  time for the wired subsystems (a non-`None` `BridgeConfig` value writes through to
  `config.settings` at bridge init), so kwargs win over env where they apply.

Dump every resolved value:

```bash
python -c "from nmem_sym import config; import json; print(json.dumps(config.settings.model_dump(), indent=2))"
```

## Configuration sources

Priority (highest wins):

1. **`SymbolGraph()` / `BridgeConfig` constructor** (for the subsystems that accept it)
2. **Environment variables**: `NMEM_SYM_DB_DSN=...` → `config.settings.db_dsn`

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

## Recipes

Task-oriented setups. All feature flags are off by default; enable in dependency order.

### Minimal production bring-up (extraction only)

The smallest useful config — connect the DB + one LLM backend and nmem-sym extracts triples
and answers queries, with the generative/drive machinery left off:

```bash
export NMEM_SYM_DB_DSN="postgresql://user:pass@host:5432/nmem"
export NMEM_SYM_VLLM_0="http://gpu:8000/v1"
export NMEM_SYM_VLLM_MODEL="Qwen/Qwen3-14B-AWQ"
# hypotheses surfacing + retention are on by default; nothing else needed.
```

### Turn on the drive system (intrinsic motivation)

Drives gate dreamstate/exploration/consolidation on homeostatic pressure. Goals and emotion
build on drives:

```bash
export NMEM_SYM_DRIVES_ENABLED=1
export NMEM_SYM_GOALS_ENABLED=1        # decompose objectives; needed for A5/A2 goal rewards
export NMEM_SYM_EMOTION_ENABLED=1      # affective state (requires drives)
# optional honest discharge + goal creation from drive intents:
export NMEM_SYM_DRIVES_HONEST_DISCHARGE=1
export NMEM_SYM_DRIVES_CREATE_GOALS=1  # requires goals_enabled
```

### Enable LLM-mediated causal prediction

The prediction plugin is graph-only by default; add LLM reasoning + grounding for abstract
outcomes:

```bash
export NMEM_SYM_PREDICTION_ENABLED=1                 # host gate to instantiate the plugin
export NMEM_SYM_PREDICTION_LLM_REASONING_ENABLED=1
export NMEM_SYM_PREDICTION_GROUNDING_LLM_ENABLED=1   # LLM-judged outcome grounding
```

### Enable extrinsic motivation (obligations)

Deadline-driven commitments that compete with intrinsic drives (requires drives):

```bash
export NMEM_SYM_DRIVES_ENABLED=1
export NMEM_SYM_OBLIGATIONS_ENABLED=1
export NMEM_SYM_OBLIGATION_PERSISTENCE_ENABLED=1   # survive restart
export NMEM_SYM_TEMPERAMENT=conscientious           # seeds how reliability feeds back
```

### Enable the self-model + procedural memory (metacognition)

```bash
export NMEM_SYM_SELF_MODEL_ENABLED=1
export NMEM_SYM_PROCEDURES_ENABLED=1
export NMEM_SYM_SCHEMAS_ENABLED=1     # promote recurring edge patterns to templates
export NMEM_SYM_ANALOGY_ENABLED=1     # cross-domain structural analogies
```

### Enable normalize_label v2 dedup (⚠ needs a backfill)

```bash
export NMEM_SYM_NORMALIZE_V2=1
```

> ⚠ Enabling this changes the dedup key. It **must** be turned on atomically with the
> backfill that recomputes `normalized_label` for existing rows, or a re-mention of an
> existing node inserts a duplicate. See `docs/investigation-dedup-analogy-waste.md`.

### Desire to communicate in production

The desire-to-communicate pipeline (endogenous surprise → candidate utterance →
recipient-scored → delivered into a live channel) is **entirely flag-gated and off by
default**. Bring it up in dependency order:

| Step | Flag(s) | Notes |
|---|---|---|
| 1 · Generate surprise | `NMEM_SYM_OUTCOME_SURPRISE=1` | Requires the host to call `record_action_outcome` (the host dual-writes it). Baselines need ≥`OUTCOME_SURPRISE_MIN_SAMPLES` per `(source, action_type)` before anything fires. |
| 2 · Store utterances | `NMEM_SYM_PENDING_UTTERANCES=1` | Wires the `outcome.surprising` consumer. Register a recipient from the host (`recipients.register_recipient`) or seed one via `NMEM_SYM_RECIPIENT_ID` / `_NAME` / `_INTERESTS` / `_INTERRUPT_COST`. |
| 3 · Deliver | host-side (the host's `proactive_comms.enabled: true`) + a live channel | The host calls `dispatch_pending_utterances` on presence; delivery gate is `worth = magnitude·relevance·(1 + BOOST·ctx_sim) − interrupt_cost ≥ PENDING_UTTERANCE_WORTH_THRESHOLD`. |

**Optional refinements** (each additive; off by default, fall back to the base behaviour):

- `NMEM_SYM_PENDING_UTTERANCE_LLM_PHRASING=1` — natural LLM phrasing (falls back to the deterministic template on any failure).
- `NMEM_SYM_PENDING_UTTERANCE_EMBEDDING_RELEVANCE=1` — semantic relevance instead of token overlap. **⚠️ Tuning:** cosine scores an on-topic hit far lower (~0.3–0.6) than token overlap (~1.0), so `magnitude·relevance` drops below `interrupt_cost`; lower `NMEM_SYM_RECIPIENT_INTERRUPT_COST` (~0.2) and/or `NMEM_SYM_PENDING_UTTERANCE_MIN_RELEVANCE` when you enable it, or nothing gets delivered.
- `NMEM_SYM_PENDING_UTTERANCE_CONTEXT_BOOST` — opportune-recall boost for on-topic utterances (default `1.0`; **`0` disables the whole embed + cosine path**, so no embeddings are stored or matched).

**Decay** (`NMEM_SYM_RETENTION_PENDING_UTTERANCE_TTL_DAYS` / `_DELIVERED_TTL_DAYS`) runs automatically as part of the dreamstate retention cycle once `NMEM_SYM_RETENTION_ENABLED` (on by default) and `NMEM_SYM_PENDING_UTTERANCES` are set.

See `docs/design/desire-to-communicate.md` (private) for the narrative design.

## Complete environment variable reference

Introspected from the `SymSettings` model in `src/nmem_sym/config.py`, the **authoritative
source** — each row is a field's canonical env var, default, type, and `description`.
Regenerate after adding or renaming flags with `python scripts/gen_config_reference.py
--write` (it re-splices the block below in place; the reference can't drift from the model).

> `NMEM_SYM_VLLM_0` … `NMEM_SYM_VLLM_N` (the round-robin backend pool) and
> `NMEM_SYM_VLLM_MODEL` are covered under **Required settings › LLM backend** above.

<!-- 209 env fields — generated by scripts/gen_config_reference.py -->

### Database

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_DB_DSN` | `(unset)` | str | Postgres DSN for the symbol graph; must be set by caller or env. |

### vLLM triple extraction

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_VLLM_BACKENDS` | (dynamic) | list | Round-robin vLLM backend URLs, discovered from indexed NMEM_SYM_VLLM_0/1/... env vars. |
| `NMEM_SYM_VLLM_MODEL` | `""` (empty) | str | vLLM model name used for triple extraction. |

### Embedding

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_EMBED_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | str | Sentence-transformer model used for node embeddings (384-d). |

### Activation / seed lookup

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_SEED_CANDIDATE_MULT` | `5` | int | find_seed_nodes pulls top_k * this many ANN candidates before re-ranking. |

### Activation trace persistence

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_TRACE_PERSIST_ENABLED` | `True` | bool | Persist full spreading-activation traces to activation_traces (procedural/interoception/self-model read this). |
| `NMEM_SYM_TRACE_SAMPLE_RATE` | `1.0` | float | Fraction of activate() runs whose trace is persisted. |

### Entity resolution

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_NORMALIZE_V2` | `False` | bool | Enable normalize_label v2 dedup key. MUST be enabled atomically with the backfill — see docs/investigation-dedup-analogy-waste.md. |
| `NMEM_SYM_CLUSTER_FULL_RESCAN_EVERY` | `0` | int | Every Nth full cycle, re-seed ALL nodes for clustering; 0 disables the periodic full rescan. |
| `NMEM_SYM_CLUSTER_KNN_K` | `20` | int | KNN neighbours examined per seed node in find_similar_pairs. |

### Retention / pruning (nightly)

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_RETENTION_ENABLED` | `True` | bool | Run nightly status/deadline-aware retention pruning of generative output. |
| `NMEM_SYM_RETENTION_BATCH` | `5000` | int | Batch size for retention deletes (bounds lock time / WAL). |
| `NMEM_SYM_RETENTION_SPECULATIVE_TTL_DAYS` | `21` | int | TTL for raw speculative hypotheses. |
| `NMEM_SYM_RETENTION_SUPERSEDED_TTL_DAYS` | `14` | int | TTL for superseded/disputed hypotheses. |
| `NMEM_SYM_RETENTION_GROUNDED_TTL_DAYS` | `90` | int | TTL for grounded hypotheses (kept long). |
| `NMEM_SYM_RETENTION_PREDICTION_RESOLVED_TTL_DAYS` | `21` | int | TTL for resolved predictions. |
| `NMEM_SYM_RETENTION_PREDICTION_PENDING_GRACE_DAYS` | `7` | int | Grace after a pending prediction's deadline before pruning. |
| `NMEM_SYM_RETENTION_PREDICTION_PENDING_TTL_DAYS` | `30` | int | Fallback created_at TTL for deadline-less pending predictions. |
| `NMEM_SYM_RETENTION_ANALOGY_TTL_DAYS` | `21` | int | TTL for candidate analogies (confirmed kept). |
| `NMEM_SYM_RETENTION_COACT_STALE_DAYS` | `30` | int | TTL for stale sub-threshold coactivations. |
| `NMEM_SYM_RETENTION_PENDING_UTTERANCE_TTL_DAYS` | `14` | int | TTL before an undelivered candidate utterance is dropped. |
| `NMEM_SYM_RETENTION_PENDING_UTTERANCE_DELIVERED_TTL_DAYS` | `30` | int | Hard-prune TTL for delivered/dropped utterance history. |

### Hypothesis generation

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_HYPOTHESIS_MIN_HOPS` | `3` | int | Minimum path length consulted by hypothesis.find_novel_paths. |
| `NMEM_SYM_HYPOTHESIS_AUTO_GROUND` | `True` | bool | Scan pending hypotheses each dreamstate cycle and auto-transition to grounded on LTM evidence. |
| `NMEM_SYM_HYPOTHESIS_POSTERIOR_ENABLED` | `False` | bool | A4: re-normalise a competing hypothesis set's posterior on evidence change. |
| `NMEM_SYM_HYPOTHESIS_POSTERIOR_TEMPERATURE` | `1.0` | float | Softmax temperature for the hypothesis posterior (>0; higher = flatter). |
| `NMEM_SYM_HYPOTHESIS_GROUNDING_SIMILARITY` | `0.6` | float | Cosine threshold matching pending hypotheses to LTM entries. |
| `NMEM_SYM_HYPOTHESIS_GROUNDING_MIN_AGE_HOURS` | `24` | int | Minimum age before a hypothesis is considered for auto-grounding. |
| `NMEM_SYM_HYPOTHESIS_GROUNDING_TTL_HOURS` | `168` | int | Age past which the grounder stops searching for evidence. |
| `NMEM_SYM_HYPOTHESIS_HUB_DEGREE_PERCENTILE` | `99` | int | Nodes above this degree percentile are excluded as path intermediates; 100 disables. |
| `NMEM_SYM_HYPOTHESIS_HUB_MIN_GRAPH_SIZE` | `200` | int | Below this node count the hub filter is skipped. |
| `NMEM_SYM_HYPOTHESIS_JOURNAL_DUAL_WRITE` | `True` | bool | Every stored hypothesis also writes an nmem journal entry. |
| `NMEM_SYM_HYPOTHESIS_ORPHAN_TTL_DAYS` | `3` | int | Days a journal-orphaned hypothesis survives before archival. |
| `NMEM_SYM_HYPOTHESIS_EVIDENCE_THRESHOLD` | `3` | int | Supporting observations before a hypothesis transitions to grounded. |
| `NMEM_SYM_HYPOTHESIS_REFUTATION_THRESHOLD` | `3` | int | Refuting observations before a hypothesis transitions to disputed. |
| `NMEM_SYM_HYPOTHESIS_ABDUCTIVE_ENABLED` | `True` | bool | Surprise events trigger an abductive generator proposing candidate causes. |
| `NMEM_SYM_HYPOTHESIS_ABDUCTIVE_MAX_PER_HOUR` | `20` | int | Per-(surprise_source.kind) hourly cap on abductive hypotheses. |
| `NMEM_SYM_HYPOTHESIS_ABDUCTIVE_MAX_HYPOTHESES` | `5` | int | Max candidate causes returned by one abductive pass. |
| `NMEM_SYM_HYPOTHESIS_MECHANISTIC_ENABLED` | `True` | bool | Enable the mechanistic hypothesis shape (dreamstate). |
| `NMEM_SYM_HYPOTHESIS_COUNTERFACTUAL_ENABLED` | `False` | bool | Enable the counterfactual hypothesis shape (corpus-bound, opt-in). |
| `NMEM_SYM_HYPOTHESIS_EXCEPTION_ENABLED` | `True` | bool | Enable the exception hypothesis shape (event-driven). |
| `NMEM_SYM_HYPOTHESIS_ANALOGICAL_COMPLETION_ENABLED` | `True` | bool | Enable the analogical-completion hypothesis shape (event-driven). |
| `NMEM_SYM_HYPOTHESIS_COMPETITION_ENABLED` | `True` | bool | New hypotheses check same-type rows for path-node overlap; grounded ones supersede competitors. |
| `NMEM_SYM_HYPOTHESIS_COMPETITION_JACCARD` | `0.7` | float | Path-node Jaccard threshold for hypothesis competition. |

### Prediction plugin

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_PREDICTION_MIN_CONFIDENCE_TO_STORE` | `0.3` | float | Minimum confidence for a prediction to be stored. |
| `NMEM_SYM_PREDICTION_NOVELTY_GATE_ENABLED` | `True` | bool | Skip re-generating a prediction whose action already has an OPEN pending prediction. |
| `NMEM_SYM_PREDICTION_DREAMSTATE_ENABLED` | `True` | bool | Run prediction generation during dreamstate. |
| `NMEM_SYM_PREDICTION_ADAPTIVE_DEPTH` | `True` | bool | Coarse-to-detailed adaptive planning depth. |
| `NMEM_SYM_PREDICTION_LLM_REASONING_ENABLED` | `False` | bool | LLM-mediated causal reasoning for predictions. |
| `NMEM_SYM_PREDICTION_LLM_REASONING_THRESHOLD` | `0.5` | float | Ambiguity threshold above which LLM reasoning is invoked. |
| `NMEM_SYM_PREDICTION_LLM_REASONING_TIMEOUT_MS` | `5000` | int | Timeout for the LLM causal-reasoning call. |
| `NMEM_SYM_PREDICTION_CONFOUNDER_DETECTION` | `True` | bool | Detect confounders during causal prediction. |
| `NMEM_SYM_PREDICTION_GROUNDING_SIMILARITY` | `0.6` | float | Cosine threshold for prediction outcome grounding against LTM. |
| `NMEM_SYM_PREDICTION_GROUNDING_LLM_ENABLED` | `False` | bool | Use an LLM to judge whether a predicted outcome occurred (broadens candidates). |
| `NMEM_SYM_PREDICTION_GROUNDING_LLM_CANDIDATE_SIMILARITY` | `0.25` | float | Lower candidate-similarity floor when LLM-judged grounding is on. |

### Sensory context injection

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_SENSORY_DB_DSN` | `(unset)` | str | DSN of the nmem-sym-sensor database for sensory context. |
| `NMEM_SYM_SENSORY_CONTEXT_ENABLED` | `False` | bool | Enrich activations with sensory descriptions (needs sensory_db_dsn). |

### Drive system (intrinsic motivation)

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_DRIVES_ENABLED` | `False` | bool | Homeostatic pressure-driven scheduling of dreamstate/exploration/consolidation. |
| `NMEM_SYM_DRIVES_WAKE_MODE` | `timer` | str | Driver heartbeat: 'timer' (fixed poll) or 'event' (wake on projected pressure). |
| `NMEM_SYM_DRIVES_HONEST_DISCHARGE` | `False` | bool | A1: scale pressure relief by each handler's reported outcome_strength. |
| `NMEM_SYM_DRIVES_CREATE_GOALS` | `False` | bool | A5: a targeted drive intent becomes a durable decomposable goal (needs goals_enabled). |

### A2 — utility-weighted plasticity

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_UTILITY_PLASTICITY_ENABLED` | `False` | bool | Reinforce procedures by achieved goal utility; blend a reward EWMA into ranking. |
| `NMEM_SYM_UTILITY_REWARD_ALPHA` | `0.3` | float | EWMA smoothing for the procedure reward signal. |

### Experiential loop (Slice D+)

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_CONSOLIDATION_ENABLED` | `False` | bool | Sweep episodes into a per-situation consolidated-pattern ledger. |
| `NMEM_SYM_FAILURE_MEMORY_ENABLED` | `False` | bool | Distil failing outcomes into symbol_failures and surface analogous prior failures. |
| `NMEM_SYM_SELF_CAPABILITY_ENABLED` | `False` | bool | Accrue per-capability success stats with a metacognitive stance. |
| `NMEM_SYM_STRATEGY_MEMORY_ENABLED` | `False` | bool | Promote recurring procedure edge-type shapes into portable strategies. |
| `NMEM_SYM_WORLD_MODEL_ENABLED` | `False` | bool | Accumulate (state,action,next_state) transitions and read back P(S'\|S,A). |
| `NMEM_SYM_DREAMSTATE_GAIN_BUDGET_ENABLED` | `False` | bool | Track each offline op's rolling yield and skip low-return ops. |

### Communication drive

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_COMMUNICATION_DRIVE_ENABLED` | `False` | bool | Intrinsic motivation to express grounded concepts (needs sensory vocabulary). |

### Outcome surprise (endogenous prediction-error)

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_OUTCOME_SURPRISE_ENABLED` | `False` | bool | Appraise each action outcome against a per-key EWMA and emit outcome.surprising events. |
| `NMEM_SYM_OUTCOME_SURPRISE_ALPHA` | `0.3` | float | EWMA smoothing for expectation + surprise-magnitude baselines. |
| `NMEM_SYM_OUTCOME_SURPRISE_MIN_SAMPLES` | `3` | int | Minimum prior observations per key before surprise can fire. |
| `NMEM_SYM_OUTCOME_SURPRISE_FLOOR` | `0.15` | float | Absolute magnitude floor below which surprise never fires. |
| `NMEM_SYM_OUTCOME_SURPRISE_Z` | `2.0` | float | Per-key z-threshold on surprise magnitude to fire. |

### Pending utterances (the "worth saying" consumer)

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_PENDING_UTTERANCES_ENABLED` | `False` | bool | Turn outcome.surprising events into stored candidate utterances. |
| `NMEM_SYM_PENDING_UTTERANCE_MIN_RELEVANCE` | `0.0` | float | Minimum relevance for a surprise to be stored as an utterance. |
| `NMEM_SYM_PENDING_UTTERANCE_LLM_PHRASING` | `False` | bool | Rephrase candidate utterances via a short vLLM call when a backend is available. |
| `NMEM_SYM_PENDING_UTTERANCE_LLM_TIMEOUT_MS` | `4000` | int | Timeout for the utterance LLM phrasing call. |

### Recipient model ("model of the other")

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_RECIPIENT_ID` | `""` (empty) | str | Optional seeded recipient id for standalone/testing (host normally registers recipients). |
| `NMEM_SYM_RECIPIENT_NAME` | `""` (empty) | str | Optional seeded recipient name. |
| `NMEM_SYM_RECIPIENT_INTERESTS` | (dynamic) | list | Comma-separated seeded recipient interests. |
| `NMEM_SYM_RECIPIENT_INTERRUPT_COST` | `0.5` | float | Cost of interrupting the recipient (social-cost gate). |
| `NMEM_SYM_PENDING_UTTERANCE_EMBEDDING_RELEVANCE` | `False` | bool | Score recipient relevance by embedding cosine instead of token overlap (needs embedder). |

### Utterance dispatch (Stages ③+④)

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_PENDING_UTTERANCE_WORTH_THRESHOLD` | `0.0` | float | Social-cost worth threshold for delivering a pending utterance. |
| `NMEM_SYM_PENDING_DISPATCH_BATCH` | `20` | int | Max pending utterances considered per dispatch call. |
| `NMEM_SYM_PENDING_UTTERANCE_CONTEXT_BOOST` | `1.0` | float | On-topic worth boost factor (1 + boost*ctx_sim); 0 = presence-only. |
| `NMEM_SYM_PENDING_UTTERANCE_COMMS_VALUE` | `False` | bool | Scale worth by a learned per-key comms-response EWMA (return loop). |
| `NMEM_SYM_PENDING_UTTERANCE_COMMS_VALUE_MIN_SAMPLES` | `3` | int | Responses required before the comms-value factor engages. |
| `NMEM_SYM_PENDING_UTTERANCE_COMMS_VALUE_MIN` | `0.5` | float | Lower clamp for the comms-value factor. |
| `NMEM_SYM_PENDING_UTTERANCE_COMMS_VALUE_MAX` | `1.5` | float | Upper clamp for the comms-value factor. |

### Recall drive

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_RECALL_DRIVE_ENABLED` | `False` | bool | A 'recall' drive that asks the connected nmem to proactively surface memory/skills. |
| `NMEM_SYM_RECALL_AGENT_ID` | `default` | str | Agent id used for the nmem surface request. |

### Per-problem pressure ("Concerns", 0.8.0)

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_CONCERNS_ENABLED` | `False` | bool | Decompose global drive pressure into object-bound concerns (needs drives_enabled). |
| `NMEM_SYM_CONCERN_FLOOR` | `0.05` | float | Concerns below this pressure are evicted. |
| `NMEM_SYM_CONCERN_MAX_PER_DRIVE` | `50` | int | Max concerns retained per drive; lowest-pressure evicted on overflow. |
| `NMEM_SYM_CONCERN_DECAY` | `0.003` | float | Per-second decay applied to every concern each tick. |
| `NMEM_SYM_CURIOSITY_CONCERNS_ENABLED` | `False` | bool | Mirror nmem's pending curiosity signals into concerns (needs concerns_enabled + nmem). |
| `NMEM_SYM_CURIOSITY_CONCERN_MIN_COMPOSITE` | `0.5` | float | Only mirror curiosity signals at/above this composite_score. |
| `NMEM_SYM_CURIOSITY_CONCERN_SCALE` | `1.0` | float | Multiplier from a signal's composite_score to concern pressure. |
| `NMEM_SYM_CURIOSITY_SYNC_INTERVAL` | `30.0` | float | Minimum seconds between curiosity→concern syncs. |
| `NMEM_SYM_CURIOSITY_SYNC_LIMIT` | `20` | int | Max pending signals pulled per sync. |
| `NMEM_SYM_CONCERN_PERSISTENCE_ENABLED` | `False` | bool | Persist native concerns to symbol_concerns (rumination across restart). |
| `NMEM_SYM_CONCERN_PERSIST_INTERVAL` | `60.0` | float | Minimum seconds between debounced concern flushes. |
| `NMEM_SYM_CONCERN_NEGLECT_MIN_REINFORCED` | `8` | int | Reinforcement count above which an unacted concern is flagged neglected. |
| `NMEM_SYM_CONCERN_NEGLECT_MIN_AGE_S` | `300.0` | float | Minimum age (seconds) before a concern can be flagged neglected. |
| `NMEM_SYM_CONCERN_NEGLECT_BOOST` | `0.2` | float | Pressure boost applied to a neglected concern. |

### Obligations (extrinsic motivation, 0.9.0)

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_OBLIGATIONS_ENABLED` | `False` | bool | Deadline-driven commitments to external requestors (needs drives_enabled). |
| `NMEM_SYM_EXTRINSIC_WEIGHT` | `1.0` | float | Meta-arbiter weight for obligation vs intrinsic pressure. |
| `NMEM_SYM_OBLIGATION_BASE_PRESSURE` | `1.0` | float | Base obligation pressure (scaled by authority × urgency × reliability). |
| `NMEM_SYM_OBLIGATION_MAX_PRESSURE` | `3.0` | float | Ceiling on obligation pressure. |
| `NMEM_SYM_OBLIGATION_TAU_HOURS` | `48.0` | float | Pressure-curve time constant (hours): urgency = exp(-remaining/τ). |
| `NMEM_SYM_OBLIGATION_CRITICAL` | `0.9` | float | Pressure at/above which an obligation preempts intrinsic drives. |
| `NMEM_SYM_OBLIGATION_GRACE_HOURS` | `24.0` | float | Grace window (hours) after a missed deadline before breach. |
| `NMEM_SYM_OBLIGATION_ACTION_COOLDOWN_S` | `60.0` | float | Minimum seconds between actions on the same obligation. |
| `NMEM_SYM_OBLIGATION_PERSISTENCE_ENABLED` | `False` | bool | Persist requestors + obligations across restart (needs obligations_enabled). |
| `NMEM_SYM_OBLIGATION_PERSIST_INTERVAL` | `60.0` | float | Minimum seconds between debounced obligation flushes. |
| `NMEM_SYM_OBLIGATION_IMPASSE_BOOST` | `0.3` | float | Extra pressure when an obligation's goal is stuck in impasse (needs goals_enabled). |
| `NMEM_SYM_RELIABILITY_CONCERN_THRESHOLD` | `0.6` | float | Fulfil-rate below which the system observes itself as unreliable. |
| `NMEM_SYM_RELIABILITY_MIN_OBSERVATIONS` | `3` | int | Resolved obligations required before the reliability judgement engages. |

### Temperament (personality axes)

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_TEMPERAMENT` | `conscientious` | str | Preset seeding the four personality axes (detached/conscientious/anxious_pleaser/burnout_prone). |
| `NMEM_SYM_CONSCIENTIOUSNESS` | (temperament preset) | float | 0..1: how strongly reliability history modulates obligation pressure. Defaults from the temperament preset. |
| `NMEM_SYM_FAILURE_VALENCE_COST` | (temperament preset) | float | 0..1: how much a missed obligation hurts (shame). Defaults from the temperament preset. |
| `NMEM_SYM_FAILURE_DRIVE` | (temperament preset) | float | -1..+1: response to accumulated failure (overcompensate vs withdraw). Defaults from the temperament preset. |
| `NMEM_SYM_SELF_CARE_FLOOR` | (temperament preset) | float | 0..1: share of attention reserved for intrinsic drives. Defaults from the temperament preset. |

### Hypothesis surfacing (search augmentation C1)

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_HYPOTHESES_ENABLED` | `True` | bool | Append speculative/grounded graph hypotheses overlapping the activated subgraph. |

### Schema induction

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_SCHEMAS_ENABLED` | `False` | bool | Discover recurring edge patterns and promote them to abstract templates. |
| `NMEM_SYM_SCHEMA_MIN_INSTANCES` | `5` | int | Minimum instances before a pattern is promoted to a schema. |
| `NMEM_SYM_SCHEMA_MIN_CONFIDENCE` | `0.3` | float | Minimum confidence for a promoted schema. |
| `NMEM_SYM_SCHEMA_MAX_PATTERN_LENGTH` | `5` | int | Maximum edge-pattern length considered for schema induction. |
| `NMEM_SYM_SCHEMA_MAX_PATTERNS_PER_CYCLE` | `20` | int | Cap on schemas promoted per cycle. |

### Analogy engine

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_ANALOGY_ENABLED` | `False` | bool | Find structurally similar subgraphs across disjoint graph regions. |
| `NMEM_SYM_ANALOGY_MIN_SCORE` | `0.6` | float | Minimum score for a stored analogy. |
| `NMEM_SYM_ANALOGY_MAX_PER_CYCLE` | `10` | int | Cap on analogies produced per cycle. |
| `NMEM_SYM_ANALOGY_MAX_ALIGNED_SIM` | `0.92` | float | Reject a candidate when mean aligned-node cosine exceeds this (near-duplicate guard); 1.0 disables. |
| `NMEM_SYM_ANALOGY_REJECT_ALIAS_PAIRS` | `True` | bool | Reject candidates joined by a related_to alias edge (clustering already flagged them). |

### Self-model (cognitive self-observation)

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_SELF_MODEL_ENABLED` | `False` | bool | Observe own behaviour and build a persistent capability model in the symbol graph. |
| `NMEM_SYM_SELF_MODEL_MIN_EVIDENCE` | `5` | int | Minimum evidence before a self-assessment is derived. |
| `NMEM_SYM_SELF_MODEL_OBSERVATION_PROMOTION_COUNT` | `3` | int | Observations before a self-observation is promoted. |
| `NMEM_SYM_SELF_MODEL_CAPABILITY_THRESHOLD` | `0.7` | float | Success rate above which a capability is asserted. |
| `NMEM_SYM_SELF_MODEL_LIMITATION_THRESHOLD` | `0.3` | float | Success rate below which a limitation is asserted. |
| `NMEM_SYM_SELF_MODEL_TREND_WINDOW` | `5` | int | Window used for self-model trend detection. |
| `NMEM_SYM_SELF_MODEL_CONCEPT_CLUSTERS` | `True` | bool | Also derive assessments keyed by concept clusters (not just node_type). |
| `NMEM_SYM_SELF_MODEL_CLUSTER_CUTOFF` | `0.3` | float | Cosine-distance cutoff for hierarchical concept clustering. |
| `NMEM_SYM_SELF_MODEL_CLUSTER_MIN_SIZE` | `3` | int | Minimum nodes per concept cluster. |
| `NMEM_SYM_SELF_MODEL_CLUSTER_MIN_OUTCOME_NODES` | `20` | int | Below this many resolved-outcome nodes, fall back to top-grounded clustering. |
| `NMEM_SYM_SELF_MODEL_CLUSTER_FALLBACK_TOP_N` | `200` | int | Top-N most-grounded nodes clustered when outcome nodes are too sparse. |
| `NMEM_SYM_SELF_MODEL_PATH_OBSERVATION` | `False` | bool | Deep metacognition: path-observation. |
| `NMEM_SYM_SELF_MODEL_SOMATIC_MARKERS` | `False` | bool | Deep metacognition: somatic markers. |
| `NMEM_SYM_SELF_MODEL_GAP_AWARENESS` | `False` | bool | Deep metacognition: gap awareness. |
| `NMEM_SYM_SELF_MODEL_ATTENTION_PATTERNS` | `False` | bool | Deep metacognition: attention patterns. |
| `NMEM_SYM_SELF_MODEL_AGENT_PERCEPTION` | `False` | bool | Deep metacognition: agent perception. |
| `NMEM_SYM_SELF_MODEL_COUNTERFACTUAL` | `False` | bool | Deep metacognition: counterfactual self. |
| `NMEM_SYM_SELF_MODEL_CAUSAL_SELF` | `False` | bool | Deep metacognition: causal self. |

### Procedural memory

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_PROCEDURES_ENABLED` | `False` | bool | Compile successful multi-step reasoning patterns into reusable procedures. |
| `NMEM_SYM_PROCEDURE_MIN_INSTANCES` | `3` | int | Minimum instances before a procedure is compiled. |
| `NMEM_SYM_PROCEDURE_MIN_CONFIDENCE` | `0.3` | float | Minimum confidence for a compiled procedure. |
| `NMEM_SYM_PROCEDURE_MAX_PER_CYCLE` | `10` | int | Cap on procedures compiled per cycle. |
| `NMEM_SYM_PROCEDURE_TRACE_LOOKBACK_HOURS` | `48` | int | Trace lookback window for procedure compilation. |
| `NMEM_SYM_PROCEDURE_SIMILARITY_THRESHOLD` | `0.5` | float | Similarity threshold matching traces to procedures. |
| `NMEM_SYM_PROCEDURE_LLM_ENRICHMENT` | `False` | bool | Enrich compiled procedures via an LLM call. |
| `NMEM_SYM_PROCEDURE_LLM_TIMEOUT_MS` | `5000` | int | Timeout for procedure LLM enrichment. |
| `NMEM_SYM_PROCEDURE_MAX_DEPTH` | `3` | int | Maximum depth of a compiled procedure. |
| `NMEM_SYM_PROCEDURE_COVERAGE_GAP_MIN_EDGES` | `5` | int | Minimum edges for a procedure coverage gap. |

### Temporal awareness

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_TEMPORAL_AWARENESS_ENABLED` | `False` | bool | Make time a first-class pressure source (silence, overdue predictions, staleness, backlog). |
| `NMEM_SYM_TEMPORAL_CHECK_INTERVAL_S` | `30.0` | float | Temporal-awareness poll interval (seconds). |
| `NMEM_SYM_TEMPORAL_SILENCE_WINDOW_S` | `300.0` | float | Window (seconds) defining conversational silence. |
| `NMEM_SYM_TEMPORAL_SILENCE_THRESHOLD` | `0.5` | float | Silence-pressure threshold. |
| `NMEM_SYM_TEMPORAL_STALENESS_HOURS` | `48` | int | Age (hours) at which grounded knowledge is considered stale. |
| `NMEM_SYM_TEMPORAL_STALENESS_MIN_GROUNDEDNESS` | `3` | int | Minimum groundedness for staleness to matter. |
| `NMEM_SYM_TEMPORAL_BACKLOG_PRESSURE_PER_ENTRY` | `0.01` | float | Pressure contributed per backlogged entry. |

### Prediction deadline factor

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_PREDICTION_DEADLINE_FACTOR` | `2.0` | float | Multiplier for a pending prediction's expected_by deadline. |

### Goal-directed reasoning

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_GOALS_ENABLED` | `False` | bool | Decompose objectives into sub-goals, track progress, detect/resolve impasses. |
| `NMEM_SYM_GOAL_MAX_DEPTH` | `4` | int | Maximum goal decomposition depth. |
| `NMEM_SYM_GOAL_IMPASSE_THRESHOLD` | `3` | int | Failed attempts before a goal is declared in impasse. |
| `NMEM_SYM_GOAL_PRIORITY_ABANDON_THRESHOLD` | `0.2` | float | Priority below which a goal is abandoned. |
| `NMEM_SYM_GOAL_MAX_SUB_GOALS` | `6` | int | Maximum sub-goals per decomposition. |
| `NMEM_SYM_GOAL_DECOMPOSITION_MIN_SIMILARITY` | `0.4` | float | Minimum similarity for graph-driven goal decomposition. |

### Emotional architecture

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_EMOTION_ENABLED` | `False` | bool | Synthesize internal signals into continuous affective state (needs drives_enabled). |
| `NMEM_SYM_EMOTION_AROUSAL_WEIGHT_DRIVES` | `0.3` | float | Arousal weight: drive pressure. |
| `NMEM_SYM_EMOTION_AROUSAL_WEIGHT_ERRORS` | `0.2` | float | Arousal weight: errors. |
| `NMEM_SYM_EMOTION_AROUSAL_WEIGHT_DEAD_ENDS` | `0.15` | float | Arousal weight: dead ends. |
| `NMEM_SYM_EMOTION_AROUSAL_WEIGHT_INSTABILITY` | `0.35` | float | Arousal weight: instability. |
| `NMEM_SYM_EMOTION_AROUSAL_WEIGHT_OBLIGATION` | `0.2` | float | Arousal weight: obligation load. |
| `NMEM_SYM_EMOTION_VALENCE_WEIGHT_GUILT` | `0.5` | float | Valence weight: reliability-deficit guilt. |
| `NMEM_SYM_EMOTION_INERTIA` | `0.8` | float | Affective-state inertia (smoothing). |
| `NMEM_SYM_EMOTION_REGULATION_LEARNING` | `True` | bool | Learn emotion-regulation parameters over time. |
| `NMEM_SYM_EMOTION_STATE_HISTORY_LIMIT` | `1000` | int | Max retained emotional-state history entries. |

### Extraction-time prompt biasing (0.5.0)

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_EXTRACTION_BIAS_CAUSAL` | `True` | bool | Prompt the LLM to prefer causal/mechanism edge types over associative. |
| `NMEM_SYM_EXTRACTION_REQUIRE_MECHANISM` | `True` | bool | Downgrade a causal edge with no mechanism to correlates_with at parse time. |
| `NMEM_SYM_EXTRACTION_PASS2_ENRICH` | `False` | bool | Pass-2 enrichment upgrading related_to triples (doubles extraction cost). |
| `NMEM_SYM_EXTRACT_MAX_PARALLEL` | `8` | int | Cap on concurrent LLM calls inside extract_triples_llm; 0 disables the semaphore. |

### Bridge operation cadences (host-driven)

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_SEARCH_AUGMENTATION` | `True` | bool | Augment search with graph hypotheses (BridgeConfig default source). |
| `NMEM_SYM_EXTRACT_ON_LTM_SAVED` | `True` | bool | Extract triples when nmem saves an LTM entry (BridgeConfig default source). |
| `NMEM_SYM_CLUSTER_ON_FULL_CYCLE` | `True` | bool | Run clustering on the full cycle (BridgeConfig default source). |
| `NMEM_SYM_DREAMSTATE_ON_NIGHTLY` | `True` | bool | Run dreamstate nightly (BridgeConfig default source). |
| `NMEM_SYM_EMIT_CURIOSITY_FOR_HYPOTHESES` | `True` | bool | Emit curiosity signals for hypotheses (BridgeConfig default source). |
| `NMEM_SYM_DRIVE_TICK_SECONDS` | `5.0` | float | Drive-loop tick cadence (seconds), read by the host drive_loop. |
| `NMEM_SYM_PREDICTION_ENABLED` | `False` | bool | Host gate for whether to instantiate the prediction plugin. |

### LLM max_tokens budgets

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_EXTRACT_MAX_TOKENS` | `2048` | int | max_tokens for triple extraction. |
| `NMEM_SYM_EXTRACT_ENRICH_MAX_TOKENS` | `256` | int | max_tokens for the pass-2 single-edge upgrade query. |
| `NMEM_SYM_PREDICTION_MAX_TOKENS` | `2048` | int | max_tokens for prediction generation. |
| `NMEM_SYM_HYPOTHESIS_PLAUSIBILITY_MAX_TOKENS` | `512` | int | max_tokens for the plausibility cascade. |
| `NMEM_SYM_HYPOTHESIS_ABDUCTIVE_MAX_TOKENS` | `1024` | int | max_tokens for the abductive candidate-causes list. |
| `NMEM_SYM_HYPOTHESIS_SHAPE_MAX_TOKENS` | `512` | int | max_tokens for mechanistic/counterfactual/exception/analogical shapes. |
| `NMEM_SYM_PROCEDURAL_ENRICH_MAX_TOKENS` | `512` | int | max_tokens for procedural enrichment. |

### Multi-turn extraction (0.7.0 Stage B)

| Env var | Default | Type | Purpose |
|---|---|---|---|
| `NMEM_SYM_EXTRACT_MULTI_TURN_ENABLED` | `False` | bool | Chunked multi-turn extraction for large source content. |
| `NMEM_SYM_EXTRACT_CHUNK_THRESHOLD_CHARS` | `6000` | int | Content shorter than this stays single-shot even when multi-turn is on. |
| `NMEM_SYM_EXTRACT_CHUNK_MAX_CHARS` | `3000` | int | Target chars per chunk for multi-turn extraction. |

