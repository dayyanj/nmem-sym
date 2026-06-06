# Changelog

All notable changes to nmem-sym are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.4.4] — 2026-06-07

**Theme: Critical prediction-write bug fix.** A long-standing
silently-failing path that turns out to explain `total_resolved=0`
across every deployment running 0.4.0+. Ship before 0.5.0.

### Fixed

- **`config.PREDICTION_DEADLINE_FACTOR` AttributeError on every
  `store_predictions` call**
  ([prediction.py:842](src/nmem_sym/prediction.py),
  [config.py:219](src/nmem_sym/config.py)).
  Since commit `46f98da` ("Add temporal awareness"), prediction.py has
  read `config.PREDICTION_DEADLINE_FACTOR` but config.py only defined
  the constant as `TEMPORAL_PREDICTION_DEADLINE_FACTOR`. The
  AttributeError was swallowed inside `store_predictions`' try/except
  with a `log.warning("Failed to store prediction: %s", e)` — so
  `symbol_predictions` received zero rows on every deployment, and
  D2's reported `total_resolved=0 after 507 dreamstate cycles` was
  downstream of a typo rather than an architectural issue. The 0.4.2
  `observe_outcome` helpers were necessary infrastructure but had
  nothing to operate on. Fix: rename the constant in config.py to
  match the call site. The old name remains as an alias and the old
  env var (`NMEM_SYM_TEMPORAL_PREDICTION_DEADLINE_FACTOR`) still
  takes effect via fallback so deployments setting it keep working.
- **`extract_triples_llm` returned bare `[]` on LLM call failure**
  ([extract.py:301](src/nmem_sym/extract.py)) but the function
  signature is `tuple[list, list]`, so callers' tuple-unpacking
  blew up on every LLM error. Now returns `([], [])`. Caught
  incidentally during 0.5.0 work.

### Added

- **Healthcheck warning rule** ([status.py](src/nmem_sym/status.py)):
  flag the "predictions explored but nothing in `symbol_predictions`"
  pattern in red. The next time a regression silently breaks
  `store_predictions`, `python -m nmem_sym.status` catches it
  immediately instead of letting it propagate to multi-month
  deployment audits.

## [0.4.3] — 2026-06-07

**Theme: Codex peer-review patch.** Two correctness fixes found by the
0.4.2 peer review against `f4acf45`. Both bugs existed prior to 0.4.2
but were now first visible because plugin auto-instantiation
(`bridge.initialize_plugins()`) makes the analogy + communication
paths actually reachable from default configurations.

### Fixed

- **`analogy.get_analogies_for_nodes` SQL** ([analogy.py:265](src/nmem_sym/analogy.py))
  — the prior query used `jsonb_array_elements($1::jsonb) AS needle` and
  then `needle::bigint`. `needle` was the table alias, not a column, so
  the cast raised at runtime and analogy surfacing during
  `augment_search()` silently produced no results even when matching
  analogies existed. Switched to `jsonb_array_elements_text($1) AS t(needle)`
  giving a text column castable to bigint.
- **Communication drive action** ([bridge.py:508](src/nmem_sym/bridge.py)) —
  with `NMEM_SYM_COMMUNICATION_DRIVE=1`, the `communication` drive could
  win arbitration and emit the mapped `communicate` action, but the
  bridge's `_handle_drive_intent` dispatch had no branch for it. Result:
  drive pressure consumed via `winner_drive.satisfy()` but only a
  "Unknown drive action" warning logged. Added explicit handler with
  `_do_communicate(intent)` no-op + viz event; documents that the host
  is expected to register a real handler via `drives.on_intent(...)`.

## [0.4.2] — 2026-06-07

**Theme: Substrate health and driver ergonomics.** Ships the seven items
in `docs/0.4.2-implementation-plan.md`. Resolves the most common silent-
failure modes named in `docs/multi-deployment-synthesis.md` from three
independent deployments. No behaviour changes — those are deferred to
0.5.0 (see `docs/multi-deployment-synthesis.md` and the v0.5.0 roadmap).

### Added

- **`drive_events` module** parallel to `viz_events`. SymbolBridge auto-
  registers as the handler when drives are enabled. Every event source in
  the package (extract, dreamstate, plasticity, schema_induction, analogy,
  self_model) now calls `drive_emit(...)` alongside its existing
  `viz_emit(...)`. Resolves the long-standing gap where
  `EVENT_PRESSURE_MAP` had 20+ keys but `bridge.feed_event` was called
  from exactly 2 sites in the package — most notably explains
  `uncertainty` / `integration` drives staying at 0.0 forever.
- **`SymbolBridge.initialize_plugins()`** — async, idempotent. Walks an
  internal `_PLUGIN_REGISTRY` and instantiates+setups+registers each
  plugin whose env flag is set. Before 0.4.2, setting
  `NMEM_SYM_ANALOGY_ENABLED=1` (etc.) only flipped a flag inside a
  plugin class that nothing in the package ever instantiated. Drivers
  now call this once after `bridge.connect(mem)`.
- **`SymbolBridge.healthcheck()`** — structured snapshot of subsystem
  wiring, plugin status, bridge stats, and feedback-channel counts
  (predictions resolved, hypotheses grounded, plasticity myelinated,
  analogies, activation_traces, schemas). Single highest-value diagnostic
  for "is the cognitive layer actually working?"
- **`python -m nmem_sym.status` diagnostic CLI** — pretty-prints the
  healthcheck output with warning rules tied to specific audit findings
  (plugin not instantiated, predictions never resolved, hypotheses never
  grounded, drive_extract failing silently, stuck-in-anxiety). All nine
  failure modes reported in D2's deployment fire as warnings on a
  synthetic D2-shaped state.
- **Prediction grounding helper APIs on `SymbolGraph`**:
  - `await graph.observe_outcome(prediction_id, outcome_description, mem=None)`
    writes an LTM entry the next dreamstate grounding cycle can match.
  - `await graph.confirm_prediction(prediction_id, evidence=None)`
    explicit confirmation with LTP applied to causal edges.
  - `await graph.refute_prediction(prediction_id, evidence=None)`
    explicit refutation with LTD applied. Closes D2's
    `total_resolved=0 after 507 snapshots` finding.
- **`NMEM_SYM_PREDICTION_GROUNDING_SIMILARITY` env var** (default 0.7)
  replaces the hardcoded cosine threshold in `_dreamstate_ground`.
  Lowerable per-deployment when outcomes are phrased differently from
  predicted labels.
- **`BridgeStats` recency timestamps and per-subsystem error breakdown**:
  - New fields: `last_extraction_at`, `last_cluster_at`,
    `last_dreamstate_at`, `last_exploration_at`,
    `last_verification_at`, `last_curiosity_emit_at`,
    `last_search_augment_at`, `last_error_at`.
  - New fields: `explorations_run`, `verifications_run` counters and
    `errors_by_subsystem` dict so a 24h-silent subsystem looks
    different from a freshly-started one.
- **`docs/cognitive-behavior-audit.md`** — code-level diagnosis of the
  four reported behaviour problems (anxiety lock-in, no analogies,
  baseline self-model, fundamental hypotheses).
- **`docs/multi-deployment-synthesis.md`** — reconciles the audit with
  three downstream deployment reports.
- **`docs/0.4.2-implementation-plan.md`** — the plan this release
  executes.
- **`docs/bringing-the-system-online.md`** updated with a new
  "Closing the prediction loop" section and a "Substrate health and
  `python -m nmem_sym.status`" section.

### Changed

- **`BridgeConfig.extract_on_ltm_saved` default flipped to `True`.**
  Every documented example sets it that way; the prior `False` default
  was a foot-gun for drivers who skipped the integration doc.
- **Drive-triggered actions now increment `BridgeStats` counters.**
  `_do_extraction`, `_do_exploration`, `_do_verification`, drive-
  triggered `_do_dreamstate` previously did work without bookkeeping —
  resolves D2's "extract drive fires 9×/hr but extractions_completed=0"
  finding.
- **`_safe()` wrapper now bumps `errors_by_subsystem[name]` alongside
  the aggregate `errors` counter.** A `errors=45` figure can now be
  broken down per subsystem (D2 specifically asked for this).

### Deferred to 0.5.0

The audit identified seven behaviour-change items as the highest-impact
user-visible work, but they are explicitly deferred to keep this
release narrow and shippable:

- Hypothesis generator rework (prompt rewrite, hub filter, edge-type
  weighting, hop floor, domain context, seed-query persistence)
- Emotion EWMA asymmetry, regulation strategy by cause, bounded avoid
- Self-model concept-cluster aggregation
- Analogy corpus-aware threshold or enriched schemas
- Lowering default prediction grounding cosine threshold
- Hypothesis grounding feedback loop from nmem
- Unified `BridgeConfig` absorbing env vars

See `docs/multi-deployment-synthesis.md` for the full deferral list and
release plan.

## [0.4.1] — 2026-06-06

- Persist activation_traces via TraceCollector observer wired into
  `graph.activate()`. Fire-and-forget insert via `asyncio.create_task`,
  gated by `NMEM_SYM_TRACE_PERSIST` (default on) and
  `NMEM_SYM_TRACE_SAMPLE_RATE` (default 1.0). Procedural memory,
  interoception, and self-model gap awareness all depend on this table —
  before 0.4.1 it was never written.

## [0.4.0] — 2026-06-06

- Capture rejected edge-type proposals when extraction's canonical edge
  set rejects an LLM proposal. Triples kept verbatim as JSONB so manual
  promotion can replay without a fresh LLM call.
- `symbol_canonical_edge_types` table for persistent per-domain
  promotion of edge labels.
- `python -m nmem_sym.proposals` CLI: `list`, `promote`, `demote`.
- `bringing-the-system-online.md` integration guide.
- See `docs/triple-extractor-findings.md` for the source finding.

## [0.3.0] — 2026-04-21

**Theme: Scale, Hypotheses & Visualization** — features and fixes discovered
during the 360-day healthcare benchmark (10,934 nodes, 4,272 hypotheses,
60,893 edges at completion).

### Features

- **Hypothesis plausibility scoring (Option B)**: dreamstate now LLM-scores
  all novel pathway hypotheses. All scored hypotheses are stored regardless of
  plausibility (no hard filter) — plausibility is metadata for ranking, not a
  gate. Preserves speculative hypotheses for creative inference scenarios.
- **Hypothesis surfacing in augment_search (C1)**: when answering a question,
  `augment_search()` now queries `symbol_hypotheses` for hypotheses whose
  path_nodes overlap with activated nodes. Top-N by `confidence × overlap_ratio`
  are included in the context. This is the feedback loop — hypotheses generated
  at night get consulted during answers.
- **Visualization events (`viz_events.py`)**: zero-dep event emitter controlled
  by `NMEM_SYM_VIZ_ENABLED=1` env var. Emits: `activation.seed`,
  `activation.fired`, `plasticity.ltp`, `plasticity.ltd`, `plasticity.hebbian`,
  `dreamstate.target`, `dreamstate.salience_decay`, `extraction.triple`,
  `bridge.curiosity`. All async, all no-op when disabled.
- **Extraction attempt tracking**: new `symbol_extraction_log` table records
  every extraction attempt (ltm_id, attempted_at, triples_found). Entries
  producing 0 triples are not retried on subsequent cycles, eliminating the
  infinite-retry backlog that caused 620s/cycle overhead at scale.

### Performance

- **KNN clustering via HNSW index**: replaced O(N²) `find_similar_pairs`
  cross-join with per-seed KNN queries using pgvector's HNSW index. At 6,095
  active nodes: 428s → 5.1s (**84x speedup**). Scales with new nodes per cycle,
  not total graph size.
- **HNSW index in schema.sql**: `ix_symbol_nodes_embedding_hnsw` now created
  automatically on schema init (m=16, ef_construction=64, vector_cosine_ops).
- **Hypothesis sort-before-cap**: candidates now sorted by novelty descending
  before `HYPOTHESIS_MAX_PER_ACTIVATION` slice. Previously, random candidates
  were selected instead of the best ones.
- **`HYPOTHESIS_MAX_PER_ACTIVATION` raised to 10**: captures more diverse
  hypotheses per dreamstate cycle (was 3).

### Fixes

- **Batch extraction as default**: `BridgeConfig.extract_on_ltm_saved` default
  changed from `True` to `False`. Per-event extraction blocked consolidation in
  high-throughput scenarios. Batch extraction via full_cycle hook is now the
  expected pattern. Per-event remains available as opt-in.
- **KNN clustering SQL alias bug**: `n.created_at` → correct alias in seed
  filter clause (was causing `UndefinedTableError` on incremental cycles).

### Benchmark results

Healthcare 360-day v2 benchmark (Qwen3-14B, consumer hardware):
- nmem-sym vs baseline: **+0.53** mean score improvement, **77% win rate**
- nmem-sym vs nmem-only: **56% win rate** head-to-head
- Strongest categories: belief revision (+1.32), cross-agent (+0.69),
  creative inference (+0.34), converging signals (+0.43)
- Full report: `nmem/docs/benchmarks/healthcare-360d-v2.md`

---

## [0.2.0] — 2026-04-14

### Initial release

- Typed knowledge graph with spreading activation
- Domain-agnostic triple extraction from LTM entries
- Entity resolution clustering (similarity-based merge + alias edges)
- Hypothesis generation via novel pathway detection
- SymbolBridge: automatic hook into nmem's consolidation lifecycle
- Neural gating model: threshold firing, LTP/LTD, Hebbian shortcuts,
  myelination, converging/diverging/reverberating pathway types
- Hard budget: max 50 nodes, 3 hops, 100ms per activation
- BSL 1.1 license (source-available, commercial)
