# Changelog

All notable changes to nmem-sym are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Fixed

- **Hypothesis grounding head-of-line starvation** (migration 029) — the periodic
  grounder fetched pending work `ORDER BY created_at ASC LIMIT 100`, always the oldest
  100 in the 24–168h window. Un-groundable oldest rows never transition and don't leave
  the window until TTL, so every cycle re-checked the same dead batch and never advanced
  (observed live on Michelle: newest row ever examined was id 264 while 974 in-window rows
  went untouched). Adds `symbol_hypotheses.last_grounding_check_at` + a partial index; the
  sweep now orders `last_grounding_check_at ASC NULLS FIRST, created_at ASC` and stamps
  every row it pulls each pass, so no batch can wedge the queue head.

### Added

- **LLM-judged hypothesis grounding** (`HYPOTHESIS_GROUNDING_LLM_ENABLED`, **default on**) —
  a two-tier `ltm_observation` grounder mirroring the prediction plugin: cast a wide net at
  `HYPOTHESIS_GROUNDING_LLM_CANDIDATE_SIMILARITY` (0.25) then LLM-classify each candidate
  memory as confirms/refutes/irrelevant, bounded by `HYPOTHESIS_GROUNDING_LLM_MAX_PER_CYCLE`
  (20/pass). Fixes the embedding-only path's inability to distinguish entailment from topical
  similarity and its under-yield on abstract claims; makes autonomous `disputed` reachable.
  Falls back to embedding-only where no vLLM backend is wired or on any judge failure. A live
  A/B on Michelle turned a days-long `0 grounded / 100 no-evidence` flatline into `9 grounded
  / 30 confirming` in the first pass.

## [1.0.0] — 2026-09-08

**First stable release.** nmem-sym's reasoning graph, world-model, and the
drives→goals→pursuit agency surface are now stable — breaking changes bump the major
version from here. Promoted to Production/Stable; rolls up everything since 0.10.2.

### Added

- **Actuation-bridge surface** — `get_actionable_goals` + `mark_goal_pursuing`: the seam a
  host actuator (nmem-act's `GoalPursuit`) drives to turn goals into observed action, plus
  drive_intent goal-lifecycle fixes (reap orphaned/resolved verify goals; `resolve_goal
  ('failed')` records a real failed trial rather than a bare 'abandoned').
- **Drives → goals, richer-grounded** — `DRIVES_GOAL_LLM_ENRICH` (LLM-enriched goal
  objectives) and **honest discharge** for outward-actuated drives: a drive discharges by
  how its action actually landed, not on a fixed timer.
- **World-model & offline cognition** — typed P(S′|S,A) over observed transitions,
  expected-gain budgeting over dreamstate, portable strategy memory above procedures, and a
  conditional self-model (`self_capability_stats`).
- **Graph substrate** — autonomous edge-type promotion in dreamstate and structural-hole
  bridging (`DREAMSTATE_BRIDGE_HOLES`), so the graph grows its own relation vocabulary.
- **Recall-drive host seam** + a **comms return-loop** (learn communication value; relief
  binds to the response).

### Changed

- **Config migrated to pydantic-settings** (`SymSettings`, `NMEM_SYM_*`), unifying the full
  flag surface behind typed settings.
- **Declares its `nmem>=1.0` dependency explicitly** (previously imported but unpinned).

### Fixed

- Prediction novelty gate + confidence floor stop runaway generation; firing-threshold
  `UPDATE` scoped to touched nodes to kill deadlocks; grounding naive-vs-aware datetime crash.

### Known limitation (multi-agent)

- Owner-scoping is **in progress, not complete.** `symbol_goals` now carries an `owner_agent`
  column (migration 017) and its full goal-lifecycle — pursuit, decompose, resolve, abandon,
  reap, impasse — is owner-scoped (`owner_agent=None` = legacy unscoped, byte-identical). But
  the rest of the agency surface (`symbol_concerns`, `symbol_pending_utterances`, obligations,
  interoception) is **not yet scoped**, so a shared graph with multiple autonomous agents is
  **still not safe** — run one agent per graph until scoping completes. Tracked in the nmem
  hive-migration plan.

## [0.10.2] — 2026-08-20

**Fix: grounding crashed on naive-vs-aware datetime comparison.**

`nmem_long_term_memory.created_at` is naive (`TIMESTAMP`), but
`symbol_hypotheses` / `symbol_predictions.created_at` are aware (`TIMESTAMPTZ`).
Grounding binds the aware symbol timestamp as a parameter into
`… FROM nmem_long_term_memory WHERE created_at > $N`, so asyncpg raised
"can't subtract offset-naive and offset-aware datetimes" on **every** LTM-based
hypothesis grounding and **all** prediction grounding. (The `symbol_edges`
watcher — aware vs aware — was unaffected, so edge-appearance hypotheses still
grounded.) Same bug class nmem itself fixed in 0.9.2. It surfaced loudly only now
because the 0.10.1 `activation_traces` fix let the dreamstate cycle run far enough
to reach grounding.

### Fixed

- A `_naive()` helper strips tz from the bound `created_at` at the 5 LTM query
  sites (hypothesis.py, prediction.py) so it matches nmem's naive-UTC column.
  Guarded — it only strips *aware* datetimes and leaves naive datetimes, strings,
  and None untouched. The aware-vs-aware `symbol_edges` binding is left aware.

## [0.10.1] — 2026-08-20

**Fix: `activation_traces` never converged on pre-migration-runner databases.**

The `activation_traces` DDL had been retrofitted into `001_initial_schema.sql`,
but `migrate_bootstrap.bootstrap_existing()` marks 001 "applied" for any
pre-runner database using a single sentinel (`symbol_nodes` exists) — it never
checks `activation_traces`. So every database that predates the runner (e.g. the
shared spwig_refinery DB) had 001 marked applied but was **missing
`activation_traces`**, and the nightly dreamstate procedure-compile
(`_scan_activation_traces`) failed with `UndefinedTableError` every cycle.

### Fixed

- Added `011_activation_traces.sql` — a **forward** migration that creates
  `activation_traces` (+ its index) with `CREATE TABLE IF NOT EXISTS`. It
  converges every database on next connect (a no-op where 001 already created
  the table), regardless of bootstrap state. Its header documents the bug so new
  tables are never again retrofitted into an existing migration.

## [0.10.0] — 2026-08-19

**Theme: backing nmem's conscious skills + amplifying its autonomous retrieve.**
Pairs with nmem 0.10.0. nmem-sym becomes the cognitive backend for nmem's new
skills interface and can proactively ask nmem to recall.

### Added

- **Skill backend methods** on `SymbolBridge` (the skill analogs of the
  obligation API): `register_skill` mirrors an nmem skill into
  `symbol_procedures` (structural graph columns take their defaults; the row is
  tagged `metadata.source="nmem_skill"` so it stays distinguishable from
  dreamstate-compiled procedures), `reinforce_skill` drives the existing
  LTP/LTD plasticity path, and `supersede_skill` / `abandon_skill` set status.
  All no-ops unless `NMEM_SYM_PROCEDURES_ENABLED`.
- **Recall drive** (`NMEM_SYM_RECALL_DRIVE_ENABLED`, off by default): a
  conservative drive that, when it wins the meta-arbiter, reaches back into the
  connected nmem via `request_surface()` to proactively surface relevant memory.
  Retrieval stays in nmem (the conscious layer) — nmem-sym only decides *when*
  to ask. Follows the deferred-relief contract (pressure isn't discharged for a
  no-op). Fires on recall pressure that carries a target.
- **Drive guard**: `search.executed` events tagged `source="autonomy"` are
  ignored by the drive accumulator, so a nmem-initiated proactive search can't
  feed back as intrinsic pressure and storm.

## [0.9.1] — 2026-08-16

**Theme: subconscious to nmem's conscious layer.** 0.9.0 gave nmem-sym its
obligation subsystem; this release makes it register itself with nmem (the
conscious interface) instead of expecting the host to wire it directly. The
obligation ledger, deadline pressure, meta-arbiter and temperament are unchanged
— what changes is that lifecycle and execution events now flow up through nmem.

### Added

- **Self-registration as a cognitive backend.** On `bridge.connect(memory)`, if
  the memory exposes `register_cognitive_backend`, the bridge plugs itself in
  (`memory.register_cognitive_backend(self)`). Hosts that use the direct API and
  a memory without the hook are unaffected — registration is skipped.
- **Reverse channel to nmem.** Obligation lifecycle events (`missed`, `breached`,
  `fulfilled`, …) are relayed up via `memory.record_obligation_event(kind,
  obligation_id, data)`, guarded so a memory without the method is fine.
- **Execution relay.** When an obligation wins the meta-arbiter, the bridge
  relays an `acting` event to nmem so the host executes the deliverable by
  subscribing on `mem.on('commitment.acting')` — the single conscious interface.
  Direct `bridge.on_obligation(...)` handlers remain for direct-API deployments.
- Queued commitments imposed on nmem before the backend attached are flushed on
  the bridge's first meta-arbiter tick.

### Fixed

- `register_requestor` deduplicates by name deterministically (lowest existing
  id) so re-registering the same requestor can't fork the ledger.

## [0.9.0] — 2026-08-09

**Theme: obligation — the first EXTRINSIC driver.** Every driver so far has been
intrinsic/homeostatic: pressure from the system's own internal state, satisfied
by restoring its own equilibrium. This release adds **obligation** — an
*allostatic, social* driver representing a commitment to an external requestor,
with deadline-driven pressure that competes with the intrinsic drives through a
meta-arbiter. It's a new *category* (extrinsic motivation), housed in its own
subsystem so it can evolve independently. Opt-in and off by default.

See [.dev-notes/0.9.0-obligation-extrinsic-motivation.md] and
[docs/cognitive-drives.md](docs/cognitive-drives.md).

### Added

- **Obligation ledger** (`extrinsic.py`, `NMEM_SYM_OBLIGATIONS_ENABLED=1`).
  Requestors (with an authority weight and a fulfilment track record) impose
  Obligations (what, by when). Pressure = `base × authority × urgency ×
  reliability`, where **urgency rises exponentially as the deadline nears**
  (`exp(−remaining/τ)`). A missed deadline follows a **spike → grace → breach**
  lifecycle (grace anchored to the deadline); breach records a reliability hit.
- **Meta-arbiter** (bridge). Obligations compete with the intrinsic drives for
  the single action slot each tick: critical obligations **preempt** the drives,
  but a **`self_care_floor`** guarantees intrinsic cycles (rest / curiosity /
  consolidation) can never be starved. Per-obligation action cooldown.
- **Temperament** — personality as configuration (`NMEM_SYM_TEMPERAMENT`
  preset + axes). `conscientiousness`, `failure_valence_cost`, `failure_drive`
  (over-compensate ↔ withdraw), and `self_care_floor` reshape how reliability
  feeds back. Presets: `detached`, `conscientious` (default), `anxious_pleaser`,
  `burnout_prone`.
- **Goals unification.** `create_goal()` finally wires the long-dead
  `symbol_goals.deadline` column. Imposing an obligation spawns a linked goal;
  goal **completion auto-fulfils** the obligation (the satisfaction gate); a goal
  in **impasse boosts** the obligation's pressure. Goal advancement rides on the
  existing dreamstate GoalPlugin (which the self-care floor keeps running).
- **Emotional character.** Obligation load raises **arousal**; a reliability
  deficit becomes **guilt** in valence, scaled by temperament; a distinct
  **`guilt`** emotion region (make-amends → reappraise). **Reliability is a new
  self-model dimension** — chronic breaches register as a self-observed limitation.
- **Persistence** (`NMEM_SYM_OBLIGATION_PERSISTENCE=1`): `symbol_requestors` +
  `symbol_obligations` tables so commitments and track record survive a restart.
- Public API on the bridge: `register_requestor`, `impose_obligation`,
  `confirm_obligation`, `renegotiate_obligation`, `abandon_obligation`,
  `obligation_state` (async; ensure-loaded before allocating ids).

### Notes

- All of the above is inert unless `NMEM_SYM_OBLIGATIONS_ENABLED=1` (which
  requires `DRIVES_ENABLED=1`); with it off, 0.8.0 behaviour is unchanged.
- Dedicated obligation regulation strategies (expedite / renegotiate / seek-help)
  and reliability *feeding back* into the arbiter as drift are noted follow-ons.

## [0.8.0] — 2026-08-09

**Theme: per-problem pressure ("Concerns").** Until now the drive system
accumulated pressure as 5–6 global scalars: a contradiction between A↔B and one
between X↔Y both fed the same `coherence` number, and when a drive fired the
action re-derived a target generically or at random — pressure raised by
problem X routinely drove work on problem Y. This release adds an object-bound
**Concern** layer between events and drives, so a specific festering problem
accumulates its *own* pressure, competes, wins, and gets a **targeted** action
that resolves it. Diffuse (free-floating) pressure still behaves exactly as
before. Everything is opt-in and off by default — with the flags unset, drives
are byte-for-byte 0.7.0.

See [docs/cognitive-drives.md](docs/cognitive-drives.md) for the model.

### Added

- **Concern layer** (`concerns.py`, `NMEM_SYM_CONCERNS_ENABLED=1`). A `Concern`
  is `(drive, target, pressure)`. A drive's total pressure is its diffuse scalar
  plus the saturating aggregate of its concerns. Events carrying provenance
  (`hypothesis.disputed`, `extraction.contradiction`,
  `self_model.coverage_gap`, `temporal.prediction_overdue`, …) route their
  positive pressure to a deduped concern instead of the global scalar; the
  arbiter picks the winning drive **then its highest-pressure concern**, and the
  intent carries a `target` the action addresses specifically. Concerns dedup,
  decay, evict below `NMEM_SYM_CONCERN_FLOOR`, and cap at
  `NMEM_SYM_CONCERN_MAX_PER_DRIVE`.
- **Targeted actions.** `bridge._do_*` read `intent.context.target`: `explore`
  activates the concern's own node/region (or a curiosity signal's summary text
  via `activation_hint`); `verify` rechallenges the specific hypothesis through
  the abductive path instead of a generic dreamstate.
- **Curiosity ↔ concern loop** (`NMEM_SYM_CURIOSITY_CONCERNS=1`). nmem's pending
  curiosity signals are mirrored into concerns (pull-based, idempotent,
  rate-limited on `tick_drives`); resolving a mirrored concern writes the
  resolution back to nmem via `cognitive.resolve_curiosity`. Trigger→drive map
  in `bridge._CURIOSITY_TRIGGER_DRIVE`.
- **Concern persistence** (`NMEM_SYM_CONCERN_PERSISTENCE=1`). Native concerns
  survive a restart via `symbol_concerns` (debounced flush; wall-clock
  timestamps; away-time decay on load; **validate-on-load** drops concerns whose
  graph target no longer holds — e.g. a hypothesis grounded while down). Mirrored
  concerns are not persisted (they re-derive from nmem).
- **Per-concern neglect** (self-model). `analyze_concern_neglect` flags a
  concern reinforced many times but never acted on (`times_acted == 0`), and the
  reflect loop boosts it so it can win the arbiter — the object-level analogue of
  the existing per-drive neglect feedback.

### Changed

- **Emotional `suppress` now dampens concerns too** (`regulation.scale_all`).
  Previously it multiplied only diffuse `drive.pressure`, so an overwhelmed
  system could never calm object-bound pressure.

### Fixed

- **Drive pressure is no longer discharged before the action runs.** `satisfy()`
  is split into `mark_fired()` (cooldown/counter, immediate) and `relieve()`
  (pressure drop, only after an intent handler completes without raising). A
  failed or no-op action no longer relieves pressure it never addressed.

## [0.7.0] — 2026-07-16

**Theme: MCP integration + multi-turn extraction.** Two independent
user needs converging on the same window: (1) LLMs and agents can
now reach nmem-sym's symbolic cognition via nmem's MCP server with
zero programmatic setup on the client side, and (2) chunked multi-
turn extraction handles content sizes that overflow even the
0.6.1-configurable max_tokens ceiling.

See [docs/0.7.0-implementation-plan.md](docs/0.7.0-implementation-plan.md)
for the full rationale. The release ships six stages (A nmem
prereqs, B multi-turn extraction, C MCP integration module, D 7 MCP
tools, E nmem lifespan hook, F briefing integration) under a
single version tag.

### Added

- **Multi-turn extraction** (Stage B). `EXTRACT_MULTI_TURN_ENABLED=1`
  activates paragraph-boundary chunking for large content. Public
  API unchanged — `extract_triples_llm` transparently dispatches
  to the chunked path when content exceeds
  `EXTRACT_CHUNK_THRESHOLD_CHARS` (default 6000). Per-chunk failures
  isolated: one bad LLM call or malformed JSON response drops that
  chunk without losing triples from the others. Dedup responsibility
  offloaded to `upsert_edge`'s existing ON CONFLICT logic — repeated
  triples across chunks increment `groundedness` as expected.

- **`chunk_by_paragraphs(content, max_chars)`** public helper.
  Greedy accumulation on blank-line boundaries; oversized single
  paragraphs sentence-split; absolute last resort is hard char-count
  split. Content is never lost.

- **`wire_into_mcp(mcp_server, memory, ...) -> WiredState`** (Stage
  C). The load-bearing MCP integration entrypoint. Never raises;
  every failure returns `WiredState(enabled=False, disabled_reason=...)`.
  Handles DSN derivation from nmem's SQLAlchemy URL, graceful
  degradation on any wiring failure, drive tick loop lifecycle,
  and MCP tool registration.

- **Seven MCP tools** blended into nmem's `memory_*` namespace
  (Stage D):
  - `memory_augment(query)` — activated subgraph + relevant
    hypotheses for prompt enrichment
  - `memory_hypothesize(question, shapes=..., max_per_shape=..., store=...)`
    — question-driven generation surfaced via MCP
  - `memory_hypothesis_stats()` — belief health (`hit_rate_v06`,
    `by_type`, `average_evidence_score`, `competition_count`)
  - `memory_hypothesis_list(status=..., type=..., limit=...)` —
    filtered hypothesis retrieval
  - `memory_hypothesis_explain(id)` — full lineage (path,
    test_predicate, evidence trail, competitors)
  - `memory_hypothesis_evaluate(id, verdict, notes)` — explicit
    agent verdicts with four semantics: `confirms` / `refutes`
    (one vote toward the accumulator threshold), `decisive_confirm`
    / `decisive_refute` (direct status transition)
  - `memory_symbol_stats()` — graph shape (nodes, edges,
    edge-type distribution, proposals)

  All return JSON strings, matching nmem's existing tool convention.
  Every tool degrades gracefully when nmem-sym isn't wired.

- **Journal-mediated briefing integration** (Stage F). nmem's
  `memory_briefing` tool auto-includes a "Relevant grounded
  hypotheses" section pulled from `bridge.augment_search()` when
  nmem-sym is wired and a query is provided. Default on
  (per user Q4); opt-out via `NMEM_BRIEFING_INCLUDE_SYMBOLS=0`.

### Fixed

- **Codex P2 (Stage B) — malformed JSON shape isolation.** A
  chunk returning valid JSON with the wrong top-level shape
  (bare list, null, string — anything that isn't
  `{"triples": [...]}`) would raise AttributeError from
  `data.get()` and abort the entire multi-turn extraction. Two-
  layer fix: `_extract_from_prompt` validates `isinstance(data, dict)`
  before calling `.get()`; multi-turn dispatch wraps each chunk in
  try/except with continue-on-error semantics as belt-and-
  suspenders.

- **Codex P2 (Stage C) — invalid tick interval env escaped
  no-raise contract.** `float(os.environ.get("NMEM_SYM_TICK_INTERVAL"))`
  called outside try/except would propagate ValueError out of
  `wire_into_mcp`, breaking the documented "never raises" contract.
  Now wrapped with warning-log + 1.0s fallback.

- **Codex P2 (Stage D) — `memory_hypothesize(store=False)` still
  persisted rows.** The first draft called
  `bridge.hypothesize_for_query` first and then overwrote results
  from a dry-run `graph.hypothesize` call, but the bridge method
  had already stored + emitted side effects. Fixed by branching on
  `store` before choosing the code path.

- **Codex P2 (final) — surprise handlers only registered when
  drives enabled.** The 0.6.0 Stage C wiring nested surprise event
  registration inside `if config.DRIVES_ENABLED:`, but abductive
  generation is documented as independent of drives. With
  `HYPOTHESIS_ABDUCTIVE_ENABLED=1` (default) and
  `DRIVES_ENABLED=0` (default), `prediction.failed` /
  `hypothesis.disputed` / `extraction.contradiction` events fired
  but no handler listened. Moved out of the drives block; abductive
  now wires reactively on every default deployment.

- **Codex P2 (final) — no-LLM fallback in `graph.hypothesize`
  ignored shapes.** Without a vLLM backend, the fallback path
  produced path_bridge candidates unconditionally. A caller asking
  for `shapes=['abductive']` still got path_bridge rows persisted.
  Fix guards the fallback with `"path_bridge" in active_shapes`.

- **Codex P3 (final) — version mismatch between
  `__init__.py` and `pyproject.toml`.** Runtime `nmem_sym.__version__`
  reported 0.6.0 while pyproject advertised 0.6.1. Aligned to 0.7.0
  as part of the release.

### Configuration

New env vars (all optional; defaults keep existing deployments on
their current behaviour):

```
# Stage B — multi-turn extraction
NMEM_SYM_EXTRACT_MULTI_TURN_ENABLED=0        # opt-in
NMEM_SYM_EXTRACT_CHUNK_THRESHOLD_CHARS=6000  # single-shot below
NMEM_SYM_EXTRACT_CHUNK_MAX_CHARS=3000        # target per-chunk size

# Stage C — MCP integration (all read by wire_into_mcp)
NMEM_SYMBOLIC_ENABLED=1                      # master switch (read on nmem side)
NMEM_SYM_DOMAIN=<optional>
NMEM_SYM_DB_DSN=<optional override>          # derives from nmem's URL otherwise
NMEM_SYM_VLLM_BACKEND=http://gpu-server:8000/v1
NMEM_SYM_VLLM_MODEL=Qwen/Qwen3-14B-AWQ
NMEM_SYM_TICK_INTERVAL=1.0                   # drive tick period

# Stage F — briefing integration (read on nmem side)
NMEM_BRIEFING_INCLUDE_SYMBOLS=1              # default on; set 0 for strict compat
```

### Prerequisites

- **nmem ≥ commit 666e9bb** — adds `DatabaseManager.url` public
  property + starts `mem.start_consolidation()` in the MCP lifespan.
- **nmem ≥ commit 1ac4c3a** — MCP lifespan hook that imports
  `wire_into_mcp`. Nmem-sym degrades to disabled state on older
  nmem (`NMEM_SYM_DB_DSN` must be set explicitly).
- **nmem ≥ commit e3d4dd7** — memory_briefing symbol-section
  integration. Only affects the Stage F feature.

### Downstream impact

Every deployment currently doing programmatic
SymbolGraph/SymbolBridge construction can migrate to the MCP path
for zero-code integration:

- **refinery** — Marketing Manager gets `memory_hypothesize` via MCP
- **NUHS stroke** — Stroke Analyst can call
  `memory_hypothesis_explain(id)` for reasoning lineage
- **DJ-AI** — founder-context questions map onto
  `memory_hypothesize`
- **emergent-gravity** — physics-advisor agents get abductive
  cascade via MCP
- **nmem-sym-sensor** — `memory_hypothesis_evaluate` for
  cross-modal ground truth
- **healthcare benchmark** — evaluable `memory_hypothesis_stats`
  via MCP

Existing programmatic wiring paths keep working unchanged; the
MCP path is additive.

### Acceptance

- 121 new unit tests across six dedicated test files
  (`test_0_7_0_b_multi_turn.py` through `test_0_7_0_d_mcp_tools.py`,
  plus the nmem-side `test_v0_7_0_a_mcp_prereqs.py`,
  `test_v0_7_0_e_mcp_symbolic_hook.py`, `test_v0_7_0_f_briefing_symbols.py`).
- 324 nmem-sym + 203 nmem tests green at release.
- Three codex review rounds (Stage B, Stage C+D, full-surface
  final) — six P2 findings caught and folded before tag.

## [0.6.1] — 2026-07-12

Backwards-compatible patch. Defaults are unchanged; existing
deployments see no behaviour difference.

### Added

- **Configurable LLM `max_tokens` budgets.** Seven new env vars cover
  every LLM call site in the package, so deployments on larger
  backends can raise output ceilings without forking. Reported by
  users hitting mid-triple JSON truncation on long-form source
  content with the previously hard-coded `max_tokens=2048`.

  | Env var | Default | Call site |
  |---|---|---|
  | `NMEM_SYM_EXTRACT_MAX_TOKENS` | 2048 | extraction main call |
  | `NMEM_SYM_EXTRACT_ENRICH_MAX_TOKENS` | 256 | pass-2 enrichment |
  | `NMEM_SYM_PREDICTION_MAX_TOKENS` | 2048 | causal prediction |
  | `NMEM_SYM_HYPOTHESIS_PLAUSIBILITY_MAX_TOKENS` | 512 | path_bridge cascade |
  | `NMEM_SYM_HYPOTHESIS_ABDUCTIVE_MAX_TOKENS` | 1024 | abductive candidates |
  | `NMEM_SYM_HYPOTHESIS_SHAPE_MAX_TOKENS` | 512 | Stage D shape helper |
  | `NMEM_SYM_PROCEDURAL_ENRICH_MAX_TOKENS` | 512 | procedural enrichment |

### Changed

- **Repo hygiene for public release.** Implementation plans,
  deployment notes, audits, and internal findings moved out of
  `docs/` into an ignored `.dev-notes/` folder — the tracked docs
  tree now contains only user-facing guides, component references,
  and the benchmark write-up. Author metadata and a stray
  private-project name in a docstring example were corrected.

## [0.6.0] — 2026-06-07

**Theme: Hypothesise like a human.** Closes the five architectural
gaps that the 0.5.x mechanical fixes left untouched, turning the
hypothesis subsystem from a periodic graph-mining batch into a
reactive belief-revision engine.

See [docs/0.6.0-implementation-plan.md](docs/0.6.0-implementation-plan.md)
for the full rationale. The release ships six internal stages
(A storage, B closed loop, C surprise + abductive, D other shapes,
E question-driven API, F competition) under a single version tag.

### Added

- **Closed test loop (Stage B — keystone).** Each hypothesis carries a
  structured `test_predicate` JSONB emitted by the LLM alongside the
  natural-language test. The watcher (`auto_ground_hypotheses`)
  dispatches by predicate kind (`ltm_observation` / `edge_appearance`
  / `prediction_outcome`), accumulates `evidence_confirming` /
  `evidence_refuting` counts over multiple passes, and only
  transitions a hypothesis to `grounded` or `disputed` after the
  N=3 threshold is crossed (user-locked Q2 — slower learning is
  fine). New `disputed` terminal state. LTP on confirmation, LTD on
  refutation. New events `hypothesis.confirmed` / `hypothesis.disputed`
  fed into the drive system.

- **Surprise triggers + abductive shape (Stage C).** Three new
  surprise events route into abductive hypothesis generation:
  - `prediction.failed` — fired by `prediction.ground_predictions`
    when an action was observed but the predicted outcome didn't
    materialise.
  - `hypothesis.disputed` — fired by Stage B's auto-grounder on N=3
    refutation; the now-refuted claim becomes the seed for "why?".
  - `extraction.contradiction` — fired by `extract.run_extraction`
    when a new triple opposes an existing edge between the same pair
    (uses `CONTRADICTING_EDGE_PAIRS` config — symmetric).

  New `generate_abductive_hypotheses` function with its own prompt
  asks the LLM for candidate causes drawn from causal-filtered
  activation. Stored with `hypothesis_type='abductive'` and
  `surprise_source` populated for lineage. Per-source-kind rate
  limiter (`HYPOTHESIS_ABDUCTIVE_MAX_PER_HOUR=20`) prevents event
  storms.

- **Four additional hypothesis shapes (Stage D).** Each writes to
  `symbol_hypotheses` with its own `hypothesis_type` and participates
  in the closed loop automatically:
  - `mechanistic` — autonomous, fires in dreamstate for causal edges
    with empty `metadata.mechanism`. Proposes the intermediate
    process. Default on.
  - `counterfactual` — autonomous, fires for highly-grounded
    (`groundedness > 5`) causal triples. Proposes downstream changes
    if the seed varies. Default off (corpus-bound).
  - `exception` — event-driven, fires when a rule has a specific
    counterexample. Proposes conditions under which the rule fails.
  - `analogical_completion` — event-driven, fires on `analogy.found`.
    Predicts which source-region features may also exist in the
    target region.

- **Question-driven API (Stage E).** `SymbolGraph.hypothesize(question,
  shapes=..., max_per_shape=3, store=True)` runs activation from the
  question and applies the requested shape generators against the
  result. `SymbolBridge.hypothesize_for_query(question, query_id)`
  wraps it for host applications — triggers journal dual-write
  immediately, surfaces results through the curiosity channel
  tagged `trigger_type='question_seeded'`, returns serialised dicts.

- **Competition + supersession (Stage F).** New hypotheses are
  checked against existing same-type rows via path-node Jaccard
  similarity (default ≥ 0.7). Competitors are linked symmetrically
  via the new `competes_with` JSONB column. When a hypothesis
  transitions to `grounded`, its competitors get `status='superseded',
  superseded_by=<winner>`. Superseded rows do not receive LTD —
  they lost to a better-evidenced alternative, not to refutation.

- **Journal-mediated lifespan (Stage A).** Every stored hypothesis
  gets a corresponding nmem journal entry tagged
  `source='dreamstate' | 'question_seeded' | 'surprise_triggered'`.
  The journal entry's natural consolidation tier (read via the new
  nmem `Memory.get_entry_tier` API) drives importance-aware TTL:
  orphaned hypotheses (journal decayed, no evidence accrued) are
  archived early; promoted ones get extended lifespan. Graceful
  degradation when the nmem readback isn't available
  (`HYPOTHESIS_JOURNAL_DUAL_WRITE=False`).

- **Migration 010** — `symbol_hypotheses` gains eleven columns:
  `hypothesis_type`, `test_predicate`, `evidence_score`,
  `evidence_confirming`, `evidence_refuting`, `evidence_ids`,
  `competes_with`, `superseded_by`, `journal_entry_id`,
  `journal_consolidation_tier`, `surprise_source`. Plus three
  indexes (`idx_hypotheses_type_status`,
  `idx_hypotheses_journal_entry`, `idx_hypotheses_superseded_by`).
  Idempotent `ADD COLUMN IF NOT EXISTS`; FK to self via DO block.

### Changed

- `hypothesis_stats` introduces `hit_rate_v06 = grounded /
  (grounded + disputed)` — the honest belief-revision rate.
  Speculative-but-still-pending rows don't drag it down; disputed
  rows explicitly count in the denominator. Also exposes `by_type`
  breakdown, `average_evidence_score` (belief strength of speculative
  hypotheses), and `competition_count`. Legacy `hit_rate` kept
  unchanged for backwards compatibility with existing dashboards;
  deprecated for removal in 0.7.0.

- `PLAUSIBILITY_PROMPT` extended to ask for the structured
  `test_predicate` field. Existing fields (`hypothesis`, `mechanism`,
  `test`, `surprise_level`, `plausibility`) unchanged.

- `EVENT_PRESSURE_MAP` gains entries for `hypothesis.confirmed`
  (negative uncertainty + competence) and `hypothesis.disputed`
  (positive uncertainty + coherence pressure — graph state misaligned).

- `auto_ground_hypotheses` signature extended with optional
  `event_emitter` kwarg. The bridge passes `drive_emit` so
  transitions fire on the existing drive event bus.

### Fixed (codex review)

- **Stage A P2 — `goals.py:274` await on sync.** Third occurrence
  of the same pattern caught in 0.5.5.1 (`goals.py:132`, `:236`);
  this one in `decompose_goal`'s procedure-matching branch. All
  three now match the rest of the codebase's `embedder.encode(x).tolist()`
  pattern.
- **Stage A P2 — dual-write SQL backlog.** The first draft filtered
  the dual-write to hypotheses created in the last hour (copied from
  the curiosity emission pattern). If nmem was down for >1 hour, every
  speculative hypothesis from that window would have been permanently
  ineligible for journal mediation. Filter removed; query orders
  oldest-first to drain backlog.
- **Stage B P1 — evidence double-counting across cycles.** The first
  draft of the accumulator could be tricked into crossing the N=3
  threshold by counting the same LTM row three times across three
  cycles. New `evidence_ids` JSONB column tracks the per-row seen-id
  set; watcher functions exclude already-counted IDs before
  incrementing. This is the load-bearing fix that makes the
  user-locked N=3 actually do what it says.
- **Stage B P2 — `schema.sql` out of sync.** Manual installs from
  the canonical schema would have failed on first hypothesis store
  with `UndefinedColumn`. `schema.sql` now mirrors migration 010 in
  full, with cross-reference comments.

### Configuration

All new env vars (defaults shown):

```
NMEM_SYM_HYPOTHESIS_JOURNAL_DUAL_WRITE=1
NMEM_SYM_HYPOTHESIS_EVIDENCE_THRESHOLD=3
NMEM_SYM_HYPOTHESIS_REFUTATION_THRESHOLD=3
NMEM_SYM_HYPOTHESIS_ORPHAN_TTL_DAYS=3
NMEM_SYM_HYPOTHESIS_ABDUCTIVE_ENABLED=1
NMEM_SYM_HYPOTHESIS_ABDUCTIVE_MAX_PER_HOUR=20
NMEM_SYM_HYPOTHESIS_ABDUCTIVE_MAX_HYPOTHESES=5
NMEM_SYM_HYPOTHESIS_MECHANISTIC_ENABLED=1
NMEM_SYM_HYPOTHESIS_COUNTERFACTUAL_ENABLED=0  # opt-in
NMEM_SYM_HYPOTHESIS_EXCEPTION_ENABLED=1
NMEM_SYM_HYPOTHESIS_ANALOGICAL_COMPLETION_ENABLED=1
NMEM_SYM_HYPOTHESIS_COMPETITION_ENABLED=1
NMEM_SYM_HYPOTHESIS_COMPETITION_JACCARD=0.7
```

### Prerequisites

- nmem ≥ commit 73ec29a (adds `Memory.get_entry_tier`). Without
  this, set `HYPOTHESIS_JOURNAL_DUAL_WRITE=0` for graceful
  degradation — the closed loop still works without
  journal-mediated TTL.

### Migration

Run via the `MigrationRunner` on first `SymbolGraph.connect()` or
manually:

```bash
psql $DSN -f src/nmem_sym/migrations/010_hypothesis_architecture.sql
```

Idempotent. All new columns are NULL-able or have safe defaults.

### Acceptance

113 new unit tests across six dedicated test files
(`test_0_6_0_a_storage.py` through `test_0_6_0_f_competition.py`).
238 unit + 2 integration green at v0.6.0 release.

## [0.5.5.1] — 2026-06-07

**Theme: Real-deployment LTM schema fixes.** Three production bugs
reported by the emergent-gravity deployment after upgrading to 0.5.4.
All three blocked the grounding contract on a real nmem 0.7.0
database. None were caught by the unit suite because they only
manifest against the actual LTM schema, not the test fixture.

### Fixed

- **`nmem_long_term_memory.metadata` column missing on nmem 0.7.0.**
  The 0.5.4 hypothesis grounding contract (and the 0.4.2 prediction
  grounding contract before it) both read/write
  `metadata.hypothesis_id` and `metadata.supports`, but nmem 0.7.0
  doesn't ship the column. Both `observe_hypothesis_evidence` and
  the `auto_ground_hypotheses` LTM filter blow up with
  `column "metadata" does not exist`. New migration **009**
  (`009_nmem_metadata_column.sql`) adds the column idempotently
  along with two partial indexes for the tag lookups
  (`idx_ltm_metadata_hypothesis`, `idx_ltm_metadata_prediction`).
  First nmem-sym migration to touch an nmem-owned table; becomes a
  no-op once nmem 0.8.0 ships the column natively.
- **Fallback LTM INSERTs omitted 11 NOT NULL columns.** Both
  `observe_outcome` (0.4.2) and `observe_hypothesis_evidence` (0.5.4)
  had a `mem=None` fallback path that wrote just
  `(content, key, category, embedding, metadata)` — but nmem 0.7.0's
  SQLAlchemy model has Python-side defaults on 11 other NOT NULL
  columns (`agent_id`, `importance`, `auto_importance`, `salience`,
  `access_count`, `promoted_to_shared`, `source`, `record_type`,
  `grounding`, `status`, `version`). Raw INSERTs bypass those
  defaults; the DB rejects on every call. Fixed by extracting both
  fallbacks into a shared `_ltm_fallback_insert` helper that supplies
  explicit values for every NOT NULL column matching the model
  defaults.
- **`python -m nmem_sym.status` had no warning rule** for the
  missing metadata column. New `bridge._healthcheck_schema_warnings`
  probes `information_schema.columns` and surfaces a red warning
  pointing operators at migration 009 when the column is absent.
  Empty when the column is present or when the nmem schema isn't
  installed at all (different problem, different breakage path).

### Added

- **`SymbolGraph._ltm_fallback_insert`** — shared helper for the
  raw-INSERT path used by both `observe_outcome` and
  `observe_hypothesis_evidence`. Supplies sensible defaults for every
  NOT NULL column. The duplication of the broken INSERT across two
  call sites was exactly what made the 0.4.2 bug latent until 0.5.4
  surfaced it again.
- **`bridge.healthcheck()` `schema_warnings`** key — list of
  human-readable warnings about missing schema preconditions. Empty
  on healthy DBs.
- **8 unit tests** in `tests/test_0_5_5_1_ltm_schema.py` covering
  migration 009 shape (idempotent ALTER + partial indexes), the
  shared helper supplies every required NOT NULL column,
  `observe_outcome` and `observe_hypothesis_evidence` both route
  through the helper, and the healthcheck probe behaviour on
  present/missing/absent-table scenarios.

### Changed

- Both `observe_outcome` (0.4.2) and `observe_hypothesis_evidence`
  (0.5.4) `mem=None` fallback paths now route through
  `_ltm_fallback_insert`. Existing callers see no API change.

### Fixed (codex review against 0.5.5 base)

- **Migration 009 could block startup on standalone deployments.**
  The original 009 unconditionally ran `ALTER TABLE
  nmem_long_term_memory`, but `SymbolGraph.connect()` runs migrations
  BEFORE the new `_healthcheck_schema_warnings` ever has a chance to
  surface a missing-table problem. On a standalone nmem-sym
  deployment (no nmem schema installed) the ALTER would raise
  `UndefinedTable` and block startup for features that don't even
  need LTM. Wrapped the ALTER and the two CREATE INDEX statements in
  a PostgreSQL `DO $$ ... $$` block that checks `to_regclass(...) IS
  NULL` first and exits cleanly when the table is absent — issuing
  a `RAISE NOTICE` so the operator can see it skipped, but not
  raising. Subsequent calls to `observe_outcome` /
  `observe_hypothesis_evidence` against the missing schema fail
  with a clear runtime symptom rather than at migration time.
  Regression test (`test_migration_guards_against_missing_ltm_table`)
  inspects the SQL string for `to_regclass`, the `IS NULL` check,
  and verifies the ALTER lives inside the guard block. Caught by
  codex peer review (P2).

### Coordination note

Deployments running 0.5.4 against nmem 0.7.0 should:

```bash
# Apply migration 009. The MigrationRunner picks it up on the next
# `await graph.connect()`; no manual SQL needed unless you want to
# preview the change first.
python -m nmem_sym.status --db-dsn <yours>
# A red "metadata column is MISSING" warning before the upgrade
# becomes an empty schema_warnings list after.
```

Deployments that worked around bug 1 inline with direct DDL (as
emergent-gravity did) can leave the column in place — migration 009
is `IF NOT EXISTS` and won't conflict.

## [0.5.5] — 2026-06-07

**Theme: Unified config (tiered) + artefact-driven polish.** Two
shipments fused into one release: the planned unified-config work
that lets drivers and tests control subsystem configuration through
`BridgeConfig` instead of `os.environ`, plus three follow-up fixes
driven by the emergent-gravity deployment artefact bundle.

### Added

- **Three-tier `BridgeConfig`** ([bridge.py](src/nmem_sym/bridge.py)):
  - **Tier 1** — the original 8 bridge-behaviour flags, unchanged.
  - **Tier 2** — 17 typed fields for subsystem on/off and hot-path
    tuning knobs (`drives_enabled`, `schemas_enabled`,
    `hypothesis_min_hops`, `prediction_grounding_similarity`, etc.).
    Default `None` = inherit from env var; non-`None` overrides at
    bridge init.
  - **Tier 3** — `overrides: dict[str, Any]` escape hatch for the
    long-tail tuning constants we haven't typed yet
    (`EMOTION_AROUSAL_WEIGHT_*`, `SELF_MODEL_*_THRESHOLD`, etc.).
    Unknown keys are still applied (forward-compat) but logged at
    warning level so typos surface.
- **`SymbolBridge.effective_config()`** — returns the resolved
  overrides that actually took effect. Surfaced in `healthcheck()`
  as `applied_overrides`.
- **`_apply_config_overrides()`** at module level applies `BridgeConfig`
  values to module-level `nmem_sym.config` BEFORE any subsystem
  reads it. Single-bridge-per-process — multi-tenant support
  remains out of scope until 0.6.0.
- **`NMEM_SYM_SELF_MODEL_CLUSTER_MIN_OUTCOME_NODES`** env var
  (default 20) — minimum resolved-prediction count before
  concept-cluster aggregation uses the primary source. Below this,
  falls back to the top-N grounded nodes.
- **`NMEM_SYM_SELF_MODEL_CLUSTER_FALLBACK_TOP_N`** env var (default
  200) — fallback corpus size when the primary source is too sparse.
- **`stats['concept_cluster_source']`** — `'resolved_predictions'`,
  `'top_grounded_fallback'`, or `'error'`. Lets operators see which
  path produced the snapshot's concept clusters.
- **Coverage-density path** in `derive_assessments` for concept
  clusters — produces "I have dense knowledge about X" assessments
  from cluster size + groundedness, so the fallback path works
  even without resolved predictions.
- **`edge_distribution.by_type`** + **`other_types`** in
  `bridge.healthcheck()` — top 25 edge types by frequency plus a
  breakdown of everything that escaped the seven categorised groups.
- **15 unit tests** in `tests/test_unified_config.py` covering
  `BridgeConfig` shape, override application, `effective_config`,
  and bridge-init ordering.
- **8 unit tests** in `tests/test_artefact_followups.py` covering
  concept-cluster fallback path selection, coverage-density
  assessments on fallback, hole-bridge SQL shape, hit_rate
  exclusion + legacy fallback, edge-type breakdown, status warning
  for high `other` share.

### Changed

- **`_hypothesize_holes`** ([dreamstate.py](src/nmem_sym/dreamstate.py))
  now writes `surprise_level='low'` and a mechanism string
  identifying the hypothesis as a structural pointer. Previously
  hole-bridge hypotheses had NULL on all 0.5.x columns and dragged
  hit_rate down toward zero on every deployment running dreamstate.
- **`hypothesis_stats`** ([hypothesis.py](src/nmem_sym/hypothesis.py))
  now computes `hit_rate` over the *gradable* subset
  (`surprise_level IS DISTINCT FROM 'low'`). Reports new
  `gradable` and `grounded_gradable` counts alongside the legacy
  `total`. Falls back to the legacy whole-population calculation
  when the `surprise_level` column doesn't exist (very old DBs).
- **`status.py`** fires a new warning when the `other` edge-type
  share exceeds 10% on a graph of ≥200 edges, naming the top 5
  uncategorised types so operators can decide whether to add them
  to a category in `config.py` or audit them for noise.

### Fixed (codex review against 0.5.4 base)

- **Self-model hit_rate calculation was duplicated and bypassed the
  follow-up 2 fix.**
  [`self_model.collect_stats()`](src/nmem_sym/self_model.py) computed
  its own `stats['hypotheses']['hit_rate'] = grounded / total`,
  ignoring the `surprise_level` filter that
  `hypothesis.hypothesis_stats()` was updated to apply. Result:
  whatever the public stats helper reported, the snapshot fed to the
  appraiser still saw the misleading low rate dragged down by
  hole-bridge structural pointers — exactly the situation follow-up
  2 was supposed to resolve, undone by a duplicate calculation
  elsewhere in the package. The self-model now runs the same
  gradable-subset query as the public helper, with the same
  defensive fallback for older DBs missing the `surprise_level`
  column. Two regression tests
  (`test_self_model_hit_rate_excludes_surprise_low` and
  `test_self_model_hit_rate_falls_back_on_missing_column`) inspect
  the resulting stats dict; the pre-fix code would have failed both.
  Caught by codex peer review (P2).

### Out of scope (deferred)

- **Full multi-tenant** (two bridges with different configs in one
  process) → 0.6.0 via contextvars.
- **Typed fields for the remaining ~40 env vars** → opportunistic.
- **Emotion EWMA fixes** — likely never needed; deployment data
  shows the cascade healed it ("bored" steady state).
- **Analogy threshold tuning** — still corpus-bound; re-evaluate
  once schemas accumulate past the 30–50 distinct-signature floor.
- **Separate critic LLM** → 0.6.0+.

## [0.5.4] — 2026-06-07

**Theme: Hypothesis grounding feedback loop.** Closes the gap the
audit flagged: until 0.5.4, `update_hypothesis_status` existed but
nothing in the package ever called it, so every hypothesis stayed
`'speculative'` until the 30-day TTL archival. 0.5.4 closes the
loop with both explicit grading helpers (mirroring the 0.4.2
prediction helpers) and a dreamstate auto-grounding step that
matches pending hypotheses to LTM evidence.

### Added

- **Three new helpers on `SymbolGraph`**:
  - `await graph.confirm_hypothesis(hypothesis_id, evidence=None)`
    — explicit grading. Sets `status='grounded'`, applies LTP to
    the hypothesis's path edges, records `evidence` LTM ids in
    `grounded_by`.
  - `await graph.refute_hypothesis(hypothesis_id, evidence=None)`
    — explicit grading. Sets `status='disputed'`, applies LTD.
  - `await graph.observe_hypothesis_evidence(hypothesis_id, description, mem=None)`
    — writes an LTM entry tagged with `metadata.hypothesis_id` so
    the dreamstate auto-grounder finds it. Uses `mem.ltm.save()`
    when `mem` is provided, raw INSERT otherwise. Same shape as
    `observe_outcome` for predictions.
- **`auto_ground_hypotheses(pool, embedder)`** ([hypothesis.py](src/nmem_sym/hypothesis.py))
  — new function that scans pending hypotheses older than
  `MIN_AGE_HOURS`, embeds the description, searches LTM for matches
  above the configured cosine threshold, confirms on hit. Does NOT
  auto-refute on absence (too aggressive — hosts that need
  refutation use `refute_hypothesis` explicitly).
- **Dreamstate Step 8.5**: runs `auto_ground_hypotheses` before the
  existing Step 9 TTL archival so newly-grounded hypotheses survive
  the sweep. Gated by `NMEM_SYM_HYPOTHESIS_AUTO_GROUND` (default on).
  Failures are isolated per-row.
- **`HypothesisGroundingStats`** dataclass: per-cycle outcomes
  (`checked`, `confirmed`, `skipped_no_evidence`, `ltp_edges_applied`).
- **`DreamstateStats.hypotheses_grounded`** — new field surfacing
  the per-cycle confirmation count.
- **Four env vars**:
  - `NMEM_SYM_HYPOTHESIS_AUTO_GROUND=1` — enable the dreamstate
    auto-grounding step.
  - `NMEM_SYM_HYPOTHESIS_GROUNDING_SIMILARITY=0.6` — cosine threshold
    for LTM matches.
  - `NMEM_SYM_HYPOTHESIS_GROUNDING_MIN_AGE_HOURS=24` — minimum age
    before a hypothesis is considered. Gives external observation a
    chance to land first.
  - `NMEM_SYM_HYPOTHESIS_GROUNDING_TTL_HOURS=168` (7 days) — stop
    searching for evidence past this window. The 30-day archival
    still applies.
- **New "Closing the hypothesis loop" section** in
  `bringing-the-system-online.md` mirroring the existing "Closing
  the prediction loop" section.
- **11 unit tests** in `tests/test_hypothesis_grounding.py`.
  Cover confirm + LTP, defensive handling of missing path_edges,
  refute + LTD, observe-writes-LTM-with-hypothesis-id, observe uses
  mem.ltm.save when provided, auto-grounding confirms matches,
  auto-grounding leaves speculative on no evidence (critical: no
  auto-refute), skips empty descriptions, no-pending returns zero,
  single-row failure isolation.

### Changed

- **`status.py` healthcheck warning rule** for "hypotheses: N
  total, 0 grounded" is now context-aware. Pre-0.5.4 it said
  "deferred to 0.5.0" — which was stale once the feature shipped.
  New rule fires different messages depending on whether
  `HYPOTHESIS_AUTO_GROUND` is enabled (suggesting
  `observe_hypothesis_evidence` calls or threshold tuning when on,
  suggesting enabling the flag when off).

### Fixed (codex review against 0.5.3 base)

- **`observe_hypothesis_evidence` could auto-confirm refuting
  observations.** The 0.5.4 helper's docstring originally said the
  host "may confirm or refute" with it, but the auto-grounder uses
  embedding similarity which does NOT capture negation — "metformin
  reduces hepatic output" and "metformin does NOT reduce hepatic
  output" embed similarly, so a refuting observation would have
  triggered `status='grounded'` and applied LTP to the hypothesis's
  path. Fix: added `supports: bool = True` parameter to the helper,
  persisted as `metadata.supports` in the LTM row, and added a
  metadata containment filter to the auto-grounder's LTM query
  excluding rows tagged `supports=false`. The helper's docstring
  now explicitly directs hosts that want to apply refutation
  feedback to call `refute_hypothesis` after writing the evidence.
  Two regression tests (`test_supports_false_evidence_is_excluded`
  inspects the SQL the auto-grounder issues;
  `test_observe_records_supports_metadata` round-trips the marker).
  Caught by codex peer review (P2).

### Out of scope (deferred)

- **nmem-side hypothesis observation events** (nmem emits when
  consolidation surfaces content matching a hypothesis path) →
  0.6.0; genuinely cross-package work.
- **Emotion behaviour fixes** → 0.5.5+ if substrate-cascade data
  still shows lock-in.
- **Analogy threshold / schema enrichment** → 0.5.5+ when schemas
  accumulate.
- **Unified config** → opportunistic.
- **Separate critic LLM** → 0.6.0+; re-evaluate after auto-grounded
  hypotheses produce confirmed/disputed ratio data.

## [0.5.3] — 2026-06-07

**Theme: Completing the substrate fix before the batched re-extraction.**
Downstream consumers confirmed they're deferring the vLLM
reprocessing until all nmem-sym substrate changes are in. 0.5.3
lands two final substrate-affecting items so the one-shot
reprocess produces the richest possible graph.

### Added

- **`pass2_enrich_triples`** ([extract.py](src/nmem_sym/extract.py)) —
  new function that revisits each `related_to` triple from the
  primary extraction pass with a focused single-triple LLM call.
  Allowed upgrade targets in preference order: CAUSAL (must supply
  mechanism), MECHANISM, STRUCTURAL. Reuses the same parse-side
  mechanism enforcement as 0.5.0 — causal upgrades without
  mechanism downgrade to `correlates_with`. Shares the 0.5.0.1/2
  `_extract_semaphores` so it doesn't saturate the backend
  independently. Defensive throughout: unknown edge types,
  malformed JSON, and network failures all keep the original
  `related_to` rather than dropping the triple.
- **`PASS2_ENRICH_PROMPT`** template documenting the upgrade
  contract for the LLM, including the explicit "fall back to
  `related_to` when in doubt" instruction.
- **`_extract_one` invokes pass-2** after the primary pass when
  `EXTRACTION_PASS2_ENRICH` is on. Default off — doubles per-entry
  LLM cost on `related_to`-heavy entries but produces a
  substantially richer substrate. Opt-in for the one-shot
  re-extraction window where the LLM bill is already committed.
- **13 unit tests** in `tests/test_pass2_enrichment.py`. Cover
  upgrade success, no-upgrade preservation, causal-without-mechanism
  downgrade, no-LLM-when-no-related_to, unknown-edge-type defensive
  keep, malformed JSON defensive keep, network failure defensive
  keep, mixed-triple selective upgrade, grounding default change,
  env-var override, and the env-var gating on `_extract_one`.

### Changed

- **`NMEM_SYM_PREDICTION_GROUNDING_SIMILARITY` default lowered from
  0.7 to 0.6.** The inherited 0.7 was conservative; D2's
  observation-style content showed it starving valid matches. 0.4.4
  confirmed predictions actually persist, so we have real grounding
  rates to tune against now. **Deployments that set the env var
  explicitly are unaffected.** Deployments relying on the default
  should expect a higher grounding hit rate on observation-style
  outcomes (with a correspondingly small chance of admitting a less
  precise match).

### Out of scope (deferred)

- **Emotion behaviour fixes** → 0.5.4+ if deployment data still
  shows lock-in after the substrate cascade fully propagates.
- **Analogy corpus-aware threshold / schema enrichment** → 0.5.4+,
  corpus-bound (needs schemas to accumulate past the 30–50
  collision floor).
- **Hypothesis grounding feedback loop** → 0.6.0; needs nmem-side
  observation work.
- **Separate critic LLM for plausibility scoring** → 0.6.0+;
  re-evaluate after 0.5.1 surprise_level data is in.
- **Unified config** → opportunistic.

### Coordination note

After 0.5.3, the recommended one-shot re-extraction setup is:

```bash
export NMEM_SYM_EXTRACTION_BIAS_CAUSAL=1      # 0.5.0 default
export NMEM_SYM_EXTRACTION_REQUIRE_MECHANISM=1 # 0.5.0 default
export NMEM_SYM_EXTRACTION_PASS2_ENRICH=1     # NEW in 0.5.3 — worth the doubled cost on this one pass
python -m nmem_sym.extract --all --domain "<your domain>"
```

After re-extraction, the substrate cascade produces all subsequent
graph activity at the new quality bar — no need to keep
`PASS2_ENRICH=1` for steady-state extraction unless you want to.

## [0.5.2] — 2026-06-07

**Theme: Self-model concept-cluster aggregation.** Adds a domain-
meaningful self-assessment path alongside the existing node-type
aggregation. Builds on the 0.5.0+0.5.1 substrate — better embedding
distribution makes clusters meaningful in ways they wouldn't have
been on the pre-0.5.0 topological substrate.

### Why this is 0.5.2 (and not emotion / analogy)

The v0.5.x roadmap had three candidates. Deployment feedback under
0.5.0+0.4.4 showed emotion coming up in **approach mode** on first
boot, suggesting the substrate cascade was already healing the
appraiser without code changes — touching emotion now risks
breaking the recovery. Analogy=0 remains corpus-bound (the
30-50-schemas collision floor from session B). That left self-model
concept-cluster aggregation, which sessions B + C both flagged as
the remaining user-visible gap: the existing aggregation by
`node_type` produces "dense knowledge about concept" — true of every
working graph, useless for operators.

### Added

- **`cluster_concept_nodes(pool, node_ids, cutoff, min_cluster_size)`**
  ([self_model.py](src/nmem_sym/self_model.py)). Hierarchical
  agglomerative clustering (scipy, cosine distance, average linkage)
  over the embeddings of nodes referenced in resolved predictions.
  Returns clusters of at least `min_cluster_size` (default 3),
  labelled by the most-grounded member node. Hard ceiling of 2000
  nodes guards against O(n²) memory on runaway prediction sets;
  scipy is lazy-imported so plain extraction paths don't pull it in.
- **`_concept_cluster_accuracy(pool, clusters)`**. Aggregates
  `symbol_predictions` outcomes (confirmed / refuted / expired /
  total / accuracy) per cluster.
- **`stats['concept_clusters']`** section in `collect_stats`. Bucket
  the same resolved-prediction outcome nodes by embedding cluster
  instead of `node_type`. Computed once per snapshot, skipped
  entirely when `NMEM_SYM_SELF_MODEL_CONCEPT_CLUSTERS=0`.
- **Concept-cluster path in `derive_assessments`** producing
  capability/limitation `SelfAssessment`s with domain-meaningful
  labels like "I'm good at predicting black hole thermodynamics
  outcomes" rather than "I'm good at predicting concept outcomes".
  Same threshold logic as the existing node-type path. Self-prefixed
  cluster labels (the self-model talking about itself) are skipped.
- **Three new env vars** (defaults):
  - `NMEM_SYM_SELF_MODEL_CONCEPT_CLUSTERS=1` — enable the feature
  - `NMEM_SYM_SELF_MODEL_CLUSTER_CUTOFF=0.3` — cosine-distance cutoff
  - `NMEM_SYM_SELF_MODEL_CLUSTER_MIN_SIZE=3` — singleton filter
- **10 unit tests** in `tests/test_self_model_concept_clusters.py`.
  Cover clustering correctness on a 3-separated-groups fixture,
  singleton dropping, most-grounded-label selection, accuracy
  aggregation per cluster, both `derive_assessments` paths firing
  together, low-total skip, self-prefixed skip, and the env-var
  disable bypass.

### Changed

- `derive_assessments` runs the existing node-type path **and** the
  new concept-cluster path. The two paths are additive — node-type
  remains a coarse safety net for early-stage graphs where embedding
  clustering is unstable.
- `collect_stats` returns the same shape as 0.5.1 plus a new
  `concept_clusters` key. Existing consumers that don't read
  `concept_clusters` are unaffected.

### Fixed (codex review against 0.5.1 base)

- **Concept-cluster self-assessments are now actually linked back into
  the graph.** Concept-cluster assessments set `domain` to a cluster
  label like "black hole thermodynamics" (a node *label*), but the
  existing edge-creation upsert at
  [self_model.py:728-733](src/nmem_sym/self_model.py) looked the
  central node up via `WHERE node_type = $1` — which misses entirely
  for cluster labels, since they're not node_types. The new
  self-assessment node would be inserted without its
  `self_capable_of`/`self_limited_by` edge to the concept cluster,
  making the new behaviour essentially invisible in queries.
  `cluster_concept_nodes` now records the most-grounded member's id
  as `central_node_id`, the cluster path puts it in the
  assessment's evidence, and the upsert path looks the central node
  up by id first (falling back to the legacy node_type lookup for
  the existing path). Two regression tests
  (`TestCentralNodeEdgeWiring::test_cluster_path_links_via_central_node_id`,
  `::test_legacy_node_type_path_still_works`) inspect the actual
  SQL the upsert issues — they can't be silenced by FakePool stubs.
  Caught by codex peer review (P2).

### Out of scope (deferred)

- **Emotion behaviour fixes** → 0.5.3 if deployment data still shows
  lock-in after 0.5.0+0.5.1+0.5.2 propagate.
- **Analogy corpus-aware threshold / schema enrichment** → 0.5.3 or
  later, once schemas accumulate past the 30–50 collision floor.
- **Hypothesis grounding feedback loop** → 0.6.0; needs nmem-side work.

## [0.5.1] — 2026-06-07

**Theme: Hypothesis-layer rework.** Builds on the 0.5.0 substrate fix.
The hypothesis generator becomes a path-conditioned speculator that
produces testable claims with mechanism + test + surprise_level, rather
than a path validator that narrates the graph. Per
`docs/0.5.1-implementation-plan.md`, deliberately sequenced after 0.5.0
because hypothesis-layer fixes only matter once the substrate has
mechanism-bearing content to traverse.

### Why this comes after 0.5.0

The pre-0.5.1 pipeline asked the LLM "is there a plausible direct
relationship between A and B?" given a path through the graph. The
LLM ratified the path, novelty was scored by graph underexploration,
and the LLM's own ratification doubled as plausibility — a
self-confirmation loop. D2 + D3 + D4 + the code-level audit all
identified this as the single most user-visible behaviour problem,
with D3 framing it most clearly: "path validator, not physics
speculator."

D4's distribution data made it clear that fixing only the
path-sampler (the originally-planned 0.5.0) would just starve
output — the substrate was 98.5% topological. 0.5.0 reshaped the
substrate; 0.5.1 reshapes the consumer.

### Added

- **`migrations/008_hypothesis_context.sql`**: six new nullable
  columns on `symbol_hypotheses` — `seed_query`, `seed_node_ids`
  (JSONB), `domain_context`, `mechanism`, `test_description`,
  `surprise_level`. Partial index on `surprise_level` IN
  ('moderate','high') for the dreamstate filter. Idempotent ADD
  COLUMN IF NOT EXISTS; existing rows keep their NULLs.
- **`HYPOTHESIS_EDGE_TYPE_WEIGHTS`** ([config.py](src/nmem_sym/config.py))
  — per-edge-type weights used by the rewritten novelty score and
  by the all-associative path rejection. Causal/mechanism = 1.0,
  structural/temporal = 0.5, associative = 0.2, others = 0.7. The
  weights table is constructed at module load from the 0.5.0
  category frozensets.
- **`NMEM_SYM_HYPOTHESIS_MIN_HOPS`** env var (default `3`). The
  pre-0.5.1 constant existed but was ignored — the floor was
  hardcoded `< 2`. Now the constant is read; the default bump
  rejects 2-hop "A and B share a common neighbour" paths that are
  trivially true in dense graphs.
- **`NMEM_SYM_HYPOTHESIS_HUB_DEGREE_PERCENTILE`** env var
  (default `99`). Top 1% of nodes by degree are excluded as path
  intermediates. Endpoints can still be hubs (we want hypotheses
  about them); only intermediates are filtered. Set to `100` to
  disable. Closes D2's `experiment`-node-at-29%-of-edges pathology.
- **`NMEM_SYM_HYPOTHESIS_HUB_MIN_GRAPH_SIZE`** env var (default
  `200`). The hub filter is skipped on graphs smaller than this —
  every node looks like a hub when there aren't many of them.
- **New fields on `HypothesisCandidate`** — `seed_query`,
  `seed_node_ids`, `domain`, `mechanism`, `test_description`,
  `surprise_level`. Threaded from the `ActivationResult` and from
  `SymbolGraph.domain` through every API entry point.
- **`min_surprise` parameter on `generate_hypotheses`**. Accepts
  `"low"` (no filter), `"moderate"` (drop low), or `"high"` (drop
  low + moderate). The Dreamstate scheduler passes `"moderate"`
  by default — see Changed.
- **14 new unit tests** in `tests/test_hypothesis_rework.py`. Cover
  prompt template, hop floor, hub filter, edge-type weighting,
  all-associative rejection, storage of context columns, and the
  surprise filter end-to-end with a stubbed LLM.

### Changed

- **`PLAUSIBILITY_PROMPT` ([hypothesis.py](src/nmem_sym/hypothesis.py))**
  rewritten from "rate this path's plausibility" to "propose a
  testable claim with mechanism + test + surprise level given this
  path as evidence." The five-field structured response is parsed
  and stored. The legacy `description` field is synthesised from
  `hypothesis + mechanism` so existing search-augment / viz readers
  keep working without schema awareness.
- **`find_novel_paths`** now applies the hub-degree filter, reads
  `config.HYPOTHESIS_MIN_HOPS`, and rejects paths composed entirely
  of associative edges before they reach LLM scoring.
- **`_score_novelty`** folds path-quality (mean edge-type weight)
  into the novelty score as a 25% component. A path through
  `causes` outscores a path through `related_to` even when LTP and
  traversal counts are comparable.
- **`DreamstateScheduler.__init__`** accepts `domain=` and threads
  it into `generate_hypotheses`. `SymbolGraph.start_dreamstate` /
  `dreamstate_once` / `dreamstate_session` pass `self.domain`.
- **Dreamstate's `min_plausibility=0.0` override removed.** The
  pre-0.5.1 override (at `dreamstate.py:425-436`) made the 0.5
  plausibility default decorative. Replaced with
  `min_surprise="moderate"` — the rewritten prompt's surprise_level
  field is self-rated by the LLM, so "low" outputs (the LLM
  acknowledging it just narrated the path) are dropped at storage
  time. Plausibility threshold falls back to its default 0.5.

### Removed

- **`HYPOTHESIS_AUTO_GENERATE`** config constant. Dead toggle since
  0.3.0 — defined but never read. The rewritten prompt makes
  per-`activate()` generation expensive enough that "always on" is
  the wrong default anyway. Callers that referenced it will now
  `AttributeError` loudly rather than silently no-op.

### Fixed (codex review against 0.5.0.2 base)

- **Hub cutoff query was off-by-design**
  ([hypothesis.py:_compute_hub_node_ids](src/nmem_sym/hypothesis.py)).
  The pre-fix query was `SELECT COUNT(*) AS degree FROM symbol_edges
  GROUP BY id`, where `id` is the `symbol_edges` row PK — so every row
  had degree=1, the `percentile_cont` over a column of 1s was 1, and
  the next query marked every node with any edge as a hub.
  `find_novel_paths` then rejected essentially every multi-hop path
  because every intermediate had at least one edge — the default
  configuration would produce zero hypotheses on any non-trivial
  graph. Now both queries share the same UNION-ALL per-node-degree
  shape so the cutoff matches the population it filters. Added a
  belt-and-braces bail-out when cutoff ≤ 1 (leaf-dominated graph).
  Caught by codex peer review (P1).
- **`schema.sql` out of sync with migration 008**. The canonical
  fresh-install path didn't include the new `seed_query` /
  `seed_node_ids` / `domain_context` / `mechanism` /
  `test_description` / `surprise_level` columns — manual installs
  would hit `column "seed_query" does not exist` on the first
  `store_hypotheses` call. Now the canonical schema declares them
  alongside the same partial index migration 008 creates.
  Caught by codex peer review (P2).
- **Three regression tests** added in
  `tests/test_hypothesis_rework.py::TestHubCutoffSqlShape` and
  `::TestSchemaInSyncWithInsert`. They inspect SQL string shape and
  file contents — they can't be silenced by FakePool stubs (which is
  how the original tests passed despite the bugs).

### Out of scope (deferred)

- **Hypothesis grounding feedback loop** (nmem-side observation
  triggers `update_hypothesis_status`) → 0.6.0; needs nmem-side work.
- **Separate critic LLM for plausibility scoring** → re-evaluate
  after 0.5.1's surprise_level field has produced some data; the
  new prompt may have made it unnecessary.
- **Emotion / self-model / analogy items** from the v0.5.x roadmap
  — assess after 0.5.0 + 0.5.1 have propagated through downstream
  deployments and the substrate-health signals have updated.

## [0.5.0.2] — 2026-06-07

**Theme: Codex peer-review patch on 0.5.0.1.** One P2 finding on the
concurrency guard, fixed before 0.5.0.1 was published.

### Fixed

- **Per-event-loop semaphore in `extract.py`.** 0.5.0.1's
  `_extract_semaphore` was a single module-level `asyncio.Semaphore`,
  which Python binds to the first event loop it's awaited under.
  Subsequent extraction calls from a different loop in the same
  process (test runners that create fresh per-case loops, repeated
  `asyncio.run()` jobs, daemons that restart their main loop) would
  raise `RuntimeError: Semaphore is bound to a different event loop`
  before any work happened — silently breaking the very burst-burden
  scenarios 0.5.0.1 was meant to protect. Replaced with a
  `WeakKeyDictionary[loop → Semaphore]` so each loop gets its own
  semaphore; entries drop when the loop is garbage-collected.
  Caught by codex review against 0.5.0 base. Regression test
  (`test_semaphore_is_per_event_loop`) calls `asyncio.run` twice and
  asserts each invocation gets a distinct Semaphore object — the
  pre-fix code raised here.

## [0.5.0.1] — 2026-06-07

**Theme: Production polish from first-deployment feedback.** Three small
items driven by a downstream deployment report on the 0.5.0 release —
no behaviour changes beyond the requested concurrency knob, the
observed_by prompt tweak, and the related_to-flood warning.

### Added

- **`NMEM_SYM_EXTRACT_MAX_PARALLEL`** env var (default `8`).
  Module-level asyncio.Semaphore in extract.py bounds the number of
  in-flight LLM requests across all `extract_triples_llm` callers
  (drive intent, ltm.saved hook, manual triggers). The post-0.5.0
  prompt is heavier (5-tier taxonomy + causal addendum), so bursty
  parallel workloads were reliably blowing up backend connection
  pools with "All connection attempts failed". Set to `0` to disable
  the cap entirely.
- **`observed_by` guidance in `EXTRACTION_PROMPT_CAUSAL_BIAS`.**
  Deployment report flagged that observation-style content like
  "qm_exp_42 produced fitness=0.99" was being extracted as
  `correlates_with` when `observed_by` is the better fit. Prompt now
  has an explicit Special case for observation/event records with
  two examples, plus a reservation note for when correlates_with is
  preferred.
- **`bridge.healthcheck()` edge-type distribution** by category
  (causal / mechanism / structural / temporal / associative /
  self_model / procedural / other / total). Computed from a single
  `SELECT edge_type, COUNT(*) GROUP BY edge_type` query — cheap on
  any reasonable graph.
- **`python -m nmem_sym.status` warnings for substrate starvation**:
  - Fires when associative share > 30% on a graph of ≥200 edges.
    Points at `NMEM_SYM_EXTRACTION_BIAS_CAUSAL=1` and the 0.5.0 plan.
  - Fires when causal share < 5% on a graph of ≥1000 edges. The
    warning explicitly notes this may be the corpus being observational
    by nature (and the prompt working as designed), not a bug.

### Tests

- Six new unit tests covering: semaphore concurrency cap, semaphore
  disabled at 0, observed_by guidance in rendered prompt, related_to
  warning fires on starved substrate, low-causal warning, and the
  "small graph" suppression case. Total 15 unit tests + 2 integration
  tests skipped without `NMEM_SYM_VLLM_0`.

## [0.5.0] — 2026-06-07

**Theme: Extraction substrate fix.** Reframes the cognitive-behaviour
work to fix the root cause rather than the symptom. The originally-
planned 0.5.0 (hypothesis generator rework) is now
[0.5.1](docs/0.5.1-implementation-plan.md), sequenced after this lands
and downstream consumers verify the edge-type distribution actually
shifted.

### Why this comes first

D4's measurement was the keystone: 98.5% of edges in their gravity-
search graph were topological (`related_to`, `co_activates`,
`instance_of`, `part_of`), <1% causal. This is not a property of the
corpus — it's the output of an extraction prompt that lists all edge
types in a flat block and lets the LLM pick whichever is easiest
(invariably `related_to` as the catch-all fallback). Both hypothesis
generation and prediction read this same substrate; fixing the
hypothesis path-sampler without first fixing the edge-type
distribution would just reject 98%+ of paths and produce nothing.
The substrate has to be fixed at extraction time.

See `docs/0.5.0-implementation-plan.md` for the full rationale and
plan.

### Added

- **Structured edge-type taxonomy in `config.py`**
  ([config.py:247–321](src/nmem_sym/config.py)). The flat
  `DEFAULT_EDGE_TYPES` frozenset became seven categorised frozensets
  — `CAUSAL_EDGE_TYPES`, `MECHANISM_EDGE_TYPES`,
  `STRUCTURAL_EDGE_TYPES`, `TEMPORAL_EDGE_TYPES`,
  `ASSOCIATIVE_EDGE_TYPES`, `SELF_MODEL_EDGE_TYPES`,
  `PROCEDURAL_EDGE_TYPES`. `DEFAULT_EDGE_TYPES` is now the union of
  all seven, so the available edges are unchanged; the categorisation
  is additive. The existing `CAUSAL_EDGE_TYPES` at
  `extract.py:87` moved to config so all subsystems share one source
  of truth (used by 0.5.1's hypothesis edge weighting,
  `bridge.healthcheck()` warnings, drives pressure map).
- **`EXTRACTION_PROMPT_CAUSAL_BIAS`** ([extract.py](src/nmem_sym/extract.py))
  — new prompt with explicit preference order: CAUSAL > MECHANISM >
  STRUCTURAL > TEMPORAL > ASSOCIATIVE. `related_to` is documented as
  LAST RESORT, with the LLM instructed to re-read the text if it
  finds itself using `related_to` for more than a small minority of
  triples.
- **`NMEM_SYM_EXTRACTION_BIAS_CAUSAL`** env var (default `1`).
  Selects the new prompt; set to `0` to reproduce pre-0.5.0
  behaviour bit-for-bit (for benchmark continuity).
- **`NMEM_SYM_EXTRACTION_REQUIRE_MECHANISM`** env var (default `1`).
  When set, a causal triple returned without a mechanism field (or
  with an empty/whitespace mechanism) is downgraded to
  `correlates_with` at parse time. Protects against the LLM
  satisfying the causal-bias prompt with unsupported claims.
- **`NMEM_SYM_EXTRACTION_PASS2_ENRICH`** env var (default `0`).
  Reserved for the optional pass-2 enrichment that revisits
  `related_to` triples and tries to upgrade them; the implementation
  is deferred to a follow-up release. The flag is reserved so
  deployments can prepare.
- **`tests/test_extraction_substrate.py`** — 11-test acceptance
  module: 9 unit-level tests (prompt rendering, taxonomy disjointness,
  mechanism downgrade behaviour, LLM-failure tuple return) that
  always run, plus 2 integration tests (skipped without
  `NMEM_SYM_VLLM_0`) that assert causal share ≥ 15% and 100%
  mechanism coverage on a fixed mechanism-rich text excerpt. The
  integration tests are the gate that proves the prompt rewrite
  actually moves the substrate distribution on real content.

### Changed

- `CAUSAL_EXTRACTION_ADDENDUM` ([extract.py](src/nmem_sym/extract.py))
  no longer treats `mechanism` as optional. The addendum now states
  it is REQUIRED and instructs the LLM to fall back to
  `correlates_with` or other mechanism/structural edges when the
  text doesn't support a mechanism. Backed by the parse-side
  downgrade for cases where the LLM ignores the instruction.

### Fixed

- **Migration 007: guarantee `symbol_edges.somatic_marker` exists on every deployment.**
  The column was added during an earlier somatic-marker feature, but as an
  in-place `ALTER TABLE ... ADD COLUMN IF NOT EXISTS` inside
  `001_initial_schema.sql` rather than as a separate numbered migration.
  Bootstrap mode marks 001 as applied if the tables it creates already
  exist, so databases bootstrapped before that ALTER landed never received
  the column. `activation.py` selects `e.somatic_marker` unconditionally
  ([activation.py:135, 153](src/nmem_sym/activation.py)), so affected
  deployments would fail every `graph.activate()` call with
  `UndefinedColumn`. Migration 007 ships the ALTER as its own file so the
  runner applies it on every existing DB regardless of bootstrap state.
  Idempotent (`ADD COLUMN IF NOT EXISTS`); safe on DBs that already have
  the column. Caught by codex peer review against 0.4.4.

### Out of scope (deferred)

- Pass-2 enrichment for `related_to` upgrades — env var reserved but
  implementation deferred to follow-up.
- Hypothesis-layer rework (originally 0.5.0) — now
  [0.5.1](docs/0.5.1-implementation-plan.md); sequenced after this
  release lands and downstream verifies the substrate shift.
- Emotion, self-model, analogy, hypothesis grounding loop — see
  `docs/multi-deployment-synthesis.md` and the v0.5.x roadmap.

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
