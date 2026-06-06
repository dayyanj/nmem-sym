# nmem-sym cognitive behaviour audit

Findings from a focused audit of four observed problems across multiple
downstream deployments of `nmem-sym 0.4.1`:

1. The emotion system is "almost always in anxiety mode"
2. No analogies are being drawn
3. Self-assessment stays at baseline
4. Hypotheses feel "fundamental" rather than insightful

The audit is grounded in code reads with file paths and line numbers
throughout. Findings are organised so each can be picked up independently
by a nmem-focused session or by whoever owns the relevant subsystem.

Also includes a separate section on **driver API / documentation gaps**
that explain why these problems are hard to detect from outside the library.

---

## Cross-cutting root cause: plugins are never instantiated

Before getting into the four specific findings — there is a single
discovery that drives roughly half of the silent-output reports: of the
six "plugin" subsystems, **only one is ever instantiated by the package
itself**. Verified by grep:

| Plugin | Defined | Instantiated in source |
|---|---|---|
| `PredictionPlugin` | [`prediction.py:312`](../src/nmem_sym/prediction.py) | ✓ `api.py:404, 410, 435` (lazy, inside `graph.predict*` methods) |
| `AnalogyPlugin` | [`analogy.py:294`](../src/nmem_sym/analogy.py) | ✗ never |
| `SelfModelPlugin` | [`self_model.py:1212`](../src/nmem_sym/self_model.py) | ✗ never |
| `SchemaInductionPlugin` | [`schema_induction.py:390`](../src/nmem_sym/schema_induction.py) | ✗ never |
| `ProceduralPlugin` | [`procedural.py:1096`](../src/nmem_sym/procedural.py) | ✗ never |
| `GoalPlugin` | [`goals.py:616`](../src/nmem_sym/goals.py) | ✗ never |

The implication is that *every* env-var-gated subsystem
(`NMEM_SYM_ANALOGY_ENABLED=1`, `NMEM_SYM_SCHEMAS_ENABLED=1`,
`NMEM_SYM_SELF_MODEL_ENABLED=1`, `NMEM_SYM_PROCEDURES_ENABLED=1`,
`NMEM_SYM_GOALS_ENABLED=1`) is silently dead unless the driver also:

1. Imports the plugin class,
2. Instantiates it,
3. Calls `await plugin.setup()` if defined,
4. Calls `plugin.register_dreamstate(bridge)`.

None of the integration docs say this. The env vars only gate the
plugin's *internal* logic — they do nothing about plugin instantiation
itself. A driver setting `NMEM_SYM_ANALOGY_ENABLED=1` and seeing
`analogies=on` in the bridge log will still get zero rows in
`symbol_analogies`, because the plugin object that reads that flag was
never created.

This is the biggest single source of "I enabled it but nothing happens"
reports. **Recommend fixing this in the next release** (proposed
approach in the driver-API gap section below).

---

## Finding 1 — Emotion system locks into anxiety via feedback loop

The complaint is "almost always in anxiety mode." The system is not
biased toward anxiety by default, but it contains a positive feedback
loop that traps it there once any error occurs.

### Classification mechanism

[`appraisal.py:290–337`](../src/nmem_sym/appraisal.py) — nearest-centre
scoring across 11 named emotion regions. Anxiety fires when **all
three** of these match:

- arousal ∈ [0.6, 1.0]
- valence ∈ [-1.0, -0.2]
- dominance ∈ [0.0, 0.4]

Anxiety is not a default fallback. The fallback when no region scores
above 0 is `"neutral"` ([`appraisal.py:299-300`](../src/nmem_sym/appraisal.py)).

Fresh-system state with defaults:
- arousal = 0.272 (below the 0.6 floor for anxiety, excitement, frustration)
- valence = +0.039 (slightly positive — anxiety needs negative)
- dominance = 0.35 (centre of anxiety's dominance range)

So the system *bootstraps* to neutral. The lock-in happens later.

### The feedback loop

1. Drive pressures accumulate passively over time. Once
   `drive_pressure_mean ≥ 0.6`, raw arousal climbs toward 0.4–0.5.
2. **First extraction error or sparse activation** pushes `error_rate`
   and `dead_end_rate` non-zero. Arousal jumps to ≥0.6. Valence drops
   negative (errors are subtracted in the valence formula at
   [`interoception.py:266–276`](../src/nmem_sym/interoception.py)).
3. System classifies as anxiety. Action tendency is `"avoid"`.
4. The "avoid" regulator
   ([`regulation.py:230–298`](../src/nmem_sym/regulation.py)) raises
   `threshold_scale ×= 1.3`. Fewer nodes activate.
5. Fewer activations → sparser traces → higher `dead_end_rate` (the
   reader at [`interoception.py:192–204`](../src/nmem_sym/interoception.py)
   averages `dead_end_ratio` from `activation_traces`).
6. Higher `dead_end_rate` → arousal stays elevated (the `0.15` weight
   from `EMOTION_AROUSAL_WEIGHT_DEAD_ENDS`).
7. Anxiety persists. Loop closes.

### Inertia compounds the problem

`EMOTION_INERTIA = 0.8` ([`config.py:236`](../src/nmem_sym/config.py))
means each tick only blends in 20% new information. Even if conditions
improve, recovery takes 10–15 ticks (~20–30 seconds at default 2s tick).
There is no fast-recovery path — no "reset on positive evidence,"
no asymmetry between rising and falling.

### Semantic bug in dead-end interpretation

When `activation_traces` is empty (pre-0.4.1 — fixed by the 0.4.1
TraceCollector wiring), `dead_end_rate = COALESCE(NULL, 0.0) = 0.0`.
The arousal formula treats `dead_end_rate = 0.0` as *good news* (no
exploration failures), reducing arousal. But it should mean "I haven't
been exploring → competence uncertainty pressure," which would
*increase* arousal in a healthy way that triggers exploration, not
hide it.

Now in 0.4.1 traces are written, so this specific case is resolved —
but the interpretation is still semantically backwards. If trace
persistence is disabled (`NMEM_SYM_TRACE_PERSIST=0`), the bug returns.

### Why curiosity / satisfaction don't help

Curiosity requires arousal ∈ [0.4, 0.9] AND valence > 0 AND
dominance ≥ 0.3 ([`appraisal.py:95–100`](../src/nmem_sym/appraisal.py)).
A fresh system has arousal too low (0.27); a stressed system has
valence negative. The window where curiosity is reachable is narrow
and gets shut by the very first extraction failure.

Satisfaction requires low arousal + positive valence + high dominance.
A system that just escaped anxiety has none of these — high inertia
keeps arousal elevated, dominance dropped during the failure cluster,
and valence takes time to recover.

### Recommendations for the nmem session

These are observations for whoever owns this — not implementation
decisions.

- **Add asymmetric EWMA**: fast decay (alpha ≈ 0.5) when raw arousal
  is *below* the current EWMA, slow rise (alpha = 0.2) when above.
  Lets the system recover quickly while still smoothing spikes.
- **Add a "satisfaction floor"**: when an activation cleanly succeeds
  (no dead ends, high path diversity, traversed myelinated edges),
  inject a small positive valence delta that bypasses the EWMA. Gives
  the system a way to *learn* it's doing well.
- **Don't raise thresholds when in avoid mode** while the cause was
  dead ends. That's the feedback loop. Either:
  (a) Adopt a different regulation strategy for dead-end-driven
      anxiety (lower thresholds to find more paths), or
  (b) Only raise thresholds when the cause was *errors* (not dead ends).
- **Bound the avoid duration**: time-decay the threshold scale back to
  1.0 over N minutes regardless of emotion state.
- **Reinterpret dead_end_rate=0**: when `COUNT(*) FROM activation_traces`
  in the last hour is below a threshold, treat as "insufficient
  evidence" rather than "all good." Possibly tie to a sample-count
  weight in the arousal formula.

---

## Finding 2 — Hypotheses are "fundamental" by construction

Three independent issues in
[`hypothesis.py`](../src/nmem_sym/hypothesis.py) and the prompt template
combine to guarantee mechanical output.

### Issue 2.1 — The prompt asks the wrong question

[`hypothesis.py:25–34`](../src/nmem_sym/hypothesis.py) — `PLAUSIBILITY_PROMPT`:

```
Path through the graph:
{path_description}

Question: Is there a plausible direct relationship between [{start_label}] and [{end_label}]?
Score the plausibility from 0.0 to 1.0.
```

The LLM is being asked to *ratify* the path it just read. It is not
being asked to propose anything beyond the literal contents of the
graph. The output is graph narration, not hypothesis generation.

A human hypothesis would answer "what would a domain expert *not*
expect?" The current prompt answers "is the traced path internally
coherent?" — to which the answer is almost always yes.

### Issue 2.2 — Minimum hop floor of 2 mathematically guarantees triviality

[`hypothesis.py:66`](../src/nmem_sym/hypothesis.py):

```python
if node.hop < 2 or len(node.path) < 3:
    continue
```

2 hops = exactly 3 nodes: A → X → B. This is by definition "A and B
share a common neighbour." In a dense graph, every pair has multiple
2-hop paths. The floor produces fundamental connections by
construction.

Note that [`config.HYPOTHESIS_MIN_HOPS = 2`](../src/nmem_sym/config.py)
exists but is *not* consulted by this line — the `< 2` is hardcoded.
Raising the constant alone wouldn't change behaviour.

### Issue 2.3 — Novelty is measured as graph underexploration, not surprise

[`hypothesis.py:139–170`](../src/nmem_sym/hypothesis.py) — novelty
formula combines (1 - avg_ltp), traversal sparsity, hop count, and a
myelination penalty. Rewards paths through fresh, lightly-traversed
edges.

This is "find edges the system hasn't worn in yet." It is not "find
connections a human would find surprising." A mechanically obvious
inference can have low LTP simply because it hasn't been queried yet.

### Other significant issues

- **Self-confirmation loop**: the same LLM that traces the path also
  scores its plausibility ([`hypothesis.py:200–277`](../src/nmem_sym/hypothesis.py)).
  Of course it says yes — it just produced internally coherent
  reasoning. No separate critic.
- **Domain context not passed**: `extract_triples_llm` passes
  `domain=` to its prompt; the hypothesis prompt doesn't.
  ([`extract.py:144`](../src/nmem_sym/extract.py) vs the hypothesis
  prompt template.) A healthcare graph and a physics graph get
  identical prompting and produce structurally identical output.
- **Dreamstate disables the plausibility filter entirely**:
  [`dreamstate.py:425–436`](../src/nmem_sym/dreamstate.py) passes
  `min_plausibility=0.0` to `generate_hypotheses`. The
  `HYPOTHESIS_MIN_PLAUSIBILITY = 0.5` default is essentially
  decorative for the main hypothesis-producing path.
- **Seed context not stored**: the original query that triggered the
  activation is never persisted alongside the hypothesis
  ([`hypothesis.py:282–305`](../src/nmem_sym/hypothesis.py)). Reviewers
  reading `symbol_hypotheses` can't judge "surprising relative to
  what?"
- **No grounding feedback**: `update_hypothesis_status` exists but
  nothing in nmem-sym ever calls it. Hypotheses stay
  `'speculative'` until [`dreamstate.py:174–192`](../src/nmem_sym/dreamstate.py)
  TTL-archives them at 30 days. The system can't learn which
  hypothesis families turn out true.
- **`HYPOTHESIS_AUTO_GENERATE` is a dead toggle** — confirmed again
  during this audit ([`config.py:79`](../src/nmem_sym/config.py)).

### Recommendations for the nmem session

- **Rewrite the prompt** so it asks the LLM to propose something
  not-in-the-path, *given* the path as evidence. Add a `surprise_level`
  field. Pass `domain=` like extraction does.
- **Raise the hop floor** to 3 (`< 3` in the code, not just the
  constant). 3-hop paths are genuinely multi-step inferences.
- **Add a "cross-domain" bonus** to the novelty formula. A path
  crossing schema/domain boundaries is structurally more surprising
  than one staying within a cluster.
- **Either restore the `min_plausibility = 0.5` filter in dreamstate,
  or document why it's disabled**.
- **Persist seed context** (`seed_query`, `seed_nodes` JSONB,
  `domain_context`) alongside each hypothesis. Migration would add
  three nullable columns to `symbol_hypotheses`.
- **Add a separate critic** for plausibility scoring (different
  prompt, different framing) so it isn't the same LLM ratifying its
  own output.

---

## Finding 3 — Analogy engine produces nothing

**Primary cause**: `AnalogyPlugin` is never instantiated in the
package. The plugin class at
[`analogy.py:294`](../src/nmem_sym/analogy.py) defines
`register_dreamstate()` at line 308, but nothing in nmem-sym calls it.

Setting `NMEM_SYM_ANALOGY_ENABLED=1` only gates the plugin's *internal*
checks. With no plugin object, the bridge's `_post_dreamstate_hooks`
list never gets the analogy callback. The dreamstate cycle completes,
no analogies run, `symbol_analogies` stays empty.

### Even when wired, secondary issues

If a driver explicitly instantiates and registers `AnalogyPlugin`:

- **Depends on schemas existing first**. The analogy hook
  ([`analogy.py:308`](../src/nmem_sym/analogy.py)) registers with
  `depends_on="schema_induction"`. If `SchemaInductionPlugin` isn't
  also instantiated, there are no schemas to draw analogies *between*,
  so the analogy engine finds nothing.
- **Threshold of 0.6 is marginal on sparse graphs**. With
  ANALOGY_STRUCTURAL_WEIGHT=0.4, ANALOGY_SEMANTIC_WEIGHT=0.4,
  ANALOGY_WEIGHT_WEIGHT=0.2: structural is always 1.0 (perfect schema
  match), but semantic depends on node embeddings being populated and
  similar. If embeddings are null or dissimilar, semantic score → 0,
  overall = 0.4 + 0.18 = 0.58, fails the 0.6 cut.
- **Direct API calls bypass hooks**. `graph.dreamstate_once()` runs
  the core cycle but doesn't dispatch post-dreamstate hooks — those
  are only fired through the bridge's `_handle_nightly()` path.
  Drivers testing analogy via `dreamstate_once()` see no output even
  with everything correctly wired.

### Recommendations

- **Fix the instantiation gap globally** (see driver API section).
- Document that analogies require schemas (chain dependency).
- Consider lowering `ANALOGY_MIN_SCORE` for early-stage graphs, or
  computing the threshold as a function of node embedding completeness.

---

## Finding 4 — Self-assessment stays baseline

**Primary cause**: same as analogy. `SelfModelPlugin` is never
instantiated ([`self_model.py:1212`](../src/nmem_sym/self_model.py)
defines it; nothing in the package creates it).

### Secondary issues if wired

- **Most observation paths are disabled by default**. Setting
  `NMEM_SYM_SELF_MODEL_ENABLED=1` only enables the basic loop. The
  interesting paths — gap awareness, somatic markers, attention
  patterns, agent perception, counterfactual replay, causal self —
  are *additional* env vars all defaulting to `"0"`:
  - `NMEM_SYM_SELF_MODEL_GAP_AWARENESS` (reads activation_traces)
  - `NMEM_SYM_SELF_MODEL_SOMATIC_MARKERS`
  - `NMEM_SYM_SELF_MODEL_ATTENTION_PATTERNS`
  - `NMEM_SYM_SELF_MODEL_AGENT_PERCEPTION`
  - `NMEM_SYM_SELF_MODEL_COUNTERFACTUAL`
  - `NMEM_SYM_SELF_MODEL_CAUSAL_SELF`
  - `NMEM_SYM_SELF_MODEL_PATH_OBSERVATION` (defined, not read in code)

- **Self-model snapshots depend on PredictionPlugin actually running**.
  Capabilities derive from per-domain prediction accuracy
  ([`self_model.py:391–407`](../src/nmem_sym/self_model.py)). If no
  prediction grounding happens (because no driver called
  `graph.predict*` repeatedly with grounding callbacks), the
  domain_accuracy table is empty and the self-model has nothing to
  report → baseline.

- **Promotion gates are conservative**. `SELF_MODEL_PROMOTE_COUNT=3`
  and `SELF_MODEL_MIN_EVIDENCE=5` — a domain needs 5+ resolved
  predictions before it enters the accuracy stats, and 3+ clustered
  observations to be promoted to a typed self-node.

- **Pre-0.4.1**: `activation_traces` was empty. Gap awareness (if
  enabled) saw 0 dead-ends → no observations. Now fixed by the 0.4.1
  TraceCollector wiring, but gap awareness is still off by default.

### Recommendations

- **Auto-instantiate** if `NMEM_SYM_SELF_MODEL_ENABLED=1`.
- **Re-bundle the sub-flags**: a single `NMEM_SYM_SELF_MODEL_DEPTH={basic,
  full}` would be more discoverable than 7 individual toggles all
  defaulting off.
- Document the prediction → self-model chain dependency clearly.

---

## Driver API and documentation gaps

Cross-cutting observations on why these problems are hard to detect from
outside the library, and what would make it easier.

### Gap 1: env vars don't instantiate plugins

The single biggest issue. Five subsystems are gated by env vars that
only flip internal checks inside plugin classes that are never created.
A driver setting `NMEM_SYM_ANALOGY_ENABLED=1` reasonably expects
analogies. The bridge even logs `analogy=on` (well — emotion does;
analogy isn't in the log line but a driver might assume it works the
same as drives + emotion which *are* auto-wired in
[`bridge.py:134–160`](../src/nmem_sym/bridge.py)).

**Proposed shape for next release**: when `SymbolBridge.connect()`
runs, it inspects env vars and auto-instantiates + registers the
plugins whose flags are set. Each plugin's registration is wrapped in
try/except so a broken plugin doesn't take down the bridge. This makes
the env var actually mean what it says.

### Gap 2: no introspection API

Neither `SymbolGraph` nor `SymbolBridge` exposes a "what is actually
wired and producing output?" method. The startup log shows
`drives=True emotion=True` but nothing tells the driver "drives
haven't ticked in 5 minutes" or "no analogy hook is registered." Drivers
have to count rows in tables and guess.

**Proposed**: `bridge.healthcheck()` returning a structured dict —
for each subsystem, `{enabled: bool, wired: bool, last_fired_at: ts,
last_output_count: int, last_error: str | None}`. Cheap to compute,
huge for diagnosis.

### Gap 3: `BridgeStats` is cumulative-only

[`bridge.py:53–63`](../src/nmem_sym/bridge.py) — counters only. A
24-hour-silent analogy engine looks identical to a freshly-started one.
No "last fired at" timestamps.

**Proposed**: add `last_*_at: datetime | None` fields alongside the
counters. The increment sites already exist, just need to set the
timestamps too.

### Gap 4: config is split across two universes

Bridge behaviours live in `BridgeConfig` dataclass; subsystem on/off
lives in `os.environ`. A driver wanting "full cognitive layer" has to
edit both. Worse, env vars are process-global — you can't have two
`SymbolGraph` instances with different subsystem configs in the same
process. Hard to test, A/B, or run multi-tenant.

**Proposed**: make every env var also a `BridgeConfig` field. Env var
becomes the default; `BridgeConfig(...)` overrides. Then one
process can spin up multiple graphs with different configs, and tests
don't have to monkeypatch `os.environ`.

### Gap 5: `extract_on_ltm_saved=False` default

[`bridge.py:42`](../src/nmem_sym/bridge.py) — defaults to `False`,
but every example in the documentation sets it to `True`. The default
doesn't match the common case. Drivers who skip the integration doc
get no extraction.

**Proposed**: flip the default. Drivers who don't want automatic
extraction can disable explicitly.

### Gap 6: no diagnostic CLI

There's `python -m nmem_sym.extract` and `python -m nmem_sym.proposals`
for narrow tasks. Nothing equivalent for "is the system actually
working?"

**Proposed**: `python -m nmem_sym.status` printing:

```
Database:       ✓ connected (postgresql://.../mydb)
Migrations:     ✓ 006 applied (latest)
SymbolGraph:    ✓ domain=physics-advisor, edge_types=68 (32 canonical, 36 default)
Plugins:
  prediction:   ✓ wired (last fired 12s ago)
  analogy:      ✗ ENABLED via env but NOT INSTANTIATED  ← red
  schema:       ✗ ENABLED via env but NOT INSTANTIATED  ← red
  self_model:   ✗ NOT ENABLED
  procedural:   ✗ NOT ENABLED
  goals:        ✗ NOT ENABLED
Bridge:         ✓ connected to nmem MemorySystem
  extract:      ✓ (134 last hour)
  cluster:      ⚠ NO RUNS — has mem.start_consolidation() been called?
  dreamstate:   ⚠ NO RUNS — has mem.start_consolidation() been called?
  drives:       ✓ 8.3 ticks/min, last intent 4s ago
  emotion:      ⚠ STUCK IN "anxiety" for 6m — see cognitive-behavior-audit.md §1
Tables (last hour):
  symbol_nodes:        12,840 (+312)
  symbol_edges:        45,221 (+1,011)
  symbol_hypotheses:      390 (+18)
  symbol_analogies:         0 (no growth)  ← red
  activation_traces:    8,233 (+221)
```

This single command would have caught every issue described in this
document on the first deployment.

### Gap 7: no structured event stream

`viz_emit` exists internally but isn't documented for driver use.
Drivers can't subscribe to "emotion changed to anxiety,"
"new hypothesis with confidence > 0.8," "analogy found between
schema A and schema B." Forces polling and Postgres LISTEN tricks.

**Proposed**: expose `bridge.subscribe(event_name, handler)` as a
documented API, wrap `viz_emit`. Used internally for visualisation, can
be used externally for monitoring/alerts.

### Gap 8: dependency chains aren't documented

The audit found at least three undocumented chains:

- **emotion → drives** (already documented and enforced)
- **analogy → schemas** (only mentioned in a `depends_on=` kwarg in
  registration code — not in any doc)
- **self_model → prediction** (depends_on `"prediction_ground"`,
  similar)

If a driver enables analogies without schemas, the analogy hook
silently never finds anything to compare against. There's no warning.

**Proposed**: each plugin's `register_dreamstate` should log a
warning if its `depends_on` hook isn't registered.

---

## Suggested release plan

If the nmem-focused session wants a roadmap:

**0.4.2 — Driver-side ergonomics, no behaviour changes**:
- Auto-instantiate plugins from env vars in `bridge.connect()`
- Add `bridge.healthcheck()` introspection
- Add `python -m nmem_sym.status` CLI
- Add `last_*_at` timestamps to `BridgeStats`
- Flip `extract_on_ltm_saved` default to `True`
- Document chain dependencies in `bringing-the-system-online.md`

**0.5.0 — Behaviour changes**:
- Emotion: asymmetric EWMA, satisfaction floor, bound avoid duration
- Hypothesis: rewrite prompt for surprise rather than ratification,
  raise hop floor to 3, add domain context, persist seed query
- Restore (or remove) `HYPOTHESIS_AUTO_GENERATE` toggle
- Either restore `min_plausibility` filter in dreamstate or document
  the bypass
- Add cross-domain bonus to novelty formula
- Add hypothesis grounding callback from nmem so status lifecycle
  actually transitions

**Later**:
- Re-bundle self-model sub-flags into depth tiers
- Add separate critic LLM for plausibility (different prompt)
- Unified config (`BridgeConfig` absorbs env vars)
- Structured event subscription API
