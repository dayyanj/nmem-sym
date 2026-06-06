# Multi-deployment synthesis — prioritised action plan

Roll-up of four diagnoses of the same four reported problems:

- **D1**: code-level audit in [cognitive-behavior-audit.md](cognitive-behavior-audit.md)
- **D2**: emergent-measurement deployment (~7.3k nodes, 64k edges, 11k hypotheses, 37 schemas, all 5 plugins wired, drives + emotion + temporal live)
- **D3**: smaller deployment (~481 emotion samples, 629 hypotheses, 12 schemas, 3 self-model snapshots, all plugins wired)
- **D4**: emergent-gravity deployment (120k+ edges, 98.5% topological / <1% causal, shares LTM with measurement project)

The headline: **the four diagnoses agree strongly on what's wrong with
hypothesis generation; they agree less on emotion, analogies, and the
self-model — and the disagreements are themselves informative**.

This doc reconciles them into one priority list the nmem-focused
session can work from. Each finding is tagged with how many of the
four diagnoses support it (e.g. **[4/4]** means universal).

---

## What this changes about [cognitive-behavior-audit.md](cognitive-behavior-audit.md)

Three corrections / clarifications from the deployment data:

1. **"Anxiety lock-in" is a failure mode, not a default**. D2 sees
   159/159 last-hour samples as anxiety; D3 sees 1/481 (= 0.2%). My
   feedback-loop mechanism is real — but it only locks in when
   underlying failures are *both real and persistent* (D2's deployment
   has bridge.errors=45, extractions_completed=0, hypothesis_hit_rate=0,
   prediction_accuracy=0.0 = chance). D3's deployment has none of
   those, and emotion appraises calm correctly. The appraiser is doing
   what it should — the substrate is what differs.

2. **"Plugins never instantiated" was the issue for fresh deployments
   following the integration doc but was *not* the cause for D2/D3/D4**
   — all three explicitly wired the plugins. The plumbing fix from D1
   still matters for new drivers, but it doesn't explain the symptoms
   any of these three are seeing.

3. **"Analogies = 0" has three distinct root causes** across the three
   deployments, none of which is the plumbing gap I identified:
   - D2: schemas are pure edge-type sequences (`co_activates-causes`)
     where `co_activates` is 29% of all edges → schemas trivially match
     too many regions → semantic gate (0.6) rejects all of them
   - D3: only 12 schemas, each with a unique `role_types` signature →
     no pairs to align → first collisions expected at 30–50 schemas
   - D4: graph is one connected cluster → no disjoint subgraph to
     compare against
   
   So "analogies = 0" is **corpus-shape-bound**, not broken. The
   library is doing the conservative thing.

---

## Where the four diagnoses converge sharpest

### Hypothesis quality is the single biggest user-visible problem **[4/4]**

Every diagnosis names this and reaches the same conclusion through
different language:

| Diagnosis | Framing |
|---|---|
| D1 (mine) | prompt asks LLM to *ratify* the path it just read; `MIN_HOPS=2` mathematically guarantees triviality; novelty rewards graph underexploration not conceptual surprise |
| D2 | hub-node problem: top hypotheses route through `experiment` (= 29% of all edges), so any two concepts get connected; "plausibility is pumped by structural connectivity, not causal content" |
| D3 | "the operator is right and this is the most important finding... `score_plausibility`'s LLM prompt is essentially 'rate this path's plausibility' — it's a path validator, not a physics speculator" |
| D4 | edge mix is 98.5% topological vs <1% causal — "the LLM falls back to topological narration because there's nothing mechanism-bearing to traverse" |

These are four faces of one architectural fact: the system samples
graph paths, narrates them, and rates the narration's coherence — and
every step in that chain biases toward the bland centre of the graph.

D2 quotes the dominant output shape directly:

```
omega_fraction → exp_88b8cef926e043c7 → experiment → strange behavior
omega_fraction → exp_88b8cef926e043c7 → experiment → gravity get stronger with more energy
omega_fraction → exp_88b8cef926e043c7 → experiment → failure in realistic gravity behavior
```

The `experiment` hub is letting any-to-any connections through with
high "plausibility" because the LLM correctly observes there is a
path. This isn't a bug per relation — it's a generator that doesn't
know what makes a hypothesis worth proposing.

### Every feedback channel that would deliver success signals is empty **[4/4 in spirit, D2 most explicit]**

D2's table is the most concrete framing — sharing verbatim:

| Channel | State | Consequence |
|---|---|---|
| `predictions.total_resolved` | 0 (after 507 snapshots) | self-model stuck in coverage-density mode; appraiser sees prediction_accuracy=0 |
| `hypotheses.hit_rate` | 0.0 (10,987 speculative, 0 grounded) | appraiser sees hypothesis_hit_rate=0.2 (default floor) |
| `bridge.extractions_completed` | 0 despite competence firing 9×/h | appraiser sees zero productive work |
| `plasticity.myelinated` | 0 despite 18,594 Hebbian shortcuts | appraiser sees myelination_ratio=0 → no "I know things well" signal |
| `analogies` | 0 of any status | the most "creative" output channel is silent |

D1 anticipated some of this; D2 measured it. D4 reframes it as a single
upstream cause: the corpus's edge distribution starves the substrate.
D3 notes the integration/uncertainty drives staying at 0.0 — same
problem at a different layer.

This is the substrate-level finding that should drive the priority
list: **anxiety, baseline self-model, and trivial hypotheses are all
downstream of the substrate being structurally unable to register
success.**

---

## Prioritised action list

### P0 — Hypothesis generator rework **[universal agreement]**

This is the single highest-impact change. All four diagnoses converge.
What it needs:

1. **Rewrite `PLAUSIBILITY_PROMPT`** ([`hypothesis.py:25–34`](../src/nmem_sym/hypothesis.py))
   so the LLM proposes a testable claim *given* the graph evidence,
   rather than rating an existing path. D3's framing is clearest: the
   current generator is a path validator; we need a path-conditioned
   speculator.
2. **Pass `domain=` into the hypothesis prompt** the same way
   `extract_triples_llm` does ([`extract.py:144`](../src/nmem_sym/extract.py)).
3. **Add a hub filter to the path sampler.** D2's experiment-node case
   is the smoking gun. Down-weight or exclude hops through nodes whose
   degree exceeds some percentile of the graph (e.g. top 1%). Could be
   an env var (`NMEM_SYM_HYPOTHESIS_HUB_DEGREE_PERCENTILE=99`).
4. **Add edge-type weighting in the path sampler.** D4's data: 98.5%
   topological vs <1% causal. Weight paths toward `causes`,
   `contradicts`, `correlates_with`, `prevents`, etc. — and skip paths
   that only touch topological edges (`related_to`, `co_activates`,
   `instance_of`, `part_of`).
5. **Raise the hop floor in code** (currently hardcoded `< 2` at
   [`hypothesis.py:66`](../src/nmem_sym/hypothesis.py); does *not*
   read from `config.HYPOTHESIS_MIN_HOPS`). Change to `< 3` and
   actually read the constant.
6. **Persist seed query + activated subgraph alongside the hypothesis**
   so reviewers can judge "surprising relative to what was asked?"
7. **Restore or remove `min_plausibility=0.0` override** at
   [`dreamstate.py:425–436`](../src/nmem_sym/dreamstate.py). Right now
   the default 0.5 is decorative.
8. **Either fix or delete `HYPOTHESIS_AUTO_GENERATE`** — confirmed
   dead toggle in D1; if the rewritten generator should fire per
   `activate()`, the flag becomes meaningful, otherwise remove the
   constant.

This is the work that turns the system from a graph narrator into a
hypothesis generator. Without it the rest of the substrate fixes don't
produce better output.

### P1 — Substrate health: feedback channels **[4/4]**

Three closely-related fixes, all blocking the appraiser, the
self-model, and ultimately the emotion mode.

**P1.1 — Document and fix the prediction grounding contract.** D2's
strongest ask. After 507 dreamstate cycles, `total_resolved=0`. Either:
- The contract is documented and drivers do it (current state: contract
  is not documented anywhere in `bringing-the-system-online.md`,
  `quickstart.md`, or `prediction-plugin.md`); or
- nmem-sym provides a helper API (`graph.ground_prediction(id, outcome)`
  or auto-grounding from observed outcome edges) that drivers can call;
- Or the prediction plugin auto-grounds based on matching observed
  triples in the graph.

This is the keystone fix for substrate health. With grounding working:
prediction_accuracy populates → self-model gets capabilities →
emotion gets positive valence signal → anxiety unwinds. Without it,
everything else is downstream.

**P1.2 — Bridge stats accounting + drive event coverage.** Two related
bugs that surfaced in D2 and D4:

- D2: extract drive fires 9×/hr, bridge logs "Executing drive intent:
  extract", but `bridge.extractions_completed=0` and `errors=45`.
  Either drive-triggered work doesn't increment counters, or
  extractions silently fail.
- D4: `integration` and `uncertainty` drives sit at literal `0.0`
  pressure forever despite >100 hypotheses generated per cycle. The
  `EVENT_PRESSURE_MAP` either has missing entries or the emitted event
  names don't match what the accumulator subscribes to.

Both look like one root cause: **drive-driven work isn't completing
the bookkeeping that would close the feedback loop**. Worth diagnosing
together.

**P1.3 — `bridge.healthcheck()` returning the feedback-channel table
above as structured data.** Already in D1's recommendation list; now
strongly reinforced by D2. Would have caught every issue described in
D2 on its first run, including the silent extractions and the empty
grounding channel. Single highest-value driver ergonomics fix.

### P2 — Behaviour refinements

These matter once substrate health is fixed. Lower priority because
each is mostly invisible if P1 closes the success-signal loop.

**P2.1 — Emotion behaviour fixes** ([`appraisal.py`](../src/nmem_sym/appraisal.py),
[`interoception.py`](../src/nmem_sym/interoception.py),
[`regulation.py`](../src/nmem_sym/regulation.py)):

- Asymmetric EWMA: fast decay when raw arousal *drops*, slow rise when
  *climbing*. Lets recovery happen quickly.
- Don't raise thresholds in "avoid" mode when the cause was dead ends
  (that's the feedback loop). Either lower thresholds, or only apply
  the ×1.3 multiplier when errors caused the anxiety.
- Reinterpret `dead_end_rate=0.0` from an empty/sparse traces table
  as "insufficient evidence" rather than "all good." Possibly tie to
  the row count in the rolling-hour window.
- Bound the avoid-mode threshold-scale duration: time-decay back to
  1.0 over N minutes regardless of emotion state.

**Note**: D3's deployment shows the appraiser working correctly when
the substrate is healthy — so these fixes are about the *failure mode*,
not the default behaviour. P1 may make these less urgent in practice.

**P2.2 — Analogy: corpus-aware threshold OR enriched schemas**

Two complementary options:

- **Corpus-aware threshold** (D3's framing): `ANALOGY_MIN_SCORE`
  shouldn't be a fixed 0.6. Compute as a function of schema count
  and node embedding completeness — start low, ratchet up as the
  corpus matures.
- **Enriched schema role_types** (D2's framing): the current
  edge-type-only schemas are too generic. Adding semantic anchors
  (anchor concepts at each role position) would make schema-level
  matching meaningful again. Pure structural matching at 0.6 will
  always fail when the structural patterns are 30% of the graph.

D3's "first collisions at 30–50 schemas" is also a real corpus-volume
threshold — drivers should be told this directly so they don't
chase the gate setting at small corpus size.

**P2.3 — Self-model: optional concept-cluster aggregation path**

D3 + D4 agree the current node-type aggregation produces statements
like "dense knowledge about concept" / "sparse coverage of template"
that don't surface domain-meaningful capabilities. Add a second
aggregation path that groups by concept cluster (k-means on
embeddings, or by schema instance membership) and produces
domain-flavoured assessments like "dense on black-hole thermodynamics,
sparse on Q-ball cosmology." Keep the existing path; this is opt-in.

### P3 — Driver ergonomics

Mostly carried over from D1. Reduced priority because the three
deployments here actually wired plugins manually — so these fixes
matter for new drivers, not for the existing ones.

- **P3.1** Auto-instantiate plugins from env vars in
  `SymbolBridge.connect()`. Wraps in try/except per plugin. The single
  fix that makes `NMEM_SYM_ANALOGY_ENABLED=1` actually do what its
  name suggests.
- **P3.2** `python -m nmem_sym.status` diagnostic CLI exposing the
  healthcheck output as a human-readable startup verification.
- **P3.3** `last_*_at` timestamps on `BridgeStats` so a silent
  subsystem looks different from a freshly-started one.
- **P3.4** Flip `extract_on_ltm_saved` default to `True` — every
  example sets it that way already.
- **P3.5** Unified config: every env var should also be a
  `BridgeConfig` field, so multi-tenant processes can have different
  configs per graph.

### P4 — Documentation gaps surfaced by this round

- **Prediction grounding contract** — currently undocumented; nothing
  in `bringing-the-system-online.md` or `prediction-plugin.md`
  explains what the host application must feed back.
- **"Feedback channels" as a first-class concept** — the integration
  doc should have a section called "the success-signal substrate"
  with the D2 table verbatim and pointers to which subsystem each
  channel powers.
- **Corpus-size expectations** — the integration doc should state that
  analogies don't fire until ~30–50 schemas exist, that the self-model
  needs ≥5 resolved predictions per domain, that hypotheses produce
  topological narration when the graph is <1% causal edges. Currently
  these emerge only by inspecting the source.
- **Hub-node sensitivity** — drivers should be told that a single
  high-degree concept (`experiment`, `event`, `thing`, etc.) will
  pump trivial hypotheses. Could be surfaced by `bridge.healthcheck()`
  ("warning: top-degree node has 29% of edges").
- **Edge-type imbalance** — same shape: if causal edge share is below
  some threshold, surface a warning. Both detect+report and ideally
  affect path sampler weighting (P0).

---

## Recommended release plan (updated)

**0.4.2 — Substrate health + driver ergonomics, no behaviour changes**:

- P1.1 prediction grounding contract docs + helper API
- P1.2 bridge stats accounting + drive event coverage diagnosis & fix
- P1.3 `bridge.healthcheck()`
- P3.1 auto-instantiate plugins from env vars
- P3.2 `python -m nmem_sym.status` CLI
- P3.3 recency timestamps in `BridgeStats`
- P3.4 flip `extract_on_ltm_saved` default
- P4 documentation updates (prediction contract, feedback channels,
  corpus-size expectations, hub-node sensitivity)

**0.5.0 — Hypothesis quality + behaviour changes**:

- P0 hypothesis generator rework (prompt, hub filter, edge-type
  weighting, hop floor, domain context, seed persistence,
  plausibility filter, dead toggle)
- P2.1 emotion behaviour fixes (asymmetric EWMA, threshold strategy
  by cause, traces-aware dead-end interpretation, bounded avoid)
- P2.3 self-model optional concept-cluster aggregation

**Later**:

- P2.2 corpus-aware analogy threshold or enriched schema role_types
- P3.5 unified config (BridgeConfig absorbs env vars)
- Hypothesis grounding feedback loop from nmem (so status lifecycle
  transitions and the system learns which hypothesis families turn
  out true)
- Separate critic LLM for plausibility scoring

---

## Three concrete questions from D2 for the nmem session

Reproduced verbatim — these are the operational questions the
deployment owner wanted answered:

1. **Hypothesis-walker hub filtering**. The walker is generating ~11k
   speculative paths whose plausibility comes from routing through a
   single high-degree hub node (`experiment`). Is there a config /
   API to down-weight or blacklist hubs in path generation? Or to
   require semantic content (not just connectivity) for a path to
   count?

2. **Prediction grounding contract**. What does the host application
   need to feed back so `prediction_ground` can mark a prediction as
   resolved? Nothing in `bringing-the-system-online.md` covers this,
   and `total_resolved=0` after 507 dreamstate cycles suggests the
   contract isn't being met by anything the host is doing.

3. **Bridge stats accounting gap**. `bridge.errors=45` and
   `extractions_completed=0`, `extractions_triggered=0` after the drive
   system has fired extract 9 times in the last hour and the bridge
   logs "Executing drive intent: extract" each time. Either the bridge
   stats counters aren't being incremented by drive-triggered work, or
   the extractions are silently failing in a way that bumps `errors`
   but not `completed`.

(Plus a fourth from D4: would weighting the path sampler toward
`causes` / `contradicts` / `correlates_with` over `related_to` /
`co_activates` produce qualitatively different hypotheses? Probably
yes, and this should be configurable.)
