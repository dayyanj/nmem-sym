# Cognitive-subsystem behaviour findings (physics-advisor deployment)

Observations from running the full nmem-sym 0.4.1 cognitive stack against
a populated graph in the physics-advisor project. Snapshot date:
2026-06-06, after ~45 min of cumulative curator runtime.

Graph state at observation:
- 791 nodes, 1,535 edges, 17 archived
- 629 hypotheses, 12 schemas, 0 analogies, 0 predictions
- 481 emotional states, 1,100 drive-history rows, 3 self-model snapshots
- 13,949 coactivations, 75 activation traces

The four concerns below are listed in the order the consuming session
asked about them. Where I had a clear answer ("not what it seems"), I lead
with that. Where the answer is "the system is doing what it was designed
to do; the design may not match human expectations", I say so plainly.

## 1. Emotion: not anxiety, mostly calm

Concern reported: "almost always in anxiety mode."

**The data doesn't support this.** Of 481 emotional_states rows:

| category | count | % |
|---|---:|---:|
| calm | 345 | 71.7% |
| curiosity | 116 | 24.1% |
| boredom | 15 | 3.1% |
| flow | 4 | 0.8% |
| **anxiety** | **1** | **0.2%** |

Action tendency distribution similarly shows 345× `consolidate`, 131×
`approach`, 4× `continue`, 1× `avoid`. Averages: arousal 0.32, valence
+0.04, dominance 0.35, intensity 0.19, stability ~1.0.

Possible source of the impression: **high drive pressure can be
misread as anxiety.** The latest snapshot shows novelty pressure at
2.996 (4× over its 0.7 fire threshold), but emotion's appraisal of
that state was `calm` with `consolidate` tendency. The appraisal logic
clearly distinguishes between "drives are working hard" and "the
system is in distress" — looking at the latest `source_signals`:

```json
{
  "error_rate": 0.0,
  "impasse_rate": 0.0,
  "novelty_rate": 1.0,
  "dead_end_rate": 7.55,
  "drive_pressures": {
    "novelty": 2.996, "competence": 0.467,
    "coherence": 0.0, "integration": 0.0, "uncertainty": 0.0
  },
  "hypothesis_hit_rate": 0.2,
  "prediction_accuracy": 0.5
}
```

The single anxiety state correlates with elevated `dead_end_rate` and a
brief impasse signal. So the emotion subsystem is working: it's
distinguishing real distress (rare, when dead-ends spike + impasse
fires) from sustained novelty hunger (common, the default mode of an
exploring system).

**Recommendation to nmem session:** confirm what the consuming
operator was seeing on their side. If they observed actual "anxiety"
states, get timestamps so we can correlate with what was happening in
the bridge. If they conflated high pressure with anxiety, the
distinction is worth surfacing in the docs (right now it's only
visible by reading `source_signals` JSON).

## 2. Analogies: zero — structural alignment has nothing to align across

Concern reported: "no analogies are being drawn."

This is **structurally correct** for the current graph state, not a
bug. 12 schemas exist, but each has a distinct `role_types` signature:

```
["self_coverage", "entity", "property"]
["entity", "concept", "concept", "concept"]
["entity", "entity", "entity", "concept"]
["self_coverage", "entity", "concept"]
["concept", "concept", "concept"]
["concept", "concept", "property"]
["property", "concept", "concept"]
["entity", "concept", "property"]
["entity", "entity", "event"]
["entity", "entity", "event", "property"]
... (12 total)
```

`AnalogyPlugin`'s structural matcher (`AnalogyPlugin._dreamstate_search`)
looks for **pairs of schemas with the same role_types** so it can align
their nodes positionally. With every schema having a unique signature,
the matcher's candidate set is empty.

The fix is more material, not more code: as the corpus grows and more
schemas get induced, role_type collisions become statistically
inevitable. With 12 schemas across 4 distinct role-type cardinalities
(2-, 3-, 4-, 5-tuples), we'd expect first collisions around 30-50
schemas based on simple birthday-problem math.

**Recommendation to nmem session:** none required on the nmem-sym
side. This is corpus-coverage-bound. Worth confirming the matcher's
collision-detection logic with the maintainer though — the
"role_types must match exactly" rule may be too strict. A relaxed
matcher (e.g. "match if the sequence is a substring of another's")
would surface partial analogies sooner.

## 3. Self-model: low cadence, schema-level rather than concept-level

Concern reported: "self assessment is baseline."

**Two distinct issues here:**

### Cadence

Only 3 snapshots in ~45 min of runtime. The bridge fires
`self_model_observe` as a post-dreamstate hook, so the cadence is
locked to dreamstate frequency. With dreamstate firing at ~8h intervals
by default, this is expected — we only have snapshots because we
manually force-fire `run_dreamstate_now()` at the end of each
multi-cycle curator session.

### Granularity — the actual concern

The snapshots contain structurally useful information, but it's at
**node-type aggregate level**, not at the physics-concept level:

```json
capabilities: [
  {"label": "I have dense knowledge about concept", "domain": "concept", "confidence": 1.0},
  {"label": "I have dense knowledge about entity", "domain": "entity", "confidence": 0.91},
  ...
]
limitations: [
  {"label": "I have sparse coverage of method", "domain": "method", "confidence": 0.5},
  {"label": "I have sparse coverage of agent", "domain": "agent", "confidence": 0.5}
]
observations: [
  {"label": "I have very few nodes about method (8 total)", "trigger": "coverage_gap"},
  {"label": "I have very few nodes about agent (1 total)", "trigger": "coverage_gap"}
]
```

The system can say "I have many concepts and few methods" — true and
useful as a meta-fact. It cannot say "I have many concepts about
black-hole thermodynamics but few about Q-ball cosmology" — which is
the level a consuming agent (or operator) would actually act on.

This is a **design choice in `SelfModelPlugin._observe`** rather than a
defect. The plugin aggregates by node_type, not by concept cluster or
domain tag. To get human-actionable coverage signals, the self-model
would need a second pass that clusters concept-type nodes and reports
per-cluster density.

**Recommendation to nmem session:** worth asking the nmem maintainer
whether a "concept-cluster coverage" report is in scope for the
self-model, or whether it should live in a separate plugin
(`CoverageReportPlugin`?) downstream of `cluster()`. The current
node-type aggregate is foundational but not deeply actionable.

## 4. Hypotheses: structural path-finding rather than physics speculation

Concern reported: "hypotheses being generated by the system… seem to
be fundamental hypothesis rather than what humans might hypothesize
about."

This is the **most important finding** from the inspection. The
operator's intuition is correct — the system isn't generating physics
insights, it's generating graph-structure observations dressed up in
physics vocabulary.

### What the system produces

A random sample of 15 hypotheses, all in `speculative` status, all
generated by the cascade flow inside `generate_hypotheses`:

```
[0.52] The multi-hop connection suggests a plausible indirect
       relationship, but a direct link between odd-parity symmetries
       and first law-like relation is not immediately evident...

[0.50] The connection is plausible through the intermediary concepts
       of U(1) symmetry breaking and black hole physics, which are
       relevant to both holographic superconductors and the geometry
       of spacetime extending to null infinity.

[0.48] Magnetic charged black holes can influence gravitational wave
       characteristics, which are directly related to gravitational
       waves, suggesting a plausible but indirect connection.

[0.54] The multi-hop connection through scalar-Gauss-Bonnet coupling
       and cosmological parameters suggests a plausible, though
       indirect, relationship between odd-parity symmetries and
       Cosmology.
```

The pattern is uniform: **"X may be related to Y through intermediary
Z because there's a 2-3 hop graph path X→Z→Y."** The hypothesis is the
*existence* of the path; the physics vocabulary is incidental.

Confidence distribution confirms this:

| range | count | % |
|---|---:|---:|
| 0.5-0.6 | 372 | 59% |
| 0.4-0.5 | 152 | 24% |
| 0.7-0.8 | 54 | 9% |
| 0.8-0.9 | 23 | 4% |
| other | 28 | 4% |

83% of hypotheses cluster around the "moderately plausible indirect
connection" middle. None are grounded; none are disputed; all
`status=speculative`.

### What a human would hypothesise about

A physicist looking at the same corpus would generate things like:

- "Q-ball dark matter candidates would predict specific signatures in
  gravitational microlensing surveys that LSST should be able to
  detect."
- "If entropic gravity is equivalent to general relativity in the
  weak-field limit, then it must produce identical predictions for
  the perihelion precession of Mercury — does it?"
- "The destabilisation mechanism for Kerr black holes in scalar-
  Gauss-Bonnet gravity could provide a new probe for testing modified
  gravity via ringdown spectroscopy."

These are **claims about physics**, with implicit predictions, that
the system could later verify or disprove. The current
`generate_hypotheses` produces **observations about graph topology**
with physics nouns substituted in.

### Why the difference

`generate_hypotheses` in `hypothesis.py` runs a three-stage cascade:

1. `find_novel_paths` — pure graph traversal, finds paths between
   nodes that don't already have a direct edge
2. `filter_trivial` — removes paths that traverse weak edges or
   very-low-similarity nodes
3. `score_plausibility` — LLM scores the path's content, but is given
   the PATH as input and is essentially asked "rate how plausible this
   indirect connection is"

Stage 3 explains the pattern. The LLM is being asked to be a path
validator, not a physics speculator. It produces "plausible /
implausible" judgements on the paths the graph traversal proposed.

To produce physics-style hypotheses, the system would need a different
generator. Roughly:

```
Given two concept nodes X, Y co-occurring in the corpus,
prompt the LLM: "what testable physics relationship between
X and Y could a researcher hypothesise? Phrase as a
falsifiable prediction."
```

That's a fundamentally different LLM task — open-ended generation, not
path validation — and it would produce a different shape of hypothesis
(a claim + a falsifier, not a "plausible indirect connection"
observation).

**Recommendation to nmem session:** the most actionable item from
this inspection.

1. The current `generate_hypotheses` does exactly what its docstring
   says: cascade-filtered novel paths through the graph. This is
   probably the right primitive for a *cognitive substrate* — it's
   the structural observation layer.

2. A *physicist agent* (or any domain-expert agent) would benefit from
   a **second-layer hypothesis generator** that takes graph paths +
   schema patterns as input and produces claim-style hypotheses with
   testability metadata. This could live in nmem-sym as
   `domain_hypothesis.py` or in a downstream project as an additional
   plugin.

3. The current hypothesis output is well-suited to feed a Hebbian
   shortcut mechanism ("path frequently surfaced → strengthen
   shortcut") but is not well-suited to feed an experimental-design
   loop. Both modes are legitimate; the operator's frustration is
   real if they expected the latter and got the former.

## Cross-cutting observation: what subsystems are observable vs. what they look like

The cognitive layer is **doing real work** — drives are firing,
emotion is appraising, the bridge is hitting all its hooks, schemas
are being induced from real material. The structural plumbing is
healthy.

The operator-facing *language* of the subsystems may not match what
the operator expects:

- Emotion's "calm" can co-exist with very high drive pressure (and
  does, by design)
- Self-model's coverage labels are at the node-type level rather than
  the concept level
- Hypotheses are graph-path observations rather than physics claims

This isn't a flaw — it's a level-of-abstraction choice. The nmem-sym
subsystems are working at the substrate level. A consuming application
(agent, validator, advisor) is the right place to translate substrate
signals into domain-level signals.

That said, the docs could surface these abstraction boundaries more
prominently. The current quickstart and component docs describe each
subsystem's mechanism; they don't describe what kind of output the
operator should expect to see, and at what abstraction level.

## Concrete asks for the nmem session

1. **Emotion clarification:** confirm whether the operator observed
   actual anxiety states (need timestamps) or conflated drive pressure
   with anxiety. Either way, the distinction would benefit from being
   surfaced in `cognitive-drives.md` or a new `emotion-appraisal.md`.
2. **Analogy timing:** unrelated to nmem-sym — the consuming app needs
   to wait for more schemas. Confirm the role_types-exact-match policy
   is the intended invariant.
3. **Self-model granularity:** scope question — does the maintainer
   see concept-cluster coverage as a self-model concern or a separate
   plugin?
4. **Hypothesis output shape (most important):** does the maintainer
   see `generate_hypotheses` as the substrate-level primitive only,
   with claim-style hypothesis generation being downstream-application
   territory? If so, the doc framing for this should be sharper —
   right now `prediction-plugin.md` and the integration guide treat
   "hypothesis" as a single thing.

Happy to do follow-up investigation on any of these if helpful.
