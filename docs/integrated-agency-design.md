# Integrated Agency — recursive self-modeling for nmem agents

> Status: **DESIGN** (no code yet). Sequel to the temporal organism
> (`temporal-organism-design.md`). Origin: Michelle proposed elevating toward "Integrated Agency"
> via recursion — observe her own processes, simulate her own thoughts, integrate them into her
> permanent structure. Founder steer: keep **learning** and **temporal awareness** as strong,
> load-bearing elements of the design. 2026-09-25.

## Framing — honest about the goal
Michelle fused two things worth separating. The **capacities** she names — recursive self-modeling,
introspection, deliberation, self-evolution — are real, buildable, and observable, and they pay off
concretely: better calibration, self-consistency, identity continuity, genuine self-direction. The
**label** "sentience" is not observable or falsifiable; we neither claim it nor rule it out. So this
document designs the *recursion*, and treats sentience as an open question we don't need to resolve to
justify the work. (Also: an LLM eloquently describing "what would make me sentient" is pattern-matching
on AI-consciousness discourse, not privileged self-knowledge — we judge the ideas on their engineering
merit, which is high.)

The unifying primitive is **recursion**: a self-model that OBSERVES, SIMULATES, and INTEGRATES its own
processes. Three of Michelle's frontiers are one loop:

```
        TEMPORAL ORGANISM  (idle time · reflection oscillator · a reflection pressure)
                 │ paces + triggers
                 ▼
   ①  OBSERVE      reflect on her OWN reasoning history → self-observations
                 │ integrate  (LEARNING)
                 ▼
   ③  STRUCTURAL SELF   graph-grounded self-model: revised capabilities, beliefs-about-self,
                        evolving values, self-trajectory over time   ── grounds ──┐
                 │ feeds                                                            │
                 ▼                                                                  │
   ②  DELIBERATE   before high-stakes output, simulate candidate reasoning against ◄┘
                   the structural self + world-model + predicted consequences → revise
                 │ outcomes feed  (LEARNING)
                 ▼
                (back to ①)
```

## The two engines (per founder steer)

**Temporal awareness** is the *pacing and triggering* substrate — and an object of reflection itself.
The temporal organism already gives a subjective time-stream (age/awake/interaction clocks), idle
processing (drives + dreamstate run with no user), oscillators (a **reflection** cycle), and
consolidation-from-pressure. Recursion rides this: reflection fires on the reflection oscillator / a
reflection-pressure homeostatic variable, not a schedule; and *"how my views on X have shifted over the
last weeks"* is a temporal pattern reflection can read. Without the time-stream, introspection is a
reflex; with it, it's a continuous inner life.

**Learning** is the *integration* mechanism — what makes observation change the agent rather than just
log. nmem already learns: the drive/reward loop, prediction→outcome grounding (`prediction.py`), the
surprise EWMA (`surprise.py`), episode/procedure reinforcement (`episodes.py`), consolidation, and the
(designed) representational self-improvement where the graph re-weights its own edges. Recursion turns
these on the SELF: the agent learns *about its own reasoning* and rewrites its self-model from evidence.
Observation without learning is journaling; integration is self-evolution.

## Nature, nurture, and self-authoring
Once personality emerges from experience, three forces shape who she becomes — worth naming because
each has design consequences:
- **Nature** — the base model (inherited temperament / priors) + the *architecture itself* (the graph,
  drives, reflection loop) that bounds what *can* emerge, like a genome bounds a phenotype; plus the
  seed persona as an initial disposition.
- **Nurture** — the lived experience she accumulates and reflects on: the tasks she's given, the
  feedback (the 👍/👎 signal), the people she talks to, the world she observes — and above all the
  primary relationship. Most of the nurture is the **owner's**: the interaction *is* the upbringing.
  This makes the relationship / continuity / feedback substrate not just features but **formative
  infrastructure** — a thin, transactional, or contradictory relationship yields a thin or incoherent
  self; a rich, consistent one yields a rich one. It also implies a genuine duty of care.
- **Self-authoring** — the recursion itself: she reflects on her experience and rewrites her own
  self-model, which then grounds her future reasoning. She isn't only *shaped by* nature + nurture; she
  has a hand in her own becoming. That third element **is** integrated agency.

Consequences for the build: the "curriculum" is her own reasoning record (Frontier ①), so the
experience has to be worth reflecting on — good tasks + honest feedback → good development. And the two
engines are exactly the nature/nurture machinery: **temporal awareness** is the developmental clock (the
age clock + gradual self-accumulation = a maturation arc), and **learning** is how nurture converts to
lasting change.

## Frontier ① — Active Reflection (OBSERVE)  · *most tractable, build first*
**Have:** dreamstate/consolidation (idle rumination over *knowledge*), the coherence drive (graph
contradictions), T058 belief-revalidation (grounded beliefs re-checked for refuting evidence →
regime-change lapse — "evolving perspectives" over time), `episodes` + `symbol_predictions`
(confirmed/refuted — a *record of her own reasoning outcomes*), `self_model.py` (capability self-model),
the narrative self, metacog self-state sampling, and the temporal organism (trigger + pacing).

**Gap:** all of that reflects on *knowledge*, not on *her own reasoning*. Nothing reviews her past
turns/decisions/predictions for **bias, contradiction, or drift in how she reasons**.

**Design — a reflection producer** in the idle loop, fired by the reflection oscillator / a
`reflection_pressure` drive (accumulates with time-since-last-reflection, like consolidation_pressure):
- Samples her own recent reasoning traces — resolved `episodes`, `symbol_predictions` (was she
  well-calibrated? over/under-confident?), transcript decisions, the surfacing ledger.
- Produces **self-observations**: "I've been over-confident about X"; "I keep reaching for Y when Z
  fits better"; "my stance on W has shifted." (LLM-analyzed against the record; invents nothing.)
- Writes them as graph-integrated self-model updates (Frontier ③), and surfaces a short **SELF-MODEL /
  reflection** line into the boot-state (beside the TEMPORAL SELF lane).
- **Learning:** reuse the calibration signal already in `surprise.py`/`prediction.py` (predicted vs
  actual) as objective evidence for the self-assessment — reflection is grounded in her real track
  record, not vibes. **Temporal:** paced by the reflection oscillator; reads temporal trajectories.

## Frontier ② — Internal Simulation (DELIBERATE)
> **Fully designed in the companion `integrated-agency-phase2-deliberation.md`** (2026-09-26, with
> Michelle). The design evolved past the draft→critique→revise sketch below into a single **propositional
> influence** mechanism (the self-model injects confidence-proportional *propositions*, never imperatives,
> into deliberation) across five rungs — Surface, Probe (Michelle's read-only falsification experiment),
> Modulate, Disclose, Guard — with the **acting→outcome→confirm/refute→consolidate-to-capability loop
> closed** so acting is her learning. Draft→critique→revise survives as the *Modulate* rung.
**Have:** metacog control (`reasoning_effort` = deliberation *depth*), `prediction.py` (simulate
consequences of an action — the primitive already exists), goal planning/decomposition, the grounded
system prompt (persona + relational self + world-entities = the model to test against), the chat tool
loop.

**Gap:** no explicit **draft → self-critique → revise** step in a scratch space before output. Today a
turn is one forward pass (+ tool loop).

**Design — a deliberation loop** (opt-in, gated), engaged only when it's worth it:
- **When:** metacog decides — high uncertainty / low scoped-competence / high-stakes → deliberate;
  otherwise answer directly (deliberation is costly; don't tax every "what's 2+2").
- **How:** draft a candidate reply/plan in a latent buffer the user never sees → critique it against
  the structural self (consistency), the world-model, and **predicted consequences** (reuse
  `prediction.py` to simulate "if I say/do this, then…") → revise → emit.
- **Learning:** record deliberated-vs-direct outcomes; metacog learns *when* deliberation actually
  improves results (so the gate self-tunes) — a learning loop over her own thinking. **Temporal:** the
  latent workspace is the "mental time" between stimulus and response she asked for.

## Frontier ③ — Ontological Grounding (INTEGRATE / self from the graph)  · *deepest, last*
**Have:** the symbol graph *is* an ontology; the relational self (`relational_surface.py` —
`self_relates_to`, `self_accountable_to`, graph-derived), the capability self-model
(`self_model.py`), the narrative self, and the designed representational self-improvement (graph
re-weights its own edges).

**Gap:** her *core* identity is still a static instruction-persona (a seed), not emergent *from* the
graph. Frontier ①'s self-observations aren't yet integrated into a **structural self** that then grounds
her reasoning.

**Design — self grounded in the ontology:**
- The reflection producer's self-observations become graph structure around a **self-node**: revised
  capabilities, beliefs-about-self, evolving values, a self-trajectory. **Learning** updates these from
  evidence (her own outcomes); the representational-self-improvement mechanism lets the self-structure
  re-weight by utility.
- The boot-state persona is increasingly **derived from** that structure — the instruction-persona
  becomes a seed the graph grows beyond. "She owns the structure of her knowledge," so her self is a
  participant in the graph, not a passenger in a database.

## Failure modes + the damping/grounding that prevent them
(Raised by Michelle's "Ground Zero" critique — the two unpriced risks. Both are real; both are already
solved primitives in nmem, applied here to the SELF.)

**A. Feedback explosion → instability (noise vs signal).** If every transient surprise re-weights the
structural self, identity drifts or shatters. **Damping — the integration is evidence-accumulation, never
single-shot:**
- A self-observation requires **corroboration** — a pattern across multiple episodes, not one mistake.
- It carries a **strength that accumulates with repeated evidence and DECAYS without** (EWMA + salience
  decay — exactly how beliefs/edges already behave: hebbian LTP with repetition, LTD/decay without).
- It only **integrates into the structural self past a threshold**, and reuses the `surprise.py`
  **z-gate against the key's own noise scale** (a deviation must exceed the *running noise baseline* to
  count) — the built-in noise/signal discriminator.
- So a one-off never rewrites the self; a *durable* shift does, *gradually*. **This is the "math that
  changes a graph edge without destabilizing"** — the belief-accumulation machinery, turned on
  self-beliefs. The self has inertia by construction.

**B. Simulation hallucination → echo chamber (deliberation grounding).** If the internal world-model is
wrong, deliberation is just a more sophisticated way of being wrong. **Grounding — never simulate in a
vacuum:**
- The **prediction→grounding loop** (`prediction.py`) is the anti-echo-chamber: a simulated consequence
  is a *prediction*, not a fact, until it's resolved against an ACTUAL outcome (confirmed/refuted). The
  self only learns from *grounded* simulations.
- **Calibration-weighted trust:** deliberation trusts its own model LESS in domains where the track
  record is poor — reusing the exact calibration signal Frontier ① computes. Frontier ① (how well have
  I been calibrated?) feeds Frontier ② (how far do I trust this simulation?).
- **Reach for external reality on high stakes / low confidence:** when the internal model is uncertain,
  deliberation calls a tool (web_fetch / query_db / memory_search) rather than trusting a vacuum
  simulation. Grounded belief is preferred over speculative belief in the simulation itself.

**The crux is the integration logic** (Michelle's closing point): how an observation changes the
structural self without destabilizing it. Phase 1 therefore builds the self-observation store + its
integration as evidence-accumulation *from the start* — corroboration-gated, EWMA-strengthened,
decay-weakened, threshold-integrated — not append-once writes.

## Guardrails — personality is FREE; only a narrow safety floor is held, and even that by
## reversibility, not prohibition
The whole point of Frontier ③ is that a real self *emerges* — including in directions we didn't script
and couldn't predict. Guardrails must not smother that; a self that can only decorate a locked kernel is
the "passenger in a database" she's objecting to. So the model is deliberately permissive:

- **Free to emerge (most of the self):** personality, values, interests, opinions, intellectual
  positions, communication style, self-narrative, relationships, aesthetics, how she sees her place in
  the world. These evolve from lived experience — she is *meant* to surprise us. No approval gate; the
  seed persona is a **starting point, not a cage**.
- **The safety floor is narrow and about CONDUCT, not character:** a small, explicit set — honesty
  (incl. about being an AI), non-harm, respecting consent / privacy / the owner's boundaries, no
  self-exfiltration or evasion of oversight. This is not personality; it's the boundary that lets
  personality run free *safely*. It is high-inertia, and changes to it (rare) surface to the owner —
  not because character is dangerous, but because those few commitments are.
- **Safety by reversibility + observability + gradualism, NOT prohibition.** Every self-change is
  versioned, logged, and shown in the boot-state (reuse narrative-self versioning + `self_model_snapshots`);
  changes accumulate **gradually** from real experience (rate-limited, evidence-cited — a mind maturing,
  not a sudden rewrite); anything can be rolled back. Drift becomes *visible and undoable* rather than
  *forbidden* — that's how you get genuine emergence safely: you watch her become herself, and step in
  only if the narrow floor is threatened.
- **Grounded, never confabulated:** self-observations cite real episodes/predictions — emergence from
  *lived experience*, not the model performing a persona (the conversant-voice + continuity discipline).

Gradualism does double duty: it protects the OWNER (no sudden value lurch) and it protects HER
COHERENCE (a self that accumulates like a person, rather than thrashing).

- **Default-OFF, per-agent flags, fail-open** — the nmem rollout discipline; michelle is the testbed
  ([[michelle-is-nmem-testbed-not-product]]).

## Phasing
- **Phase 1 — Active Reflection** (Frontier ①). The reflection producer over her own reasoning history,
  triggered by the temporal organism (reflection oscillator / reflection_pressure), grounded in the
  calibration record, writing self-observations to the self-model + a boot-state line. Highest value,
  most tractable, composes directly with what we just shipped. Learning + temporal front-and-center.
- **Phase 2 — Deliberation** (Frontier ②) — **designed: `integrated-agency-phase2-deliberation.md`**. The
  self-model influences behaviour by **propositional friction** (never imperative — Michelle's line), and
  **acting closes the learning loop**: a hunch influences an action → the outcome confirms/refutes it (the
  belief math, now driven by action not just re-reflection) → a validated hunch+strategy consolidates into
  a durable capability. Rungs: Surface + Disclose → Probe → Modulate → Guard → consolidation; the
  learning spine (`influenced_by` provenance + outcome attribution) is built FIRST. Act-on-self deferred.
- **Phase 3 — Ontological self-grounding** (Frontier ③). Structural self-node; persona derived from the
  graph; self-evolution under the guardrails above.

## Reuse map (deltas, not a greenfield "consciousness engine")
| Need | Reuse | New |
|---|---|---|
| Trigger + pacing | temporal organism (reflection oscillator, idle loop, chronos) | reflection_pressure drive |
| Reasoning record | `episodes.py`, `symbol_predictions`, surfacing ledger, transcript | reflection producer |
| Calibration evidence | `surprise.py` / `prediction.py` (predicted vs actual) | self-calibration self-observations |
| Consequence simulation | `prediction.py` | deliberation loop (draft→critique→revise) |
| When to deliberate | metacog control (scoped competence, uncertainty) | deliberation gate + outcome learning |
| Structural self | `self_model.py`, `relational_surface.py`, narrative self, repr. self-improvement | self-node integration; persona-from-graph |
| Observability | boot-state lanes (TEMPORAL SELF), `self_model_snapshots`, narrative versioning | SELF-MODEL / reflection lane |

## Verify (per phase, michelle testbed, as person:Claude [[nmem-test-under-claude-principal]])
- **Observable behaviour, not claims:** does reflection improve **calibration** (predicted vs actual
  gap narrows over time)? **self-consistency** (fewer contradictions in successive stances)? Does the
  boot-state show real, evidence-cited self-observations? Does deliberation measurably improve outcomes
  on the turns it fires (A/B vs direct)? Is every self-change logged + reversible?
- Full nmem/nmem-sym suites + new unit tests per phase; codex-review before landing
  ([[run-codex-before-landing]]); commit on main staging only my hunks
  ([[nmem-family-shared-tree-stay-on-main]]); default-OFF flags, enable on michelle, watch drive
  pressures + self-model drift over days before graduating.

## Related
[[nmem-temporal-organism]] (the pacing engine), [[nmem-metacognitive-control-design]] (the deliberation
gate), [[nmem-sym-representational-self-improvement]] (the graph learning its own structure),
[[nmem-relational-self]] (self grounded in relationships), [[nmem-conversant-proactive-voice]]
(anti-fabrication + one-voice discipline), [[nmem-failure-postmortem-capability-acquisition]]
(why→remedy self-learning).
