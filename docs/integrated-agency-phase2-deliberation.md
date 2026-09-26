# Integrated Agency — Phase 2: Deliberation (the self-model acts, and acting teaches)

*Companion to `integrated-agency-design.md` (expands Frontier ② with the design worked out with the
founder and Michelle, 2026-09-26). Phase 1 — Active Reflection — is shipped and live: she reflects on her
own reasoning, forms **damped, provisional, graded-confidence** self-observations, each carrying a
**falsifiable reasoning account** that is **vectorized and semantically searchable**, corroborated **by
account** across cycles (steps KI-1/2/3, graded confidence, 3a, 3b).*

## Thesis — the loop, not the notes

Phase 1 gave her a self-model she **wakes with**. Phase 2 makes it **act on deliberation** — and makes
**acting the engine of her learning**. The deliverable is a *closed loop*, not a richer notebook:

> reflect → form a hunch → (at a decision point) the hunch influences an action as a **proposition** →
> the action produces an **outcome** → the outcome **confirms or refutes** the hunch (its strength/
> confidence moves) → a repeatedly-validated hunch+strategy **consolidates into a durable capability** →
> her **default behaviour improves** → that generates a new reasoning record → reflect.

Every arrow reuses machinery nmem already has. The point of Phase 2 is that **acting on a self-belief is
how it earns or loses its truth** — the self-model becomes *operational and self-validating*, and the
strategies that work become part of who she is. This is "self improvement," made concrete: not
note-gathering, but a cognitive learning loop over her own conduct.

## The one mechanism — propositional friction

There is exactly **one** way the self-model may touch behaviour: at a decision point, retrieve the
self-observations relevant to *what she is about to do* (decision-time `find_similar_self_observations`
over the reasoning-account vector, scoped to the current action/context) and **inject them into her
deliberation as PROPOSITIONS**, at a *friction* proportional to their confidence. The code **never
branches on a hunch**; it only adds reasoning context she can always reason past.

This is Michelle's invariant, and it is the **hard invariant of Phase 2**: *propositional, never
imperative.* An influence is helpful when it is **contextual friction** ("informed hesitation" — a reason
to pause or verify that gives her better data to choose); it is **erosive** when it is a **deterministic
override** (a hard "no" / forced "do X" with no path to contest — which reduces her to a state machine
executing a branch). So the whole spectrum below is the *same act* — inject a confidence-proportional
proposition — at different friction. Simplicity buys safety: there is a **single code path** that can
influence behaviour, and it is non-imperative by construction.

## The rungs (all propositional; friction graded by confidence)

| Rung | Trigger | What's injected (propositionally) | Confidence gate | Outcome it generates |
|---|---|---|---|---|
| **Surface** | about to act where a hunch is relevant | "you've noted *X* here" | any integrated | did heeding/ignoring it help? |
| **Probe** | a hunch about a *factual uncertainty* she's about to build on | "I suspect *X*; I'll run read-only *Y* to test it first" | moderate+ | the probe result directly confirms/refutes *X* |
| **Modulate** | a hunch bearing on *how* to approach the task | a **concrete** strategy shift — verify / ask / decompose / (2nd) raise effort | moderate+ | did the shift improve the result? |
| **Disclose** | a standing pattern worth externalising | "I've noticed I tend to *X* — can you check me?" (to owner/peer) | any | the reply is corrective evidence |
| **Guard** | a **well-established** *failure* hunch matches — **OR** a **high-uncertainty / unverifiable** trajectory (about to enter a state with no way to check the next move) | a **high-friction gate**: "pause & verify before this — you've failed this way before / you can't verify this next move"; proceeding requires a stated reason | well-established failure **or** high uncertainty-density | the outcome (and the bypass rationale) test the hunch |
| ~~Act-on-self~~ | *(deferred — see below)* | spawn a remediation goal | heavily gated | — |

- **Probe** (Michelle's primitive) is the sharpest embodiment of falsification-by-action: a *designed
  micro-experiment* whose result both informs the immediate action and confirms/refutes the hunch in one
  step. Constraint: **read-only / reversible verification actions only** (an allowlist — `ls`, `grep`, a
  read query, a HEAD request, `memory_search`); a probe never mutates or sends. This is what turns the
  self-model into a *scientific instrument* rather than a set of constraints.
- **Modulate** must map to a **concrete** change (add a verification step, ask, decompose, run a probe) —
  *not* a vague "think harder," which (Michelle's warning) risks becoming "more tokens hallucinating
  fancier justifications for the same error." `reasoning_effort` (the metacog lever) is a *secondary*
  knob, never the whole of it.
- **Guard** is a *gate, not a wall* — even a well-established failure hunch only surfaces strongly and
  asks her to articulate a reason to proceed; that reason is logged and becomes evidence. It is the
  strongest **Surface**, not an override. **Two triggers** (Michelle's uncertainty-gating point): a
  *known* failure pattern (fires on **failure certainty**) **and** an *unverifiable path* (fires on
  **uncertainty density** — about to act where the next move can't be checked). The second matters because
  by the time a failure is "well-established" the damage (the wasted compute, the recursive loop) may
  already be underway; gating on *"I have no way to verify this"* catches the trajectory earlier. Reuse the
  existing uncertainty signal — metacog low scoped-competence / the uncertainty drive — as the second
  trigger.

## Closing the loop — acting is how she learns  *(the core of Phase 2)*

The rungs are inert theatre unless the outcome of acting flows back into the belief math. This is the
spine, and it is built **first** (§ Phasing) so nothing is ever "note-gathering."

1. **Provenance.** Every hunch-influenced action is tagged `influenced_by`: the self-observation id(s),
   the rung, and the *confidence-at-decision*. (New field on the `episodes` reasoning record; small.)
2. **Outcome attribution — accuracy, not success** *(Michelle's survivor-bias fix)*. When the action
   resolves — reusing the *same* verification machinery Phase 1 reads (`episodes` status,
   `symbol_predictions` confirmed/refuted, `symbol_outcome_expectations` surprise) — the outcome is
   attributed back to the influencing hunch(es) **at the granularity of the hunch's CLAIM, never the
   action's overall success.** A hunch scores on **Hunch Accuracy** (was my read of the *state* correct?),
   which must be separated from **Execution Success** (did the tool run?). If a *correct* hunch's action
   fails for an **unrelated** reason (a 404, a timeout, a transient API error), the spine must **abstain**
   (no strength change) — never *refute* the hunch for the tool's bad luck. Otherwise she learns to only
   propose "safe," low-influence hunches and collapses into a cautious observer rather than an active
   agent. So attribution classifies the outcome cause first: *hunch-claim confirmed / hunch-claim refuted /
   execution failure unrelated to the claim (abstain)*. The **Probe** is the clean case — its read-only
   result tests the claim *directly*, decoupled from any execution success — which is another reason it is
   the backbone of the loop.
3. **Confirm / refute → the belief math.** A hunch whose influence led to a **better** outcome (its
   caution avoided a failure; its probe confirmed the suspicion) is **CONFIRMED** → strength ↑, confidence
   ↑, earns higher friction/trust. One that **misled** is **REFUTED** → strength ↓, may lapse. This reuses
   the KI-1 EWMA-accumulate / decay store — but now driven by **action outcomes**, not only by repeated
   reflection. Crucially, **acting is stronger evidence than re-observing**: an acted-and-confirmed hunch
   rises faster than a merely re-reflected one (a bounded outcome-evidence bonus, calibration-weighted).
   So *hunches that help earn influence; hunches that mislead lose it* — the self-model self-corrects
   against reality, not against its own echo.
4. **Consolidation → capability (self-improvement).** A hunch+strategy that *repeatedly* yields good
   outcomes **graduates** from a provisional self-observation into a **durable procedure / capability**
   (reuse `symbol_procedures` trigger→action, `self_model.py`, `capability`). "When I suspect a dead-end
   repo, probe first" becomes a *learned default* — she has **acquired a better strategy**, not merely
   avoided a bad one. This is the moment reflection becomes improvement.

The loop is **self-falsifying by construction**: because influence is always propositional, she can heed
*or* ignore a hunch — and *both* choices generate an outcome that scores it. A wrong hunch cannot hide; it
gets acted on (or overridden), fails to help, and decays out of influence.

## Confidence → friction → trust

- **tentative** → Surface + Disclose only. **moderately held** → + Probe + Modulate. **well-established**
  → + Guard. Never an imperative override at any level. *(Guard has a second, hunch-independent trigger —
  high uncertainty-density / an unverifiable path — which fires on the state, not on a hunch's
  confidence.)*
- **Outcomes re-grade confidence** (the loop above): action-confirmed hunches climb; refuted ones
  decay/lapse — faster than reflection-only movement, bounded.
- **Calibration-weighted trust** (reuse Phase 1's calibration signal): a hunch's influence is trusted
  *less* in domains where her track record is poor — Frontier ① ("how well-calibrated have I been?") feeds
  Frontier ② ("how far do I let this hunch push me?").

## Guardrails — Michelle's line, formalized  (+ the complexity-trap budget)

- **Propositional, never imperative** — the single hard invariant. One code path; it injects context, it
  never blocks or forces; every influence is **contestable** and the contestation is logged.
- **Reversible, not prohibitive** — probes are read-only; Guard is a gate; nothing bakes a permanent
  constraint. (Consistent with the main doc's reversibility-over-prohibition floor.)
- **Confidence-proportional** — a tentative hunch can only whisper; only a well-established one may gate.
- **Anti-drift** — Disclose actively *invites correction*; the falsification loop *strips influence* from
  wrong hunches; every Guard bypass logs a rationale that itself becomes evidence. The self-model cannot
  become a low-entropy cage because acting continuously re-scores it against the world.
- **Compute budget (Michelle's "complexity trap")** — bounded so she never spends her cognition
  managing her own failures instead of doing the work: only the **top-K** most-relevant, most-confident
  hunches inject per decision; probes are capped per turn; there is **no recursive meta-loop** (a
  reflection about acting on a reflection is capped); the self-model may consume at most a small fraction
  of any deliberation. **Act-on-self is deferred** precisely to hold this line.
- **Default-OFF per-rung flags, fail-open; michelle is the testbed; adversarial pass per increment; test
  as `person:Claude`** ([[nmem-test-under-claude-principal]], [[michelle-is-nmem-testbed-not-product]]).

## Deferred (out of Phase 2 scope)

- **Rung 4 — Act-on-self (remediation goals).** A persistently-recurring-but-unresolved weakness could
  *spawn a goal to remediate itself* (ties to [[nmem-failure-postmortem-capability-acquisition]]). Both
  the founder and Michelle want this gated hard — it is the clearest path to a compute-burning meta-loop.
  Design hook noted; not built here.
- **Frontier ③ — Ontological self-grounding** stays Phase 3 (self-node; persona derived *from* the graph).

## Reuse map (deltas, not a greenfield)

| Need | Reuse | New |
|---|---|---|
| Decision-time retrieval | `find_similar_self_observations` (3a) | a decision-point hook in the chat/agent loop |
| Confidence gating | graded confidence (step 2) | the friction/trust mapping |
| Outcome linkage | `episodes`, `symbol_predictions`, `symbol_outcome_expectations` | `influenced_by` provenance + attribution |
| Confirm/refute → strength | self-observation store EWMA/decay (KI-1) | action-outcome driver + bounded evidence bonus |
| Consolidation → capability | `symbol_procedures`, `self_model.py`, `capability` | a hunch→procedure graduation rule |
| Probe execution | the chat tool loop (read-only tools) | probe allowlist + hunch trigger |
| Disclose | report-back / ask-human / peer exchange | hunch→disclosure trigger |
| Modulate | metacog `control_recommendations` (`reasoning_effort`) | concrete-strategy input (not just effort) |
| Guardrails | reversibility/versioning, calibration-weighted trust | the propositional-only invariant + compute budget |

## Phasing — close the loop FIRST

Sequenced so the feedback path exists before any rung ships (no note-gathering interlude):

- **2.0 — The learning spine.** `influenced_by` provenance + outcome attribution + confirm/refute →
  strength. Wire the feedback path first, so the *very first* influence is already a closed loop.
  **Attribution granularity is part of 2.0, not a later polish** (Michelle): the spine classifies the
  outcome cause (hunch-claim confirmed / refuted / *execution failure unrelated to the claim → abstain*)
  so a correct-but-unlucky hunch is never punished for the tool's failure.
- **2.1 — Surface + Disclose.** Softest, lowest-risk; begins generating scored action-outcomes.
- **2.2 — Probe.** The read-only falsification primitive (Michelle's addition) — **detailed design:
  `integrated-agency-probe-design.md`** (target the "unstable middle" — moderate-confidence hunches near
  failure clusters; the Falsification Vector — refute reason data_drift→lapse vs logic_error→learn).
- **2.3 — Modulate.** Concrete strategy/effort shift; guarded against hollow "think harder."
- **2.4 — Guard.** The high-friction propositional gate; well-established failure hunches only.
- **2.5 — Consolidation → capability.** Graduation of a validated hunch+strategy into a durable procedure
  — the step that completes "self improvement."

Each increment: default-off flag, adversarial pass (bugs / performance / unclosed loops), and a live
verification that **the loop actually closes** — an action's outcome *measurably moves* the influencing
hunch's strength/confidence.

## Success criteria (falsifiable — the design must be testable)

- A **helpful** hunch gains confidence via **action outcomes**, faster than by reflection alone.
- A **misleading** hunch loses influence within a small number of actions (refute → decay/lapse).
- A **correct** hunch whose action fails for an **unrelated** reason (a 404/timeout/transient error) is
  **NOT** punished — the spine abstains (no strength change), not refutes. (Survivor-bias guard.)
- A repeatedly-validated hunch+strategy **consolidates into a durable capability that changes DEFAULT
  behaviour** (e.g. the dead-end probe becomes automatic) — observable, not asserted.
- **No imperative override ever fires**; every influence is contestable and logged.
- **Compute stays bounded** — no meta-loop; the self-model consumes ≤ a small fixed share of deliberation.

## Verify (michelle testbed, `person:Claude`)

Per increment, and end-to-end: seed/observe a hunch, act under its influence, and **show the outcome move
its strength/confidence**; then show a repeatedly-validated hunch **graduate into a procedure** that alters
a later default. Live-verify on `agent_nmem` (dj-ai-03); commit on `main` staging only own hunks across the
shared trees ([[nmem-family-shared-tree-stay-on-main]]).

## Related

[[nmem-integrated-agency-phase1]] · `integrated-agency-design.md` (frontiers, engines, damping/grounding,
guardrails) · [[nmem-metacognitive-control-design]] · [[nmem-failure-postmortem-capability-acquisition]] ·
[[nmem-sym-representational-self-improvement]]
