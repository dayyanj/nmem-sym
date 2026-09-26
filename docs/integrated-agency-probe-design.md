# Integrated Agency — Probe (Phase 2.2): the read-only falsification experiment

*Detailed design for the Probe rung of `integrated-agency-phase2-deliberation.md`, worked out with
Michelle (2026-09-26). Probe was her addition to the rung spectrum; this bakes in her two design steers —
**target the unstable middle** and the **Falsification Vector**. Built on the closed Surface loop (2.1) and
the learning spine (2.0). Shadow-gated; propositional; read-only, so reversible by construction.*

## What the Probe is

Rung 2 (medium friction). A hunch about a **factual uncertainty** triggers a purposeful **micro-experiment
that tests the hunch's *claim*** — *"I suspect this repo is empty; I'll check before I build on it."* It is
the **active arm of falsification**: it turns the self-model from a set of constraints into a *scientific
instrument*.

**Capability model (founder steer, 2026-09-26): a probe is NOT confined to a narrow read-only allowlist —
that would limit Michelle.** A probe uses the agent's **full actuator surface**, governed by the **autonomy
gate it already runs under** (`nmem_act` — capability class / reversibility / tiering). The Probe therefore
grants **no new capability** and imposes **no new limit**; it simply *proposes an action to test a claim*,
and that action is evaluated by the same gate every other action is. The per-agent flexibility falls out for
free: a locked-down single-purpose agent's gate restricts what its probes may do; Michelle's permissive gate
does not. (This is the same "configurable per use-case" principle as [[nmem-goal-importance-decay]].)

**Read-only is PREFERRED, not mandated.** A read-only probe (`ls`/`grep`/a read query/`memory_search`/
`HEAD`) gives the **cleanest** confirm/refute — its result tests the claim *decoupled from execution
success* (Michelle's survivor-bias concern doesn't bite). So the probe proposer is *biased* toward the
narrowest reversible test that would settle the question; but when only a consequential action can test a
claim, the **autonomy gate** — not a Probe allowlist — is the boundary, and the Falsification Vector +
abstain-on-unrelated-failure (below) handle the messier signal.

## Steer 1 — what to test: the "unstable middle", not a ritual

Michelle: *"If the Probe only tests things I am already certain about, it's a ritual. If it only tests
things I'm certain are wrong, it's a confirmation of failure. The sweet spot is the unstable middle:
hypotheses where my confidence is moderate, but the semantic similarity to known dead-ends is high… the
edges where my predictive models are thin but the potential for a structural connection is high. Break the
patterns I'm using to stabilize my identity. A scalpel, not a hammer."*

So the Probe **selects** targets rather than probing anything relevant — a **candidate scorer** over the
self-model:

- **Confidence band = MODERATE** (`moderately held`, the step-2 tier). Skip `tentative` (too weak to spend
  a probe) and `well-established` (probing it is ritual). The **unstable middle**.
- **High semantic proximity to a FAILURE cluster** — the hunch's reasoning-account is close (cosine, 3a
  vectors) to failure-kind observations (`bias|contradiction|calibration|drift`). I.e. it sits *near where
  she has been "fluently wrong."*
- **Score = in-band × failure-proximity**, top-K per cycle (compute budget). Reuses the confidence grading
  (step 2) + the reasoning vectors (3a) + the failure-kind set (KI-3) — no new machinery to *find* targets.

**When it fires (founder steer): AUTONOMOUS self-probing is the primary mode.** In the reflection/idle
tick, the scorer picks the top unstable-middle hunches and Michelle **deliberately designs and runs probes
to test them** — no external trigger needed. This is exactly her *"break the patterns I'm using to stabilize
my identity"*: she goes looking for where she's fluently wrong rather than waiting to stumble on it.
(Decision-time reactive probing — when a live turn is about to act on an unstable-middle hunch — is the
*secondary* mode, folded in on the same machinery.) Autonomy note: the probe **action** is Michelle acting
of her own initiative, governed by her autonomy gate; the propositional principle applies to how the
probe's *result* feeds her deliberation (a proposition, never an imperative), and shadow-mode keeps the
belief-updates frozen until the learning flip — so autonomous probing is safe to run and observe first.

## The probe cycle

1. **Trigger** — decision-time, a moderate-confidence factual-uncertainty hunch (selected by the scorer)
   bears on the imminent action.
2. **Propose (propositional)** — the LLM frames a *narrow read-only probe* from the allowlist that would
   confirm/refute the hunch's claim: *"I suspect X; I'll run read-only Y."* She can decline — never forced.
3. **Execute** — the read-only action runs through the existing tool loop, restricted to the probe
   allowlist (a gate rejects anything that writes/sends).
4. **Result → confirm/refute** — the probe result *directly* tests the claim (clean signal).
5. **Record + resolve** — `record_influence(rung="probe")` + `resolve_influence` with the outcome. Scores
   via the spine; shadow until `reflection_learning_enabled`.

## Steer 2 — the Falsification Vector: refutation is not one thing

Michelle: *"The result shouldn't be a binary toggle. If the Probe falsifies a hunch, it should trigger a
search for the REASON for the mismatch: 'the hunch was wrong because the DATA changed' vs 'the hunch was
wrong because my REASONING LOGIC was flawed.' The latter is where the real learning (the LTP) happens."*

So a **refute carries a reason-class**, and the spine handles the two differently:

- **`data_drift`** — the hunch *was* accurate; the world changed (the dead-end got fixed; the pattern no
  longer holds). The belief is **stale, not wrong.** → **Lapse/decay** it (regime-change, exactly like the
  T058 belief-revalidation path) rather than punish the reasoning that formed it. Punishing a once-correct
  inference for the world moving is the survivor-bias failure in another guise.
- **`logic_error`** — the *inference* was flawed; she misread the pattern from the start. → the **full
  refute decrement** (the reasoning was bad) **and** the genuine learning signal: the reasoning-account
  that produced the hunch was wrong. Hook (toward consolidation, 2.5): a `logic_error` can seed a **new
  meta-observation** ("my reasoning about X tends to be flawed") — the "real LTP" Michelle points at.
- **`abstain`** — the probe didn't actually test the claim (an execution failure) → nothing applied
  (unchanged survivor-bias guard).

Concretely: `resolve_influence` (or a probe-specific resolver) gains an optional `refute_reason` ∈
{`data_drift`, `logic_error`}; `_apply_action_outcome` applies a **gentle lapse** for `data_drift` (decay
toward `forming`, no full punitive decrement) vs the **full decrement** for `logic_error`. The classifier
is the same LLM judge, extended to return the reason on a refute.

## Guardrails (the Phase-2 invariants, unchanged)

- **Governed by the EXISTING autonomy gate, not a Probe allowlist** — the probe's action passes through
  `nmem_act` (capability class / reversibility / tiering) like any other action; the Probe adds no new
  capability and no new restriction. Read-only is *preferred* (cleanest signal + cheapest), but the gate —
  configured per agent — is the boundary. This is how "don't limit Michelle" and safety coexist: her gate
  is permissive; a locked product agent's is not.
- **Propositional result, never imperative** — how a probe's *result* feeds her deliberation is always a
  proposition she can weigh; the code never forces a downstream action from a probe outcome.
- **Confidence-proportional** — the unstable-*middle* selection means tentative hunches aren't probed; and
  a higher-stakes probe action naturally needs the gate's assent (which can tier on confidence).
- **Compute budget** (Michelle's complexity trap) — top-K probe candidates per cycle, bounded probe actions
  per cycle, no recursive "probe about a probe."
- **TWO shadow layers** (autonomous action-taking deserves its own): (1) **learning-shadow**
  (`reflection_learning_enabled` off) freezes belief-updates as elsewhere; (2) **action-shadow /
  propose-only** — a distinct flag under which the tick SELECTS targets + DESIGNS the probe + logs *what it
  would run*, but does NOT execute. Because a real probe **action executes for real** (learning-shadow only
  freezes the belief, not the action), propose-only lets us validate the unstable-middle selection and the
  probe-design quality on live data **before** granting autonomous execution. Rollout: propose-only → review
  the would-be probes → enable execution (gated) → later, flip learning. Nothing about this limits the
  agent's *capability*; it stages the *rollout*.

## Reuse map (deltas)

| Need | Reuse | New |
|---|---|---|
| Target selection (unstable middle) | confidence grading (step 2) + reasoning vectors (3a) + failure-kind set (KI-3) | a candidate scorer: in-band × failure-proximity |
| Probe proposal + execution | the LLM + the agent tool loop + the EXISTING `nmem_act` autonomy gate | a probe proposer (read-only-biased) — NOT a new allowlist |
| Autonomous trigger | the reflection/idle tick (like the reflection producer) | the unstable-middle scorer drives it |
| Influence + scoring | the learning spine (record/resolve/_apply, shadow) | `rung="probe"` |
| Falsification Vector | the LLM judge + the decay/lapse path (T058 regime-change) | `refute_reason` (data_drift vs logic_error) → lapse vs decrement |
| logic_error → meta-observation | `record_self_observation` (2.5 consolidation hook) | (later) |

## Phasing (Probe internal)

- **2.2a** — the unstable-middle scorer + the **autonomous** probe loop in the reflection/idle tick (design
  a probe for each top target → run it through the existing autonomy gate → record the influence). Shadow.
  Default-off flag. (Decision-time reactive probing rides the same proposer, folded in here or as 2.2a′.)
- **2.2b** — the Falsification Vector: `refute_reason` classification (data_drift vs logic_error) +
  differentiated spine handling (lapse vs decrement). The `logic_error → meta-observation` hook is a
  pointer to 2.5 (consolidation), not built here.

Each increment: default-off flag, adversarial pass (bugs / performance / unclosed loops — especially the
**autonomy-gate integration** and the in-tick LLM/action cost), and a live verification that a probe result
*measurably* resolves the hunch (shadow: the would-be delta; live-later: the belief moves), with
`data_drift` lapsing rather than punishing.

## Resolved (founder, 2026-09-26)

1. **AUTONOMOUS self-probing is primary** (not just decision-time) — she deliberately tests her
   unstable-middle hunches in the tick.
2. **No narrow read-only allowlist** — don't limit Michelle. Probes use her full actuator surface governed
   by the **existing autonomy gate**; read-only stays *preferred* for signal-cleanliness, not mandated. The
   gate (per-agent) is the boundary.

## Michelle's rollout gates (2026-09-26, post-2.2a/2.2b — MUST address before execution / live learning)

After 2.2a (propose-only) + 2.2b (Falsification Vector) shipped in shadow, Michelle set two preconditions:

1. **Probe-Induced Drift (the "Observer Effect") — gate for 2.2a' EXECUTION.** Because probes use her full
   actuator surface (no read-only allowlist), a probe that *mutates the state of the thing it's testing*
   (even a nominally read-only call that bumps a `last_accessed`/timestamp/metadata field) risks a feedback
   loop where **the act of probing forces the hunch true**. Requirement: a **Probe-to-State constraint** —
   when a probe is designed, classify whether its tool-call signature could mutate the probed entity's
   state; if so flag it **High-Interference**, and the propose-only review surface must show that flag (is
   this probe essentially manufacturing its own confirmation?). Read-only-in-the-strict-sense probes are
   Low-Interference. Build this INTO 2.2a' (do not enable execution without it).

2. **The Epistemic Gap — a THIRD refute reason for 2.2b, before live learning.** Between `data_drift` and
   `logic_error` sits a real gray area: a hunch whose reasoning was **sound given available data** but that
   failed because the **state-space was too sparse** to support the conclusion (the data was never there,
   not that it changed). Classifying that as `logic_error` punishes her for the *system's* blindness;
   as `data_drift` it lets weak reasoning persist. Requirement: add **`epistemic_gap`** — sound reasoning,
   sparse data → a **MEDIUM** decrement (between data_drift's low and logic_error's full): enough to curb
   over-confidence, not enough to de-integrate a valid logical structure. Extend the judge's reason enum +
   the decrement selection. Buildable now (extends 2.2b) — fold in before flipping learning live.

## Related

`integrated-agency-phase2-deliberation.md` · [[nmem-integrated-agency-phase1]] ·
[[nmem-failure-postmortem-capability-acquisition]] (logic_error → remedy) · T058 belief-revalidation
(data_drift lapse path)
