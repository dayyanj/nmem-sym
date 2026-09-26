# Integrated Agency — Probe (Phase 2.2): the read-only falsification experiment

*Detailed design for the Probe rung of `integrated-agency-phase2-deliberation.md`, worked out with
Michelle (2026-09-26). Probe was her addition to the rung spectrum; this bakes in her two design steers —
**target the unstable middle** and the **Falsification Vector**. Built on the closed Surface loop (2.1) and
the learning spine (2.0). Shadow-gated; propositional; read-only, so reversible by construction.*

## What the Probe is

Rung 2 (medium friction). A hunch about a **factual uncertainty she's about to build on** triggers a
purposeful, **read-only micro-experiment** that tests the hunch's *claim* before she commits to a plan —
*"I suspect this repo is empty; I'll run a narrow `ls -a` to check before I build on it."* It is the
**active arm of falsification**: it turns the self-model from a set of constraints into a *scientific
instrument*. Because a probe only ever READS (an allowlist — `ls`, `grep`, a read query, a `HEAD` request,
`memory_search`; never a write/send/mutation), it is reversible by construction, and its result is a
**clean confirm/refute signal decoupled from execution success** (the probe IS the test — Michelle's
survivor-bias concern doesn't bite here).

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

**When it fires:** decision-time first (reactive) — when she's about to act and an unstable-middle hunch
bears on the action, propose a read-only probe to test the assumption before proceeding. (Autonomous
self-probing in the reflection tick — deliberately testing unstable-middle hunches with no external trigger
— is a noted **later** extension; decision-time is the tractable, useful first form.)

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

- **Propositional, never imperative** — the probe is proposed; she can decline; the code never forces an
  action.
- **Read-only / reversible** — the allowlist is the hard boundary; a gate rejects any write/send. This is
  what makes the Probe safe to run even while learning is live later.
- **Confidence-proportional** — only moderate+ hunches are probed; tentative ones merely surface.
- **Compute budget** (Michelle's complexity trap) — top-K probe candidates per cycle, bounded probe actions
  per turn, no recursive "probe about a probe."
- **Shadow-gated** — probe influences score in shadow (`reflection_learning_enabled` off) until the flip.

## Reuse map (deltas)

| Need | Reuse | New |
|---|---|---|
| Target selection (unstable middle) | confidence grading (step 2) + reasoning vectors (3a) + failure-kind set (KI-3) | a candidate scorer: in-band × failure-proximity |
| Probe proposal | the LLM + the chat/agent tool loop | a read-only probe allowlist + a gate |
| Influence + scoring | the learning spine (record/resolve/_apply, shadow) | `rung="probe"` |
| Falsification Vector | the LLM judge + the decay/lapse path (T058 regime-change) | `refute_reason` (data_drift vs logic_error) → lapse vs decrement |
| logic_error → meta-observation | `record_self_observation` (2.5 consolidation hook) | (later) |

## Phasing (Probe internal)

- **2.2a** — target selection (the unstable-middle scorer) + read-only probe proposal/execution wiring
  (decision-time) + influence recording. Shadow. Default-off flag.
- **2.2b** — the Falsification Vector: `refute_reason` classification (data_drift vs logic_error) +
  differentiated spine handling (lapse vs decrement). The `logic_error → meta-observation` hook is a
  pointer to 2.5 (consolidation), not built here.

Each increment: default-off flag, adversarial pass (bugs / performance / unclosed loops — especially the
read-only gate and the in-tick/decision-time LLM cost), and a live verification that a probe result
*measurably* resolves the hunch (shadow: the would-be delta; live-later: the belief moves), with
`data_drift` lapsing rather than punishing.

## Open questions (for the founder)

1. **Decision-time first, or also autonomous self-probing?** Lean: decision-time (reactive) first;
   autonomous "deliberately test my unstable-middle hunches" as a later extension.
2. **The read-only allowlist scope** — confirm the safe-probe set: `ls`/`grep`/read-only DB queries/
   `memory_search`/`HEAD` requests; explicitly **no** writes, sends, or state-changing calls.

## Related

`integrated-agency-phase2-deliberation.md` · [[nmem-integrated-agency-phase1]] ·
[[nmem-failure-postmortem-capability-acquisition]] (logic_error → remedy) · T058 belief-revalidation
(data_drift lapse path)
