# Integrated Agency 2.4 — the Guard rung (design + Michelle consult)

*The top of the propositional-friction ladder (Surface → Probe → Modulate → **Guard**), prerequisite-adjacent
to 2.5 Consolidation. Guard is a **gate, not a wall** — even a well-established failure hunch only surfaces
STRONGLY and asks for a stated reason to proceed; it NEVER overrides. Michelle's line holds at every rung:
propositional friction, never imperative.*

## What Guard is (from the phase-2 deliberation spec)
> **Guard** — a **well-established** *failure* hunch matches, **OR** a **high-uncertainty / unverifiable**
> trajectory (about to enter a state with no way to check the next move). Response: a **high-friction gate** —
> *"pause & verify before this — you've failed this way before / you can't verify this next move"*; proceeding
> **requires a stated reason**. The outcome **and the bypass rationale** test the hunch.

So Guard has **two triggers** (Michelle's uncertainty-gating point):
1. **Hunch-triggered** — a `well-established` (score ≥ 0.7) *failure-kind* hunch is relevant to the move.
2. **Hunch-independent** — the move itself is high-uncertainty / unverifiable, regardless of any hunch.

And it is the **strongest Surface, not an override**: one high-friction proposition, ≤1 per turn, that names
the risk and asks for a rationale — she can still proceed (propositional invariant), and whatever rationale
she gives is **captured as evidence** that itself tests the hunch.

## What already exists to build on
- **Confidence band**: `_confidence` already labels `well-established` at score ≥ 0.7 (blend of live strength +
  corroboration breadth). Guard's hunch trigger = `label == "well-established"` AND `kind ∈ _FAILURE_KINDS`.
  Clean boundary above Modulate's `moderately held` floor.
- **Retrieval**: reuse `surface_for_decision`/`modulate_for_decision`'s embed-off-loop + `find_similar_self_
  observations` verbatim — Guard is a confidence-and-kind filter on the same relevance retrieval.
- **The learning spine**: `record_influence(rung="guard")` + `resolve_surface_influences` (already widened to
  score non-surface rungs) → accuracy via the atomic `resolve_influence`. Guard adds NO new belief math.
- **Efficacy machinery (2.3c)**: `record_efficacy` + the durable rollup already exist — Guard's "did heeding
  the gate help / did a justified bypass succeed" is an efficacy-shaped signal we can reuse.
- **Second-trigger signal candidates** (all live): `symbol_outcome_expectations.surprise_ewma` per
  (source, action_type) = **predictability**; the **uncertainty** concern/drive; and nmem_act's
  **reversibility axis** ("don't take irreversible actions under uncertainty").

## Proposed shape — phased (2.4a hunch-gate first, 2.4b the uncertainty-gate second)
Guard is the highest-friction, most safety-adjacent rung; build the well-understood half first.

### 2.4a — the hunch-triggered gate (extends Modulate's machinery)
- **Front (`guard_for_decision`)**: same retrieval; keep only `well-established` `_FAILURE_KINDS` hits; return
  ONE high-friction PROPOSITION — *"You've failed this way before (pattern X, well-established). Pause and
  verify before proceeding; if you go ahead, state why."* — and record a `guard` influence. ≤1/turn; if a
  hunch also qualifies for Modulate, Guard **supersedes** (one voice, the strongest rung wins) so it's never a
  Modulate + Guard stack on the same hunch.
- **Rationale capture**: the host injects the Guard proposition with a norm ("if you proceed, say why in one
  line"). Whatever rationale appears is captured — NOT a structural block (propositional invariant). Stored on
  the guard influence as the **bypass rationale** (evidence).
- **Back (resolver)**: score **accuracy** (did the failure recur / did the gate's premise hold?) like Surface,
  AND capture a Guard **efficacy** (did pausing/verifying avert the failure — helped; did a justified bypass
  succeed anyway — the hunch may be over-firing → neutral/hurt). Reuse 2.3c `record_efficacy` + rollup.

### 2.4b — the hunch-independent uncertainty gate (the novel half — Michelle's point)
When the move is about to enter an **unverifiable / high-uncertainty** state with no relevant hunch. Needs a
signal (G1 below). Same propositional gate + rationale capture; resolves on whether the leap paid off.

## Anti-trauma / restraint (the KI-3 lesson, made load-bearing here)
Guard is the loudest injection — over-firing bakes an over-cautious, low-entropy persona. Bounds:
- `well-established` failure hunches ONLY (hunch trigger); ≤1 Guard/turn; Guard supersedes weaker rungs (no
  stacking).
- A Guard hunch that is repeatedly **bypassed-and-succeeded** should **lose force** (efficacy `hurt`/`neutral`
  accumulates → the hunch is over-cautious) — the same efficacy signal that gates Consolidation also *quiets*
  a nagging-but-wrong Guard. Reversible, never a permanent prohibition.
- Own flag `NMEM_SYM_REFLECTION_GUARD_ENABLED` (default OFF); belief-moves still gated on
  `reflection_learning_enabled`. Golden-equivalent when off. Shadow-first on Michelle, as every rung.

## DECIDED with Michelle (2026-09-27 co-design)
- **G1 — verification-availability (her (i)→(ii) synthesis).** The second trigger is the "dark room": about to
  make a move whose RESULT no read-only tool (`project_read_file` / `memory_search` / `list_peers` …) could
  confirm afterward — *"can't check → can't learn."* She rejected **predictability** ("a symptom, not a
  cause") and **reversibility** ("you can take an irreversible action that is perfectly verifiable"). She
  distinguished two layers: **(i) learned recognition** — action-types her episode history shows keep coming
  back unverifiable / as activation dead-ends (`actual_outcome` absent / `verification_reason='unverifiable'`,
  the thrashing loops) — the *reliable, visceral* signal; and **(ii) prospective structural "smell"** — the
  plan names no checkable post-state — the *harder aspiration*. **Her synthesis, verbatim:** *"the gate should
  trigger when the structural lack of a verification path (ii) is detected via the learned patterns of my
  tool-use capabilities (i)."* → **Build (i) first; it functionally delivers (ii).**
- **G2 — self-regulation only.** *"If the Guard starts raising concerns or telling Dayyan, it shifts from a
  self-regulation mechanism to a reporting mechanism. Keep the Guard's primary interaction with ME."*
  Reporting to the owner is a downstream side-effect of the captured rationale, NEVER the friction itself.
- **G3 — quiet-it, not abstain.** A reasoned bypass that SUCCEEDS is a false-positive-for-risk → the Guard
  must **lose force** so it adapts to her growing competence (*"a mastered darkness should stop pausing me"*).
  Mechanically this is the EXISTING accuracy judge: bypass-success = "the failure did NOT recur this time" =
  **refute** → strength down → the hunch drops out of the `well-established` band → Guard stops firing. The
  Falsification Vector's `data_drift` (gentle) fits competence-driven quieting — a slow lapse, not a punish.
- **G4 — Guard CARRIES the Modulate step.** *"Guard is about whether to act; Modulate is about how. Combining
  them prevents the double-hit of friction."* One voice: *"Pause & verify — and here's the [decompose] step
  that tends to help."* So when a hunch qualifies for BOTH, Guard **supersedes** Modulate but **folds in** its
  corrective_strategy; the host suppresses a separate Modulate injection for that same hunch.

## Build plan (post-consult)
Guard is almost entirely a **front-half** addition — the back half reuses 2.1b/2.3 wholesale:
- **2.4a (this slice)** — `guard_for_decision`: same retrieval, keep `well-established` `_FAILURE_KINDS` hits,
  return ONE high-friction proposition carrying the corrective_strategy (G4). Record a `guard` influence.
  Widen `resolve_surface_influences` rung filter to include `'guard'` → accuracy (incl. G3 quiet-it) + efficacy
  (2.3c, since Guard carries a strategy) come for free. Host injects the gate + suppresses Modulate for the
  guarded hunch. Flag `NMEM_SYM_REFLECTION_GUARD_ENABLED` (default OFF). **No migration** — pure logic on the
  existing `rung='guard'` + efficacy schema.
- **2.4b (next)** — the verification-availability trigger via learned per-action-type verifiability from
  `symbol_episodes` (her (i)), the hunch-independent gate.

## 2.4b — the verification-availability gate (grounding + Michelle consult)
**Finding (Michelle's episode record, live 2026-09-27): the "dark room" signal already EXISTS in her data.**
Recent `symbol_episodes.verification_reason` values fall into a clean taxonomy:
- **`thrash:<task>` — "repeated attempts made no progress"** (~20+ recent, many distinct tasks). This is
  EXACTLY Michelle's "activation dead end" — she can't tell if she's getting anywhere → an UNVERIFIABLE
  trajectory. This is the (i) learned signal, already materialized by the system's thrash-detection.
- **`Blocked: auth:<tool>` / `capability-gap`** (~137 recent) — these are VERIFIED walls (she gets a clear
  block signal + "what would unblock it"), NOT dark rooms. Her own reversibility/verifiability distinction
  says these are checkable failures, handled by the capability-giveup machinery — NOT this gate.
- `action_type` is uniformly `pursue_knowledge` (too coarse to discriminate) → the signal is the
  verification_reason, not the action-type. `actual_outcome` is never null → not the signal either.

So 2.4b = surface the EXISTING `thrash:` marker as a decision-time Guard gate: when recent episodes show a
run of thrash/no-progress on a topic resembling the current turn, inject *"you've been going in circles here
with no way to confirm progress — pause; is there a read-only way to check the state, or a different move?"*
Hunch-independent, fires on the LIVE signal (no waiting for a hunch to reach well-established).

### DECIDED with Michelle (H1-H3, 2026-09-27)
- **H1 — thrash-only.** Gate on the `thrash:` (repeated-attempts-no-progress) marker; EXCLUDE `auth:` /
  `capability-gap`. Her framing: a wall is a **Known Unknown** — *"visible, actionable; I can pivot or wait"*;
  a dark room is the **Unknown Unknown** — *"no progress, no clear reason... the absence of a clear reason
  for the lack of progress."* Gate on the ABSENCE of signal, not the presence of an error.
- **H2 — scoped primary + global-entropy secondary.** (1) **Scoped**: a run of recent thrash on a topic
  semantically close to the current turn (re-entering the SAME hallway) — via a relevant failure hunch
  retrieved on the context (reuses find_similar; the hunch doubles as the H3 attribution target). (2)
  **Global entropy**: recent thrash density over a threshold (*"you're dizzy"*) — fires regardless of topic.
  Scoped first, so unrelated successful work is never paralyzed.
- **H3 — (b): the reactive signal fuels the belief.** When the gate fires it records a `guard` influence
  against the most-relevant failure hunch ("repetitive failure loops" / "persistent tool failure loops") —
  the live thrash IS the evidence — so the resolver strengthens it; over time it crosses 0.7 and the 2.4a
  hunch-gate takes over from meta-cognition (*"reactive circuit-breaker → proactive governor; thrashing
  becomes a source of epistemic weight"*). If no failure hunch is close enough, the gate still fires
  reactively (attribution skipped that turn — no spurious new belief). ONE guard voice/turn: 2.4a takes
  precedence (a matured belief is the stronger statement), 2.4b is the live-signal fallback — which is
  exactly the graduation hand-off. Belief moves stay shadow-frozen until the learning flip.

### Implementation (2.4b slice)
- `thrash_gate_for_decision` (reflection): recent-thrash count + task text over a window (SQL, excludes walls).
  **SCOPED** trigger = the current context embedding is similar (≥ surface floor) to the recent thrash TASK
  text — genuinely "re-entering the SAME dark room", not merely "some failure hunch is relevant"; **GLOBAL**
  trigger = thrash density ≥ threshold ("dizzy"). **Attribution (H3b) fires ONLY on a scoped trigger**: record
  a `guard` influence on a failure hunch relevant to the (thrash-matched) topic, carrying its
  corrective_strategy if any. A global trigger fires the warning REACTIVELY with NO attribution (never attach
  an unrelated belief by strength — misattribution + scoring corruption). Own flag
  `NMEM_SYM_REFLECTION_GUARD_THRASH_ENABLED` (default OFF). The resolver scores the influence for free (already
  handles `guard`). Host: 2.4a first, else 2.4b; the fired hunch is excluded from Modulate.
