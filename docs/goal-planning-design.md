# Goal planning & feasibility — "CAN I achieve this? HOW?" (DESIGN ONLY)

> Status: **design-only**, founder-directed (2026-09-10). A new nmem-sym capability that fills the missing
> stage between a goal and its execution. Separate concern from the pressure-handling/affective arc
> (`pressure-handling-design.md`), though it shares the honesty discipline and directly addresses the floored-
> dominance finding (baseline-t0): an agent with goals but no execution path is faithfully low-agency.

## 0. The gap (grounded in the current code)
The goal lifecycle today: `objective → decompose_goal` (graph-similarity split into sub-*objectives*, the WHAT) →
`find_matching_procedures` → if none, `resolve_impasse` sets `impasse_type="no_procedure"`, injects a little
novelty+competence pressure, and **returns** (goals.py:615-638). Nothing bridges a sub-objective to a concrete
HOW, and nothing asks whether the goal is even achievable. So a goal with no obvious executor sits at
`progress=0`. Abandonment is PRIORITY-GATED, not time-based as first written: `goal_impasse_threshold`
defaults to **3**, but `abandon_stale_goals` only culls goals below the priority-abandon threshold — so
LOW-priority goals abandon fast while HIGH-priority ones are never stale-abandoned and **replan forever** (why
michelle's 4 seeded objectives sit at 160-271 cycles).

**Evidence (michelle t0):** 112/115 active goals impassed, all `progress=0`, `impasse_type=no_procedure`,
160-271 cycles, since her creation — her 4 seeded objectives + their decomposed "Establish: …" research
subgoals, none executable because she has no actuators/procedures (`procedure_match_rate=0`). The competence-
pressure nudge *gestures* at "I lack a capability" but never closes the loop.

## 1. The missing stage
A **means-ends planning + feasibility** step that turns "no matching procedure" from a dead-end into a decision.
Two sub-steps: **feasibility (CAN I?)** then **plan (HOW?)**. It runs as a nmem-sym capability, host-fed with the
available actuators, driven by the agent_core lifecycle loop (§6).

## 2. Proactive vs reactive — a gate decides (founder #1)
Both mentalities have merit: **proactive** (project-manager — plan before attempting) and **reactive**
(wait-and-see — only plan when it actually impasses). A per-goal **gate** chooses:
- **Proactive** when the goal is high-priority, deadline-bearing, or owner/externally-given (`source_type=external`)
  — plan the route up front rather than burn an impasse cycle discovering it's unexecutable.
- **Reactive** (default) for speculative / low-priority / drive-spawned goals — don't pay planning cost on goals
  that may never matter; plan only if/when they reach `no_procedure`.
The gate keys on `priority`, `deadline`, `source_type`, and a planning-cost/cooldown budget. Default reactive
keeps cost bounded; escalation to proactive is the exception, not the rule. (The gate is itself cheap + structural
— no LLM.)

## 3. Feasibility — fast structural check, then an ADVERSARIAL three-bucket review (founder #2, #4)
**Stage 3a — fast structural pre-check (no LLM, cheap):** does an existing `self_capability` / a host-declared
actuator / a `find_matching_procedures` hit already serve this? If yes → straight to plan/bind (§4). This keeps
the common case off the LLM.

**Stage 3b — adversarial LLM feasibility review** (only when 3a finds no obvious route). Structured, skeptical —
it must **partition the goal's requirements into three buckets** and is prompted to be *honest, not optimistic*
(hallucinating feasibility is the same self-deception the affective arc fights — an unachievable goal dressed as
achievable is a lie to oneself):
- **EXISTS** — capabilities / host actuators / knowledge the agent already has that apply.
- **OBTAINABLE** — what it can *try* to acquire, each tagged with an acquisition METHOD (§5): compose existing
  procedures · use a host actuator it hasn't tried · **request from the owner/founder** · **self-install** on a
  computer it has access to.
- **UNOBTAINABLE** — hard limitations with no acquisition path → **honest termination**: record a
  `self_limitation` in the self-model and resolve the goal cleanly (NOT an endless impasse; NO false guilt).
Inputs: the goal, the self-model (`self_capability`/`self_limitation` nodes + `self_capability_stats`), the
host-declared actuator set, relevant graph knowledge, and prior approaches recalled from **nmem** (LTM /
commitments) via the bridge. Output: the partition + a confidence.

## 4. Planning — HOW, validated (no hallucinated tools)
For EXISTS + OBTAINABLE, produce a concrete **plan**: an ordered set of steps, each bound to a REAL executor —
an existing procedure, a host-declared actuator, or an acquisition subgoal (§5). The plan is **validated against
the actual registry** before it's accepted: a step may bind only to a procedure that exists or an actuator the
host declared (`context['actuators']`, the metacog pattern) — invented tools are rejected and bounce the step to
OBTAINABLE or UNOBTAINABLE. Bounded (step count, depth, cost). Accepted steps become subgoals with a bound
executor, so `progress` can finally move; the parent leaves `no_procedure`.

## 5. Acquisition — the OBTAINABLE loop (host-mediated; founder #2)
nmem-sym does NOT execute acquisition (it's host-agnostic) — it emits a typed **acquisition intent**; the host
runtime executes and reports back, and on success registers the new capability/actuator so replanning can bind it:
- **compose** — combine existing procedures into a new one (nmem-sym-internal; procedural composition).
- **learn** — a procedure emerges from promoted episodes (`compile_procedures`/`_promote_to_procedure`) — indirect
  and data-driven (procedures are NOT LLM-invented), so "learn" = "do the thing enough that it promotes," often
  itself a plan of host-actuator steps.
- **request-owner** — surface a capability request to the founder/owner through the host ("michelle needs tool X
  to pursue goal Y") — a human-in-the-loop gate; the founder provides/installs the tool or declines.
- **self-install** — for an agent with `computer_use`, install/obtain the tool on its own machine via the host's
  computer-use actuator. Powerful → **approval-gated** (§7).
The existing `no_procedure` competence-pressure nudge is subsumed: instead of a vague drive nudge, the agent now
has a concrete acquisition subgoal with a method.

## 6. Placement + driver (founder #3)
- **Capability in nmem-sym** — it owns goals (`symbol_goals`), procedures (`procedural.py`), the self-model
  (`self_model.py`), graph knowledge, and LLM access (`vllm_backends`; precedent: `drives_goal_llm_enrich`/A5
  already LLM-touches goals). Reads **nmem** via the bridge for prior approaches.
- **Host supplies** the actuator set (like `metacog context['actuators']`) and **executes acquisition intents**
  (install / ask-founder). nmem-sym stays host-agnostic.
- **Driven by agent_core** via the existing `bridge.run_goal_lifecycle(owner_agent=…)` seam
  (`goal_lifecycle_external`, the B-ii cutover — one driver). Hooks: the `no_procedure` branch of
  `resolve_impasse` (reactive) + a pursue-time call gated by §2 (proactive).

## 7. Guardrails (determinism-first, same discipline as the arc)
- **Honest feasibility** — the 3b review is adversarial/skeptical; it may not mark UNOBTAINABLE things OBTAINABLE.
  An over-optimistic planner is a self-deception vector; a calibration/eval check on feasibility accuracy is part
  of the build (did OBTAINABLE things actually get obtained?).
- **Validate plans against the real registry** — bind only to existing procedures / host-declared actuators.
- **Bounded + cooldown** — no re-planning a goal every cycle; plan depth/step/cost caps; a per-goal plan is cached
  until its inputs change.
- **Approval gates** on the powerful acquisition methods — `self-install` and `request-owner` route through the
  host's approval path (the founder is in the loop for installing software / granting tools).
- **Structural-first** — 3a (no LLM) handles the common case; the LLM only runs when there's genuinely no obvious
  route.

## 8. Why this matters (the payoff)
It addresses the core reason an agent gets *stuck*: goals with no execution path. It replaces the perpetual
`no_procedure` impasse with one of three honest outcomes — **plan & execute**, **acquire then execute**, or
**honestly terminate** — and it is the faithful fix for the floored-dominance finding: an agent that can advance
its goals, acquire what it needs, or cleanly let go of the impossible has *real* agency (dominance rises because
it's earned, not cosmetic). Needed by the rebuilt michelle (with `computer_use`) and the main DJ-AI alike.

## 9. Open questions for review
1. **Gate policy** — exact keys/thresholds for proactive vs reactive (priority/deadline/source), and the planning-
   cost budget.
2. **request-owner channel** — how a capability request surfaces to the founder (host notification / Teams /
   approval card) and how a grant registers a new actuator back into the agent.
3. **self-install scope + approval** — what an agent may install, and the approval contract (founder-gated).
4. **Feasibility eval** — how we measure that the adversarial review is *honest* (OBTAINABLE→obtained rate;
   UNOBTAINABLE false-positives), to keep it from becoming an optimism generator.
5. **Relationship to the competence drive** — does an acquisition subgoal satisfy/!replace the competence-pressure
   nudge, and how does acquisition success feed `self_capability`?

## 10. Codex pass-1 outcome — direction sound, design under-specified (5 P1 + 4 P2)
The adversarial pass confirmed the DIRECTION but found the design under-specifies its integration with the
existing (intricate) goal machinery and rests on a few unsupported assumptions. A v2 must resolve these before
build. The standouts reframe the design:

- **P1 · Procedures are NOT executable callables (reframes §4).** A `Procedure` is an edge/node sequence +
  preconditions + expected outcome; `find_matching_procedures` is embedding-similarity and doesn't check
  preconditions hold. A "real procedure id" can be irrelevant/unusable. **The real executors are the HOST
  ACTUATORS** — plans must bind to those; procedures are remembered *approaches*, not callables. Also "steps
  become subgoals" loses ORDERING (the host selector ranks by priority, has no dependency-readiness, excludes
  `pursuing`), so plan order isn't preserved.
- **P1 · Planning hooks conflict with the existing impasse state machine (§§2,6-7).** Need explicit states
  (planning / executable / running / awaiting-acquisition / retryable / terminal) + rules for what advances/resets
  impasse age and blocks legacy re-decomposition — else low-priority acquisition is abandoned instantly while
  high-priority acquisition loops.
- **P1 · CAN-I is not decidable from the current self-model (§3).** `self_capability`/`self_limitation` +
  `self_capability_stats` are too coarse to conclude a *concrete* goal is UNOBTAINABLE.
- **P1 · compose/learn acquisition is unresolved (§5).** Procedures come ONLY from promoted episodes; there's no
  on-demand compose/learn mechanism — those routes are hand-wavy as written.
- **P1 · Host-mediated acquisition is expressible but not a protocol (§§5-6).** The request→execute→register-back
  contract across the nmem-sym/host boundary must be defined, not assumed.
- **P2 · The gate/cooldown don't bound system-wide planning or preserve urgency** (top-20-by-priority admission
  lets high-priority goals monopolize; re-decompose doesn't dedup; cache "until inputs change" must exclude
  ordinary `updated_at` churn) — need inherited urgency + root/per-agent budgets + admission fairness.
- **P2 · "Honestly terminate" can leave a stuck tree or regenerate the goal.** Parent progress = achieved / ALL
  children, so an abandoned acquisition child blocks the parent; resolving a parent doesn't cancel descendants;
  A5 dedups only vs OPEN goals so the same concern respawns; an abandoned goal doesn't close its obligation. Need
  active-plan membership, descendant cancellation, retry-suppression that survives terminalization, and
  `credit_procedures=False` on feasibility rejection (don't penalise a stored procedure without a trial).
- **P2 · OBTAINABLE→obtained isn't measurable with the current schema** — no assessment/requirement-id/method/
  verified-registered records; needs immutable linked assessment+acquisition records distinguishing
  unattempted / pending-approval / denied / failed / verified-obtained.
- **P2 · Dominance/competence payoff is not implied — and has a perverse incentive.** Dominance counts every
  active goal with `impasse_cycles>0` as impassed, so a *valid long-running plan still depresses dominance*, while
  **terminating goals improves the ratio without any execution** (an abandon-to-feel-agentic trap). The formula
  rewards `procedure_match_rate`, not host-actuator availability; and the competence/novelty nudge needs a
  `drives` accumulator both lifecycle callers OMIT (competence's action is `extract`, not acquire). Dominance must
  be decoupled from raw impasse-count and measured on *verified advancement*, not plan-creation.

**v2 agenda (before any build):** (a) define the goal state machine + how planning interacts with impasse-age /
abandon / re-decompose; (b) bind plans to HOST ACTUATORS with an ordering/dependency contract (procedures are
hints, not executors); (c) the host acquisition protocol (request→execute→register-back) + immutable
assessment/acquisition records (also the measurement substrate); (d) a feasibility model that can actually decide
UNOBTAINABLE (or restrict to EXISTS/OBTAINABLE and never assert UNOBTAINABLE cheaply); (e) decouple the dominance
signal from raw impasse-count and reward only verified advancement. Direction approved; **not buildable as §§1-9
stand.** Still design-only; no urgency (it's for the rebuilt michelle, not the live system).

## 11. Codex pass-2 (gpt-5.6-terra, diverse prior) — convergence + refinements
A second, independent adversarial pass on a different model **converged on every P1/P2** from §10 (procedures
aren't executors; CAN-I not decidable; planner-vs-impasse-state conflict; host acquisition needs a first-class
contract not telemetry; measurement schema absent; and the same catch that `run_goal_lifecycle` calls
`resolve_impasse` with NO `drives` accumulator so the competence nudge never fires). Two independent reads agreeing
is strong evidence these are real. Net-new refinements folded into the v2 agenda:
- **Feasibility trichotomy: supported / unsupported / UNKNOWN — never infer "impossible" from MISSING evidence.**
  Absence in the self-model is *unknown*, not unobtainable; an LLM minting a `self_limitation` then terminating
  would turn sparse evidence into durable FALSE self-belief — the same honesty failure the affective arc guards
  against (don't manufacture a limitation, as we don't manufacture guilt). This replaces §3b's UNOBTAINABLE→
  terminate with UNKNOWN→defer (keep, don't self-limit).
- **Impasse-threshold correction:** default `goal_impasse_threshold=3` (not ~100); abandonment is priority-gated —
  low-priority abandons fast, high-priority replans forever. The state machine must add `awaiting_approval` /
  `awaiting_host` / `blocked` states EXCLUDED from stale-abandon, and **attempt-based, not tick-based** failure
  counting (every lifecycle tick currently increments `impasse_cycles`).
- **`self_capability_stats` is written unscoped** (`agent_id=""`, bridge.py:2345) despite scoped goal ownership —
  a pre-existing bug the CAN-I check would inherit; fix scoping before relying on it.
- **Registry entries need full descriptors** — action schema, authority, parameters, quotas, safety/approval,
  availability, outcome verifier — bound as immutable capability descriptors + a registry version, revalidated at
  dispatch. "A host actuator named X exists" ≠ authorized or suitable for this concrete goal.
Both passes' verdict: **do not build as written; direction is right.** v2 reframing (terra's crisp form):
feasibility returns supported/unsupported/unknown; planning binds only to a persistent capability registry +
dispatch contract; acquisition is a durable, correlated state machine; only THEN does success/decline/timeout
data feed capability beliefs + calibration.

## 12. Build order (founder, 2026-09-10)
**Goal planning is the FIRST of the three parked designs to build**, then Loop 2h (ledger), then Loop 2g
(repertoire). Immediate next step is NOT code: both codex passes said "don't build as written," so the next step
is a **v2 design** that resolves the §10 + §11 agenda (bind plans to host actuators; feasibility =
supported/unsupported/UNKNOWN; explicit goal state machine + attempt-based failure + awaiting-* states excluded
from stale-abandon; host acquisition request→execute→register-back protocol + immutable records; decouple the
dominance signal from raw impasse-count) → codex-review the v2 → then build. Much of the core (feasibility/UNKNOWN
path, the state machine, the dominance decouple) is buildable + testable on CURRENT michelle without actuators;
the acquisition/host-contract + `computer_use` parts align with the michelle rebuild.
