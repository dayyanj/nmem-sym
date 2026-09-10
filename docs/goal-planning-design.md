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

---

# V2 DESIGN (resolves the §10 + §11 agenda; codex-review target)

## 13. The reframe — goal planning is a state machine over a capability registry
V1 framed this as "bridge a goal to a procedure." Both passes killed that: procedures are *remembered
approaches* (embedding-matched node/edge sequences + preconditions, [procedural.py:80](../src/nmem_sym/procedural.py#L80)),
NOT callables — `find_matching_procedures` is similarity and never checks a precondition holds. **The real
executors are HOST ACTUATORS** (the `context['actuators']` the metacog seam already consumes,
[bridge.py:2126](../src/nmem_sym/bridge.py#L2126)). So v2 is four things, in dependency order:

1. **A goal *plan-state* machine** (§14) orthogonal to `status`, with attempt-based (not tick-based) failure and
   explicit awaiting-* states excluded from stale-abandon.
2. **A feasibility model** (§15) returning **supported / unsupported / unknown** — never inferring "impossible"
   from missing evidence (an LLM minting a `self_limitation` then terminating = manufacturing a durable false
   self-belief, the exact honesty failure the affective arc guards against).
3. **A persistent capability registry** (§16) of host-declared actuator *descriptors* (immutable, versioned) that
   plans (§17) bind to — with ordering/dependency preserved in plan steps, not lost to child-goal priority.
4. **A durable acquisition state machine** (§18) with a real host protocol (request→execute→register-back) and
   immutable correlated records — which is *also* the measurement substrate (§20). Only verified advancement then
   feeds capability beliefs, calibration, and the decoupled dominance signal (§19).

**michelle-grounding:** §14 (state machine), §15 (feasibility→unknown/defer, which is the HONEST outcome when she
has no actuators), §19 (dominance decouple), and the two wiring-bug fixes (§19.3) are buildable + testable on
**current** michelle with zero actuators. §16–§18 (registry, actuator-bound planning, acquisition) align with the
**rebuild** (computer_use + tools). That split is the build plan (§21).

## 14. The goal plan-state machine (resolves §10-P1-states, §11 attempt-based)
Do **not** overload `status` (its 4 active values drive indexes + every lifecycle query). Add an **orthogonal
`plan_state`** column + an **`attempts`** counter on `symbol_goals`; `status` stays as-is.

```
plan_state:  none → assessing → { feasible | deferred | blocked } → planned → executing → { done | failed }
                                       │
  unsupported/unknown─────────────────┘ (deferred, NOT terminated)
```
- **none** — legacy / not yet touched by the planner (today's behavior; additive).
- **assessing** — feasibility review in flight (§15).
- **feasible** — assessment says *supported*; ready to plan (§17).
- **deferred** — *unknown* feasibility (no evidence either way) OR *unsupported-but-acquirable*: keep the goal, do
  NOT self-limit, do NOT abandon; re-assess on a cooldown or when inputs change (new actuator registered, new
  capability evidence).
- **blocked / awaiting_host / awaiting_approval** — a plan exists but a step needs host action (§18); **excluded
  from stale-abandon and from the impasse tick** (it's not the agent's fault it's waiting).
- **planned → executing → done/failed** — a validated plan is bound and steps dispatch (§17).

**Attempt-based failure (not tick-based).** Today the lifecycle blindly does `impasse_cycles += 1` every run
([goals.py:864](../src/nmem_sym/goals.py#L864)) — a goal that never got a real attempt still "ages." v2: the tick
increments `impasse_cycles` **only for goals in `plan_state IN (none, assessing, feasible)`** (genuinely
un-actioned) and `attempts` increments **only on a real dispatch outcome** (§17). `abandon_stale_goals` and
`detect_impasses` gain `AND plan_state NOT IN ('deferred','blocked','awaiting_host','awaiting_approval','executing','planned')`
so:
- a **valid long/waiting plan never stale-abandons** (kills the high-priority-replans-forever churn + the
  low-priority-instant-abandon asymmetry from §0);
- an **unknown-feasibility goal defers** instead of looping `no_procedure` forever;
- abandonment is reserved for goals that are *both* un-actionable *and* not deferrable (explicit
  `plan_state='failed'` after attempt exhaustion, still priority-gated).

## 15. Feasibility — supported / unsupported / unknown (resolves §10-P1-CANI, §11 trichotomy)
Replaces §3's EXISTS/OBTAINABLE/UNOBTAINABLE. The verdict is a **trichotomy**, and **UNKNOWN is the default**:

- **Stage 15a — structural pre-check (no LLM).** For each requirement the goal implies, consult (i) the scoped
  **capability stance** ([capability.py:105](../src/nmem_sym/capability.py#L105)): `strong`→supported,
  `weak`→unsupported-*with-evidence*, `unfamiliar`/absent→**unknown**; (ii) a **registry** hit (§16) →
  supported-if-available; (iii) a `find_matching_procedures` hit as a *hint only* (remembered approach, not proof).
  The common case (an available actuator or a known-strong capability) resolves here, off the LLM.
- **Stage 15b — adversarial LLM review, ONLY on the unknowns.** Skeptical, honesty-first. It may reclassify
  unknown→supported (evidence surfaced) or unknown→unsupported **only with a cited basis**; it may **NOT** assert
  impossibility from absence. Output partitions requirements into **has / can-try-to-acquire(+method) / unknown**.
- **The honesty invariant:** absence of evidence ⇒ **unknown ⇒ defer (keep the goal)**, NEVER a minted
  `self_limitation` + terminate. A `self_limitation` node may be written **only** from *verified* repeated failure
  (the existing `self_model` promotion path, [self_model.py:615](../src/nmem_sym/self_model.py#L615)), never from a
  planning guess. (Symmetric with the arc: we don't manufacture guilt; we don't manufacture incapacity.)

Every assessment is persisted immutably (§20) so OBTAINABLE→obtained and UNKNOWN-resolution rates are measurable.

## 16. Capability registry — host actuator descriptors (resolves §11 full-descriptors, §10-P1-executors)
A new **persistent, versioned registry** of what the agent can actually *do*. "An actuator named X exists" ≠
authorized/suitable, so each entry is a full immutable **descriptor**:

`capability_registry(id, agent_id, name, action_schema jsonb, authority, parameters jsonb, quota jsonb,
approval_required bool, availability, outcome_verifier, registry_version int, descriptor_hash, created_at,
superseded_at)`. Immutable rows: a changed actuator = a NEW row + bumped `registry_version` + `superseded_at` on
the old one. **Revalidated at dispatch by `descriptor_hash`** — a plan bound to version N is rejected if the
descriptor changed under it (bounces the step back to planning). Host registers/updates via a new bridge method
`register_actuators(agent_id, descriptors)`; nmem-sym stays host-agnostic (it stores + binds, never invents).
Generalizes the ephemeral `context['actuators']` name-set into a durable, describable contract.

## 17. Planning — bind to actuators, preserve order (resolves §10-P1-executors, §10-P2-termination)
For a `feasible` goal, produce a **plan** in two new tables (ordering + dependency live HERE, not in child-goal
priority which the host selector can't honor — §10-P1):
- `goal_plans(id, goal_id, state{draft|accepted|executing|done|failed|superseded}, registry_version, …)`
- `goal_plan_steps(id, plan_id, step_index, requirement, capability_id→registry, depends_on int[], state{pending|
  ready|running|done|failed|blocked}, attempts, last_outcome, …)`

A step binds **only** to a registry `capability_id` (validated at accept AND re-validated at dispatch by hash, §16)
or an acquisition request (§18) — **invented tools are rejected**. A step is **ready** when its `depends_on` are
`done` (real dependency-readiness, not priority ranking). Dispatch runs ready steps via the host; the step outcome
(success/failure) increments the GOAL's `attempts` (§14) and, on success, advances `progress`. Bounded: step count,
depth, cost cap; the plan is cached until `registry_version` changes or an input the assessment cited changes
(**not** ordinary `updated_at` churn — §10-P2).

**Termination hygiene (§10-P2):** resolving a goal **cancels its descendant plan + acquisition requests**
(no stuck tree); feasibility *rejection* calls `_reward_goal_procedures(..., credit=False)` (don't penalize a
stored procedure never actually tried); a `failed`/terminal goal **closes its obligation** and writes a
retry-suppression marker that survives terminalization (A5 dedups only vs OPEN goals → the same concern would
respawn otherwise).

## 18. Acquisition — durable state machine + host protocol (resolves §10-P1-protocol, §10-P1-compose/learn)
V1's compose/learn were hand-wavy (procedures only come from promoted episodes, [procedural.py:559](../src/nmem_sym/procedural.py#L559)).
V2 makes acquisition a **first-class, correlated state machine**, host-executed:

`acquisition_requests(id, goal_id, plan_step_id, agent_id, capability_name, method{compose|learn|request_owner|
self_install}, state{unattempted→pending_approval→{approved→executing→{verified_obtained|failed}} | denied},
request_payload jsonb, host_ref, result jsonb, created_at, updated_at)` + an immutable `acquisition_events` log for
every transition (the correlation/measurement trail, §20).

- **compose** — nmem-sym-internal: synthesize a composite procedure from existing ones (the one route that does
  *not* need the host); still only a *hint*, success proven by a real dispatch.
- **learn** — emit the sub-plan of host-actuator steps whose repetition promotes a procedure
  (`compile_procedures`); "learn" = "do it enough that it promotes," not LLM-invent.
- **request_owner / self_install** — **host protocol**: nmem-sym emits a typed intent (the row @ `pending_approval`);
  the host runs its approval path (founder-in-the-loop), executes (asks founder / installs via `computer_use`),
  then calls back `register_actuators` (§16) + transitions the row to `verified_obtained`. The goal sits in
  `awaiting_host`/`awaiting_approval` (§14) meanwhile — excluded from abandon. **Approval-gated** per §7.

## 19. Dominance + competence — reward verified advancement (resolves §10-P2-dominance, §11 wiring)
### 19.1 Decouple dominance from raw impasse-count
Today `impasse_rate = goals(impasse_cycles>0)/active` ([interoception.py:249](../src/nmem_sym/interoception.py#L249))
punishes valid long plans and **rewards abandonment** (terminal goals leave the denominator with zero execution).
Replace the single `−0.35·impasse_rate` term with **earned agency**, computed from plan-state:
- **stuck_rate** = goals in `plan_state IN (none,assessing,feasible)` with `attempts=0` **and** not `deferred` /
  `blocked` / `awaiting_*`, over active goals → the genuine "I can't act" signal (negative weight).
- **advancement_rate** = goals with a `done`/`running` plan step OR rising `progress` OR a live acquisition, over
  active → **earned** control (positive weight).
- Deferred/blocked/awaiting goals are **neutral** (neither stuck nor advancing — honest: waiting isn't helpless).
- Terminal goals are **excluded from both** → abandonment can no longer inflate dominance. Dominance rises only
  from *verified* advancement, not plan-creation and not abandonment.

### 19.2 `procedure_match_rate` → `actuator_coverage`
The dominance formula rewards `procedure_match_rate` (similarity hits), not whether the agent can actually execute.
Add/副-weight **actuator_coverage** = fraction of active goals whose feasibility is `supported` by a *registry*
entry. On current michelle (no actuators) this is 0 — faithfully low dominance — and rises as the rebuild registers
tools. (Keep `myelination_ratio`; it's real.)

### 19.3 Two wiring-bug fixes (both cheap, both on current michelle)
- **Pass `drives` into `resolve_impasse`.** `run_goal_lifecycle` omits it ([goals.py:887](../src/nmem_sym/goals.py#L887))
  so the competence/novelty nudge never fires; thread `self._drives` through the bridge wrapper
  ([bridge.py:2256](../src/nmem_sym/bridge.py#L2256)). (In v2 the nudge is *subsumed* by an acquisition subgoal, but
  the plumbing must exist.)
- **Scope `self_capability_stats`.** The coarse writer omits `agent_id` → rows land at `agent_id=''`
  ([bridge.py:2366](../src/nmem_sym/bridge.py#L2366)) while the reader queries scoped ([capability.py:172](../src/nmem_sym/capability.py#L172))
  → the CAN-I check (§15a) would read nothing. Pass `agent_id=self._agent_id or ""`. Pre-existing bug the feasibility
  check would inherit; fix before relying on it.

## 20. Measurement substrate (resolves §10-P2-measurable)
The immutable `goal_feasibility_assessments` (§15) + `acquisition_requests`/`acquisition_events` (§18) are the
eval substrate. Derivable without new instrumentation:
- **OBTAINABLE→obtained rate** = `verified_obtained / (attempted acquisitions)` per method — the core honesty metric
  (does "can-try" actually pan out?).
- **UNKNOWN-resolution** = how unknowns later resolve (supported vs unsupported-with-evidence) — detects an optimism
  or pessimism bias in 15b.
- **false-incapacity guard** = count of `self_limitation` writes that a later success contradicts → must trend to 0
  (the honesty invariant, §15).
- **feasibility calibration** = predicted `supported` vs realized dispatch success.

## 21. Build phases
**Phase G1 — state machine + honesty + dominance, on CURRENT michelle (no actuators).**
`plan_state`/`attempts` columns + the tick/abandon/detect guards (§14); feasibility 15a→unknown/defer using
capability stance (§15, LLM 15b optional/off first); `goal_feasibility_assessments` table (§20); the dominance
decouple (§19.1) + both wiring fixes (§19.3). **Payoff even with zero actuators:** michelle's 112 `no_procedure`
goals move to `deferred` (honest) instead of looping + aging; dominance stops being floored by impasse-count and
stops rewarding abandonment. Fully testable now.

**Phase G2 — registry + actuator-bound planning (aligns with the michelle rebuild).**
`capability_registry` + `register_actuators` (§16); `goal_plans`/`goal_plan_steps` + validated binding + ordering
(§17); `actuator_coverage` into dominance (§19.2). Needs host-declared actuators → lands with the rebuild.

**Phase G3 — acquisition (needs host protocol + computer_use).**
`acquisition_requests`/`acquisition_events` + the request→execute→register-back protocol + approval gates (§18);
compose/learn routes. Closes the OBTAINABLE loop.

**Schema note:** nmem-sym uses idempotent `CREATE TABLE IF NOT EXISTS …_SQL` ensured at setup (the migration-017/018
pattern) — the library's normal path, NOT the refinery's alembic (refinery constraints untouched). New columns on
`symbol_goals` via `ALTER TABLE … ADD COLUMN IF NOT EXISTS` (mirrors the existing `owner_agent` backfill,
[goals.py:64](../src/nmem_sym/goals.py#L64)). **Codex adversarial review before G1 lands** (standing methodology).

## 22. Open questions for the v2 codex pass
1. **plan_state orthogonal to status** — is an orthogonal column the right call vs new top-level statuses? (chose
   orthogonal to avoid touching the 4-active-status invariant everywhere; confirm it doesn't create a
   status×plan_state combinatorial hole a query misses).
2. **stuck vs deferred boundary (§14/§19.1)** — is "unknown⇒deferred⇒neutral-for-dominance" exploitable (defer
   everything to avoid looking stuck)? Need the cooldown/re-assessment to force deferred→{feasible|failed}
   eventually so `deferred` can't be a permanent hiding place.
3. **registry revalidation granularity (§16)** — `descriptor_hash` per entry vs a global `registry_version`: which
   invalidates plans correctly without thrashing?
4. **attempt-based tick (§14)** — does gating the `impasse_cycles` increment on `plan_state` break the §7
   lifecycle-parity gate (`test_lifecycle_parity_unscoped_equals_old_dreamstate_set`)? Likely yes → the parity test
   must be re-baselined for the new increment rule (flagged, not silently broken).
5. **feasibility LLM cost (§15b)** — per-goal adversarial review on every unknown could be expensive at michelle's
   goal volume; confirm the 15a structural gate + cooldown bounds it.

---

# 23. V2.1 — resolutions to codex pass-3 (gpt-5.6-terra)

Pass-3 verdict: **"do not build V2 as written"** — direction/framing confirmed (procedures aren't executors; a
durable host capability contract is right), but **7 P1 seams** + 3 P2 remain. The resolutions below **supersede**
the cited v2 claims. Two are genuine redesigns (23.3 dominance, 23.4 honest-G1); the rest are specification
tightening. A third pass should re-verify 23.1 + 23.3 before G1 lands.

## 23.1 One eligibility predicate PER PURPOSE, retrofitted to every consumer (P1-①, P2-②)
The gap: adding `plan_state` + ad-hoc `NOT IN` guards to abandon/detect/tick leaves **status×plan_state escape
hatches** — `get_actionable_goals` ([goals.py:719](../src/nmem_sym/goals.py#L719)) and `mark_goal_pursuing`
([goals.py:761](../src/nmem_sym/goals.py#L761)) have no plan_state predicate, so a `deferred`/`awaiting_host` goal
that's still `active` is offered to the legacy host selector and dispatched. Fix: define a **single source-of-truth
set of named predicates**, one per PURPOSE, applied at EVERY consumer (not scattered clauses):
- **dispatchable** (host selector / `get_actionable_goals` / `mark_goal_pursuing`): `status∈active-set AND
  plan_state='executing' AND has a ready step`. Everything else (none/assessing/feasible/planned/deferred/blocked/
  awaiting_*) is NOT dispatchable.
- **impasse-aging** (the `impasse_cycles++` tick — BOTH sites, §23.10): `plan_state∈(none,assessing,feasible)`.
- **impasse-visible** (`detect_impasses`/`resolve_impasse` entry): `plan_state∈(none,assessing,feasible)`.
- **abandon-eligible** (`abandon_stale_goals`): impasse-aging AND `attempts`-exhausted AND priority-gated; NEVER
  deferred/blocked/awaiting.
- **dominance-denominator** (interoception): superseded by §23.3 (no denominator).
- **context-visible** (`find_active_goals` [goals.py:681](../src/nmem_sym/goals.py#L681), `format_goal_context`,
  obligation sync [bridge.py:1894](../src/nmem_sym/bridge.py#L1894)): surface deferred/waiting WITH their state
  label; obligation sync must stop treating `impasse_cycles>0` as impassed → use impasse-visible.
Consumers to retrofit (enumerated, so none is missed): `get_actionable_goals`, `mark_goal_pursuing`,
`detect_impasses`, `abandon_stale_goals`, `find_active_goals`, `goal_stats`, the external tick
([goals.py:864](../src/nmem_sym/goals.py#L864)) AND legacy dreamstate tick ([goals.py:1002](../src/nmem_sym/goals.py#L1002)),
obligation sync, interoception.

## 23.2 Assess-before-abandon, over ALL eligible rows, atomically (P1-① critical)
The gap: `detect_impasses` is `LIMIT 20`-by-priority ([goals.py:552](../src/nmem_sym/goals.py#L552)) but
`abandon_stale_goals` scans ALL stale rows ([goals.py:522](../src/nmem_sym/goals.py#L522)) — so in one lifecycle run
only the top 20 of michelle's 112 get assessed/deferred, and the rest are abandoned before assessment. V2's "112
goals move to deferred" was therefore false. Fix: the lifecycle runs a **feasibility-assessment/defer pass over ALL
impasse-visible rows (unbounded-but-paged) BEFORE the abandon pass**, and a goal that assesses to `deferred` leaves
abandon-eligibility **in the same transaction**. The `LIMIT 20` stays only on the legacy `resolve_impasse` path.

## 23.3 Dominance — anchor on ABSOLUTE verified throughput, NOT an active-goal ratio (P1-③, REDESIGN)
The gap (my v2 claim was **wrong**): *any* ratio over active goals lets both abandon (drops num+denom) AND defer
(drops stuck-num, keeps denom) lower `stuck_rate` → dominance rises with **zero execution**. Defer becomes a new
abandon-to-feel-agentic hiding place. Root cause = the active-goal denominator itself
([interoception.py:240](../src/nmem_sym/interoception.py#L240)). Fix: the agency term becomes a **positive,
saturating function of VERIFIED advancement EVENTS in a trailing window** — count of (a) goals achieved + (b)
plan-steps verified-`done` by the outcome verifier (§23.7/§23.8) in the last N hours, via `1 − e^(−k·events)`.
- **Absolute, not ratio:** abandoning or deferring a goal produces NO advancement event → cannot move dominance.
  Helplessness = the ABSENCE of advancement while goals exist, not a ratio. Parking everything leaves dominance low
  (honest: you parked, you didn't gain control).
- **Only VERIFIED-done counts** — a hung/running step or a live acquisition never verifies → no false agency.
  "Rising progress" is dropped (today `progress` is just achieved-child-count, [goals.py:369](../src/nmem_sym/goals.py#L369)).
- **Drop** `stuck_rate`/`advancement_rate` ratios and the `−0.35·impasse_rate` term. **Keep** `myelination_ratio`.
  Re-derive the shift/scale explicitly for the new extrema (agency term ∈[0, A_max]); the old `[-0.35,+0.65]`
  normalization no longer applies and must be restated with concrete weights.
- On current michelle (no actuators → no verified steps) dominance is honestly **low and stays low** until real
  advancement happens — the faithful signal, ungameable by abandon/defer.

## 23.4 Honest G1 reframe — NOT feasibility planning (P1-②)
The gap: on a fresh zero-actuator michelle, `assess_capability` is an exact `(agent_id,capability)` lookup
([capability.py:171](../src/nmem_sym/capability.py#L171)) with no requirement→capability extractor and no registry
→ **every requirement is UNKNOWN**, and nothing can ever change it (no registry/acquisition event, "cooldown" was
prose not schema). And a coarse historical `action_type=strong` is NOT proof the current host exposes/authorizes it
— reading it as `supported` contradicts v2's own registry premise. Resolution — **G1's value is narrower than v2
claimed**:
- G1 delivers the **plan_state machine + 23.1 predicates + 23.2 assess-before-abandon + 23.3 dominance anchor +
  wiring fixes** — NOT feasibility *planning*. Net effect on michelle: her 112 `no_procedure` goals stop the
  loop-age-abandon churn and sit honestly `deferred`; dominance stops being floored/gamed by impasse-count.
- On G1 `supported` is reachable ONLY via a registry entry (which doesn't exist until G2). So G1 **legitimately**
  yields UNKNOWN→defer by design, not by gap. Coarse action-type stats do NOT grant `supported`.
- `deferred` is not permanent-by-accident: the assessment row (§23.5) carries `next_assessment_at` + an
  `input_fingerprint` (self-model version, `registry_version`, capability-evidence hash). `register_actuators`
  (G2) + new evidence bump the fingerprint → deferred goals re-assess. On G1, with no such events, `deferred` is
  **stable by design** (nothing changed → nothing to re-assess) — honest, not a bug.

## 23.5 `goal_feasibility_assessments` — fully specified (P2-③)
Immutable; re-assessment writes a new row via `supersedes_id`. Columns:
`(id, goal_id, agent_id, verdict{supported|unsupported|unknown}, requirements jsonb
[{requirement_id, text, bucket, basis, capability_ref, method}], confidence, assessor_version,
registry_version_snapshot, input_fingerprint, supersedes_id, next_assessment_at, created_at)`. `input_fingerprint`
is the cache key; `next_assessment_at` the re-assessment clock; the whole row the §20 measurement substrate.

## 23.6 self_limitation honesty invariant — its OWN evidence standard (P1-⑦)
Correction: the existing self_model mints `self_limitation` from domain PREDICTION accuracy (`confirmed/total`,
**including expired** predictions, [self_model.py:389](../src/nmem_sym/self_model.py#L389),
[:654](../src/nmem_sym/self_model.py#L654)) — expiry is NOT a verified dispatch failure, so my "only from verified
repeated failure" claim was false about current code. Resolution:
- The feasibility path **must not consume existing `self_limitation` nodes as proof of `unsupported`** (they may be
  expiry-born). An `unsupported` verdict requires **cited evidence = verified capability-dispatch failures** (linked
  acquisition/dispatch records, §23.8), a distinct evidence class, and it writes its OWN typed record INSIDE
  `goal_feasibility_assessments` (basis + linked failure ids), NOT a self_model node. The self_model path is left
  untouched (it's an epistemic observation about predictions, not a capability claim).
- §20's false-incapacity guard gets the explicit links it needs: an `unsupported` assessment FKs its dispatch-
  failure records; a later verified dispatch-success for the same `requirement_id` flags the contradiction.

## 23.7 Dispatch protocol + descriptor-hash (P1-④)
- `goal_plan_steps` stores the **expected `descriptor_hash`** (snapshot at plan-accept), not just `capability_id`.
  At dispatch: resolve the capability **by NAME to the CURRENT non-superseded registry row** and compare its hash
  to the step's expected hash — mismatch ⇒ bounce to planning. (Reading the stored immutable old row would falsely
  match after supersession, so resolve-current-by-name is mandatory.) **Per-entry hash, NOT global
  `registry_version`** (which over-invalidates unrelated plans).
- A real **ready-step dispatch protocol replaces the priority selector** for planned goals: the host pulls READY
  steps (`depends_on` all `done`) via a NEW bridge method (not `get_actionable_goals`), each carrying
  `plan_step_id` + descriptor + `expected_hash` + a **lease/idempotency token**; the outcome callback carries
  `plan_step_id` + token + verifier result. Outcomes ([episodes.py:48](../src/nmem_sym/episodes.py#L48),
  [:86](../src/nmem_sym/episodes.py#L86)) gain `plan_step_id`/`descriptor_hash`/idempotency fields.
  `get_actionable_goals`/`mark_goal_pursuing` are reserved for legacy/unplanned goals, gated by **dispatchable**.

## 23.8 Acquisition records — correlation + honest "obtained" (P1-⑥)
`acquisition_requests` FK the RESULT: `resulting_capability_id→capability_registry.id`, `resulting_descriptor_hash`,
`verifier_result`, `approval_decision`(identity+ts), `callback_token`(idempotency) + an immutable
`acquisition_events` transition log. **`verified_obtained` requires** the verifier to confirm a CURRENTLY-available,
authorized descriptor whose lineage traces to THIS request's `callback_token` (kills same-named-unrelated registers
and stale-post-denial callbacks). Metric terms pinned: **attempted** = any request past `unattempted` (reached
`pending_approval`+); denied/timed-out/failed = attempted-not-obtained; executing-never-reported past a TTL ⇒
`failed`. No excluding-to-inflate.

## 23.9 compose/learn demoted — not dispatchable acquisitions (P1-⑤)
A composed/learned procedure is a remembered APPROACH ([procedural.py:768](../src/nmem_sym/procedural.py#L768)),
not a registry actuator, so it cannot bind to a §17 step and cannot be `verified_obtained` as a capability. The
§18 method enum narrows to **{request_owner, self_install}** (the only routes that register a real host actuator).
compose/learn, if kept, are **planning HINTS** (§17) that seed a plan of host-actuator steps — success proven only
by verified host dispatch, never "obtained capability."

## 23.10 Lifecycle-parity (P2-①)
Factual correction: `test_lifecycle_parity_unscoped_equals_old_dreamstate_set` does NOT exist in-repo (the name is
only in comments/docs), and there are TWO tick sites — external lifecycle ([goals.py:864](../src/nmem_sym/goals.py#L864))
and legacy dreamstate ([goals.py:1002](../src/nmem_sym/goals.py#L1002)). Resolution: G1 changes the increment rule
at BOTH sites (impasse-aging predicate, §23.1) and **explicitly retires tick-parity as a requirement** (changing the
increment IS the point); a new test asserts the attempt/plan_state-based increment at both sites. No silent break.

## 23.11 Net build gate
After 23.1–23.10: **G1** = {`plan_state` + 6 named eligibility predicates + assess-before-abandon + absolute-
throughput dominance + `goal_feasibility_assessments` w/ re-assessment clock + the two wiring fixes} — buildable on
current michelle; honest value = **stops the churn + de-games dominance** (NOT feasibility planning). **G2** =
capability registry + dispatch protocol + descriptor-hash + actuator-bound planning. **G3** = acquisition
(request_owner/self_install only) + correlated records. **Founder decision:** build honestly-scoped G1 now (the
substrate the rebuild stands on) vs fold G1 wholesale into the michelle rebuild. A focused codex verification on
**23.3 (dominance anchor)** + **23.1 (predicates)** is the recommended gate before G1 code lands.

## 24. G1 — BUILT (2026-09-10), gated OFF, codex-clean
Founder chose **build honest-G1 now**. Landed behind `goal_planning_enabled` (default **off** = byte-identical;
every goal stays `plan_state='none'`, which every eligibility predicate includes). Commits: `70fa871` (build) +
`6616abe` (codex P2 fixes). Full suite **1150 passed / 18 skipped**; 10 new tests in `tests/test_goal_planning_g1.py`.
- **Schema** (`goals.py`): `symbol_goals.plan_state`/`attempts` (ALTER … IF NOT EXISTS) + `goal_feasibility_assessments`
  ledger (immutable, `input_fingerprint` cache-key + `next_assessment_at` clock).
- **§23.1 predicates** (`PLAN_DISPATCHABLE`/`PLAN_IMPASSE_AGING`/`PLAN_IMPASSE_VISIBLE`/`PLAN_ABANDON_OK`) wired into
  every consumer: `get_actionable_goals`, `mark_goal_pursuing`, `detect_impasses`, `abandon_stale_goals`, both
  impasse ticks, obligation-sync.
- **§23.2/§23.4** `assess_and_defer_goals`: assess ALL impassed impasse-visible goals (unbounded) BEFORE abandon →
  G1 verdict always `unknown` → `plan_state='deferred'` + assessment row. Never mints a `self_limitation`.
- **§23.3** dominance = `w_myel·myelination + w_adv·(1−e^(−k·events))` (absolute verified-advancement; owner-scoped);
  legacy `−0.35·impasse_rate` retained when flag off.
- **§23.10** impasse tick impasse-aging-gated at BOTH sites; tick-parity retired. **Wiring:** drives → `resolve_impasse`
  on both lifecycle paths; coarse `self_capability_stats` write + its readers scoped to the agent.
- **Codex diff review** (base `7c2d41d`, terra): 0 P1, 4 P2 — all fixed in `6616abe` (scoped cap readers,
  owner-scoped advancement count, fingerprint-change re-assessment, dreamstate-path drives).
- **NEXT (founder-gated):** flip `goal_planning_enabled=1` on michelle (isolated + `goal_lifecycle_external=True`)
  and verify her 112 `no_procedure` goals move to `deferred` (not abandoned) + dominance stops being floored by
  impasse-count. Then G2 (registry + actuator-bound planning) with the rebuild.

### 24.1 LIVE on michelle (2026-09-10, verified)
Flipped `NMEM_SYM_GOAL_PLANNING_ENABLED=1` on michelle (dj-ai-03, isolated `michelle_ai` DB; her nmem-sym is an
EDITABLE install of this repo, so the commits are her runtime). Schema created on boot; the shipped
`assess_and_defer_goals` (run once, unscoped, as her `_dreamstate_goals` calls it — her goal lifecycle was ~17h
stale) produced:
- **124 impassed goals → `plan_state='deferred'`** (was: all `none`); **0 abandoned** — the loop-age-abandon churn
  is stopped. 124 immutable `goal_feasibility_assessments` rows: `verdict='unknown'`, `assessor_version='g1'`,
  `basis='no-registry'`, fingerprint `reg0|caps1`, `next_assessment_at`=+24h backstop.
- **Dominance (her live signals, via the shipped `_collect_signals`+`_compute_dominance`): NEW `0.6506` vs LEGACY
  `0.0089`.** She has **88 verified-advancement events/24h** (real achievements) but `impasse_rate=0.976` — the
  legacy formula floored her at 0.0089 *despite* that throughput; the absolute-throughput anchor reads 0.65. The
  floored-dominance finding was a signal BUG (impasse-ratio), not genuine helplessness. Ungameable: the 124
  deferrals produced no advancement event → cannot move dominance. (Her own `emotional_states` will show ~0.65 on
  the next event-tick; `WAKE_MODE=event`, no tick since the 08:29:40 restart.)
- **Caveat (G2 refinement):** the 88 "achievements" include reaped `drive_intent` verify goals that resolve
  `achieved` even on prediction *expiry* — so advancement is mildly over-credited by the pre-existing reap
  semantic. Distinguishing genuine achievement from reap-on-expiry is a G2 measurement refinement, not a G1 blocker.
- Flag left ON (founder-approved). Env backed up to `~/michelle/michelle.env.bak-g1-*`.

---

# 25. G2 BUILD-SPEC — capability registry + actuator-bound planning + dispatch (codex-review target)

G1 made no-route goals defer honestly and de-gamed dominance. **G2 turns `deferred`→`feasible`→`planned`→
`executing` for goals a host actuator can actually serve** — the feasibility-*planning* payoff. It consolidates
§16/§17/§23.7/§23.8. Design discipline: spec → codex → build the buildable core gated off (stub actuator) → codex
the diff. New flag `goal_registry_enabled` (requires `goal_planning_enabled`); off = G1 behavior exactly.

## 25.1 What's buildable+testable NOW vs needs the rebuild
**Now (stub actuator, gated):** the registry + `register_actuators`; `goal_plans`/`goal_plan_steps`; plan
validation (bind only to live registry entries, DAG check, descriptor-hash snapshot); ready-step selection +
lease/idempotency + the dispatch/outcome API; feasibility-with-registry (`deferred`→`feasible`); the LLM planner
(stubbable). **Rebuild-only:** a REAL host actuator (`computer_use`, web, etc.) actually executing dispatched
steps. Everything else is unit-testable now with a stub actuator that returns canned outcomes.

## 25.2 Schema (idempotent `CREATE TABLE IF NOT EXISTS`, the library pattern)
- **`capability_registry`** — immutable, versioned host-actuator descriptors (§16/§23.7):
  `(id, agent_id, name, action_schema jsonb, authority, parameters jsonb, quota jsonb,
  approval_required bool, availability text DEFAULT 'available', outcome_verifier text,
  descriptor_hash text, registry_version int, superseded_at timestamptz, created_at)`.
  Partial-unique `(agent_id, name) WHERE superseded_at IS NULL` → exactly one LIVE row per (agent, actuator).
- **`goal_plans`** — `(id, goal_id→symbol_goals, agent_id, state {draft|accepted|executing|done|failed|superseded},
  created_at, accepted_at, superseded_at)`.
- **`goal_plan_steps`** — `(id, plan_id→goal_plans, step_index int, requirement text, capability_id→capability_registry,
  expected_hash text, depends_on int[], state {pending|ready|running|done|failed|blocked}, attempts int,
  last_outcome jsonb, lease_token text, lease_expires_at timestamptz, updated_at)`. Ordering + readiness live HERE
  (not child-goal priority, §23.7).

## 25.3 `register_actuators(agent_id, descriptors)` (host → nmem-sym; §16)
New bridge method. For each descriptor: compute `descriptor_hash` over its content; if a live row for
`(agent_id, name)` has the SAME hash → no-op (idempotent); else `superseded_at=NOW()` the old row and INSERT a new
one with `registry_version+1`. nmem-sym STORES + binds; it never invents actuators. The host calls this at boot and
whenever its toolset changes (a G3 acquisition also calls it on `verified_obtained`). A bumped hash/version is the
re-assessment trigger that flips a `deferred` goal's `input_fingerprint` (§23.4) → re-plan.

## 25.4 Feasibility-with-registry (upgrades §15a / `_assess_feasibility_g1`)
When `goal_registry_enabled`, the structural pre-check consults the registry: if the goal's requirement(s) bind to
live registry entries (via the planner, 25.5) → `verdict='supported'` → **`plan_state='feasible'`** (not deferred).
No registry binding → `unknown`→`deferred` (G1, unchanged — UNKNOWN is never "impossible"). `input_fingerprint`
now folds `registry_version` so a newly-registered actuator re-opens deferred goals promptly (§23.4, wired in G1).

## 25.5 The planner (LLM, stubbable; §17) — HOW, validated
For a `feasible`/to-be-assessed goal, the planner (reuses the `_enrich_goal_objective` httpx+`response_format`
pattern — `response_format` is the only enforcing path, guided_json is a no-op) is handed the goal + the LIVE
registry descriptors and must return an ordered step list, each step bound to a **registry capability by id/name**
+ `depends_on`. Then **deterministic validation** (no LLM trust):
- every step's `capability_id` must resolve to a LIVE registry row → else reject the step (invented tool);
- `depends_on` must form a DAG over the plan's own step indices (no cycle, no forward-dangle);
- snapshot each step's `expected_hash` = its bound descriptor's current hash;
- bounded (step/ depth/ cost caps).
Accepted → `goal_plans.state='accepted'`, steps `pending`, goal `plan_state='planned'`. A requirement with no
registry binding stays `unknown` (→ G3 acquisition later), never a hallucinated tool.

## 25.6 Dispatch protocol (§23.7) — replaces the priority selector for planned goals
- **`next_ready_steps(agent_id, limit)`** (new bridge method): returns steps whose `depends_on` are all `done`,
  each with `plan_step_id` + the resolved descriptor + `expected_hash` + a **lease** (`lease_token` +
  `lease_expires_at`), atomically flipping them `ready→running` (a claimed step isn't re-handed until the lease
  expires). This is what a host actuator pulls — NOT `get_actionable_goals` (reserved for legacy/unplanned, gated
  `dispatchable`).
- **re-validate at dispatch:** resolve the capability by NAME to the CURRENT live row; if its hash ≠ the step's
  `expected_hash` → the descriptor changed under the plan → bounce the step to `blocked` + re-plan (don't dispatch
  a stale binding). Per-entry hash, never a global version (§23.7).
- **`report_step_outcome(plan_step_id, lease_token, status, outcome)`** (new): idempotent on `lease_token`
  (a stale/duplicate callback is ignored); `done`→advance (increment goal `attempts`, recompute progress, unblock
  dependents, a verified `done` is a §23.3 advancement event); `failed`→`attempts++`, step `failed`, plan may
  `failed` when a required step exhausts retries. A plan reaching all-steps-`done` → `goal_plans.state='done'` →
  goal resolved `achieved`.

## 25.7 Dominance/advancement tie-in (§23.3)
The G1 advancement query already counts `goal_plan_steps WHERE state='done'` (guarded; 0 in G1). In G2 that term
goes live → dominance rises from VERIFIED step completions, not plan creation. Fixes the G1 caveat (reap-on-expiry
over-credit) by grounding advancement in real dispatch outcomes as they start flowing.

## 25.8 Guardrails / honesty (unchanged discipline)
Plans bind only to live registry entries (no invented tools); UNKNOWN requirements defer (never asserted
impossible); `approval_required` actuators route through the host approval path before dispatch (G3 territory but
the flag is respected at dispatch); all records immutable/append where they're the measurement substrate (§20).

## 25.9 Flags + test plan
- Flags: `goal_registry_enabled` (master, needs `goal_planning_enabled`); `goal_planner_llm_enabled` (the LLM
  planner; off → structural-only binding by exact actuator-name match, still testable).
- Tests (mock-pool + stub actuator, no DB): register_actuators idempotency/supersession/hash-bump; plan validation
  rejects invented tools + cycles + snapshots hash; `next_ready_steps` respects `depends_on` + leases; descriptor-
  hash mismatch bounces to `blocked`; `report_step_outcome` idempotent on lease_token + advances/blocks correctly;
  feasibility flips `deferred`→`feasible` on a matching registry entry; flag-off = G1 byte-identical.

## 25.10 Open questions for the G2 codex pass
1. **requirement→capability granularity** — one requirement per goal (G1) vs the planner decomposing a goal into
   multiple requirements each binding a different actuator; does the DAG live in `goal_plan_steps` alone or also
   spawn child goals (and if child goals, how does that interact with G1's deferral/abandon predicates)?
2. **lease semantics** — lease TTL + what reclaims an expired-lease `running` step (a sweep? next `next_ready_steps`
   call?); idempotency key = `lease_token` vs a separate dispatch id.
3. **plan supersession** — when a registry change bounces a step, re-plan the whole goal vs re-bind the one step;
   how `goal_plans` supersession avoids orphaning in-flight steps.
4. **achieved-goal semantics** — a plan completing resolves the goal `achieved` with `credit_procedures=?`;
   reconcile with the existing A2 credit path + the reap-on-expiry over-credit caveat.
5. **approval gating** — is `approval_required` enforced at `next_ready_steps` (don't hand out) or at the host; how
   does a pending approval map onto `plan_state` (`awaiting_approval`, excluded from abandon per §23.1)?

## 26. G2 codex pass-1 (terra) — "do not build as written" (8 P1); scope realization
The pass confirmed §25's direction (procedures-not-executors; UNKNOWN-not-impossible; resolve-current-by-name hash;
planned/executing protected from abandon) but found **8 P1 build-blockers** that split into two groups with
different readiness:

**Group A — the PLANNING half ("CAN I?/HOW?"), buildable now but under-specified:**
- **Requirement binding is circular (P1).** G1's only requirement is the whole objective text (`r0`); deferred→
  feasible needs real requirement extraction → the **LLM planner is a hard dependency**, the "LLM-off exact-name-
  match" fallback is meaningless (objective "research competitors and write a report" never `==` `web_search`). So
  the feasibility-flip is LLM-gated, not structural.
- **Name/hash ≠ suitability/authority (P1).** A step must carry schema-validated invocation args + expected effect,
  validated against the descriptor's `action_schema` — not merely "a row named X exists."

**Group B — the EXECUTION/DISPATCH half, genuinely REBUILD-COUPLED (needs a real host contract):**
- No durable evidence model for "verified done" — needs an append-only dispatch/outcome ledger keyed by a stable
  dispatch/attempt id + verifier verdict/evidence (mutable `last_outcome` is insufficient). (P1)
- `pending→ready` transition undefined; retry-limit / required-step flags missing. (P1)
- Lease + idempotency unresolved: the duplicate-side-effect hazard (lease expires AFTER the real action, before
  callback → worker B repeats it) needs a per-attempt lease AND a stable operation idempotency key + reclaim/
  cancellation. (P1)
- Replanning unsafe: sibling-lease quarantine + non-authoritative old callbacks on plan supersession. (P1)
- Not wired into the lifecycle + predicate conflicts: `assess_and_defer` selects `feasible` and always writes
  `deferred` (would re-defer a planned goal); `PLAN_DISPATCHABLE` admits `executing` so a legacy executor could
  claim a goal the step-dispatcher owns — needs a single state-transition owner + separate legacy-goal vs plan-step
  dispatch predicates. (P1)
- Advancement-from-steps is cross-owner (no `goal_plans→symbol_goals` owner join) and double-counts at plan
  completion (terminal step done + goal achieved both counted). (P1 + P2)
- `approval_required` / authorization / OAuth-scope are host-side decisions with no schema/contract yet. (P2)

**Realization:** Group B can only be SUBSTANTIATED against the rebuilt michelle's real host — authorization
decisions, verifier evidence, and idempotency against real side-effects can't be validated on a stub without
guessing the host contract (this is exactly §21's "G2 needs host-declared actuators → lands with the rebuild").
Group A (registry + `register_actuators` + LLM planner + deferred→feasible→`planned`, validated against the
registry) IS buildable now and is the high-value "can I plan a route?" half. **Decision point (founder):** build
**G2a (planning-only)** now — stops at `planned`, no dispatch/execution — and defer **G2b (execution protocol:
dispatch ledger, lease+idempotency, verifier, approval, advancement-from-steps)** to the rebuild; OR defer all of
G2 to the rebuild and keep building elsewhere. The original build-order (§12) assumed G2 as one piece; codex shows
the execution half is rebuild-coupled, so splitting G2a/G2b is the honest move.

## 27. G2a BUILT (2026-09-10), gated off, codex-clean
Founder chose **build G2a (planning) now**. Landed behind `goal_registry_enabled` (needs
`goal_planning_enabled`; off = G1 byte-identical). Commits `cd78bde` (build) + `9de90d3` (codex P1 fixes).
Full suite **1177 passed / 18 skipped**; 16 tests in `tests/test_goal_planning_g2a.py`. **Planning-ONLY** —
turns a no-route `deferred` goal into `planned` when a validated plan binds its requirements to LIVE registered
actuators; stops there. **G2b (execution) stays deferred to the rebuild.**
- **`planning.py` (new):** `capability_registry` + `goal_plans` + `goal_plan_steps`; `register_actuators`
  (immutable/versioned, idempotent-on-hash, supersede-on-change, per-agent advisory lock); canonical
  `descriptor_hash`; `validate_plan` (reject invented actuators; **full action-schema check** —
  type/enum/bounds/length/additionalProperties, not just `required`; DAG/cycle); the LLM planner
  (`_enrich`-pattern httpx + `response_format`; **NO name-match fallback**); `try_plan_goal` (atomic
  `deferred`→`planned`, injectable for tests).
- **`goals.py`:** assess pass **plans-or-defers** (never re-defers a planned goal); **per-goal owner** in the
  unscoped lifecycle (owner-scoped goals plan against their own agent's registry); `registry_generation`=`MAX(id)`
  (bumps on EVERY mutation) folded into the feasibility fingerprint → a registered actuator re-opens deferred goals
  promptly; supported assessments recorded `assessor_version='g2a'` + real generation.
- **`bridge.py`:** `register_actuators(descriptors)` (host → nmem-sym).
- **Codex:** spec pass (§26, 8 P1 → G2a/G2b split) + diff pass (3 P1 + 1 P2, fixed `9de90d3`) + verify
  pass (2 follow-on P1 — recursive nested-schema validation + per-owner re-assessment, fixed `be81d43`).
- **No LIVE change on michelle** (registry empty until the rebuilt host calls `register_actuators`); G2a's
  verification is the test suite. It lights up when actuators are registered.
- **NEXT:** G2b (dispatch ledger + lease/idempotency + verifier + approval + advancement-from-steps +
  `next_ready_steps`/`report_step_outcome`) then G3 (acquisition: request_owner/self_install).

## 28. CORRECTION — michelle already actuates; "rebuild" was a stale framing (2026-09-10)
Verified michelle's real runtime (`/mnt/nas_projects/apps/michelle-ai`, `python -m service.server`, systemd
`michelle-ai.service` on dj-ai-03). **She is NOT a tool-less skeleton and there is no from-scratch "rebuild"
pending** — earlier notes (and §§21-27's "rebuild-coupled / aligns with the rebuild") were a stale assumption,
now corrected:
- **She has LIVE computer_use.** Actuation is built on **`nmem-act`**: the computer-use sandbox is a registered
  nmem-act Action driven by its ReferenceRunner (`service/actuation.py`, `service/sandbox_client.py`).
  `config/michelle.yaml`: `computer_use.enabled: true` (sandbox `127.0.0.1:8080`) + `cognition.actuation.enabled:
  true` — "LIVE (founder go 2026-09-06) — michelle acts autonomously". The tooling was RE-HOMED from DJ-AI into
  this architecture (sandbox_client: "copied verbatim from DJ-AI; slated for nmem-agent-core"), NOT lost.
- **Division of labour:** nmem-sym owns goal selection/claim/resolve; **nmem-act owns actuation + outcome.** So the
  "execution layer" I deferred as G2b ALREADY EXISTS and is live — G2b is INTEGRATION with nmem-act, not new host
  construction.
- **Her pursuit loop** (`nmem.agent_core.goal_store` → `get_actionable_goals`, `source_type='drive_intent'`) only
  actuates DRIVE_INTENT goals (~89 resolved/24h via the sandbox). Her 4 seeded `external` objectives + 120
  `decomposition` subgoals are a SEPARATE, currently-INERT track the actuator never touches — this IS the
  "all-intention-no-action" finding.
- **G1 deferral impact = none (verified):** the 124 goals G1 deferred were exactly those 120 `decomposition` + 4
  `external` (ZERO `drive_intent`), so her live pursuit lost nothing; deferring her seeded objectives also shields
  them from stale-abandon. The dominance fix (0.0089→0.65) stands.
- **Real next step (buildable NOW, no rebuild):** (a) register michelle's sandbox as a `capability_registry`
  descriptor so feasibility sees it; (b) bridge G2a's `planned` state into her pursuit path — either teach
  `get_actionable_goals`/agent_core to dispatch `planned` goals, or route a planned `decomposition` goal into a
  `drive_intent` pursuit. That connects her inert "Establish: X" objectives to the sandbox she already has. THIS is
  the honest G2 integration (supersedes the "rebuild-coupled" language in §§21/24.1/25.1/27).

# 29. G2-INTEGRATION build-spec — connect planned goals to michelle's live nmem-act pursuit (codex target)

Goal: make michelle actually PURSUE her seeded `external` objectives + `decomposition` subgoals via the
sandbox she already has, through the G2a feasibility→planned pipeline + her EXISTING nmem-act executor. No
rebuild. Three pieces across three repos, all gated; off = today's behavior.

## 29.1 The seam (verified)
- **nmem-sym** owns goals + G1/G2a plan-state + the registry (`planning.py`).
- **nmem `agent_core`**: `SymbolGoalStore` (`goal_store.py`) adapts `symbol_goals`→nmem-act `GoalStore`,
  FILTERED to `source_type='drive_intent'` + `plan_state IN ('none','executing')` (via `get_actionable_goals`).
  `runtime._start_pursuit` builds ONE `GoalPursuit` over it; `_pursue_loop` runs it every `interval`.
- **nmem-act** owns the pursuit lifecycle (claim→execute→outcome) via `GoalPursuit` + the ReferenceRunner.
- **michelle-ai** (`service/`): the sandbox executor (`actuation.build_runner`, nmem-act Action
  `pursue_knowledge`) + `_build_pursuit_proposal`. Her pursuit only drains `drive_intent` → seeded/
  decomposition goals sit inert.

## 29.2 Piece 1 — register michelle's sandbox as a CATCH-ALL knowledge actuator (michelle-ai boot)
michelle has ONE generic actuator (the sandbox), not N typed tools, so multi-step LLM planning is the wrong
shape. Register a single **catch-all** descriptor at boot via `bridge.register_actuators(...)`:
`{name:"pursue_knowledge", action_schema:{properties:{objective:{type:string}},required:["objective"]},
catch_all:true, authority:"read-only web/desktop knowledge-seeking", outcome_verifier:"finding recorded",
approval_required:false}`. `catch_all:true` is the host HONESTLY declaring "this actuator attempts any
knowledge objective" (distinct from the rejected name-match heuristic — the host asserts the capability, it
isn't inferred). Add `catch_all BOOLEAN` to `capability_registry` (ALTER … ADD COLUMN IF NOT EXISTS).

## 29.3 Piece 2 — deterministic single-step planning for a catch-all actuator (nmem-sym)
New planner path in `planning.try_plan_goal`, BEFORE the LLM: if a live descriptor has `catch_all=true`, bind
the goal as a ONE-step plan `{step_index:0, actuator:<catch_all>, args:{objective: goal.objective}}` and
validate as usual. Deterministic, no LLM, honest (the host declared the generic capability). The LLM planner
(§25.5) stays the path for multi-tool agents. So on michelle: impassed knowledge goal → `catch_all` plan →
`plan_state='planned'` + `verdict='supported'`.

## 29.4 Piece 3 — a PLANNED-goal pursuit, disjoint from drive_intent (nmem + nmem-sym)
A planned goal (any source_type) must reach a `GoalPursuit`. Reuse, don't rebuild:
- **nmem-sym:** `get_actionable_goals` gains an optional `plan_states` arg (default `('none','executing')` —
  byte-identical) and `source_type=None`→any. A **planned-dispatch** selector = `plan_states=('planned',
  'executing')`, `source_type=None`. `mark_goal_pursuing` (claim) also flips `plan_state 'planned'→'executing'`
  so the two dispatch sets stay DISJOINT (a drive_intent store uses `('none','executing')`+source filter; the
  planned store uses `('planned','executing')`+any source — a claimed planned goal is 'executing' in both, but
  `mark_goal_pursuing` is atomic so only one claims it). On resolve, `plan_state`→terminal; on release, back to
  `'planned'`.
- **nmem `agent_core`:** `SymbolGoalStore` gains a `plan_states`/`source_type=None` config; `runtime` optionally
  starts a SECOND `GoalPursuit` over a planned-goal store (config `pursuit.planned.enabled`), sharing the SAME
  executor + proposal builder. michelle's sandbox pursues a planned goal identically to a drive_intent one.
- **Advancement/dominance (§23.3):** a resolved planned goal is `achieved` → already a verified-advancement
  event; no double count (goal-granular, no separate step-done events on this single-step path).

## 29.5 Gating + what's testable now
Flags: `goal_registry_enabled` (G2a, already) + `pursuit.planned.enabled` (agent_core) + the michelle-ai boot
registration. All off = today. **Testable now WITHOUT the rebuild** (michelle is live): unit-test the catch-all
deterministic plan + the `plan_states` selector + claim plan_state transition (mock pool); then LIVE on
michelle — register the sandbox, enable planned pursuit, watch a `decomposition` "Establish: X" goal go
`deferred`→`planned`→`executing`→`achieved` via the sandbox (the real "all-intention→action" proof).

## 29.6 Open questions for the G2-integration codex pass
1. **Disjointness/double-pursuit:** is `mark_goal_pursuing` atomicity enough to prevent the drive_intent store
   and planned store both pursuing a goal that's 'executing', or does the planned store need to exclude
   `source_type='drive_intent'`?
2. **plan_state on claim/resolve:** threading plan_state transitions through `mark_goal_pursuing`/`resolve_goal`
   /`release` — does it break the G1 eligibility predicates or the §23.1 invariants (e.g. an 'executing' goal
   is dispatchable AND impasse-invisible — correct)?
3. **catch_all honesty:** does a `catch_all` actuator reintroduce the "name ≠ suitable" problem, or is a
   host-declared generic knowledge-seeker legitimately different (it attempts + honestly reports non-findings)?
4. **failure loop:** a planned goal whose sandbox pursuit fails → back to 'planned' and re-pursued forever? Need
   an attempt cap (the `attempts` column) → terminal 'failed' after N, so it can't churn the sandbox.
5. **recover/orphan:** `SymbolGoalStore.recover_orphaned` resets 'pursuing'→'pending'; for a planned goal that
   must reset plan_state 'executing'→'planned' too, else it's stranded.

# 30. G2-INTEGRATION v2 — resolve codex pass (7 P1 + P2); build contract

Pass verdict: "do not build §29 as written; happy path viable, 7 build-blockers." Resolutions (each supersedes
§29 where they conflict). One is a behavior decision for the founder (30.3).

## 30.1 ONE transition owner + conditional plan_state (P1-1, P1-2, P2)
- **Claim must admit `planned`:** `mark_goal_pursuing` gains a `plan_states` param (default `('none','executing')`
  = byte-identical). The planned store claims with `('planned','executing')`. The claim CONDITIONALLY advances
  state: `plan_state = CASE WHEN plan_state='planned' THEN 'executing' ELSE plan_state END` — so a claimed legacy
  drive goal (`none`) stays `none`, a claimed planned goal → `executing`. (Fixes the "claim always false" deadlock
  AND the "blanket flip drive goals to executing" P2.)
- **Planning only transitions UNCLAIMED goals:** `try_plan_goal`'s UPDATE adds `AND status <> 'pursuing'` so the
  lifecycle can't plan a goal the drive loop is actively pursuing (kills the orphaned-accepted-plan race, P1-2).
- **Resolve/release conditional:** `resolve_goal` sets `plan_state` terminal ONLY when it was `executing`
  (`CASE WHEN plan_state='executing' THEN 'done'/'failed' ELSE plan_state END`); release sets `executing`→`planned`
  only (never manufactures a planned-without-plan). Legacy drive goals (`plan_state='none'`) are untouched.

## 30.2 catch_all — full registry plumbing (P1-3)
Not just an ALTER: add `catch_all BOOLEAN DEFAULT FALSE` to `capability_registry` DDL, to `_HASH_FIELDS` (so
false→true SUPERSEDES the descriptor), to the `register_actuators` INSERT, and to the `live_descriptors` SELECT +
returned dict. Otherwise the flag is stored-false / invisible / hash-invariant.

## 30.3 Knowledge-goal ELIGIBILITY — the behavior decision (P1-4)
codex's sharpest catch: michelle's `external` objectives include DISPOSITIONAL goals ("Challenge the reasoning of
DJ and DJ-AI", "Offer a genuinely different view", `identity.py:20`). A catch-all KNOWLEDGE sandbox + the handler's
"completed-without-a-non-finding-phrase = verified" rule would FALSELY mark such a goal `achieved` from an
unrelated article. So auto-planning must be SCOPED to genuinely knowledge-seekable goals, not "any source_type".
- **Contract:** the catch_all descriptor declares `accepts_source_types` (e.g. `['decomposition']`). The
  deterministic planner binds a goal to it ONLY if `goal.source_type ∈ accepts_source_types`. **Conservative
  default = `decomposition` only** → michelle's "Establish: X" knowledge subgoals get planned+pursued; her 4
  high-level dispositional `external` objectives stay `deferred` (honest — a knowledge sandbox can't "achieve" a
  disposition). `drive_intent` already has its own loop. **FOUNDER DECISION (30.3):** is `decomposition`-only the
  right scope, or should some `external` objectives also auto-plan? (Recommendation: decomposition-only now;
  revisit once there's a goal-class tag richer than source_type.)
- Verification-quality (did the finding actually satisfy the goal, vs a plausible-but-off answer) is a deeper
  sandbox-handler issue — noted as a follow-up; the existing non-finding detection + attempt cap (30.5) bound the
  damage (an unsatisfiable subgoal fails honestly rather than looping).

## 30.4 Config passthrough + second pursuit task (P1-5)
- **michelle-ai `cognition.py`:** stop clobbering the whole `pursuit` dict (`:79`) — merge/pass through
  `pursuit.planned.*` so it reaches agent_core.
- **nmem `agent_core` `runtime._start_pursuit`:** when `pursuit.planned.enabled`, build a SECOND `GoalPursuit`
  over a planned store (`plan_states=('planned','executing')`, `source_type=None`) sharing the same executor +
  proposal builder; `_pursue_loop`/recover own both tasks.

## 30.5 Failure/retry policy + attempt cap (P1-6)
Define it (currently contradictory: unverified→terminal `failed` one-shot; infra→released forever; `attempts`
column unused). Policy: on a COMPLETED-but-unverified outcome, `attempts += 1`; `attempts < goal_plan_max_attempts`
→ release to `planned` (retry later); `>= cap` → terminal `failed`. Infra/exception → release WITHOUT incrementing
(not the goal's fault). Wire the `attempts` read/write in the planned store's `resolve`; add
`goal_plan_max_attempts` (default 3). Consistent terminal state; bounded sandbox churn.

## 30.6 Selector-aware recovery (P1-7)
`recover_orphaned` currently resets EVERY `pursuing` goal for the owner → the planned pursuit's recover could reset
a goal the drive pursuit is live-executing (double-claim). Make recover selector-aware: each store recovers only
goals matching ITS selector, and the planned store transitions `executing`→`planned` (not blind
`pursuing`→`pending`). 

## 30.7 Proposal source (P2)
michelle-ai `_build_pursuit_proposal` hard-codes `source="drive:novelty"` (`:176`) → a successful
external/decomposition pursuit would wrongly discharge the NOVELTY drive. Derive `source` from the goal
(`goal:{source_type}`), so only genuine drive goals discharge drives.

## 30.8 Build order (all gated; off = today)
nmem-sym (30.1 conditional transitions + `plan_states` params + 30.2 catch_all + 30.3 eligibility) →
nmem agent_core (30.4 second pursuit + 30.6 selector-aware recover) → nmem-act/goal_store (30.5 attempts cap) →
michelle-ai (30.4 config passthrough + 30.7 source + `register_actuators` at boot). Unit-test the nmem-sym/
agent_core pieces (mock pool, injected planner); then LIVE on michelle behind `pursuit.planned.enabled`. Re-run
the cross-repo codex pass on v2 before building.

## 30.9 BUILT across 4 repos + codex diff review (2026-09-10)
Commits: nmem-sym `f1bd6bd`+`4f33b7d` · nmem `641c02f`+`564387e` · nmem-act `6508cbc` · michelle-ai `a2033c3`.
Tests: nmem-sym 1183 · nmem agent_core 109 · nmem-act 9. **4-repo runtime coherence verified on michelle's
venv** (editable installs of the NAS repos). Codex diff review (3 P1 + 4 P2):
- **P1 fixed:** (1) committed the `get_actionable_goals(plan_states=)` API + `goal_plan_max_attempts` config
  that nmem already called (review caught them uncommitted → committed state was broken); (2) `validate_plan`
  enforces catch_all eligibility on the LLM/injected planner path too (a dispositional goal can't bind the
  sandbox); (3) `try_plan_goal` transitions only from an OPEN status (can't corrupt a terminal goal).
- **P2 fixed:** plan_states allowlist (injection surface); owner-scoped plan-step advancement count.
- **P2 ACCEPTED (G2-LITE limitations, documented):** (a) the two pursuit loops share michelle's single
  sandbox — double-booking is prevented by the sandbox's HTTP 409 + release-retry, not a lock; mitigate by
  giving the PLANNED pursuit a LONGER interval. (b) The planned pursuit is GOAL-granular: a one-step catch-all
  plan resolves the goal (one advancement event, verified correct) but does NOT track `goal_plans`/
  `goal_plan_steps` state and does NOT honor multi-step deps — so keep `goal_planner_llm_enabled` OFF for it
  (michelle uses the deterministic single-step catch-all). True per-step dispatch is G2b-full.
- **Sound (codex-confirmed):** conditional claim/resolve byte-identical for legacy 'none' goals; drive race
  closed; catch_all plumbing complete (false→true supersedes); recovery selectors disjoint; attempt cap
  correct; no false novelty discharge; no injection in mark_goal_pursuing.

**Live-enable on michelle (founder-gated):** `NMEM_SYM_GOAL_REGISTRY_ENABLED=1` +
`cognition.actuation.planned.enabled: true` (+ a longer `interval_seconds` than the drive loop). Then an
"Establish: X" decomposition goal should go `deferred`→`planned`→`executing`→`achieved` via the sandbox.

# 33. COMPUTER-USE = a PLUGGED-IN ACTOR in agent_core.actors (thin-host migration; build spec)

Biggest remaining `michelle-ai`→(env+config) reduction (memory `michelle-ai-thin-host-architecture`). The
computer-use sandbox is generic — two verbatim copies exist today (DJ-AI **v1** `service/sandbox_client.py` +
michelle `service/sandbox_client.py`; the header already says *"slated for nmem-agent-core"*). **(Codex round-1
reviewed the first draft — "sound in direction, not build-ready"; every P1/P2/P3 below is folded in. Founder steer:
computer-use is a TOOL that gets PLUGGED IN, not a library built-in.)**

## 33.1 Reframe: a declared actor, not a first-class built-in (founder steer)
DJ-AI-v2 already proves the pattern: its actuators are **declared, plugged-in tools** — `actuation.init_tools()`
reads a config `actors:` block + a `plugins_dir`, and `agent_core.actors.assemble_registry(spec)` wires them into
one `ActionRegistry`. nmem-act's own `actions/web.py` says it out loud: concrete actuators are *host-registered
extensions*, never in the safe `default_registry`. So computer-use rides **that same seam** — it is **not** a
first-class agent_core module that's always present.

This is orthogonal to the earlier "general actuator, not a typed tool" decision (§28/§31), which was about
DISPATCH + VERIFICATION semantics (NL-objective + judgement, catch_all) — NOT packaging. Both hold at once:
**packaging = plugged-in actor**; **semantics = catch_all general actuator with intrinsic verification**.

## 33.2 Home + module surface — `agent_core/actors/computer_use.py`
Lands in the `actors/` family (beside `a2a`/`mcp`/`utcp`/`webhook`), imported lazily by `assemble_registry` ONLY
when a host declares it → **httpx stays optional** (resolves codex P1#1; add a `computer-use` extra to
`nmem/pyproject.toml`, import httpx lazily inside `SandboxClient` with an error pointing at the extra). Surface:
1. **`class SandboxClient`** — graduate `sandbox_client.py` as an INSTANCE (codex P2: no module-global `_config`,
   so two runtimes/sandboxes in one process don't clobber each other). From a config dict: `enabled, url,
   request_timeout, max_steps, wall_clock_s, computer_use_max_per_day`. Methods `is_enabled / start_session(task,
   mode, max_steps) / get_session(sid) / abort_session(sid) / aclose`.
2. **`async def drive_sandbox(client, task, *, timeout_s) -> (status, note, steps)`** — the poll loop (graduate
   `cognition._pursue_via_computer_use`): start → poll to completion → `achieved|failed|infra` + 500-char result +
   steps; abort on timeout/cancel. **`enabled` is a real gate** (codex P2): disabled → `("infra", …, [])` BEFORE
   dispatch (today it's only observational in `/health`).
3. **`def build_research_action(client, *, judge=None, action_name="pursue_knowledge", min_chars=16) -> Action`** —
   the RESEARCH actuator (codex P2: *"general computer use" ≠ `pursue_knowledge`* — a generic desktop action whose
   success is "opened settings" must NOT inherit min_chars=16). Handler = graduated `_sandbox_handler` MINUS
   `_is_nonfinding`: it returns a RAW `ActionResult` (finding + `status`/`infra`/`goal_id`/`objective`/
   `procedure_ids` in observations) and does NOT self-certify. A structural `Verifier(min_chars=16)` is attached
   INTRINSICALLY (the honest floor); an optional host `judge` adds Layer-2. Naming keeps the door open for a future
   `build_desktop_action` with a different result contract.
4. **`def computer_use_actions(spec, *, judge=None) -> list[Action]`** — the declarative entry a future
   `assemble_registry` `computer_use:` branch would call (build a `SandboxClient` from `spec` → `[build_research_
   action(client, …)]`). **DEFERRED this slice** (see §33.3 — the branch is selector-visible; not wired until the
   composite-evidence policy exists). Ship the building blocks (1–3, 5); not this declarative wrapper/branch yet.
5. **`async def register_computer_use_capability(bridge, *, goal_scope, client, action_name)`** — graduate
   `_register_sandbox_capability` (the catch_all descriptor for the feasibility planner). **Disabled ≠ skip**
   (codex round-2 P1 stale-descriptor): a descriptor from an earlier enabled boot stays `available` in the
   PERSISTENT registry and `live_descriptors` (filters `availability='available'`, `planning.py:188`) keeps binding
   goals to a dead sandbox. So register `availability = 'available' if client.is_enabled() else 'unavailable'` —
   `availability` is part of `descriptor_hash` (`planning.py:97`), so flipping it SUPERSEDES the stale row (no new
   nmem-sym code). Scoped to `goal_scope` — see §33.5.

**Single owner (codex round-2 P1):** the client, the `Action`, the capability registrar, and `aclose` must share
ONE instance — a bare `list[Action]` factory leaves no handle for `register_computer_use_capability(client=…)` or
`client.aclose()`. michelle's thin `sandbox_client` shim owns the one `SandboxClient`; `build_research_action` and
`register_computer_use_capability` both take it explicitly.

## 33.3 Dispatch: DIRECT path only this slice; selector DEFERRED (codex round-2)
The same `Action` is reachable two ways via `AgentRuntime(build_executor=(bridge)->executor)`, but **only the
direct path ships now**:
- **Direct single-actuator pursuit (michelle today, PRESERVED — THIS SLICE):** `ReferenceRunner` drives the one
  `Action`; `GoalPursuit` hands it the NL objective. **ReferenceRunner ENFORCES `Action.verifier`**
  (`runner._apply_verifier`) — the intrinsic structural floor holds. michelle stays exactly here, `READ_ONLY`,
  register-after-start ordering unchanged → behaviour-preserving.
- **Selector tool (DJ-AI-v2 style — DEFERRED, NOT wired this slice):** codex round-2 found a real **composite
  dishonest-success hole**: `ToolCallingExecutor` *does* enforce `Action.verifier` per step (`tool_calling.py:123`,
  `:200` → `runner._apply_verifier`), BUT the selector's `Done(succeeded=True)` (`tool_calling.py:197`) makes
  `_composite()` SUCCESS *even with a verifier-rejected step* (`tool_calling.py:263`), and the reduced step trace
  drops the nested verifier verdict (`:248`) so `_apply_pursuit_contract` (`actors/__init__.py:109`) re-derives
  `verified=True` → sink records success + drive discharges + goal resolves `achieved`. That re-opens the §32
  honesty hole. Fixing it is a **cross-tool composite-evidence rule** (a `Done(True)` can't convert a
  verifier-rejected research result into proof), NOT a migration detail. So: **do not expose computer-use to the
  selector until that policy exists.**
- **Non-exposure is enforced by code, not intent (codex P1):** adding a `computer_use:` branch to
  `assemble_registry` would make it selector-visible in the generic/Studio path (`studio_server` feeds the
  assembled registry to `build_executor`; the envelope enumerates every action). Therefore **this slice does NOT
  add the `assemble_registry` branch** — the module is used only by michelle's hand-built `ReferenceRunner`. The
  declarative branch (+ a selector-exposure flag filtered in `_envelope`, + the gate/approval wiring below) is a
  documented follow-up gated on the composite-evidence rule.
- **Selector gate/approval (follow-up requirements, codex P1):** when wired, classify it `HIGH_RISK` (only
  HIGH_RISK requests approval in tiered mode — `autonomy.py:62`); allowlist BOTH `pursue_knowledge` and the
  composite `llm_tool_call`; supply a real approval hook (Studio passes none); define approval scope (composite vs
  per-call); and note `capability_registry.approval_required` is metadata, NOT enforcement (`planning.py:145`).

## 33.4 Verification intrinsic; the judge adapter stays host-side (codex P1#3)
Phase A is proven live (§32.8: 21/31 false→honest) and codex confirms intrinsic structural is behaviour-preserving
for live michelle (her master flag is already ON). So: structural verification is **always attached** by
`build_research_action` (retire the `ACTUATOR_VERIFY_ENABLED` off-gate + delete `_is_nonfinding`). The **judge is
host-specific** — it calls michelle's backend — so `core must not import service.model_backend`: michelle KEEPS
`_build_judge` (backend→`Judge` adapter) and PASSES it in (`build_research_action(judge=…)`), gated by
`config.verify_judge` / `ACTUATOR_VERIFY_JUDGE_ENABLED`. (Supersedes §32.5 byte-identical-off.)

## 33.5 Distinct scopes + instance (codex P2)
Two identities must stay separate, not collapsed into one ambiguous `agent_id`:
- **`memory_agent_id`** = michelle's display/memory identity (`"michelle"`) — what the experiential sink journals under.
- **`goal_scope`** = `runtime.hive.agent_id` (`None` for an isolated agent whose goals are `owner_agent=NULL`) — what
  `register_computer_use_capability` + the feasibility fingerprint resolve against (the §30.10 scope-fix,
  generalized). Passing `"michelle"` here re-creates the scope-mismatch bug; passing `None` to the journal changes
  ownership. Name the params explicitly.

## 33.6 What `michelle-ai` KEEPS (config + thin seams)
- `agent.yaml` `computer_use:` config (url/budgets) — already there; + optional `verify_judge`.
- **`sandbox_client.py` → a THIN shim** (codex P1#2: deleting it breaks `server.py` import/configure/`/health` +
  `tools/watch_first_pursuit.py`): holds ONE `agent_core.actors.computer_use.SandboxClient` built from config and
  delegates `configure/is_enabled/cfg/start_session/get_session/abort_session` — callers unchanged; the
  implementation graduates. ~25 LOC.
- **`actuation.build_runner`** → build the client (via the shim), `computer_use.build_research_action(client,
  judge=_build_judge() if verify_judge else None)`, the existing reflective sink, `ReferenceRunner`. KEEP
  `_build_judge`, `_reflect`, `_record_skill`, `_reflect_enabled`, `get_runner`. DELETE `_sandbox_handler`,
  `_is_nonfinding`, `_build_verifier` + the `ACTUATOR_VERIFY_ENABLED` off-gate (all graduated/retired).
- **`cognition._register_sandbox_capability`** → a thin call to `register_computer_use_capability(bridge,
  goal_scope=_runtime.hive.agent_id, client=…, action_name=actuation.ACTION)`. **`_pursue_via_computer_use` DELETED**
  (graduated to `drive_sandbox`).
- **`_build_pursuit_proposal` — UNTOUCHED.** The app-specific CONTEXT seam (codex confirms it's cleanly separable,
  runs before dispatch). The drives session is actively evolving `proposal_source`/`source_ref` here — do NOT touch.
- Net: ~180–200 host LOC removed; michelle converges on the DJ-AI-v2 skeleton.

## 33.7 DJ-AI dedup (noted, not done here)
DJ-AI **v1** has the verbatim client → can delete it and declare the actor later (its own migration; don't touch
the repo). DJ-AI **v2** currently has NO computer-use at all (read-only curated tools only) → when it wants it, it
adds `actors: {computer_use: {url, …}}` to `djai.yaml` with ZERO code. That pure-config adoption IS the payoff.

## 33.8 Build order & verify (direct-path slice)
`nmem` (`agent_core/actors/computer_use.py` = `SandboxClient` + `drive_sandbox` + `build_research_action` +
`register_computer_use_capability`; `computer-use` pyproject extra; **NO `assemble_registry` branch**) → michelle-ai
(thin `sandbox_client` shim owning the one client; `actuation.build_runner` uses `build_research_action(client,
judge=_build_judge() if verify_judge)`; `cognition._register_sandbox_capability` → `register_computer_use_capability`
with `goal_scope=_runtime.hive.agent_id`; delete `_sandbox_handler`/`_is_nonfinding`/`_build_verifier` + off-gate;
keep `_build_judge`/`_build_pursuit_proposal` untouched; `agent.yaml` untouched except optional `verify_judge`) →
codex diff review → restart michelle → verify a live pursuit runs end-to-end (planned "Establish: X" → sandbox →
honest verified/failed) + `/health` sandbox block intact + the §32.8 re-audit metric holds. Tests: `agent_core`
computer_use units (mock `SandboxClient`: disabled→`infra` before dispatch; disabled→descriptor registered
`unavailable`; structural verifier attached + enforced by `ReferenceRunner`; `goal_scope` vs `memory_agent_id`
kept distinct). Selector path + declarative branch = documented follow-up (§33.3), gated on the composite-evidence rule.

## 30.10 LIVE on michelle (2026-09-10) + a scope bug fixed live
Enabled on michelle (registry + planned pursuit @600s). **Planning half VERIFIED live:** after the sandbox
registered, the assess pass moved **120 `decomposition` goals `deferred`→`planned`** (each bound to
`pursue_knowledge`), while her **4 dispositional `external` objectives stayed `deferred`** — the eligibility
gate (accepts=`['decomposition']`) working exactly as the founder scoped it. Execution (`planned`→`executing`
→`achieved`) then runs on her 600s planned-pursuit loop via the sandbox.
- **Scope bug found + fixed live (nmem-sym `4bb6af2`, michelle-ai `97f27f4`):** michelle is ISOLATED →
  `hive.agent_id` is None → her goals are `owner_agent=NULL` (correct for isolated mode — `owner_agent` is for
  SHARED hive graphs; NO data fix needed). Registering the actuator under her DISPLAY identity
  (`identity.AGENT_ID="michelle"`) while goals/pursuit run unscoped left `live_descriptors(None)` + the
  fingerprint unable to resolve it → nothing planned (first attempt: planned 0). Fix: register under the
  runtime's effective pursuit scope (`hive.agent_id`=None), and `bridge.register_actuators` now honors an
  EXPLICIT `None` (sentinel default) instead of coercing it to the bridge id. Registry/goals/pursuit/fingerprint
  must share ONE scope.

# 31. ARCHITECTURAL TARGET — the sandbox is a GENERAL ACTUATOR, not a tool (founder, 2026-09-10)

A founder steer that reframes where this work lands (michelle-ai is being dwindled to ENV + agent CONFIG only;
anything any agent benefits from lives in `nmem-act` / `agent_core` / `nmem-sym` — see memory
`michelle-ai-thin-host-architecture`).

## 31.1 Tool vs general actuator
- A **tool** is narrow, typed, and STRUCTURALLY verifiable: `web_search(query)`, `calendar_create(event)` — known
  shape, success checkable from the outcome's structure (API returned; event exists). This is what the G2a typed
  `capability_registry` + multi-step planner was designed for (discrete tools an agent *acquires*).
- The **computer-use sandbox is NOT a tool** — it's a GENERAL-PURPOSE ACTUATOR (a sub-agent *embodiment*): you hand
  it a natural-language OBJECTIVE, it runs its own autonomous VLM desktop loop, and "did it succeed?" is a
  **judgement about free-text narrative**, not a structural check. It's michelle's *hands*, not an item in a
  toolbox.

## 31.2 Why this explains the false-achieve (#390)
For a typed tool, success is structural. For a general actuator there is NO typed outcome — only a narrative to
judge — so a crude substring check ("no non-finding phrase ⇒ achieved") was never going to hold (#390 "Establish:
cognitive deficit" → "navigated to Napkin AI… limited step budget" → marked `fact`). **Verification for a general
actuator is inherently a JUDGEMENT** ("did this narrative establish the objective?"), in a way it isn't for a tool.

## 31.3 Home: `nmem-act`, not michelle-ai
`sandbox_client.py`'s own header: *"Copied verbatim from DJ-AI (already agent-generic); slated for
nmem-agent-core."* It's duplicated across DJ-AI + michelle and already flagged for migration → generic by evidence.
Target: the **general computer-use actuator (client + Action + judgement-based outcome verification) lives in
`nmem-act`**, wired by `agent_core`; **michelle-ai keeps only config** (sandbox URL, step/wall-clock budgets). The
`verified = … not _is_nonfinding(note)` determination in michelle-ai moves to core as the actuator's judgement
verifier (michelle LOSES it, doesn't gain anything).

## 31.4 Implication for G2 (honest recalibration)
- The G2a `catch_all` descriptor was a **pragmatic bridge** — fitting michelle's ONE general actuator into a
  registry built for discrete typed tools. It works and is live; it is NOT the clean end-state.
- Clean end-state: a **first-class "general actuator" concept in `nmem-act`**, distinct from the typed
  `capability_registry` (which stays for discrete tools an agent acquires). A general actuator takes an NL
  objective + carries a judgement verifier; a typed tool carries an action_schema + structural verifier.
- **G2b (typed multi-step / multi-tool per-step dispatch) is LOWER priority than framed** for michelle: her
  actuation is general-actuator-shaped, not toolbox-shaped. Her near-term honest win = *one general actuator +
  judgement-based verification*, both in `nmem-act`.
- **NOT a rebuild of live G2** — G1/G2a/G2-integration stay as-is and working. This is the recorded TARGET for when
  the verification fix (§30.3 follow-up) is built: it lands as "nmem-act owns the general actuator + its outcome
  judgement," not a patch in michelle-ai.

# 32. ACHIEVEMENT-VERIFICATION FIX — honest outcome classification in nmem-act (build spec)

## 32.1 The audit that justifies it (2026-09-10)
Of 26 achieved PLANNED goals (resolved 10:35→15:16 under code unchanged since 2026-09-08 — NOT stale): **~15%
genuine** (#381/#391/#392), ~12% blocked/truncated (#302 reCAPTCHA, #390 budget-wander), ~8% mismatched (#429 — a
graphing run for a "verify product offerings" goal), and **~60% HOLLOW** (empty/no finding, yet `achieved`). Root:
`verified = (status=='achieved') and not _is_nonfinding(note)` — an **empty note passes** (`_is_nonfinding("")` is
False), so empty/blocked/truncated/mismatched sandbox runs read "achieved." This silently inflates dominance,
advancement, and the feasibility ledger's `supported→obtained`. It's the same honesty failure the affective arc
fights (don't manufacture guilt/incapacity → don't manufacture ACHIEVEMENT). The ActionResult→Outcome field
mapping is correct (`_to_outcome: actual_outcome=result.outcome`), so a real finding DOES reach the sink — the bug
is **classification** (empty/blocked ≠ success), not plumbing.

## 32.2 Single-judge constraint (locked)
Production verification runs with a **single judge** (the agent's own backend) — an arbitrary nmem-act agent has
one LLM, not a fleet. A multi-model PANEL is a **dev/calibration luxury only** (validate the single judge against
panel + human labels on the audit set, then ship the single judge). So the design is **structural-first** (most
failures need no judge) + a **thin, adversarial, default-to-FAIL single judge** for the semantic case. Self-bias
(the actor's model judging its own work) is mitigated by structural-first + adversarial framing + default-fail;
a host MAY designate a separate verifier backend but the design must not REQUIRE it.

## 32.3 Design — `nmem-act.verify_outcome(objective, finding, *, judge=None)` → (verified, reason)
Generic, reusable, lives in nmem-act (the general actuator's outcome verification):
- **Layer 1 — structural (deterministic, no LLM, always on):** `failed` if the finding is empty/whitespace, too
  short/insubstantial, or matches an INCOMPLETE/BLOCKED signal set (expanded, proper `_is_nonfinding`): "could not",
  "unable to", "cannot proceed", "reCAPTCHA", "blocked", "no connection", "step limit", "step budget", "timed out",
  "not verif", "no answer". Catches the ~72% hollow+blocked+truncated with zero LLM cost.
- **Layer 2 — single skeptical judge (gated, only if L1 passes + a judge is supplied):** one call — "OBJECTIVE: …
  FINDING: … Did the finding DIRECTLY and SUBSTANTIVELY establish the objective? Answer VERIFIED only if so; else
  FAILED. Default FAILED if unsure." `response_format`-structured `{verified: bool, reason: str}`; default-FAIL on
  error/ambiguity. Catches the mismatched case (#429) structure can't see.

## 32.4 Wiring (honest failure flows through the machinery we already built)
- **michelle-ai** `_sandbox_handler`: return the raw finding + call `nmem_act.verify_outcome(obj, note,
  judge=<michelle backend, gated>)`; **DELETE `_is_nonfinding`** (migration win — michelle-ai shrinks). michelle
  keeps only sandbox I/O.
- A NOT-verified outcome → honest `failed` → the G2-integration **attempt cap engages** (retry < cap, terminal
  `failed` at cap) and the sink records it as an `observation` (not a `fact`). Empty/blocked/mismatched stop being
  `achieved`.
- **capability_registry.outcome_verifier** descriptor declares the level per actuator (`structural` |
  `structural+judge`) — the seam from §31/G2a, finally used.

## 32.5 Flags + byte-identical-off
`actuator_verify_enabled` (master; off ⇒ legacy `_is_nonfinding` path, byte-identical) + `actuator_verify_judge`
(Layer-2 gate; off ⇒ structural-only, still fixes ~72%). Default: structural on for the general actuator once
validated; judge opt-in after calibration.

## 32.6 Validation target
Re-run the §32.1 audit after landing: genuine-rate should JUMP (hollow/blocked/truncated/mismatched → honestly
`failed`); the attempt cap starts firing (previously 0); dominance/advancement/the feasibility ledger de-inflate to
honest levels. Calibrate the single Layer-2 judge against the multi-model panel + human labels on the 26-goal audit
set (the panel's only production-relevant use). Discipline: design → codex → gated build → re-audit.

## 32.7 Codex review → v2 build contract (supersedes the §32.3/32.4 shape where they conflict)
Codex (3 P1 + 4 P2 + 2 P3): right intent, fixes the empty-note bug, but NOT build-ready as written. Corrections:

- **[P1] Enforce verification at the RUNNER, not the handler or sink.** `Action` has no verifier field; `ReferenceRunner._to_outcome` just maps handler `ActionResult.success`. If the handler merely *calls* `verify_outcome`, any other handler can still emit `verified=True` and bypass it; and `capability_registry.outcome_verifier` is stored text connected to nothing. → Make a **`Verifier` a first-class nmem-act concept attached to the registered Action** (or a runner wrapper). The runner applies it **after handler return, before the sink / GoalPursuit read**, and sets BOTH `Outcome.status`/utility AND `observations['verified']`. The handler returns the RAW finding; it no longer decides `verified`. (Sink stays side-effects-only — not an enforcement point.)
- **[P1] Keep the completion-status gate as a mandatory prerequisite.** Verification takes the full result, not just `(objective, finding)`: `verified` requires `sandbox_status == 'achieved'` AND structural pass AND (optional) judge. A sandbox `error`/`infra` with a long plausible partial must never pass. Signature → `verify(objective, result) -> Verdict`, reading `result.observations['status']` + finding.
- **[P1] Judge = an injected bounded async contract.** `Judge(objective, finding) -> Awaitable[Verdict]`; nmem-act must NOT import michelle. michelle adapts `model_backend.chat`. All of {timeout via `wait_for`, parse failure, exception} are caught INSIDE verification → `verified=False, reason=…` — a slow/raising judge must never wedge the single serial pursuit loop nor surface as a runner ERROR that loses objective attribution.
- **[P2] Journal the CLASSIFIED status, not the raw sandbox status.** Carry `sandbox_status` (raw) and `verification_status` (classified) separately; the sink journals `verification_status` + the verifier reason — else it writes "Outcome (achieved):" for a rejected finding (another honesty leak).
- **[P2] Structural signals from METADATA, not arbitrary prose substrings.** "could not reproduce", "blocked in France", "no answer" are genuine findings; `HTTP 404` is valid-but-short. Lean on sandbox completion metadata (step-limit/blocked/error flags the sandbox emits) + empty-check; require failure-language to be an ACTOR CONCLUSION, and make any min-content rule objective-aware. (michelle's sandbox I/O should surface `completion_reason` as a structured field rather than burying "[reached step limit]" in prose.)
- **[P2] The self-judge is a calibrated HEURISTIC, not proof.** default-fail protects failures/ambiguity, not a confident false VERIFIED from the same backend; it sees truncated text, not sources/trace. Give it the full finding (not 500 chars); treat mismatch-detection as best-effort; REQUIRE held-out panel+human calibration before enabling Layer 2.
- **[P2 — real G2 bug to fix regardless] Released planned goals get re-decomposed.** On a failed attempt <cap, `release()` sets `status='pending', plan_state='planned'`, but the lifecycle's decompose-pending step selects `status='pending'` WITHOUT a plan_state filter → a retry spawns extra decomposition children. → the decompose-pending selection (both lifecycle sites) must exclude managed rows (`AND plan_state='none'`).
- **[P3] Don't delete `_is_nonfinding` yet — keep it as the flag-OFF path** so `actuator_verify_enabled=off` stays byte-identical; the new runner-verifier is the flag-ON path; michelle's `_is_nonfinding` is deleted only AFTER the new path is validated + default-on (the migration completes then, not now).
- **[P3] `outcome_verifier` = validated enum** (`none | structural | structural+judge`), versioned, and actually wired into the Action's verifier policy (not persisted prose).
- **Confirmed sound:** no circular import; objective reliably present for planned goals; the G2 attempt cap genuinely engages; a terminal-failed planned goal can't be re-planned.

**v2 build order:** nmem-act (Verifier attached to Action + runner enforcement + `verify` structural-core + `Judge` contract) → nmem-sym (decompose-pending `plan_state='none'` filter; `outcome_verifier` enum) → agent_core sink (journal verification_status+reason) → michelle-ai (register Action w/ verifier, backend→Judge adapter, surface `completion_reason`, keep `_is_nonfinding` as flag-off) → gated build → re-audit. Flags: `actuator_verify_enabled` (master) + `actuator_verify_judge` (Layer 2, calibration-gated).

## 32.8 BUILT + LIVE on michelle (Phase A, 2026-09-10)
Commits: nmem-act `97a9b7d`+`11ef581` · nmem-sym `f7fab28` · nmem `29f4a9e` · michelle-ai `e30045a`+`b4ed38c`.
Tests: nmem-act verify 12 · nmem-sym goals 31 · nmem agent_core 105. Codex diff review: 2 P1 + 3 P2 + 1 P3;
both P1 fixed (structural markers made a SUPERSET of legacy `_is_nonfinding` — a narrow set would've let
"couldn't find…" pass, weaker than what it replaced; strict default-FAIL judge parser — `startswith` alone
accepted "VERIFIED? No…"). Enabled `ACTUATOR_VERIFY_ENABLED=1` on michelle (structural only; judge OFF).
- **RE-AUDIT (shipped verifier vs the 31 historical "achieved" planned goals): 21 flip to honest FAILED
  (empty/hollow + blocked #302 reCAPTCHA), 10 stay VERIFIED.** ~68% of false achievements corrected by
  structural alone. The 10 remaining include the genuine findings + the non-empty MISMATCHED cohort (#429
  graphing-prose for a verify-goal) that only Layer-2 catches.
- **Live effect (forward):** every new pursuit is runner-verified at pursuit time → hollow/blocked → `failed`
  → the G2 attempt cap engages → dominance/advancement/the feasibility ledger de-inflate to honest levels.
- **Phase B (deferred, gated `actuator_verify_judge`):** the single skeptical judge for the mismatch cohort —
  enable only AFTER held-out panel+human calibration (self-bias; it's a heuristic not proof).
- **Deferred follow-ups (codex P2/P3, not regressions):** structured `completion_reason` metadata (vs prose
  markers, to stop false-failing a genuine finding that contains a marker as content); the
  `capability_registry.outcome_verifier` validated-enum→policy seam (michelle wires the verifier directly for
  now). michelle-ai's `_is_nonfinding` stays as the flag-OFF path until Phase A is proven over time, then
  deleted (completes the thin-host migration).

## 12. Build order (founder, 2026-09-10)
**Goal planning is the FIRST of the three parked designs to build**, then Loop 2h (ledger), then Loop 2g
(repertoire). Immediate next step is NOT code: both codex passes said "don't build as written," so the next step
is a **v2 design** that resolves the §10 + §11 agenda (bind plans to host actuators; feasibility =
supported/unsupported/UNKNOWN; explicit goal state machine + attempt-based failure + awaiting-* states excluded
from stale-abandon; host acquisition request→execute→register-back protocol + immutable records; decouple the
dominance signal from raw impasse-count) → codex-review the v2 → then build. Much of the core (feasibility/UNKNOWN
path, the state machine, the dominance decouple) is buildable + testable on CURRENT michelle without actuators;
the acquisition/host-contract + `computer_use` parts align with the michelle rebuild.
