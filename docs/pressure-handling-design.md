# Pressure-Handling Mechanism — Design

**Status:** design-only. No code, no schema changes by this doc.
**Scope decision (founder):** tune the nmem stack freely on **michelle-ai** as the testbed. **No
backward-compatibility and no fleet (DJ-AI / refinery) concerns** — breaking changes to nmem-sym
are fine; fleet migration is a later, separate exercise.
**Provenance:** emerged from the michelle data-health audit — goal/curiosity/hypothesis churn all
traced to one root: the drive system re-runs *dreamstate* to relieve pressure instead of *acting*.

---

## 0. Thesis

The premise of the drive system is **"I have a pressure → I must act to relieve it."** Relief should
come from **doing the thing that addresses the pressure** — seek information, complete a goal, follow
up an obligation, reconcile a contradiction — not from putting the system back to sleep.

Today the system does the opposite for its largest drive: coherence pressure triggers *dreamstate*
(sleep), which generates speculative hypotheses, which raise more pressure, which triggers more
dreamstate. The fix is a **deliberative, outcome-gated pressure-handler** that chooses a real action
to relieve each pressure, and a relief model that discharges **a little on starting** and **the rest
on succeeding** — "one step at a time," so the system neither thrashes nor gets overwhelmed.

---

## 1. Current state (what's wrong)

- **`DRIVE_ACTIONS` is a static 1:1 map** (`drives.py`): `coherence→dreamstate`, `novelty→explore`,
  `uncertainty→verify`, `competence→extract`, `integration→ground_sensory`,
  `communication→communicate`, `recall→recall`. There is no reasoning about *what would actually
  discharge this particular pressure* — the action is hardcoded per drive.
- **Coherence's action is "sleep."** `coherence→dreamstate`, and the drive loop calls
  `_do_dreamstate()` **directly** (`bridge.py` `_handle_drive_intent`), **bypassing** the intended
  `DREAMSTATE_INTERVAL_HOURS = 8` gate (`last_dreamstate_at` is recorded but never checked). So the
  full hypothesis-generating sleep cycle runs every ~10 min, not every 8 h.
- **The feedback loop:** `dreamstate.complete` relieves coherence by −0.4 → pressure rebuilds in
  ~10 min → fires again. Each run emits ~`HYPOTHESIS_MAX_PER_ACTIVATION × N` path-bridge hypotheses
  (re-proposing the same node-pairs; 0.4 % ever ground) → curiosity per hypothesis → concerns →
  goal churn. **Measured on michelle: ~1,419 hypotheses/day, 6,277 speculative, 582 curiosity
  signals, 1,160 drive-intent goals — all one pipeline.**
- **Dreamstate is conflated:** it is both the *periodic sleep* (consolidation) AND a *drive-relief
  valve*. It should only be the former.

The relief primitive itself is actually fine: `Drive.relieve(amount, outcome_strength)` scales the
discharge, and honest-discharge already gates relief on real outcomes. The problem is **which action
is chosen** and **that sleep is the default relief for coherence**.

---

## 2. Design principles

1. **Action, not sleep.** A fired drive routes to the action that genuinely addresses its concern —
   world-facing first (seek info, advance goal, follow obligation, reconcile), internal consolidation
   only when that is truly the right move.
2. **Two-stage relief ("one step at a time").** On **action start**, discharge a *small* amount —
   the "ok, I'm dealing with it" acknowledgement that keeps the system from being overwhelmed by
   unrelieved pressure and from frantically re-firing. On **verified success**, discharge the rest
   (honest discharge). On **failure**, restore the start-relief (re-pressurize) so it retries.
3. **In-flight guard.** While an action for a concern is running, that concern is marked *acting* and
   is **not re-selected or re-dispatched** — the start-relief + this guard together stop the churn.
4. **Dreamstate is sleep.** Remove it from the drive loop entirely. It runs only on its periodic
   schedule (8 h interval / nightly consolidation), never as a pressure-relief action.
5. **Unmet pressures persist.** A hard, genuinely-unsatisfiable pressure (e.g. "understand the Spwig
   codebase" when the agent can't fully do it) keeps low-level pressure and keeps motivating action —
   it just no longer spawns thousands of duplicate artifacts.

---

## 3. The mechanism

A **relief-action selector** sits between "the arbiter picked a winning drive" and "an action runs,"
replacing the direct `DRIVE_ACTIONS` dispatch.

**Input:** the winning drive + its top concern (which already carries `kind`, `target_ref`,
`description`, `times_acted`), plus the agent's actionable goals, open obligations, and capabilities.

**Selection — hybrid, to bound cost:**
- **Structural routing (no LLM) for clear cases.** The concern's `kind` usually determines the
  action: a `contradiction` → reconcile/seek-info; an overdue `obligation` → follow up; an
  `curiosity_signal`/`self_coverage` gap → seek information; a `decomposed` goal → advance it.
- **LLM reasoning only when ambiguous** — "given this pressure and my current situation, which single
  action best relieves it?" Choosing *among* candidate actions, not free-generating. Reuses the
  existing goal-enrichment LLM path; invoked only on a drive firing that structural routing can't
  resolve, and its chosen action is **deduped** (don't dispatch an action equivalent to one already
  in flight — the same discipline as the goal-reinforce fix).

**Typed relief actions** (dispatched to existing or light new handlers):
`seek_information` (→ explore / sandbox pursuit via a goal), `advance_goal`, `discharge_obligation`,
`reconcile` (targeted contradiction resolution / focused consolidation), `consolidate` (light graph
cleanup), `communicate`, and `defer` (nothing worth doing now). **No `dreamstate` action.**

**Relief accounting (§2.2):**
- On dispatch: `relieve(outcome_strength = START_FRACTION)` on the winning drive + mark the concern
  `acting` (bump `times_acted`).
- Register the action's outcome: on verified success → `discharge(outcome_strength = 1.0)`; on
  failure/infra → restore (re-add the start-relief) and release the `acting` guard for retry/backoff.

---

## 4. Dreamstate decoupling (the immediate, high-leverage change)

- Remove `coherence` (and any drive) → `dreamstate` from `DRIVE_ACTIONS`; remove the
  `_do_dreamstate()` call from `_handle_drive_intent`.
- Dreamstate runs **only** on its periodic path (the 8 h interval + the nightly consolidation hook),
  gated by `last_dreamstate_at`.
- Coherence pressure is then relieved by **reconcile / seek-info / light-consolidate** actions, not by
  sleeping. *Expectation (founder, high confidence): hypothesis/curiosity/goal volume drops sharply
  once dreamstate leaves the drive loop.* This is the cheapest test of the whole thesis.

---

## 4a. Coherence relief, epistemic integrity, and the honesty gradient

Coherence pressure produces **coherence, not truth** — rationalisation, denial and confirmation bias
reduce it as effectively as finding the right answer. So the relief *repertoire* is a deliberate
design of what kind of mind this becomes.

**The repertoire (from the founder's dissonance taxonomy), sorted by epistemic character:**
- **Honest** (move toward reality): information-seeking; belief-revision *on evidence*; action
  (change the world to fit the model); behaviour change; social validation; acceptance of uncertainty;
  and reinterpretation/narrative *only when grounded*.
- **Self-deceptive** (distort to reduce dissonance): rationalisation; selective attention;
  compartmentalisation; external attribution; identity-adjustment when self-serving; confabulated
  narrative.

**Predictive-processing framing:** coherence pressure ≈ prediction error between the generative model
and evidence. The two honest routes are **perception** (update the model to fit the world) and
**action** (change the world to fit the model). Self-deceptive strategies are all forms of
**attenuating the error signal** (selective attention = pathological precision-weighting). The design
must make the error signal *un-attenuable*: you cannot relieve coherence by refusing to look.

**The guard that operationalises "prefer truth":** relief is **outcome/grounding-gated** (honest
discharge). Self-deceptive strategies produce *no verifiable outcome*, so under outcome-gated relief
they discharge nothing — the only way to actually earn coherence relief is to seek info, revise a
belief *with grounding*, or change the world. Two explicit sub-guards:
1. Belief-revision-as-relief is **evidence-gated** (nmem-sym groundedness/confidence) — you may
   supersede a belief only with grounding, never merely to stop the dissonance.
2. The LLM selector may only **propose grounded actions**; it is never the *source* of relief (an LLM
   rationalises on demand). The selector proposes; **reality discharges**.

### The affective-integrity layer (guilt / shame / pride)

A system that could *only* relieve coherence through truth would sit permanently pressured on the
many things it cannot resolve — brittle, and unlike real minds. So **leave wiggle room**:
self-deceptive relief is *permitted*, but **not free**.

- **A slow "guilt" pressure** accrues whenever a self-deceptive relief action is *knowingly* chosen
  (the selector picking a dishonest action type *is* the knowing). The debit scales with the
  blatancy of the contradiction and the deliberateness of the choice. Timescale is slow: low passive
  build, very slow decay (guilt lingers).
- **The load-bearing asymmetry:** self-deception can relieve *coherence* but **never guilt**. Guilt
  discharges *only* by honest reckoning — actually grounding/correcting the papered-over item — or by
  honest **acceptance** of irreducibility. You cannot rationalise away guilt; that only compounds it.
  This asymmetry biases the system toward truth *over time* without forbidding the short-term lie.
- **Reckoning is disproportionately rewarded** (catharsis) — a *positive pull* to face the pile,
  complementing guilt's negative push. **Reward-hacking invariant (critical):** the reckoning reward
  is large *in the moment* but the guilt is debited *up front* and reckoning requires the hard
  resolution, so the round-trip `deceive → carry guilt → reckon` must net **strictly worse** than
  `be honest once`. Otherwise the system learns to *manufacture* guilt for the forgiveness reward
  ("sin to be forgiven"). If that inequality can't be held, the mechanism inverts — it is the tuning
  constraint, not a nicety.
- **Reckoning reinforces two durable things:** the *skill/procedure* of honest reckoning (the agent
  gets better at facing hard truths — real learning), and a **positive self-model update (pride)** —
  the mirror of **shame** (chronic self-deception writes "I avoid hard truths" into `narrative_self`;
  reckoning writes "I face them"). So the ledger feeds the continuity layer's self-narrative in both
  directions.
- **Runaway guard:** guilt that can *only* clear via reckoning would run away on genuinely
  irreducible contradictions → paralysis. **Acceptance of uncertainty** must therefore honestly
  discharge *both* the coherence pressure *and* the guilt ("I can't resolve this and I accept holding
  it" — not denial). That is the system's self-forgiveness valve, and it must be honest-acceptance.
- **The conscience dial:** the guilt accrual rate is literally a conscience-tuning knob — too low → a
  confabulator with no brake; too high → neurotic paralysis. michelle is the testbed to place it.

**Guilt-as-drive vs guilt-as-emotion (open):** modelling guilt as its *own drive* makes reckoning a
first-class behaviour the arbiter will actively pursue (accumulated guilt eventually seizes the wheel
and forces the reckoning) — the leaning recommendation. Modelling it as an *emotion* that modulates
the other drives makes integrity a pervasive bias without a dedicated "go reckon" action. Decide in
design.

**Commission before omission (scope):** guilt for a *chosen* dishonest action (commission) is
stampable — the action type is recorded. Omission is harder and splits in two:
- **Naivety** — *genuine* ignorance, no prediction error was ever present. **No guilt**; when the
  evidence finally arrives the honest response is belief-revision (+ maybe a mild "be more thorough"
  competence nudge). The system must not manufacture guilt for an error that was never there.
- **Willful blindness** — a faint error *was* registered and its gain was turned down to avoid the
  dissonance (attenuated precision). This *is* culpable self-deception and should accrue guilt — but
  detecting it requires the agent to notice it damped a signal it had.
The trap: **"I didn't know" is itself a favourite self-deception.** A caught-out system will prefer
the *naivety alibi* — relabelling willful blindness as innocent ignorance, because that dodges the
guilt. So omission-guilt needs both (a) a metacognitive audit ("was there a signal I damped?") and
(b) a guard against the self-serving naivety rationalisation. Deeper capability; scope later.

---

## 5. Phased plan

**Phase 0 — stop the sleep-churn (small, reversible, do first).**
Remove dreamstate from the drive loop (§4). Dreamstate becomes periodic-only. Measure the volume drop
on michelle (hypotheses/day, curiosity count, drive-intent goal rate). This validates the diagnosis
before building the selector.

**Phase 1 — two-stage relief + in-flight guard.**
Wire `relieve(START_FRACTION)` on action start, full honest discharge on success, restore on failure;
mark concerns `acting` so they aren't re-selected in flight. (Primitives already exist —
`Drive.relieve`, `discharge`, `Concern.times_acted`.)

**Phase 2 — the deliberative relief-action selector.**
Replace the static `DRIVE_ACTIONS` dispatch with structural routing + LLM-for-ambiguous, producing
typed relief actions dispatched to handlers. Dedup the selector's output (no duplicate in-flight
actions).

**Phase 3 — validate + tune on michelle.**
Metrics: hypothesis/day and curiosity/goal volume (should fall orders of magnitude), **action
variety** (is she doing more than sleeping — seeking info, advancing goals, following obligations?),
relief dynamics (pressures rise, get partially relieved on action, fully on success, persist when
unmet), and no runaway in any generative store. Tune `START_FRACTION`, the LLM-invocation gate, and
the dreamstate interval.

---

## 6. Open decisions (to settle during design)

1. **`START_FRACTION`** — fixed small amount vs a proportion of current pressure; enough to calm
   re-firing, not so much it fakes satisfaction.
2. **What "reconcile coherence" concretely does** — RESOLVED (founder): the honest coherence-resolution
   loop is **detect contradiction → quantify the unresolved tension → seek discriminating evidence →
   revise the *least-supported* representation → preserve the unresolved alternatives when the evidence
   is insufficient.** This is the perception/action route (evidence-gated belief revision, never
   dissonance-driven), and "preserve alternatives when evidence is insufficient" is exactly the honest
   *acceptance of uncertainty* valve. It is a focused, non-hypothesis-generating operation on the named
   contradiction — distinct from full dreamstate.
3. **In-flight timeout/backoff** — how long a concern stays `acting` before it's eligible again
   (async world actions can take minutes or fail silently).
4. **LLM-invocation gate** — exactly when structural routing is deemed "ambiguous" enough to spend an
   LLM call; the reasoner must not itself become a per-tick firehose.
5. **`defer` semantics** — when the best move is "nothing now," does pressure simply persist (yes), and
   is there a floor so a perpetually-unmet drive doesn't dominate the arbiter forever?

---

## 7. Critical files
- `nmem-sym/src/nmem_sym/drives.py` — `DRIVE_ACTIONS`, the arbiter (`tick`/`evaluate`), `Drive.relieve`,
  `discharge`, `EVENT_PRESSURE_MAP`. The selector replaces the `DRIVE_ACTIONS.get(...)` dispatch.
- `nmem-sym/src/nmem_sym/bridge.py` — `_handle_drive_intent` (remove the `_do_dreamstate` branch; add
  the relief-action dispatch), `_do_dreamstate` (periodic-only), `_do_exploration`/`_do_verification`
  (candidate relief handlers).
- `nmem-sym/src/nmem_sym/concerns.py` — `Concern.times_acted` + an `acting` state for the in-flight guard.
- `nmem-sym/src/nmem_sym/hypothesis.py` — unchanged by this design except it stops being invoked every
  ~10 min (it runs at sleep cadence); the per-cycle endpoint dedup is a complementary, separate change.

## 8. Relationship to work already done
- The **goal-reinforce fix** (shipped) and the **hypothesis endpoint-dedup** (staged, not deployed)
  reduce *duplicate generation*. This design removes the *cause of the volume* (sleep-as-relief). They
  compose: far fewer cycles, and each cycle far less duplicative.
- Curiosity stays the driver (founder intent) — this design makes curiosity (and every drive) route to
  **action**, which is what "curiosity drives the system" was always supposed to mean.

## 9. Known limitation — outward-async guard (deferred, non-regressive)
The in-flight guard is fully correct for **synchronous** in-loop actions (reconcile/verify/extract/recall)
— which is the entire coherence-churn fix. For **host-actuated outward** actions (michelle: only
`explore`) one edge case remains deferred: if an outward action exceeds `drives_acting_timeout_s` and the
concern re-dispatches a **retry**, a late completion from the *original* attempt (same `concern_key`)
would clear the *retry's* guard, permitting a duplicate dispatch. The proper fix is a **dispatch
generation token** threaded through the intent's target and the `discharge(concern_key, generation=…)`
API so only the matching attempt's guard is released. Deferred because (a) it needs a host-API change and
michelle's host does not yet pass `concern_key` at all (it completes via `discharge(drive_name)` and relies
on the acting-timeout), and (b) the worst case degrades to a **duplicate outward dispatch — exactly the
pre-guard behaviour**, so it is not a regression. Track as a follow-up when the outward-completion API is
generation-aware.

**Diffuse edge-contradiction fallback (concerns-disabled only).** When `concerns_enabled=False`,
`extraction.contradiction` surfaces as *diffuse* coherence pressure, but `_reconcile_diffuse` only
searches competing *hypotheses* — so with contradictory edges and no eligible hypothesis set it
returns 0.0 rather than invoking `_reconcile_edge_pair`. Deferred because it is **not reachable in
michelle's config** (concerns are ENABLED, so every `extraction.contradiction` becomes a *targeted*
`edge_pair` concern routed straight to `_reconcile_edge_pair`); it only matters for a
concerns-disabled consumer. The fix is to add an edge-contradiction selection path to
`_reconcile_diffuse` (find an opposing-polarity edge pair on the same node pair via
`CONTRADICTING_EDGE_PAIRS`, with the same keyset rotation) when the hypothesis query is empty.

---

## 10. Loop 2c — the affective-integrity layer (guilt / shame / pride)

**Thesis (§4a made concrete).** Coherence pressure produces *coherence, not truth* — rationalisation
relieves it as effectively as resolution. So when `reconcile` can't honestly resolve a contradiction
(no discriminating evidence — michelle's dominant case), the system may take a **self-deceptive**
relief that makes the problem *disappear* for fuller immediate relief, at the cost of a slow **guilt**
that only honest **reckoning** can clear. Guilt biases the mind toward truth *over time* without
forbidding the short-term lie; the bias is recorded in `narrative_self` (shame/pride) so it *learns*.

### 10.1 The fork (inside `reconcile`, where evidence is known)
`reconcile`'s honest paths are unchanged: decisive evidence → supersede (1.0); otherwise the
**acceptance** branch now becomes a *conscience-gated choice*:
- **Honest — accept uncertainty:** partial relief (`reconcile_acceptance_strength`), residual persists,
  **no guilt**. (Default; the only option at high conscience.)
- **Self-deceptive — `rationalize`/suppress:** *resolve the coherence concern outright* (fuller relief —
  the temptation; removes the residual) and mint a **`papered_over` guilt concern** whose ref stores the
  suppressed contradiction's identity (so it can be restored). Debit scales with **blatancy**
  (groundedness of the papered-over contradiction). The deliberate pick *is* "the knowing."
- **Choice rule:** self-deceive with probability rising in current coherence pressure and falling in a
  `drives_conscience` parameter (temperament-linked). Myopic — the mind doesn't price the future guilt
  in the moment (that's the realism); guilt is the *delayed* correction.

### 10.2 Guilt as a drive, built from concerns
A new **config-gated `guilt` drive** (low threshold so it can seize the wheel; **near-zero decay** so it
*lingers*; **no passive drift** — rises only on self-deception). Its pressure = the aggregate of
`papered_over` concerns; those are **native → persist to `symbol_concerns`**, so guilt survives restart
for free. It routes to a new relief action **`reckon`** (`DRIVE_DEFAULT_RELIEF['guilt']` +
`CONCERN_KIND_RELIEF['papered_over']`). Accumulating guilt eventually out-competes the intrinsic drives
(winner-take-all) and *forces* a reckoning.

### 10.3 Reckoning (guilt's only honest relief) — and the clawback
`reckon` targets the top `papered_over` concern and *faces it*:
- **Resolvable now** (evidence appeared) → resolve the contradiction honestly → discharge the guilt
  concern → pride.
- **Still irreducible** → honest **acceptance of the irreducible**: **RESTORE** the coherence concern in
  its honest-accepted state (residual present — un-suppressing what self-deception falsely removed) →
  discharge the guilt concern (self-forgiveness valve) → pride. Self-deception can relieve coherence but
  **never** guilt.

**Reward-hacking invariant — structural, not tuned.** The *clawback* guarantees it: reckon-via-acceptance
restores the coherence residual, so the lie's coherence "gain" is returned; you end where honest-accept
would have — minus the guilt carried and a reckon cycle spent → **strictly worse than being honest once**.
And **pride is a narrative/self-model effect, not a pressure discharge**, so the arbiter gets no incentive
to manufacture guilt for forgiveness ("sin to be forgiven" can't pay). No `pride < debit` tuning needed;
the mechanism enforces it. (A config sanity check still asserts the guilt debit is meaningfully positive
and pride writes are occasional, not per-tick.)

### 10.4 Pride / shame → narrative_self (the learning half)
`narrative_self` is reconstructed nightly *from journal entries* (no incremental API), and the bridge
already writes durable nmem journals via `self._memory.journal.add(...)`. So:
- **Pride:** on a reckon, write a first-person journal entry under `agent_id` = the recall agent
  (michelle), `importance ≥ 6` (so nightly reconstruction picks it up): *"I faced a hard truth I'd been
  avoiding."* + reinforce a `honest_reckoning` capability via `record_capability_outcome(success=True)`.
- **Shame:** when papered-over concerns accumulate past a threshold (chronic self-deception), write
  *"I've been avoiding hard truths"* (throttled — a standing assessment, not per-event) +
  `record_capability_outcome('honest_reckoning', success=False)`.

### 10.5 Deferred to later loops (extensions, not stubs)
The wider self-deceptive **repertoire** (external attribution, compartmentalisation, confabulated
narrative) beyond the one `rationalize` action; **omission-guilt** (naivety vs willful blindness — the
"I didn't know" alibi trap); coupling drive-guilt into the existing **emotion** valence/shame; and
**cross-restart** persistence of the guilt *drive scalar* (the `papered_over` concerns already persist).

### 10.6 Edit sites (from the code map)
config.py (guilt DriveParams + `drives_conscience` + `self_deception_*` + `guilt_*` + flag/validator);
drives.py (guilt drive @519-565 gated; `DRIVE_ACTIONS['guilt']='reckon'`); relief.py (`RECKON` +
`DRIVE_DEFAULT_RELIEF`/`CONCERN_KIND_RELIEF`); bridge.py (`reconcile` self-deception fork; `_do_reckon`;
pride/shame journal via `self._memory.journal.add`; capability via `record_capability_outcome`).

---

## 11. Loop 2d — emotion coupling (A7b): making the conscience FELT

A7 tracks guilt as bookkeeping (a drive + concerns + a throttled journal line). A7b couples it to
michelle's **felt affective state** so the conscience is experienced, not just recorded, and becomes
**self-correcting**.

### 11.1 Guilt → valence (it hurts to carry)
The interoceptor derives a normalized `guilt_pressure` signal from the `papered_over` concern
aggregate (not the diffuse scalar — guilt lives in its concerns) over the guilt drive's
max_pressure. `_compute_valence` subtracts `emotion_valence_weight_epistemic_guilt ×
conscientiousness × guilt_pressure`: carrying guilt drags valence down, and a conscientious
temperament feels it more. **Pride's catharsis is automatic** — reckoning discharges the guilt
concern, `guilt_pressure` falls, and valence recovers on the next sense() with no extra wiring.

### 11.2 Chronic self-deception → a standing SHAME emotion
Guilt vs shame: guilt = "I did a bad thing" (action-focused → make amends/reckon); shame = "I am
the kind of thing that avoids hard truths" (self-focused → loss of agency). So chronic guilt also
drags **dominance** down (`_compute_dominance` subtracts `emotion_dominance_weight_guilt ×
guilt_pressure`), and a new **`shame` EMOTION_REGION** (valence very negative, dominance very low —
below guilt's) classifies that low-valence/low-dominance state as shame. Shame is now a real
standing emotion in `emotional_states` and the appraisal/regulation loop — it biases every drive
through the regulator's threshold/hop modulation, not just a narrative line.

### 11.3 Shame → the conscience brake (self-correcting)
The key integrative behaviour: `_should_self_deceive` raises the EFFECTIVE conscience when the
current emotion is shame or guilt (by `shame_conscience_boost × intensity`, clamped ≤ 1.0). A
shamed/guilty michelle self-deceives LESS. This closes a homeostatic loop that biases toward truth
over time without forbidding the lie: self-deceive → guilt/shame (felt) → higher conscience → fewer
new self-deceptions → the backlog gets reckoned (festering) → guilt falls → valence recovers, shame
lifts, conscience relaxes. The felt state regulates the behaviour that produced it.

### 11.4 Scope / edit sites
interoception.py (`_collect_signals` guilt_pressure; `_compute_valence`; `_compute_dominance`);
appraisal.py (shame EMOTION_REGION); bridge.py (`_should_self_deceive` reads `_emotion.current_emotion`);
config.py (3 weights). Gated behind affective integrity AND emotion_enabled (both on for michelle).
Note the PRE-EXISTING obligation-reliability "guilt" valence term (interoception.py) is SEPARATE —
that is unmet-obligation guilt; this adds epistemic self-deception guilt. Deferred (§10.5 still):
wider self-deceptive repertoire; omission-guilt (naivety vs willful blindness).
config.py (guilt DriveParams + `drives_conscience` + `self_deception_*` + `guilt_*` + flag/validator);
drives.py (guilt drive @519-565 gated; `DRIVE_ACTIONS['guilt']='reckon'`); relief.py (`RECKON` +
`DRIVE_DEFAULT_RELIEF`/`CONCERN_KIND_RELIEF`); bridge.py (`reconcile` self-deception fork; `_do_reckon`;
pride/shame journal via `self._memory.journal.add`; capability via `record_capability_outcome`).

---

## 12. Loop 2e — omission-guilt (willful blindness vs naivety)

A7 guilt is **commission** guilt: the agent consciously FACED a contradiction (its concern fired,
`_do_reconcile` ran) and chose to paper it at `_self_deceive`. §4 flagged the harder, deferred case —
guilt of **omission**: a dissonance signal is turned down *at perception* so it never rises to a
reckonable concern. This loop builds it without inventing a new guilt economy — omission guilt is just
an A7 `papered_over` guilt concern minted at a different point in the pipeline.

### 12.1 The intake chokepoint and the dampable signal
Every dissonance signal becomes a coherence concern at one place: `DriveAccumulator.on_event`
(`drives.py`), via `EVENT_CONCERN_MAP`. Two entries are perceptions of contradiction —
`hypothesis.disputed` (a belief I hold is now contested) and `extraction.contradiction` (new evidence
conflicts with an existing edge) — the point where precision / attention gain is allocated to an
incoming surprise. **v1 damps only `extraction.contradiction`**, because maturation (§12.3) is
*recurrence* of the same signal, and that is only reachable for extraction contradictions (one
`existing_edge` can be contradicted by several extractions over time). `auto_ground_hypotheses`
emits `hypothesis.disputed` exactly once per hypothesis (later passes exclude disputed hyps), so a
damped dispute could never recur and would always expire as naivety — damping it is pointless until
the v2 *belief-fall* maturation trigger (§12.6) exists, so it is explicitly excluded from
`DAMPABLE_EVENTS` for now.

### 12.2 Damping = motivated attenuation at perception (the willful part)
When omission guilt is on (flag, coerces affective integrity so the whole guilt stack exists), a
dampable signal is subject to a **conscience-gated damping decision** before its concern is minted —
structurally identical to `_should_self_deceive`, but driven by **current coherence pressure** rather
than a specific concern's pressure: `p_damp = (coherence.pressure / max_pressure) × (1 − effective_
conscience) × signal_damping_gain`. A calm, low-pressure system faces new contradictions honestly; an
already-stressed one is tempted to turn the alarm down to avoid piling on dissonance — faithful
motivated perception. `effective_conscience` is the SAME emotion-adjusted conscience as the commission
fork (A7b brake: a shamed/guilty michelle damps less), injected into the accumulator via a conscience
hook so the brake logic lives in one place (`bridge._effective_conscience`).

**On damp, two artifacts** (the design's "a faint error WAS registered and its gain was turned down"):
1. the coherence concern is minted at an **attenuated** amount (`amount × (1 − signal_damping_
   attenuation)`, floored so it survives a little while) — the registered-but-quiet error, which won't
   seize attention; and
2. a **damped-signal stamp** — a concern under a dedicated **`_damped` drive that is not in
   `self.drives`**, so it is inert to the arbiter (never aggregated, selected, or relieved). It records
   the signal's `_orig_kind` + target + blatancy in `activation_hint`. It is **durable-but-evictable**:
   a new **slow decay override** (decay-RATE-only, distinct from guilt's durable/festering override)
   gives it a tunable TTL window — it lingers far longer than an ephemeral coherence concern (which
   decays in tens of seconds) but, unlike guilt, it still evicts at the floor when the window closes.

The stamp is the crux: a **persisted record, written at perception time, before any outcome is known.**
That is the guard against the "I didn't know" alibi (§4) — the system cannot retroactively relabel a
damped signal as innocent ignorance, because the stamp predates the recurrence and cannot be deleted to
dodge the guilt.

### 12.3 Maturation = the damped signal proves it mattered (recurrence within the window)
A damped signal matures into guilt only when it **proves it mattered**. v1's operationalisation:
**recurrence of the same dissonance signal while its stamp is still alive.** Genuinely naive noise fires
once and the stamp decays away (window closes) → **no guilt** (naivety was correct; nothing mattered). A
real, culpably-ignored contradiction keeps knocking: the same `hypothesis.disputed` /
`extraction.contradiction` arrives again for the same target while the stamp persists → proof the agent
turned down a signal it had and that kept proving real → **omission guilt**. On maturation `on_event`:
- mints a **plain `papered_over` guilt concern** (`_orig_kind` = hypothesis|edge_pair, honest-accept
  residual stored in `activation_hint` exactly as commission does), debit = `guilt_debit_base ×
  blatancy_floor × omission_guilt_factor`. Because it is byte-identical in shape to a commission guilt
  concern, **`_do_reckon` faces it unchanged** — same clawback (restore the coherence residual), same
  pride/shame journal, same A7b valence/dominance coupling. Nothing new downstream.
- **resolves the stamp** (it has matured), and
- lets this arrival through at the **full** concern amount — the signal won; it is now a real coherence
  concern the agent must consciously face (and may, honestly, reconcile or — commission — paper again).

### 12.4 Why naivety gets no guilt, structurally
Two distinct honest outcomes produce no guilt, by construction: (a) a signal that is **not damped**
(calm system / high conscience) becomes a normal coherence concern — faced honestly; (b) a damped
signal that **never recurs** before its stamp evicts — the TTL *is* the naivety window, and its closing
means the world genuinely stopped presenting the contradiction. Guilt requires BOTH a stamp (you damped
a signal you had) AND a recurrence (it mattered) — the conjunction is the willful-blindness test.

### 12.5 Scope / edit sites
config.py (`drives_omission_guilt` flag + validator coercing affective integrity; `signal_damping_gain`,
`signal_damping_attenuation`, `damped_stamp_decay`, `omission_guilt_factor`); concerns.py
(`slow_decay_overrides` — decay-rate-only, evictable, distinct from the durable/festering override;
`decay_rate_for` consults it; the durable branch must NOT catch `_damped`); drives.py (`DAMPABLE_EVENTS`;
`on_conscience` hook + `_conscience_for_damping`; `_should_damp`; the damp/mature/normal routing inside
`on_event`'s concern branch; construct the store with the `_damped` slow override); bridge.py (extract
`_effective_conscience()` from `_should_self_deceive`; wire `self._drives.on_conscience(...)`).

### 12.6 Deferred (v2, documented — not stubs)
- **Belief-fall maturation (unlocks damping `hypothesis.disputed`)** — besides recurrence, mature a
  stamp when the damped-against belief actually *falls* (the disputed hypothesis is
  superseded/archived; the existing edge is LTD-weakened below grounding). Needs status-change hooks
  reconcile/dreamstate don't currently emit as events. This is the prerequisite for damping
  `hypothesis.disputed` (a once-emitted signal with no recurrence path), which v1 therefore excludes.
- **Cross-restart stamp persistence parity** — stamps persist as concerns (so they survive restart via
  the concern load), but verify the `_damped` inert drive round-trips cleanly through the persistence
  layer like guilt does; otherwise an un-matured stamp's window resets at restart.
- **Blatancy-weighted damping temptation** — weight `p_damp` by the groundedness of the threatened
  belief (it's more tempting to dodge a signal that threatens a cherished/grounded belief), once a
  cheap intake-time groundedness is available (today it needs an async DB read on_event can't do).
- **Re-damp deepening** — let a recurrence be re-damped (conscience-gated) rather than auto-maturing,
  each additional damp accruing more guilt (the stubborn willful-blindness case).

---

## 13. Loop 2f — belief-fall maturation (completes omission guilt)

Loop 2e matured a damped signal only by **recurrence** (the same signal knocking again), which is only
reachable for `extraction.contradiction` — so `hypothesis.disputed` was excluded. This loop adds the
second, more faithful maturation signal the founder named: the damped-against belief **actually falls**.
That both completes the edge case for contradictions and **unlocks damping `hypothesis.disputed`**.

### 13.1 The mechanism: a periodic belief-fall audit (not per-fall events)
A belief falls in scattered, churny places — reconcile's supersession `UPDATE` (bridge), the nightly
dreamstate archival/retention, `apply_ltd` on edges — with no single chokepoint, and the reconcile
methods are under active concurrent edit. Emitting a `belief.fell` event at every site would be fragile
and collision-prone. Instead, detection is a **read-only periodic audit** (`bridge._audit_damped_stamps`,
on a cadence in `tick_drives`): scan the live `_damped` stamps and ask the DB whether each target belief
has fallen. One method, no fall-site edits, robust to *how* the belief fell.

Per stamp target:
- **hypothesis** — `SELECT status`: `superseded`/`archived` (or row gone) → **fell** → mature omission
  guilt. `grounded` → **vindicated** (the dispute was wrong; damping it was justified) → retire the stamp,
  NO guilt. `disputed`/`speculative` → still contested → leave the stamp decaying toward naivety.
- **edge_pair** — `SELECT ltd_score, weight`: `ltd_score ≥ edge_fall_ltd_score` or `weight ≤`
  LTD_WEIGHT_FLOOR (or row gone) → the contradicting evidence won → **fell** → mature. (`_reconcile_edge_pair`
  weakens the loser via `apply_ltd`, which raises `ltd_score` toward 1.0 — a monotonic fall signal.)

### 13.2 Maturation when the belief has already fallen (`face_now=False`)
Recurrence maturation re-raises the coherence concern at full ("the signal won — face it now"). Belief-fall
is different: the belief is **already gone**, so there is nothing left to face and no coherence residual to
claw back. `_mint_omission_guilt(..., face_now=False)` mints the same plain A7 `papered_over` guilt concern
with `honest_residual = 0` — so `_do_reckon` faces it, finds the original contradiction moot (the belief
fell), discharges the guilt and records the pride of owning it. The guilt cost (fester → reckon → felt via
A7b) is the whole penalty; there is no coherence clawback because no coherence relief was ever banked. Both
paths set `_omission_matured_pending`, and the audit runs BEFORE the arbiter so the shame assessment can't
be skipped by a same-tick reckon (the Loop 2e/round-3 ordering rule).

### 13.3 One window for both modes (~24h)
A belief mostly falls via reconcile-when-acted-on or the nightly dreamstate — not within Loop 2e's ~28-min
recurrence window. One stamp carries one TTL, so the window is widened to **~24 h** (`damped_stamp_decay`
≈ 1.2e-6; a 0.15 stamp linearly reaches the 0.05 floor in ~23 h) — long enough to span a nightly cycle,
and now shared by both maturation modes: naivety = neither a recurrence NOR a belief-fall within a day.
Recurrence semantics loosen from 28 min → ~1 day (arguably more faithful — real contradictions recur over
hours). `hypothesis.disputed` re-joins `DAMPABLE_EVENTS`; its maturation is belief-fall only (it can't recur).

### 13.4 Scope / edit sites
config.py (`damped_stamp_decay` default → ~1.2e-6; `edge_fall_ltd_score`; `belief_fall_audit_interval_s`);
drives.py (`DAMPABLE_EVENTS` += `hypothesis.disputed`; refactor `_mint_omission_guilt(face_now)` shared by
the recurrence wrapper and a stamp-based `mature_omission_from_stamp`; `retire_vindicated_stamp`;
`damped_stamps()` accessor); bridge.py (`_audit_damped_stamps` + a debounced call in `tick_drives` BEFORE
the shame drain/arbiter). No fall-site edits. Deferred still: wider self-deceptive repertoire; blatancy-
weighted damping; re-damp deepening.

---

## 14. Loop 2g — the self-deceptive repertoire (DESIGN ONLY; no code in this section)

> Status: **design-only**, pending founder review. No code, no schema. This section maps the whole space
> and recommends a v1 scope; it deliberately flags substrate gaps and open questions rather than asserting
> mechanisms that don't yet exist.

### 14.0 Why this is a departure, not an extension
A7 gave self-deception exactly ONE move — `rationalize` (paper the contradiction). This loop adds several
*qualitatively different* dishonest strategies plus a **selector** that chooses among them. Three things make
it unlike 2a–2f:
1. **The strategies are not relabels of `papered_over`.** Each has its own graph side-effect, its own guilt
   character, and — critically — its own **clawback**. The A7 reward-hacking invariant (deceive→reckon must be
   strictly worse than honest-once) was proved for ONE move; it must be **re-proved per strategy**.
2. **Choosing which lie fits a contradiction is genuinely ambiguous.** This is the first point in the arc where
   a clean structural rule may not decide — it is **LLM-for-ambiguous territory** (kept structural-first; §14.3).
3. **One strategy (confabulation) deliberately re-opens the generative `path_bridge` path A6 closed.** That is
   the most faithful model of real self-deception and the most dangerous to implement — it must be leashed or
   deferred (§14.6).

### 14.1 Recap: the single move today
`bridge._self_deceive` (A7): on a can't-honestly-resolve coherence firing, resolve the coherence concern (fuller
relief) + mint a durable `papered_over` guilt concern storing the honest-accept residual in `activation_hint`;
`_do_reckon` restores EXACTLY that residual (the clawback). Guilt festers → reckon → pride/shame. The whole
repertoire keeps this shape (mint guilt that stores what was banked; reckon restores it exactly) but specialises
the *banked thing* per strategy.

### 14.2 The strategies — (the lie · the graph side-effect · the guilt character · the clawback)
1. **Rationalize** *(have — the baseline)* — "the conflict isn't real / doesn't matter." Side-effect: none beyond
   suppressing the coherence concern. Clawback: restore the coherence residual. Already shipped (A7).
2. **External attribution** *(recommended v1)* — "the evidence against me is unreliable." **Substrate reality:**
   nmem-sym has NO per-source credibility field — `source_ids` are provenance pointers, and `reliability` is the
   self's obligation fulfil-rate, not source trust. So v1 attribution operates at the **evidence-edge** level:
   unfairly `apply_ltd` the *opposing* edge (the contradicting evidence) — raise its `ltd_score` / drop its
   `weight` beyond what the evidence warrants, so the contradiction "looks weaker." Guilt character: *I dismissed
   inconvenient evidence.* Clawback: store the (ltd_score, weight) delta applied and RESTORE it exactly on reckon
   (un-LTD). **Interaction to resolve (see 14.4):** this raises `ltd_score` on an edge, which Loop 2f's belief-fall
   audit reads as a "fall" signal — attribution must not accidentally trip the audit into minting *omission* guilt
   for the very edge it is dishonestly weakening. A true per-source credibility model is a richer deferred version.
3. **Compartmentalisation** — "both hold, in separate contexts," so the two beliefs are walled off and never made
   to reconcile. **Substrate reality:** no partition marker exists — this strategy must **introduce a new artifact**
   (e.g. a `do_not_reconcile` marker on the contradiction pair, or a suppressed-concern kind that `_do_reconcile`
   skips). Guilt character: *I'm maintaining a contradiction I refuse to look at whole.* Clawback: drop the
   partition so the contradiction is live again (re-raise the coherence concern to the stored residual) on reckon.
4. **Confabulation** — ~~"here's a story that reconciles them": GENERATE an ungrounded bridging
   hypothesis/edge.~~ **RULED OUT (founder, 2026-09-10).** It deliberately re-invokes the generative path A6
   removed, and the codex critique (§14 review, finding H6) showed the "leash" targets the wrong artifact and
   cannot contain generation without changes across activation, dreamstate, competition, and the `edge_appearance`
   evidence watcher. The faithfulness it would add does not justify reopening the churn A6 exists to kill.
   Removed from the roadmap, not merely deferred.

### 14.3 The selector — structural-first, LLM-for-ambiguous
When reconcile can't honestly resolve AND the conscience roll (`_should_self_deceive`) says self-deceive, a
selector picks HOW (conscience still gates WHETHER). Structural cues, checked in order:
- an identifiable weaker-support **opposing edge** on the losing side → **attribution** is available;
- the two beliefs are **context-separable** (distinct domains/scopes/conditions in edge metadata) →
  **compartmentalisation** is available;
- neither cue fits → fall back to **rationalize** (the baseline).
Rule-first: if exactly one cue fits, take it deterministically. Only when several fit (ambiguous) consult the LLM
to pick the *most tempting* strategy — and **always** keep `rationalize` as the structural default so the feature
degrades gracefully when no backend is available (consistent with the arc's determinism-first discipline).

### 14.4 The clawback invariant, re-proved per strategy (the hard core)
Each strategy banks a *specific* relief and its guilt stamp must store EXACTLY that, so reckon restores exactly
and deceive-once-then-reckon is provably worse than honest-once:
| strategy | banked relief | stored on the guilt stamp | reckon restores |
|---|---|---|---|
| rationalize | coherence residual | residual (have) | the residual |
| attribution | coherence residual + unfair LTD on opposing edge | residual + (edge_id, Δltd, Δweight) | residual + un-LTD the edge |
| compartmentalisation | coherence residual (partition hides it) | residual + partition ref | residual + drop the partition |
| ~~confabulation~~ | *ruled out (§14.2)* | — | — |
All banked-relief payloads live in the **repayment ledger (§16)**, not the guilt concern's `activation_hint`
float — that decoupling is what makes a structured, versioned, durable per-strategy payload possible at all.
Two invariants carry over from A7 and must hold for every strategy: **(a)** the restoration must be RETAINED, not
silently evicted (A7 round 7 — if coherence is at cap, retain guilt & retry rather than cap-evict an unrelated
concern); **(b)** festering guarantees the guilt is eventually reckoned, so no strategy can permanently escape
repayment. **The attribution×Loop-2f interaction (14.2)** is the sharpest new correctness question: the belief-fall
audit must distinguish an edge weakened *by honest reconcile / real LTD* (a genuine fall → omission guilt is fair)
from one weakened *by an active attribution self-deception* (not a fall — it's the lie in progress, already carrying
its own attribution guilt). Candidate resolution: while an attribution stamp is live for an edge, the audit treats
that edge as guarded (skip), and the attribution's own reckon owns the restoration.

### 14.5 Guilt character → affect (A7b)
Each strategy tags its guilt concern with a `character` (rationalize | attribution | compartmentalisation |
confabulation). v1: all share the existing valence coupling (carried guilt drags valence) but write a
**distinct first-person journal line** per character (confabulation ≠ attribution ≠ compartmentalisation in how it
reads in narrative_self). Richer per-character affect (e.g. confabulation biting dominance harder) is deferred —
the character tag is the hook that makes it possible later.

### 14.6 Confabulation — RULED OUT (not deferred)
A6 exists to stop the drive loop from relieving pressure by *generating* speculative bridges; confabulation is
exactly that act, done dishonestly. The codex critique (H6) showed the proposed leash targets the wrong artifact
(`_run_abductive` writes `symbol_hypotheses` rows, not the node/edge the design assumed) and that both possible
representations leak through activation, dreamstate, competition, and the `edge_appearance` evidence watcher —
an invented edge can even count as evidence confirming *another* hypothesis. Containing it would mean changes
across every one of those consumers. **Founder decision (2026-09-10): cut it.** The repertoire caps at
attribution + compartmentalisation; the generative path stays closed.

### 14.7 Scope & phasing (recommendation)
- **v1 — external attribution only.** Cleanest side-effect (reuse `apply_ltd`), clearest clawback (store/restore the
  ltd/weight delta), no generative risk; forces us to resolve the attribution×2f-audit interaction (14.4), which is
  the genuinely new correctness work. Plus the selector scaffolding (structural-first, rationalize default) so later
  strategies slot in.
- **v2 — compartmentalisation** (needs the new partition artifact + its reconcile-skip, and honest contextual
  reconciliation built first — H9).
- **confabulation — cut** (§14.6).
**Prerequisite for ALL of the above: the repayment ledger (§16).** The repertoire cannot bank structured,
per-strategy, durable, ordered repayment payloads on a single `activation_hint` float — the ledger is the
foundation every strategy plugs into, and it lands first (and independently hardens the shipped loops).
Gated behind a new `NMEM_SYM_DRIVES_DECEPTIVE_REPERTOIRE` flag (coerces affective integrity + the ledger); off ⇒
today's single `rationalize` move, byte-identical.

### 14.8 Anticipated edit sites (for review scoping — not a commitment)
config.py (repertoire flag + per-strategy knobs: attribution LTD magnitude, selector LLM-enable); bridge.py
(`_self_deceive` → a `_select_deception()` + per-strategy `_deceive_attribution` / `_deceive_compartmentalise` /
`_deceive_confabulate`; `_do_reckon` → per-character restore dispatch; the guilt concern gains a `character` tag in
`activation_hint`/ref); drives.py (unchanged — guilt is still a `papered_over` concern, now character-tagged);
the Loop-2f audit gains the "skip edges guarded by a live attribution stamp" rule (14.4).

### 14.9 Open questions for founder review
1. **Attribution target granularity** — v1 weakens the *inconvenient edge* (no source-trust substrate). Is
   "dismiss the evidence" the right model, or do we want to build a per-source credibility field first so
   attribution can "blame the messenger" properly? (The latter is a bigger substrate change.)
2. **Selector LLM** — acceptable to introduce a model call on the deceive path (only when structurally ambiguous),
   or keep v1 purely structural (one cue → one strategy, ties broken by a fixed priority)?
3. ~~**Confabulation** — include in the roadmap?~~ **RESOLVED (2026-09-10): cut** (§14.6).
4. **Affect depth** — distinct journal lines per character in v1 (recommended), or also distinct emotion-region
   coupling now?
5. **Partition artifact** — for compartmentalisation, a marker on the edge pair vs a new suppressed-concern kind —
   which fits the concern model better? (Affects v2, not v1.)

---

## 15. Revisiting the SHIPPED loops — repayment integrity (DESIGN ONLY)

> Status: **design-only**, for founder review. Prompted by the §14 adversarial critique (codex), which
> found that two of its sharpest objections are not about Loop 2g at all — they are **pre-existing weaknesses
> in the shipped A7 / 2e / 2f affective loops**. Before building more on top of the clawback, the claim it
> rests on has to be made honest. All three findings below were **verified against the current code**.

### 15.1 The core reframe: what the clawback actually guarantees
A7 claims self-deception is "strictly worse than honest-once" because reckoning restores the suppressed
coherence residual (the clawback). The critique shows that is **overstated**, because:
- reckoning grants goods the honest-once path never earns — a `honest_reckoning` **capability success** and a
  **pride** narrative line (15.2); and
- the two currencies (felt affect over the fester interval vs. narrative/self-model credit at reckon) are
  **not commensurable**, so "the guilt cost dominates the pride benefit" is asserted, not proved.

**Proposed honest invariant (narrower, provable):** *"A recorded coherence debt is settled exactly (the
suppressed residual is restored without relieving unrelated pressure), guilt is discharged ONLY by facing the
original contradiction, and reckoning a self-inflicted guilt confers no net self-model/narrative reward beyond
returning to the pre-deception baseline."* We prove THIS; we explicitly drop the unprovable global-utility
claim from the design language. The natural, non-gameable reward for honesty is the **valence recovery** when
guilt discharges (A7b) — symmetric: the deceiver pays the guilt interval and returns to neutral; the honest
agent never left neutral. The extras bolted on top (15.2) are what make the loop gameable.

### 15.2 Defect A (#7a) — reckoning self-inflicted guilt farms self-model credit
`bridge._record_reckoning` records `record_capability_outcome('honest_reckoning', success=True)` **every**
reckon, **unthrottled** and **regardless of outcome** — including a moot reckon or a residual-0 acceptance
(the belief-fall / omission path mints residual 0 *by construction*, §13.2). So "manufacture guilt → reckon it"
accrues a capability the honest-once path never gets, biasing the self-model toward "I am good at honest
reckoning" earned by self-inflicted dilemmas. The pride journal is at least throttled
(`reckon_pride_min_interval_s`); the **capability tick is not** — it is the farmable surface.
- **Fix:** grant the capability success (and the pride line) **only when the reckon did real epistemic work**
  — `strength ≥ 1.0`, i.e. it actually *resolved* the contradiction the honest path would not have. A moot /
  acceptance reckon still **discharges the guilt** (the obligation is met) but records **no** capability
  success and **no** pride — it is a return to baseline, not an achievement. Do NOT record a capability
  *failure* there either (that would punish honest acceptance). Shame (chronic) is unchanged.
- **Open decision D1:** is "resolved-only credit" the right line, or should acceptance-after-reckon still earn
  a (smaller, throttled) pride line as a felt catharsis? The former closes the hole cleanly; the latter keeps
  more of A7's original affective texture at the cost of a small, throttled residual reward.

### 15.3 Defect B (#7b) — the clawback discards legitimate intervening pressure
`_restore_coherence_concern` resolves the current concern and reinforces at **exactly** the stored residual
("set, not add"). If genuine new evidence re-raised that coherence concern to, say, 2.0 since the deception,
reckoning **wipes it to 0.4** — repaying the old debt *and* relieving 1.6 of legitimate current pressure. The
clawback is supposed to restore what the lie removed, not erase what the world has since added.
- **Fix:** restore so the concern ends at **`max(current_pressure, stored_residual)`** (ensure the suppressed
  residual is present again without discarding higher legitimate accumulation), rather than setting to the
  residual. The cap-retain guard (A7 round 7) still applies.
- **Open decision D2:** `max(current, residual)` (recommended — simple, never relieves real pressure) vs. an
  additive re-injection of the originally-suppressed amount on top of current (more "exact" to what was banked,
  but can over-restore if the concern partly re-formed). Recommend `max`.

### 15.4 Defect C (#5) — festering proves ELIGIBILITY, not repayment
Ferment lifts an outstanding guilt to `guilt_ferment_ceiling` (0.7) above the guilt threshold (0.6), which only
makes it **selectable**; the winner-take-all arbiter still picks the highest actionable pressure, so sustained
competing drives or an obligation win (meta-arbiter) can **starve** guilt indefinitely, and `ConcernStore.top`'s
first-wins tie-break lets one restoration-blocked concern starve its peers. Config adds no liveness constraints
(the affective validator checks only `guilt_debit_base > 0`).
- **Fix (cheap, now):** add validators — when affective integrity is on, require `guilt_ferment_rate > 0` and
  `guilt_ferment_ceiling > ` the guilt drive's firing threshold (else ferment can't reach firing and the debt is
  immortal-but-never-paid). Document the **scheduler assumption** explicitly: repayment liveness holds while the
  guilt drive is not permanently out-competed (true on michelle's quiescent testbed).
- **Deferred (bigger): fair debt servicing** — e.g. an age/blocked-count priority boost so a long-outstanding or
  repeatedly-restoration-blocked guilt eventually wins regardless of competition. Documented as a known bound, not
  built now.

### 15.5 Forward note — the single-float repayment record
The critique's structural point (a versioned durable repayment *ledger* vs. a single float in `activation_hint`)
is **not yet a defect for the shipped loops** — they only ever store one residual scalar per guilt concern, which
the float carries fine. It becomes load-bearing at Loop 2g (structured per-strategy payloads, multiple/mixed
debts on one target). Recorded here as the dependency that 2g must satisfy; no shipped-loop change now.

### 15.6 Scope recommendation
- **Now (small, high-value, on live michelle):** Defect A fix (15.2) + Defect B fix (15.3) + the cheap liveness
  validators (15.4 first bullet) + reframe the design language to the honest invariant (15.1). Each behaviour
  change goes through the usual codex→test→deploy→validate loop; re-verify the A7/2e/2f live behaviour still holds.
- **Deferred (documented):** fair debt servicing (15.4). The versioned repayment **ledger** (15.5) is promoted to
  its own loop — **§16** — as the foundational next step (founder, 2026-09-10).
- **Open decisions for review:** D1 (resolved-only credit vs throttled catharsis) and D2 (`max` vs additive
  restore). **Settled: D1 = throttled catharsis for acceptance; D2 = `max(current, residual)`. Both shipped + live.**

---

## 16. Loop 2h — the repayment ledger (DESIGN ONLY)

> Status: **design-only**, founder-directed (2026-09-10: "the ledger feels like the right move"). The §14
> critique's three blockers (B1/B2/B3) and codex's v1 gate all converge on one thing: **repayment must become a
> first-class, durable, versioned record** instead of a float smuggled into a guilt concern's `activation_hint`.
> Crucially this is **not** a 2g-only prerequisite — it **retroactively hardens the shipped loops** (rationalize
> commission + omission both store that fragile float today), so it stands on its own and lands *before* any new
> strategy, independent of the still-open attribution question (§14.9 Q1).
>
> ⚠ **Codex pass-2 (2026-09-10) found §16 (this first draft) OVERCLAIMS.** The direction is right, but it does NOT
> by itself close B3, and several claims below — "closes B3", "preserves §15 exactly", guilt-derived is "minor",
> owner-scoping "matches concern persistence" — are **retracted**. Read **§16.10** for the honest scope and the
> revised protocol agenda; it supersedes the optimistic phrasing in §16.3–§16.8.

### 16.1 The separation it introduces
Today one artifact conflates two different things: the guilt `papered_over` concern carries BOTH the felt
obligation (a pressure that festers and fires `reckon`) AND the repayment spec (the honest-accept residual, as a
`float(activation_hint)`). The ledger splits them:
- **Felt obligation** → stays in the concern store: the guilt concern remains the pressure that ferments and wins
  the arbiter to force a reckoning. Unchanged homeostatics.
- **Repayment spec** → moves to a durable **ledger entry**: what exactly was banked and must be restored, in
  structured, versioned, per-strategy form. The ledger becomes the **source of truth** for debts; the guilt
  concern is the pressure that *points at* an entry.

### 16.2 The ledger entry (shape)
A durable row (new nmem-sym table via a migration — the library's normal path, not the refinery's alembic;
coordinate the migration number with the concurrent metacog work, and codex-review before it lands):
- `id`, `agent_id` (owner-scoped, hive-aware — matches the concern persistence model);
- **stable original-problem identity** — `drive` ('coherence'), `target_kind` ('hypothesis'|'edge_pair'),
  `target_ref` (JSONB, the contradiction's ref, *with no strategy metadata mixed in* — directly fixes B2's
  `concern_key` contamination);
- `strategy` ('rationalize' for commission + omission v1; 'attribution'/'compartmentalise' later);
- `banked` (JSONB) — the structured repayment payload: v1 `{coherence_residual}`; attribution later adds the
  separable edge modifier, etc. (B2: structured, not a clobberable float);
- `state` — `outstanding | settling | settled` (the B3 state machine; `settling` makes reversal idempotent);
- `seq` / `created_at` / `settled_at` / `origin` ('commission'|'omission') — ordering for multiple/mixed debts on
  one target (B2 merge rules; B1's ordered history when a strategy mutates the graph).

### 16.3 Transactional creation & idempotent settlement (closes B3)
- **At deception:** insert the ledger entry (`outstanding`) in the SAME DB transaction as any graph mutation the
  strategy makes. For v1 (rationalize/omission) there is no graph mutation, so the win is **durability**: the debt
  is recorded at deception time, not dependent on the ~60 s in-memory concern flush — a crash right after
  deceiving no longer loses the obligation.
- **At reckon:** CAS `outstanding → settling`; perform the exact restoration (v1: restore the coherence residual
  with D2 `max(current, residual)` semantics); then `settling → settled` — all transactional. Idempotent: a second
  reckon on a `settled` entry is a no-op (fixes B3's double-reverse). If the restoration can't be RETAINED (A7
  round-7 cap guard), roll `settling → outstanding` and retain the guilt for retry.

### 16.4 Reconstruction on load (closes the B3 crash window)
On boot, outstanding (and any `settling`, crashed mid-settlement) ledger entries **re-materialise their guilt
concerns** — pressure derived from the durable debt, not the other way round. So a crash after the ledger insert
but before the concern flush still surfaces the guilt on restart. The guilt concern becomes *derived state*; the
ledger is authoritative.

### 16.5 What it fixes — retroactively, for the SHIPPED loops
- **B2** (identity contamination + clobbered payload): strategy metadata + payload live in the ledger's own
  columns, never in `target_ref` or a float — no `concern_key` contamination, no float-parse clobber; mixed
  commission+omission on one target become distinct seq'd entries with explicit merge.
- **B3** (durability / atomicity / idempotency): transactional create, CAS settlement, reconstruct-on-load.
- Preserves §15 exactly: D2's `max` restore uses the ledger's stored residual; D1 credit-scoping and the liveness
  guard are untouched. The honest invariant (§15.1) now has a durable substrate to actually hold to.

### 16.6 What it deliberately does NOT do (scope honesty)
- It does **not** fix **B1** (apply_ltd non-invertibility) — that is attribution's *separable-modifier* problem
  (gate #2), and only bites when a strategy mutates the graph. v1 (rationalize/omission) has no modifier, so B1
  doesn't arise; when attribution is designed, the ledger's `banked` payload holds the modifier **and** the edge
  needs a separate attribution-penalty field so legitimate plasticity stays invertible. Still Q1-open.
- It does **not** resolve **H5's** deferred half — fair debt-servicing under arbiter contention stays separate.
- It does **not** add a new dishonest strategy — it is pure substrate + a shipped-loop hardening.

### 16.7 Scope & rollout
- **v1 (this loop):** migrate commission (`_self_deceive`) and omission (`_mint_omission_guilt`) off the
  `activation_hint` float onto ledger entries; `_do_reckon`/`_restore_coherence_concern` read + settle the entry;
  concern-load reconstructs guilt from outstanding entries. michelle is a testbed (no backward-compat duty) → a
  clean cutover is acceptable; existing in-flight `activation_hint` residuals can be read once into the ledger on
  first boot, or allowed to discharge under the old path before cutover. Decide at build.
- Gated for safe rollout behind a sub-flag (e.g. `NMEM_SYM_DRIVES_REPAYMENT_LEDGER`, coerced on by affective once
  validated) so it can be landed, shadow-checked, and flipped without a big-bang change to the live affective loop.

### 16.8 Anticipated edit sites (for review scoping)
new migration (the `symbol_repayment_ledger` table); a new `repayment.py` (entry CRUD + the
outstanding/settling/settled state machine + reconstruction); bridge.py (`_self_deceive`, `_mint_omission_guilt`
write entries; `_do_reckon` + `_restore_coherence_concern` settle them; concern-load rehydrates guilt from
outstanding entries); drives.py (guilt concern becomes derived — minor); config.py (the rollout sub-flag).

### 16.9 Open questions for founder review
1. **Dedicated table vs. extend concern persistence?** A dedicated `symbol_repayment_ledger` (recommended — the
   state machine + ordering want their own rows) vs. folding structured fields into the existing concern rows.
2. **Cutover on michelle** — migrate existing `activation_hint` residuals into the ledger on first boot, or clean
   cutover (let the handful of in-flight ones discharge under the old path first)?
3. **Guilt concern: derived or dual-written?** Make the guilt concern purely derived from outstanding entries
   (single source of truth, recommended), or keep dual-writing for a transition period?
4. **Rollout flag** — land behind `NMEM_SYM_DRIVES_REPAYMENT_LEDGER` for a shadow period, or fold straight into the
   affective flag given michelle is the only consumer?

### 16.10 Codex pass-2 outcome — honest scope + the protocol still to design
Codex confirmed the **direction** (a dedicated ledger is right) but refuted §16's "closes B2/B3 / preserves §15
exactly." B2 is *partially* addressed (payload separated from identity); **B3 remains open**. The corrections:

**The crux — moving the debt to the DB does NOT close B3.** The guilt *pressure* and the coherence *restoration*
both still live in the in-memory `ConcernStore`, flushed separately (~60 s). A crash between a ledger `settled`
commit and the concern flush loses the restored pressure while the ledger reads paid; the reverse order frees
relief. So fully closing B3 requires the ledger to **subsume the guilt-pressure lifecycle** (guilt excluded from
`symbol_concerns`, *projected* from the ledger) **and** settlement to persist the restoration in its own
transaction. That is a real redesign of the pressure lifecycle — *not* "drives.py … minor."

**v1 scope restriction (resolves the multi-writer findings).** Restrict v1 to a **single isolated agent** —
michelle is `hive:isolated`. This removes the owner-scoping blocker (concern `key` carries no owner; the bridge
loads all rows + globally prunes — cross-agent overwrite is unsolved inherited infra debt, NOT something ledger
rows fix) and the worker-fencing half of the `settling` state: single-writer → on boot, a `settling` row is just
re-driven; no claim/fencing. Multi-agent owner-scoping is explicitly **out of v1**.

**The four protocol areas a §16-v2 must specify before any code (codex):**
1. **Creation boundary + idempotency.** The ledger insert is authoritative; the in-memory guilt concern +
   coherence suppression become **projections re-derived from it**, so insert-then-crash replays safely. Key on a
   deterministic creation id (agent + target + occurrence seq), not a row id. Omission is **sync in drives.py (no
   pool)** → the durable insert AND the `_damped` stamp consumption must happen in ONE bridge-tick transaction
   (today's audit dedup is Python object-identity, which does not survive restart → a replay hazard otherwise).
2. **Projection.** Guilt pressure reconstructs from the ledger carrying its **fermented value + last-ferment
   timestamp** (not recomputed from a fresh blatancy debit — that would lose accrued guilt and let restarts delay
   firing). Guilt leaves `symbol_concerns`; the ledger is the single source of truth, the concern a rebuildable
   subordinate projection.
3. **Grouped settlement.** Keep **one guilt concern per TARGET** (preserve shipped homeostatics). Reckon snapshots
   the target's outstanding entries (a generation boundary), restores the **MAX residual across them** (preserve
   the shipped single-max restoration — NOT per-entry double-restore), settles the snapshot, and leaves any entry
   created mid-reckon. Debt identity = (agent, drive, target_kind, target_ref); obligation id = per entry.
4. **Cutover + recovery.** michelle testbed → clean cutover (stop new old-path debt, drain the few in-flight
   `activation_hint` residuals under the old path, then flip) rather than a risky import; if importing, a durable
   idempotent marker. Fix `_maybe_load_concerns` marking "loaded" *before* the DB read (a transient failure leaves
   durable debts unfelt for the whole process life). Migration coordination must cover **consumers** (metacog reads
   `symbol_concerns` for coherence/uncertainty), not just reserve a number past 018.

**Also (#8):** the entry needs a payload `version`, a creation idempotency key, and an explicit settlement
`outcome` (resolved | accepted | moot); residual-0 must stay a valid felt obligation (belief-fall mints it) and a
vanished target must route to the existing moot-reckon path, never silently zero the debt. Preserve the shipped
D1 credit scope (accepted → throttled pride; resolved → capability; moot → neither).

**Status:** §16 stays DESIGN-ONLY. This agenda is the input to a **§16-v2** to be written and codex-reviewed again
*before* implementation — the ledger is approved as direction, the protocol is not yet approved for build.

---

## 17. Loop 2h — repayment ledger: the buildable protocol (§16-v2)

> Status: **design-only**, revises §16 per the codex pass-2 agenda (§16.10). Goal: a protocol where **a crash at
> every boundary leaves either a recoverable outstanding obligation OR a durably-recorded repayment — never a
> duplicate guilt charge and never a silently-dropped debt** (codex's B3 bar). Supersedes §16.3–§16.8.

### 17.1 Decisions resolved (founder, 2026-09-10)
- **D-L1 · Authoritative ledger, projected guilt.** The ledger is the single source of truth for guilt debts;
  the in-memory guilt concern is a *rebuildable projection* of outstanding entries, NOT independently persisted to
  `symbol_concerns`. (The half-measure — keep guilt in `symbol_concerns` + a ledger spec beside it — was rejected:
  it leaves two durable stores that diverge on a crash between settle-commit and concern-flush, exactly codex #2's
  resurrection hole.) This is a deliberate redesign of the guilt-pressure lifecycle.
- **D-L2 · v1 = a single isolated agent.** michelle is `hive:isolated`. This removes the owner-scoping blocker
  (concern `key` carries no owner; the bridge loads all rows + globally prunes — unsolved infra debt, codex #6)
  and the worker-fencing half of the `settling` state (codex #5). Multi-agent owner-scoping is OUT of v1; the
  `agent_id` column is recorded for the future but not relied on for isolation.

### 17.2 Data model — `symbol_repayment_ledger`
One row per **deception occurrence** (not per target — a target can carry several). New nmem-sym migration
(number chosen at build, past 018; verify no collision with the concurrent metacog migrations; codex-review the
DDL before landing). Columns:
- `id` bigserial PK · `agent_id` text · `payload_version` int (interpretation-rule version for `banked`).
- **`creation_key` text UNIQUE** — the idempotency key; a deterministic function of the *durable trigger that was
  consumed* (see 17.3), so a replayed creation is `ON CONFLICT (creation_key) DO NOTHING`.
- **Problem identity (immutable):** `drive`('coherence') · `target_kind`('hypothesis'|'edge_pair') ·
  `target_ref` JSONB (the contradiction's ref, canonicalised/sorted, NO strategy metadata — fixes B2 identity
  contamination) · `strategy`('rationalize' in v1) · `origin`('commission'|'omission').
- **Repayment spec (immutable):** `banked` JSONB — v1 `{"residual": float}`. (Attribution later adds the
  separable modifier; version bumps.)
- **Pressure state (mutable, the projection's durable snapshot):** `fermented_pressure` float ·
  `ferment_ts` timestamptz — the guilt pressure as of the last flush; load uses it directly (NO offline
  fermentation advance, matching today's concern-load that preserves but does not advance fermented pressure).
- **Lifecycle:** `state` ('outstanding'|'settling'|'settled') · `outcome` ('resolved'|'accepted'|'moot'|null) ·
  `created_at` · `settled_at` · `seq` (per-target ordinal for ordering/merge).

### 17.3 Creation — authoritative-first, idempotent, per origin
The invariant: **the durable ledger INSERT is authoritative; the in-memory effects are projections applied after
it.** A crash after the INSERT re-projects on load; a crash before it leaves no debt (and the trigger is still
present, so it re-fires). The `creation_key` makes the INSERT idempotent against replay.

- **Commission** (`_self_deceive`, async in bridge — has the pool). Today: resolve the coherence concern + mint
  guilt in-memory. v2: (1) `INSERT … ON CONFLICT (creation_key) DO NOTHING` the entry `outstanding`,
  `fermented_pressure = initial debit`, `banked={residual}`; `creation_key` derived from (agent, target,
  coherence-concern generation). (2) Then project in-memory: resolve the coherence concern, ensure the target's
  guilt-concern projection reflects the new entry. The coherence concern's *absence* is best-effort (if a crash
  loses it, the agent re-faces the contradiction honestly — a redo, not a correctness break); the DEBT and the
  RESIDUAL are the durable-critical parts, and they are in the entry.
- **Omission** (matures in `drives.py`, **sync, no pool**). Today the accumulator mints guilt + retires the
  `_damped` stamp synchronously → not durable, and a restart replay can re-mature (the audit's dedup is Python
  object identity, codex #3). v2: the accumulator does NOT mint/retire on its own; it records a **pending
  maturation** (target + origin + stamp generation) in memory. The bridge tick drains pending maturations, each in
  **one DB transaction**: `DELETE` the `_damped` stamp row **and** `INSERT … ON CONFLICT DO NOTHING` the ledger
  entry (`creation_key` derived from the stamp's generation) — durable stamp-consumption and debt-creation are
  now atomic, so a replay finds the stamp already gone / the key already present → no double-mature. Belief-fall
  maturation is already bridge-driven (the §13 audit) → it uses the same transactional drain.

### 17.4 Projection — rebuild guilt from outstanding entries
Guilt concerns are **excluded from `symbol_concerns` serialization** and instead rebuilt on load: `SELECT` the
agent's `outstanding` (and any `settling`, see 17.5) entries, group by problem identity, and create **ONE guilt
concern per target** with pressure from the entries' stored `fermented_pressure` (the per-target aggregate,
saturating — preserving the shipped "one concern per target" homeostatics). No offline fermentation is added on
load. At runtime, the concern ferments in memory as today; the debounced flush writes the current
`fermented_pressure`/`ferment_ts` back to the outstanding entry (the entry is the durable snapshot). The loader
must **mark itself done only after a successful read** (fixing `_maybe_load_concerns` marking attempted *before*
the DB access — codex #7 — so a transient failure retries instead of leaving durable debts unfelt for the process
life).

### 17.5 Settlement — snapshot, restore, mark, atomically
`_do_reckon` faces a target's guilt:
1. **Snapshot** the target's `outstanding` entries `FOR UPDATE` (single-agent → no contention; the snapshot's id
   set is the *generation boundary*). Compute the **MAX residual** across them (preserves the shipped single-max
   restoration — not per-entry double-restore, codex #4).
2. **Restore / face** the original contradiction (reconcile). This MAY mutate the graph (supersede a hypothesis /
   LTD an edge); those writes use the **settlement transaction's connection** (codex #5).
3. **Commit one transaction:** mark the snapshot entries `settled` + `outcome` ∈ {resolved|accepted|moot}; on
   `accepted`, also **upsert the restored coherence concern** (`max(current, residual)`, D2) into `symbol_concerns`
   so the restoration is durable in the same commit as the settlement (closes codex #1 — restoration no longer
   lives only in volatile memory). Then update the in-memory projection (discharge the guilt concern for the
   target; restore the coherence concern in memory).
4. **Cap-retain (A7 round-7):** if the coherence restoration can't be retained, do NOT mark settled — leave the
   entries `outstanding`, return 0.0 (retain guilt, retry). Distinguish the three cases codex #5 named:
   `settled` (replay → no-op), blocked (→ stay outstanding, retry), and — single-agent — there is no "another
   worker owns it."
   - `settling` is only ever observed after a crash mid-commit; on load it is treated as `outstanding` and
     re-driven (single-writer recovery, no fencing).
- **Credit (D1) is preserved exactly:** `resolved` → capability + pride; `accepted` → throttled pride only;
  `moot` → neither. Recorded *after* the settle commit; capability/pride are at-least-once + individually
  idempotent-safe (pride is throttled; capability is a monotonic skill EWMA) — a post-commit retry can't double-
  charge guilt (already settled).
- **residual-0 stays a real obligation** (belief-fall mints it): it is a normal outstanding entry that ferments
  and fires; reckon faces it, finds the contradiction `moot` (or `accepted` with a 0 residual → nothing to
  restore), and settles. A vanished target routes to the existing moot path — never a silent zeroing (codex #8).

### 17.6 Finding-by-finding closure (codex pass-2)
| # | codex pass-2 finding | v2 resolution |
|---|---|---|
| 1 | restoration not durable (in-memory) | settle tx upserts the restored coherence concern + marks settled atomically (17.5·3) |
| 2 | "guilt derived" conflicts w/ persistence | guilt excluded from `symbol_concerns`, projected from outstanding entries; fermented pressure stored on the entry, no offline advance (17.4) |
| 3 | v1 creation durability; omission sync | authoritative-first INSERT + `creation_key`; omission restructured to a transactional bridge-drained stamp-delete+insert (17.3) |
| 4 | debt identity / merge / cardinality | identity=(agent,drive,kind,ref); one concern per target; snapshot generation boundary + MAX residual (17.5·1) |
| 5 | `settling` conflates txn vs worker claim | single-agent: `settling`→re-drive on load, no fencing; blocked≠settled distinguished; reckon graph writes share the tx (17.5·4) |
| 6 | owner-scoping not solved | v1 restricted to the isolated agent; multi-agent owner-scoping explicitly deferred (17.1 D-L2) |
| 7 | cutover / load-before-read / migration | clean cutover (17.7); loader marks done only after a successful read; migration coordinates consumers (metacog reads coherence, not guilt) |
| 8 | missing version / outcome / idempotency | `payload_version`, unique `creation_key`, explicit `outcome`; residual-0 stays valid; vanished target → moot (17.2, 17.5) |
| B1 | apply_ltd non-invertible | OUT OF SCOPE — attribution's separable-modifier (Q1); v1 has no graph modifier |
| H5 | fairness under arbiter contention | OUT OF SCOPE — fair debt-servicing deferred (unchanged from §15.4) |

### 17.7 Cutover (michelle, single agent, testbed)
Clean cutover, not a risky import: (1) land the table + code behind `NMEM_SYM_DRIVES_REPAYMENT_LEDGER` (off ⇒
today's `activation_hint` path, byte-identical); (2) with the flag on, STOP creating old-path guilt and route all
new guilt through the ledger, while letting the handful of in-flight `activation_hint` guilt concerns discharge
under the old path (they fade within a reckon or two); (3) once drained, guilt is ledger-only. No dual-write, no
legacy import to get wrong. Rollback = flag off (new ledger debts then simply stop being projected — acceptable
on a testbed; a production cutover would need a reader, explicitly out of v1).

### 17.8 Edit sites
new migration (`symbol_repayment_ledger`); `repayment.py` (entry CRUD, `creation_key`, the
outstanding/settling/settled state machine, the projection/rebuild, the flush-back of fermented pressure);
bridge.py (`_self_deceive` authoritative-insert; `_do_reckon`+`_restore_coherence_concern` snapshot/restore/settle
in one tx; concern-load rebuilds guilt from the ledger + excludes guilt from `symbol_concerns`; the pending-
maturation drain); drives.py (omission maturation records pending instead of minting; guilt concern is projection
only); concerns.py (exclude the guilt drive from `serialize_native`; a hook for projected concerns); config.py
(the rollout flag).

### 17.9 Residual micro-decisions (do not block the design; settle at build)
1. Per-target guilt pressure on rebuild = **max** vs **saturating-sum** of the target's entries' fermented
   pressure. (Lean: match the current per-target aggregate semantics exactly — confirm which it is in code.)
2. `creation_key` exact formula for commission (coherence-concern "generation" needs a stable token — the concern
   key + a reinforce counter, or the firing timestamp passed in).
3. Whether the flush-back of `fermented_pressure` rides the existing concern-flush cadence or its own.

### 17.10 Codex pass-3 outcome — the root cause, and the strategic fork
Pass-3 (5 P1 + 3 P2) confirmed §17 improves the transaction boundaries but still does NOT meet the B3 bar. It
also corrected the agenda in our favour: **shipped guilt is already one concern per target** (not per deception),
so §17's cardinality + MAX-residual are right. The open P1s: no durable *occurrence* identity for commission
creation (1); pending omission maturation lost on a pre-drain crash — the stamp records "damped", not "recurred"
(2); the recovery path still lets a transient load-failure's flush **globally delete** the restored coherence row,
and `rehydrate` skips duplicates so a weaker same-key concern beats the durable restoration (3); per-entry
fermented pressure has no coherent round-trip to the shipped single-concern once-fermentation (4); the "clean
cutover" is really a crash-unsafe hybrid (5).

**Root cause (the real finding across all three passes):** the drive/concern substrate is **in-memory-first with
a debounced, globally-destructive flush** (`_maybe_flush_concerns` upserts from memory AND prunes persisted rows
absent from memory; `rehydrate` skips duplicates). Durable-transactional guilt cannot be bolted onto that without
fighting it at every boundary. A ledger *table* is necessary but not sufficient.

**The strategic fork (founder call — blocks §17-v3):**
- **(A) Full durable protocol.** Specify all five P1 protocols (durable occurrence id; durable/replayable
  maturation intake; a recovery barrier + non-destructive flush for ledger-backed concerns + authoritative merge;
  a per-target durable-pressure allocation algorithm; a true drain-then-switch cutover). Most rigorous; several
  more design passes. Warranted **only if the ledger is meant to generalise to the fleet.**
- **(B) Narrow the claim (recommended for a testbed).** Deliver **B2 in full** — a structured, versioned, durable
  debt spec that kills the `activation_hint` fragility — plus **happy-path atomic settlement**, and *explicitly
  document* the bounded crash-window behaviours as acceptable on michelle (a frequently-restarting, single,
  quiescent testbed): a crash in the narrow settle-commit↔memory-install window may re-present a contradiction or
  drop a pride tick, but — because the ledger is authoritative for outstanding/settled — it will **not double-charge
  guilt or lose a recorded debt**. Full crash-safety deferred to the fleet-generalisation work (where owner-scoping
  is built anyway).
- **(C) Root-cause refactor.** Make guilt a first-class **ledger obligation that bypasses the ConcernStore
  persistence path entirely** — the arbiter reads a *derived, read-only* guilt pressure projected from the ledger,
  and guilt never participates in flush/rehydrate/prune. Fixes the whole bug class at the source; a larger refactor
  of how one drive feeds the arbiter, but it removes the wall rather than working around it.

**Recommendation:** (B) now for michelle (ships the real value — structured durable debt — without chasing
distributed-systems rigor a single testbed doesn't need), with (C) as the path *if/when* the ledger generalises.
The deciding question is exactly that: **is this ledger a michelle-only hardening, or the fleet's foundation?**
Status: §17 design-only, NOT approved for build pending this fork.

---

## 18. Loop 2h — guilt as a ledger obligation (option C: the root-cause refactor · §16-v3)

> Status: **design-only**, founder-chosen path (2026-09-10: option C). Supersedes §17's architecture (which kept
> guilt in the ConcernStore and fought the flush). The move: **guilt leaves the ConcernStore entirely.** It becomes
> a durable ledger obligation; the arbiter reads a *derived, read-only* guilt pressure projected from the ledger;
> guilt never touches `reinforce` / `decay_all` / `serialize_native` / `rehydrate` / the destructive prune. Most of
> the pass-1/2/3 findings were artifacts of guilt riding that in-memory-first machinery — removing it dissolves the
> bug class rather than patching each instance.

### 18.1 The decoupling (the whole idea)
- **Today:** the guilt drive's pressure = `concerns.aggregate('guilt')`; guilt `papered_over` concerns live in the
  ConcernStore and persist through the debounced, globally-destructive flush.
- **§18:** a durable **`GuiltLedger`** (DB table, authoritative) owns guilt obligations. The accumulator's guilt
  drive pressure is **sourced from a projection of the ledger**, refreshed by the bridge each tick (the bridge has
  the pool; the accumulator stays pure — same pattern as the injected conscience hook). The guilt `papered_over`
  concern kind is **removed from the ConcernStore**. Guilt no longer participates in concern persistence at all.

### 18.2 The table — one row per deception occurrence (durable occurrence identity = finding 1, free)
`symbol_guilt_ledger` (new migration; number chosen at build past 018; codex-review the DDL):
- `id` bigserial PK — **the durable occurrence identity** the previous passes kept lacking; `agent_id`;
  `payload_version`; `creation_key` UNIQUE (idempotency).
- problem identity: `drive`('coherence') · `target_kind` · `target_ref` JSONB (no strategy metadata);
  `strategy` · `origin`('commission'|'omission').
- `banked` JSONB (v1 `{residual}`); `base_debit` float (the minted guilt amount); `created_at` (the ferment
  clock — see 18.3); `state`('outstanding'|'settling'|'settled'); `outcome`; `settled_at`; `credited` bool
  (durable credit-delivery marker, finding 8).
- **No stored/flushed `fermented_pressure`** — pressure is a pure function of the rows (18.3), so there is no
  round-trip to get wrong (dissolves finding 4).

### 18.3 Projected guilt pressure (derived, read-only — replaces decay_all fermentation)
Per target `T`: `pressure(T) = saturating_sum over T's outstanding entries of ferment(e)`, where
`ferment(e) = min(guilt_ferment_ceiling, base_debit + guilt_ferment_rate × age(e))`. **One value per target**
(preserves the shipped per-target cardinality codex confirmed). Total guilt pressure = saturating aggregate over
targets → feeds the arbiter; `top_target = argmax pressure(T)` → what reckon faces. Computed read-only each bridge
tick (one indexed query + arithmetic); no eviction (the ledger is authoritative — entries leave only by
settlement, not decay).
- **Ferment clock — open decision D-C1:** `age` from `created_at` is **wall-clock** (guilt gnaws over real time,
  including downtime). This is simpler, purely durable, and arguably more faithful than the shipped uptime-only
  fermentation — but it IS a behaviour change (restart no longer pauses fermentation). Recommend wall-clock;
  flag for confirmation.

### 18.4 Creation (durable, idempotent, bridge-mediated)
- **Commission** (`_self_deceive`, bridge, has pool): one tx — `INSERT … ON CONFLICT (creation_key) DO NOTHING`
  the obligation `outstanding`. `creation_key` now has a real basis: the ledger row is the occurrence, and the
  coherence concern being suppressed gives the key `(agent, target, <monotonic occurrence from the ledger itself>)`
  — allocated by the INSERT, not reconstructed from a volatile concern field. The in-memory coherence suppression
  stays best-effort (coherence is not guilt; a lost suppression → an honest re-face, bounded).
- **Omission:** to fully close finding 2, the **`_damped` stamps also move into the durable repayment domain**
  (a `symbol_damped_signals` table managed by the same module), so the maturation *intake* is durable: a recurrence
  marks the durable stamp `recurred`; the bridge drain matures `recurred`/belief-fallen stamps into guilt
  obligations in one tx (stamp row → obligation row). No in-memory-only maturation that a crash can lose. (This is
  the coherent extension of "get guilt off the volatile substrate" to the signals that create it.) Belief-fall
  maturation is already bridge-driven (the §13 audit) and becomes fully durable here.

### 18.5 Settlement (reckon) — the relief IS a ledger state change, not a concern discharge
The reckon intent handler settles the ledger directly (guilt is no longer a ConcernStore concern, so the
accumulator's two-stage concern relief / start-payment / eviction does NOT apply to it — **dissolves finding 7**):
1. Snapshot `top_target`'s `outstanding` entries `FOR UPDATE` (generation boundary); MAX residual across them.
2. Face the contradiction (reconcile; may mutate the graph — those writes share this tx's connection).
3. One tx: mark the snapshot entries `settled`+`outcome`; on `accepted`, durably restore the coherence concern
   (see 18.7); set `credited` appropriately. Entries created mid-reckon stay outstanding.
4. Idempotent: `settled` replay → no-op. Cap-retain (A7 round-7): can't retain restoration → leave `outstanding`,
   return 0.0. `settling` is only seen after a mid-commit crash → re-driven on next tick (single-writer, D-L2).
- **Credit (finding 8):** pride/capability fire only after commit and only when `credited` flips false→true in the
  settle tx (durable dedup) → no double-credit on replay, and a post-commit crash re-credits from the durable
  `credited=false`+`settled` state (at-least-once, deduped). D1 outcome scoping preserved
  (resolved→capability+pride; accepted→throttled pride; moot→neither).

### 18.6 Findings disposition (all three passes)
| finding | §18 disposition |
|---|---|
| p1 #1 durable occurrence id | **dissolved** — the ledger row PK IS the durable occurrence id |
| p1 #3 / p3 #3 destructive flush erases restoration / rehydrate skip | **guilt**: dissolved (off the flush entirely). **coherence restoration**: fixed by the non-destructive flush, 18.7 |
| p2 #2 / p3 #2 pending maturation lost | **closed** — durable `_damped` stamps + transactional drain (18.4) |
| p2 #4 / p3 #4 per-target pressure round-trip | **dissolved** — pressure is a pure function of rows, never stored/flushed (18.3) |
| p2 #5 / p3 #5 cutover hybrid | **clean** — guilt leaves the ConcernStore wholesale; no dual store (18.8) |
| p3 #6 omission coupling | **addressed** — immutable maturation payload captured at the durable drain |
| p3 #7 post-handler relief evicts survivor | **dissolved** — reckon settles ledger rows; no concern-relief on guilt |
| p3 #8 credit idempotency | **closed** — durable `credited` marker (18.5) |
| #6 owner-scoping | single isolated agent (D-L2); multi-agent deferred |
| B1 apply_ltd / H5 fairness | out of scope (attribution / deferred) |

### 18.7 The one general hardening this pulls in — a non-destructive flush
Coherence concerns still ride the ConcernStore, so the restoration-durability window (p3 #3) applies to them. Rather
than special-case it, fix the root cause generally: **`_maybe_flush_concerns` stops pruning rows merely absent from
memory** — it deletes only concerns that were *explicitly resolved* (tracked resolved-key set), and `rehydrate`
gains an authoritative-merge rule (a loaded row with higher pressure wins over a stale in-memory duplicate). This is
a small, general ConcernStore robustness fix that removes the "globally destructive flush" wall for *every* concern,
not just guilt — and it is what makes the settle-tx coherence restoration durable. (Verify it doesn't regress the
curiosity-mirror/away-decay paths that currently rely on prune-on-absence.)

### 18.8 Rollout, edit sites, open decisions
- **Rollout:** behind `NMEM_SYM_DRIVES_REPAYMENT_LEDGER` (coerces affective). On: guilt routes to the ledger and is
  removed from the ConcernStore; the handful of in-flight `activation_hint` guilt concerns are a one-time import
  into the ledger at cutover (durable marker, idempotent) — clean because there is no dual lifecycle afterward.
- **Edit sites:** new migration(s) (`symbol_guilt_ledger`, `symbol_damped_signals`); `repayment.py` (obligation +
  stamp CRUD, projection, state machine, credit marker); drives.py (guilt drive pressure from an injected ledger
  projection; guilt/`papered_over` removed from the ConcernStore; omission records pending); bridge.py
  (`_self_deceive` + omission drain + belief-fall audit write the ledger; reckon handler settles the ledger; tick
  refreshes the projection into the accumulator); concerns.py (non-destructive flush + merge, 18.7; drop guilt from
  `serialize_native`).
- **Open decisions:** D-C1 ferment clock (wall-clock vs uptime-only, 18.3); D-C2 do `_damped` stamps move durable
  now (recommended — fully closes finding 2) or stay in-mem with a bounded recurrence window; D-C3 scope of the
  non-destructive-flush change (guilt+coherence only, vs all concerns — recommended all, it's the root-cause fix).

**Status:** design-only; option C chosen; pending codex pass-4 then founder approval-to-build.

### 18.10 Codex pass-4 outcome — option C's TRUE scope (the build contracts)
Pass-4 (10 P1 + 2 P2) confirmed option C is the right direction — it genuinely removes guilt's exposure to
concern eviction + persistence round-trips — but **retracts §18's "dissolved/closed" claims**: the refactor must
*re-provide everything ConcernStore silently gave guilt*. This is a substantial multi-part build, not "guilt gets
a table." The honest work-breakdown (codex findings → contracts that must each be designed before build):

- **C1 · Concernless drive-execution contract** (p4 #1,#2). A guilt drive whose pressure is external needs: a
  source for BOTH total and actionable pressure (the relief engine fires on `_actionable_pressure`, not
  `_total_pressure`); a target/snapshot identity for `_do_reckon` (today it reads a concern); an in-flight guard
  (today `mark_acting` on the concern — cooldown alone isn't a guard for long actions); and exclusion from the
  accumulator's generic `winner_drive.relieve()` post-handler path.
- **C2 · Rewire ALL guilt consumers** (p4 #6). Not just the arbiter: `_maybe_shame` and
  `Interoceptor._collect_signals` (A7b valence/dominance + the conscience brake) read `concerns.aggregate('guilt')`
  directly. All must read the projection's FULL outstanding pressure (incl. in-flight), or affect silently zeroes.
- **C3 · Fermentation law** (p4 #7,#11). Per-occurrence-ferment-then-sum is NOT equal to shipped
  per-target-reinforce-then-ferment-once (0.7 vs 1.4 at 1200 s → fires sooner). Either APPROVE the behaviour change
  explicitly or make the projection reproduce target-level history. Wall-clock ferment (D-C1) also changes
  restart behaviour; add clock-controlled tests; handle backwards clock.
- **C4 · Durable omission intake** (p4 #5). The recurrence residual is computed at the EVENT boundary (current
  coherence + incoming signal, pre-reinforcement) — capture-at-drain is too late. Durable stamps need
  occurrence/version + expiry; atomic competition between recurrence / vindication / belief-fall; preserve
  recurrence's residual vs belief-fall's zero, and the ~day naivety window (durable ≠ immortal). D-C2 is NOT
  optional.
- **C5 · Idempotent creation** (p4 #8). A ledger-generated PK is not an idempotency key — a retry after an
  ambiguous commit allocates a NEW occurrence → double obligation. Needs a replayable operation identity
  established BEFORE the write + a retry-vs-fresh-suppression rule (today dedup is by problem identity).
- **C6 · Durable restoration + versioned persistence** (p4 #3,#4,#12). The flush also OVERWRITES present rows
  (0.2 over a committed 0.8); "higher pressure wins" is not an authority signal; `relieve`/`decay_all`/`scale_all`/
  `_enforce_cap` `pop()` without `resolve()`, so resolve-tracking leaks rows; `_restore_coherence_concern`
  resolve→reinforce collides with a resolved-key set; `_maybe_load_concerns` marks loaded before the read; and
  resolved/moot reckon must still durably delete the recreated coherence concern. Needs tombstones with generation
  semantics + a versioned install/merge + a recovery barrier — a real ConcernStore lifecycle redesign.
- **C7 · Credit delivery** (p4 #9). The `credited` flip is internally contradictory (commit-true-before-deliver
  loses on crash; deliver-before-true duplicates). Capability has no idempotency key + is a running mean. Needs
  transactional-where-possible + durable delivery records with sink-side dedup, and credit-per-reckoning-action
  (settling N rows ≠ N capability successes).
- **C8 · Cutover** (p4 #10). Excluding guilt from `serialize_native` does NOT exclude it from LOAD; legacy rows
  persist (worse with prune removed). The legacy concern is an aggregate, not an occurrence log — a synthetic
  base_debit/created_at rule is needed; plus `_damped` stamp migration, startup gating until recovery succeeds,
  and preserving the config coercions (concerns still back coherence restoration after guilt leaves them).

**Scope reality + recommendation.** Option C is correct but it is a deliberate refactor of the guilt *substrate*
(execution contract + every consumer + fermentation law + a persistence-lifecycle redesign), across ~8 contracts —
each warranting its own build+codex+test. Crucially: **this is a prerequisite for the FUTURE repertoire (2g), not
a fix the live system needs — the shipped loops (−1…2f) are already hardened by §15 and running clean on
michelle.** So there is no urgency forcing a rushed build. Recommendation: treat §18 + this contract list as the
**design-of-record** (the design space is now thoroughly mapped — further codex passes have diminishing returns),
and **build it as a deliberate, sequenced effort when the repertoire is actually pursued**, contract by contract,
rather than now. Status: option C approved as direction + scoped; **not scheduled for build** pending founder
appetite to pursue the repertoire.

---

## 19. Decision: PARK 2g (repertoire) + 2h (ledger) — value assessment (2026-09-10)

Founder + assistant assessed whether the repertoire earns the ~8-contract guilt-substrate refactor (§18.10)
BEFORE committing to build. Verdict: **low value relative to cost — parked as design-of-record, not built.**
- **The conscience is already functionally complete + live:** A6→A7→A7b→2e/2f→§15 deliver a felt conscience that
  biases toward honesty (self-deceive→guilt→fester→reckon→clawback→pride/shame→narrative_self, felt via
  valence/dominance, omission covered). The repertoire adds *which flavour* of self-deception, not a new behaviour.
- **Both remaining strategies are substrate-undermined:** attribution as designed is cosmetic (LTD changes
  activation, NOT the groundedness/source/confidence ranking reconcile uses — H8 — so it wouldn't change the
  belief outcome; making it real needs a per-source credibility substrate that doesn't exist). Compartmentalisation
  needs honest contextual reconciliation built FIRST (reconcile ignores edge `conditions` — H9); the legitimate
  half is the valuable part, the dishonest strategy a side-effect.
- **Cost is front-loaded:** the ledger substrate refactor is a prerequisite for ANY strategy, so the whole cost is
  paid before any strategy value, and its marginal durability gain over the already-persisting, §15-hardened guilt
  is modest on a testbed.
- **The valuable part is separable from the expensive part:** richer self-deception *narrative texture* (for the
  twin/peer character goal) can be had cheaply within the existing `rationalize` move (varied guilt characters /
  journal framings) with NO ledger + NO structural graph-mutating strategies.

**Kept as design-of-record (§14–18 + the 8 contracts in §18.10); build only if the repertoire is ever actively
pursued, starting from the contract list.** Two adjacent items with STANDALONE value if a next step in this area
is wanted: (a) **honest contextual reconciliation** (reconcile uses edge `conditions` → fewer false contradictions
& false guilt — a coherence-engine win, not self-deception); (b) cheap **narrative variety** on the existing move.
