# Drive Homeostasis & Intake-Wiring — design + fix plan

Status: **DESIGN-ONLY** (nothing built). For codex four-eyes review, then founder go.
Author context: investigation of michelle-ai drive imbalance (dj-ai-03, `michelle_ai` DB).
Constraints: nmem-sym `main` has concurrent committers; **DJ-AI is FROZEN on this shared
source** → every change MUST be default-off / additive / byte-identical when the flag is off,
and codex-reviewed before landing. Validate on michelle (editable install) only.

---

## 1. Problem, re-diagnosed against live data

The reported symptom was "the novelty drive dominates; it accumulates but never discharges;
the other four drives (coherence/competence/uncertainty/integration) sit at exactly 0." The
live data refines this materially:

- **Discharge is not broken.** `agent_core/actuation.py:61-63` calls
  `bridge.discharge_drive('<drive>', 1.0)` on every **verified** `drive:*` pursuit. Live
  novelty diffuse pressure = 0.0 (fully discharged), so the pursuit→verify→discharge path
  works. Non-findings (`verified=False`) discharge nothing *by design* (honest-discharge).
  Abandoned goals never reach the sink, so they never discharge — that is the real
  "pressure that doesn't clear," and today it is **recall**, not novelty (see §2.5).

- **The imbalance is INTAKE, not discharge.** Only drives with an *always-on intake
  producer* ever fire and generate goals. Goal generation by drive (`symbol_goals`,
  `source_type='drive_intent'`, lifetime / last-24h):
  novelty 439 / 18a+49ab · **recall 147 / 42a+358ab** · uncertainty 13 / 6 ·
  coherence 3 / 3 · **competence 0** · **integration 0**.
  novelty's cumulative dominance is from an earlier window; in the last 24h **recall**
  dominates and abandons ~88% of its goals.

### Rejected hypotheses (ruled out during investigation — do not re-chase)
- **"goal.achieved relief deltas suppress competence/uncertainty cross-stream."** FALSE.
  `goal.created/achieved/abandoned/impasse` are emitted via **`viz_emit`** (goals.py:238/508/526/896).
  `viz_emit` is a **purely observational** channel (it drives the brain-visualizer and nothing
  else — founder-confirmed); it does NOT route into the `drive_emit` bus that feeds
  `DriveAccumulator.on_event`. So their EVENT_PRESSURE_MAP entries (drives.py:361-374) are
  **designed-but-never-wired** — the intended homeostatic coupling (achievement relieves
  competence, impasse raises it) was authored in the map but never connected to the
  accumulator, so it has never once fired. (Candidate: either wire goal.* into the drive bus
  deliberately — a real behavioral lever for competence — or delete the dead map entries. See §2.6.)
- **"Passive drift will eventually lift the starved drives."** FALSE. `PASSIVE_PRESSURES`
  (drives.py:394) is net-negative for every drive: `pressure_now` (drives.py:97) drifts at
  `passive_rate − decay_rate`, and decay_rate > passive_rate for all five
  (e.g. uncertainty 0.001 − 0.003 = −0.002/s). Idle drift only *slows decay*; it can never
  build a starved drive. A drive rises only if events push it faster than decay.
- **"It's just a flag that's off."** FALSE. Concerns/curiosity/prediction/self-model flags
  are all ON in `michelle.env`. The gaps are missing emitters and a ref-key mismatch in code.

### The mechanical root cause
The only concern producer that runs **every cognitive tick** is curiosity mirroring
(`bridge._sync_curiosity_concerns`, bridge.py:1333). It maps signals to drives via
`_CURIOSITY_TRIGGER_DRIVE` (bridge.py:1325): `contradiction/conflict→coherence`,
`missing_information/gap→novelty`, `unusual_pattern→uncertainty`, **default→novelty**.
michelle's curiosity signals are almost all `gap`/`missing_information`, so the one
always-on producer feeds **novelty** (and recall has its own always-on seeding loop). Every
other drive depends on a periodic audit or an event that rarely/never fires:

| drive | concern intake event | emitter | fires for michelle? |
|---|---|---|---|
| coherence | `extraction.contradiction` | extract.py:1026 | rarely (in-mem concern, honest-accept reconcile) |
| coherence | `hypothesis.disputed` | hypothesis.py:1018 | **never — 0 disputed hypotheses ever** |
| uncertainty | `temporal.prediction_overdue` | temporal.py:198 (runs in tick) | **never — 0 overdue-pending now** |
| competence | `self_model.limitation_discovered` | self_model.py:1903 | rarely; **and the concern can't mint — see §2.2** |
| competence | `self_model.capability_degraded` | **none** | never |
| novelty | `self_model.coverage_gap` | **none** | never |
| novelty | `procedure.coverage_gap` | procedural.py:1238 | occasionally |
| integration | `bridge.grounding_revoked` | **none** | never |
| integration | `sensory.promoted` | **none** | never |

Meanwhile uncertainty's *substrate* is enormous: **6,272 speculative (ungrounded)
hypotheses** vs 27 grounded — exactly what the uncertainty drive is defined to represent —
with no intake path converting that reservoir into pressure.

---

## 2. The fixes

Every fix is gated behind its own default-OFF flag; OFF ⇒ byte-identical to today. Each
lists a validation on michelle + a unit test. "Producer pattern" = the existing
`TemporalMonitor._check_staleness` / `_check_backlog` shape (temporal.py:220/268): count a
standing quantity in the drive tick, emit a synthetic event carrying a computed pressure.

### Fix #0 — Instrumentation: expose per-drive TOTAL pressure (PREREQUISITE)
**Problem.** `interoception._collect_signals` (interoception.py:166) records
`drive_pressures[name] = drive.pressure` — the **diffuse scalar only**. It excludes the
concern aggregate (`DriveAccumulator._total_pressure`, drives.py:974), which is where
concern-backed drives (novelty via curiosity mirror) actually carry pressure. So the metric
everyone reads structurally understates every concern-backed drive and cannot show whether
any fix worked.
**Change.** Add a parallel `drive_total_pressures[name] = acc._total_pressure(name, drive)`
to the snapshot (keep `drive_pressures` for continuity). Optionally also record concern
count per drive. No behavioral change — pure observability.
**Flag.** None needed (additive read-only field), or `NMEM_SYM_INTEROCEPTION_TOTAL_PRESSURE`
if we want it opt-in. Recommend: unconditional (it's a diagnostic field, no behavior).
**Validate.** After deploy, `emotional_states.source_signals.drive_total_pressures` shows
novelty ≫ its diffuse 0 (proving curiosity concerns carry it). **Test:** unit test that a
drive with a live concern reports total > diffuse.
**Effort:** S. **Priority:** 1 (nothing else is measurable without it).

### Fix #2 — Competence concern never mints (ref-key mismatch bug)
**Problem.** `self_model.limitation_discovered` is emitted with payload `{'count': N}`
(self_model.py:1903), but its `ConcernSpec` requires ref key `('capability',)`
(drives.py:450). `_extract_ref` returns None → **the competence concern is never minted**;
competence can only ever get a transient diffuse delta that decays. Same for
`capability_degraded` (no emitter at all).
**Change (two parts).**
(a) Emit real target identity: change self_model.py to emit one event **per newly-derived
limitation** carrying `{'capability': <name>}` (batched already exists as `count`; keep a
diffuse summary event too if desired). This makes the object-bound concern mint with a real
target so `verify`/`extract` can act on the *specific* capability.
(b) Add the missing `capability_degraded` emitter in the self-model cycle when a
capability's success-rate trend crosses down (self_model already computes trends —
`result.trends_detected`).
**Flag.** `NMEM_SYM_SELF_MODEL_LIMITATION_CONCERNS` (default off).
**Risk.** Emitting per-limitation could storm if a cycle derives many; cap per-cycle (mirror
the dreamstate.hypothesis batching rationale) — e.g. top-K by severity, one event each.
**Validate.** Force a self-model cycle (`POST /admin/nightly`), confirm a `capability`
concern appears in the live concern store and competence `_total_pressure` > 0.
**Test:** limitation event with `{'capability': x}` mints a competence concern keyed on x.
**Effort:** S–M. **Priority:** 2 (clear correctness bug; unlocks a whole drive's concern path).

### Fix #1 — Uncertainty substrate producer (highest behavioral leverage)
**Problem.** uncertainty has a 6,272-hypothesis latent substrate and no intake path. Its
only live event (`prediction_overdue`) is dormant because predictions resolve
confirmed/refuted before they go overdue (187 confirmed / 63 refuted / 173 pending /
4 expired; 0 overdue-pending).
**Change.** Add `TemporalMonitor._check_speculation_backlog(pool, drives)` following the
`_check_backlog` pattern: query the ratio/count of `status='speculative'` hypotheses (or
speculative-older-than-N or with low groundedness), and emit
`temporal.speculation_backlog` with a saturating pressure
(`min(cap, count * per_hypothesis)` or a ratio-based curve). Add the EVENT_PRESSURE_MAP
entry `temporal.speculation_backlog → [('uncertainty', +x)]`. The uncertainty drive's action
is already `verify` (drives.py:410), which grounds speculative hypotheses — so relief is
already wired and this *closes a real loop* (more speculation → uncertainty pressure →
verify pursuits → grounded/refuted → speculation falls → pressure drops).
**Design choices for codex (§4 Q1).** ratio vs absolute count vs age-weighted; whether to
route to an object-bound concern (target = a hypothesis cluster/region) so `verify` acts on
the *right* speculation instead of diffuse; interval (staleness runs each tick — is that too
hot for a 6k-row scan? add rate-limit + index check).
**Flag.** `NMEM_SYM_TEMPORAL_SPECULATION_BACKLOG` (default off).
**Risk.** Runaway: if verify can't keep up with generation, uncertainty pins high. Mitigate:
saturating curve + the drive's own cooldown; measure verify throughput before/after.
**Validate.** With flag on, uncertainty `_total_pressure` rises, `verify` intents fire,
speculative count trends down over a day. **Test:** synthetic 200 speculative rows → producer
emits proportional uncertainty pressure; 0 rows → no event.
**Effort:** M. **Priority:** 3.

### Fix #4 — Curiosity trigger-type diversity (feed uncertainty & coherence from the live producer)
**Problem.** The one always-on producer (curiosity mirror) defaults to novelty and michelle's
signals are ~all `gap`/`missing_information`. So even the working producer can't feed
uncertainty/coherence. Root is upstream in nmem's curiosity signal generation (trigger_type
assignment), not in nmem-sym's mapping.
**Change.** In nmem's curiosity signal producer, emit `unusual_pattern` (→uncertainty) and
`contradiction`/`conflict` (→coherence) trigger types where the graph supports them
(e.g. low-groundedness clusters → unusual_pattern; competing edges → contradiction). This is
a nmem-side change (`nmem/src/nmem/cognitive/…`), coordinated with the frozen-DJ-AI rule
(default off / additive).
**Flag.** `NMEM_CURIOSITY_DIVERSE_TRIGGERS` (default off).
**Risk.** Overlaps Fix #1 for uncertainty (two producers) — decide whether they double-count
(likely fine: different targets) or gate one. Codex §4 Q2.
**Validate.** curiosity signals show a mix of trigger types; coherence/uncertainty concerns
appear from the mirror. **Test:** signal with trigger_type='unusual_pattern' mirrors to an
uncertainty concern.
**Effort:** M. **Priority:** 4 (complements #1; needs a cross-repo nmem change).

### Fix #5 — Recall abandonment churn (the current live "domination")
**Problem.** recall generated 406 goals in 24h and abandoned ~358 (88%). recall seeds a goal,
nothing surfaces, the goal ages out to `abandoned`, recall re-fires without discharging —
a churn loop. This, not novelty, is today's actual runaway. **Needs a focused root-cause dig
before a fix is specified** (why do recall pursuits find nothing — empty query targets? a
surfacing threshold? the `_do_recall`/`seed_recall` no-op path from
[[recall-drive-host-seam]]?).
**Change (provisional, pending the dig).** Candidates: (a) gate recall goal creation on a
minimum expected-yield / require a concrete target (don't seed recall for empty/degenerate
queries); (b) treat a no-surface recall as *honest deferral that decays the drive slightly*
rather than leaving a goal to abandon (align with the "deferred relief" path already in
`_do_recall`); (c) rate-limit recall goal creation.
**Flag.** `NMEM_SYM_RECALL_YIELD_GATE` (default off).
**Validate.** recall abandonment rate drops sharply; recall goal creation rate falls;
verified-yield holds. **Test:** TBD after the dig.
**Effort:** M–L (dig first). **Priority:** 5 (biggest *live* churn, but needs investigation;
could be promoted if the dig shows a one-line gate).

### Fix #3 — Integration: decide wire-vs-retire
**Problem.** integration's *both* intake events (`bridge.grounding_revoked`,
`sensory.promoted`) and *both* resolve events (`bridge.grounding_confirmed`,
`sensory.grounded`) have **no emitter anywhere**. integration is 0 by construction. michelle
has no sensory stream (that's the twin's TABULA2), so for her role integration may be
legitimately N/A.
**Change (decision).** Option A (recommended for michelle): **document integration as N/A
for a non-sensory agent** and leave the dead references, OR gate the integration drive out of
the accumulator when no sensory/grounding source is present (so it isn't a permanently-0
noise drive). Option B (real fix, agent-general): wire `bridge.grounding_revoked` where the
graph actually revokes a cluster grounding (cluster.py / bridge grounding path) — a genuine
integration signal that any agent with clusters can exercise, independent of sensory.
**Flag.** `NMEM_SYM_INTEGRATION_GROUNDING_EVENTS` (default off) if Option B.
**Validate.** Option B: force a grounding revoke → integration concern mints.
**Effort:** S (A) / M (B). **Priority:** 6 (lowest value for michelle specifically).

### §2.6 — Cleanup (not a homeostasis fix, but adjacent): dead goal.* pressure map
`goal.created/achieved/abandoned/impasse` EVENT_PRESSURE_MAP entries are dead (viz-only
emit). Either (a) delete them to remove the misleading dead code, or (b) deliberately route
goal.* into the drive bus if the *intended* homeostatic coupling (achievement relieves
competence, impasse raises it) is actually wanted — that would be a real behavioral change
and its own design. Flag `NMEM_SYM_GOAL_EVENTS_TO_DRIVES` if (b). Recommend (a) unless the
coupling is desired, in which case it's arguably a strong lever for competence and should
graduate to a numbered fix.

---

## 3. Priority order & rationale

1. **Fix #0 (instrument total pressure)** — prerequisite; nothing else is verifiable without it. S.
2. **Fix #2 (competence ref-key bug)** — clear correctness bug, small, unlocks competence concerns. S–M.
3. **Fix #1 (uncertainty substrate producer)** — highest behavioral leverage, idiomatic, closes a real loop. M.
4. **Fix #4 (curiosity trigger diversity)** — feeds uncertainty+coherence from the always-on producer; cross-repo. M.
5. **Fix #5 (recall churn)** — biggest *live* runaway; needs a root-cause dig first (may promote). M–L.
6. **Fix #3 (integration)** — lowest value for michelle; a decision (retire/gate) more than a build. S/M.

Dependency notes: #0 gates validation of all. #1 and #4 both target uncertainty — sequence
#1 first (self-contained in nmem-sym), then #4 (cross-repo) once #1's curve is calibrated.
Decide the §2.6 goal.* question before #2, because routing goal.achieved→competence relief
would interact with #2's competence concerns.

---

## 4. Open questions for codex (four-eyes)
- **Q1 (Fix #1):** ratio vs absolute-count vs age-weighted pressure for speculation backlog?
  Object-bound concern (which target?) vs diffuse? Is a per-tick 6k-row scan acceptable, and
  is there a `status`/`groundedness` index to support it? Runaway risk if verify < generation?
- **Q2 (Fix #4 vs #1):** do the two uncertainty producers double-count? Gate one when the
  other is on, or let them co-exist (different targets)?
- **Q3 (§2.6):** is the goal.* → drive coupling *intended* (achievement should relieve
  competence, impasse should raise it)? If yes, that's a bigger competence lever than Fix #2
  and reorders priorities. If no, delete the dead map entries.
- **Q4 (Fix #2):** per-limitation events (object-bound, may storm) vs one batched event with a
  representative capability — which better serves the `extract`/`verify` action that will act
  on the concern?
- **Q5 (measurement):** is `drive_total_pressures` the right success metric, or should we
  track goal-generation share per drive over a window (the behavioral signal) instead of /
  in addition to pressure?
- **Q6 (homeostasis philosophy):** should the system *balance* drives (a starved drive gets a
  floor / the dominant one a soft cap), or is per-drive intake correctness enough? i.e. is
  there a missing arbiter-level fairness mechanism, or is intake-parity the whole fix?

---

## 5. Codex four-eyes review — reconciled findings & revised plan (v2)

Two independent adversarial passes: **gpt-5.6-terra** (verdict: *redesign*) and **gpt-6-astra**
(verdict: *build-with-changes — redesign the pressure→action→completion contract before
building intake producers*). They **converge**: the v1 plan mostly adds pressure, but in this
codebase "pressure arrives" ≠ "the correct work can relieve it." Building the intake
producers first would manufacture capped pressure, no-op/generative actions, false discharge,
and more churn. Do the controller contract first. Full transcripts:
`scratchpad/codex_astra.md`, `scratchpad/codex_terra.md`.

### 5.1 Confirmed structural defects (root causes; both reviewers unless noted)

- **D1 — Event-envelope bug (drive_emit flat vs on_event nested). [astra P1; re-verified by me.]**
  `drive_emit(type, data)` builds a **flat** payload `{**data, 'type': type}`
  (drive_events.py:77); `_on_drive_event` forwards it flat (bridge.py:791-793); `feed_event`
  passes it straight through (bridge.py:779) to `on_event`, which reads provenance from
  `event.get('data', {})` (drives.py:674) → **always `{}`** → `_extract_ref` → None → **the
  concern never mints.** So `extraction.contradiction`, `hypothesis.disputed`,
  `self_model.limitation_discovered` (every `drive_emit`-sourced event) can NEVER mint an
  object-bound concern. This — not per-drive intake — is the deepest reason `symbol_concerns`
  is empty and coherence/competence never form concerns. The paths that *do* work nest
  correctly: `temporal` calls `on_event({'type','data'})` directly; `procedural` calls
  `feed_event({'type','data'})` (procedural.py:1251); curiosity bypasses `on_event` via
  `store.mirror`. **Fixing the envelope activates previously-dead provenance handling → needs
  its own compat gate + e2e tests through the real emitter (not hand-built nested data).**
  → This subsumes v1 Fix #2's ref-key change, which would not have worked on its own.

- **D2 — Completion attribution: discharge settles the wrong concern. [astra P1.]**
  `actuation.py:63` calls `discharge_drive(name, 1.0)` with **no `concern_key`** →
  `discharge()` picks whichever concern is highest *now* and does not clear its acting guard
  (drives.py:934-950). An action dispatched for concern A can complete after B became highest
  and relieve/resolve **B**. The target key exists at `goals.py:283` (`source_ref.target_key`)
  — thread it through proposal→outcome→discharge with an attempt id + exactly-once settlement.
  Corollary: **"discharge is not broken" was not established** — novelty diffuse = 0 is also
  consistent with net decay + negative deltas, and excludes the concerns alleged to carry the
  pressure.

- **D3 — Pressure→action taxonomy mismatch (the action doesn't reduce the source). [both P1.]**
  (a) uncertainty `verify` fallback returns `0.0` without acting under the relief engine
  (bridge.py:3535) and re-fires unchanged; the hypothesis-targeted path runs *abductive
  generation for a disputed hypothesis* (bridge.py:3478) — it can create **more** hypotheses.
  (b) Every mirrored curiosity concern keeps kind `curiosity_signal`, which the relief engine
  **always routes to `explore`** regardless of drive (relief.py:72) + is `resolve_on_action`
  (concerns.py:251) — so an "uncertainty"/"coherence" curiosity concern explores and
  self-resolves, never verifies/reconciles. (c) competence `capability` concern → `extract`,
  which only handles `ltm_entry` and otherwise batch-extracts (bridge.py:3556), reports
  success, and **falsely discharges** with no evidence the capability improved.

- **D4 — Diffuse pressure cannot create host pursuits. [astra P1.]**
  `_maybe_create_goal_from_intent` returns unless the intent carries a **target key**
  (bridge.py:2544). A concern-less (diffuse) drive firing runs the internal no-op handler and
  never creates a pursuable goal. So a producer that raises only *diffuse* pressure (v1 Fix #1
  as written) yields **no pursuits** — it just re-fires the no-op. (Explains why uncertainty,
  fed only diffusely, produced ~13 goals ever.)

- **D5 — on_event ignores computed payload pressure. [both P1.]**
  `on_event` applies **fixed EVENT_PRESSURE_MAP constants**, not `data['pressure']`
  (drives.py:705). `_check_backlog`/prediction-deadline already compute a `pressure` value that
  is *already ignored* today. A proportional "curve" needs a real standing-pressure mechanism
  (`mirror`/`reinforce` to a computed level), not a map entry + payload field.

- **D6 — Honest-discharge + abandonment = retry imbalance. [astra P1.]**
  Verified success removes pressure; **failure/abandonment removes the goal's admission
  barrier without reducing the source or recording durable target-level futility** → unmet
  needs stay repeatedly eligible → effort is preferentially spent on what the agent *can't* do.
  The recall 88%-abandon churn is the visible symptom. Need a target/query-fingerprint-keyed
  **negative-result/backoff** policy that separates "need still unresolved" from "another
  attempt is worth making." (recall pressure is a `recall_query` concern, not diffuse — so
  "decay the drive a little" acts on the wrong state.)

- **D7 — Competence's direct-injection path is inert. [astra P1; corrects my v1 claim.]**
  A per-new-limitation `+0.2` competence injection *exists* (self_model.py:1843), but
  `SelfAssessment.is_new` defaults False and is never assigned (self_model.py:74/802) → it
  never fires. So competence is starved for a *different* reason than v1 said; a real fix needs
  `is_new` transitions + capability-specific action + a recovery/resolve event (none exists in
  `EVENT_CONCERN_RESOLVE`).

- **D8 — Arbiter is winner-take-all, no fairness/aging. [both, Q6.]**
  Highest-actionable-pressure wins with cooldowns; totals saturate; ties inherit stable
  ordering (drives.py:1055); no bounded-wait/aging. A persistently high producer starves ready
  drives. **Intake parity is NOT the goal** — zero pressure can correctly mean "no unmet
  need." Add aging/service guarantees only *after* attribution + retry are correct; never a
  pressure floor (it manufactures work for inapplicable drives).

### 5.2 Corrections to the v1 diagnosis (both reviewers)
- "Nothing measurable without Fix #0" — **false**: `DriveAccumulator.state()` already exposes
  `total`/`concern_pressure` via `bridge.drive_state()` (drives.py:1438). Fix #0 → **P2**, and
  the new persisted field is **not byte-identical** (changes `source_signals`) → flag-gate it;
  don't fold totals into `drive_pressure_mean` (feeds arousal, interoception.py:326).
- "Zero by construction" (integration) — too strong; external `feed_event`/`inject_pressure`
  are valid inputs. Also the doc omitted the unproduced `bridge.sensory_grounded` relief entry.
- Intake isn't only *missing* — it's also *cancelled*: `dreamstate.hypothesis (+0.08)` is
  followed by `dreamstate.complete (−0.15)` (dreamstate.py:808).
- "Always-on recall seeder" — **unproven in nmem-sym**; `seed_recall` is a host seam with no
  internal caller. Must be demonstrated in `agent_core`/nmem before diagnosing the loop.
- temporal/curiosity producers are **30s-throttled**, not every-tick.
- **Measurement rigor:** the DB counts were taken across inconsistent windows (recall
  "147 lifetime" < last-day figures; 42+358=400 vs the 406 quoted). Re-run with explicit
  timestamps, owner-scope, and creation-vs-status-vs-window semantics before asserting rates.

### 5.3 Revised build order (reconciled)
0. **Baseline measurement using the EXISTING `state()` API** — diffuse / concern-agg / total /
   actionable (guard-excluded) / cooldown / in-flight / firing-share / handler-outcome /
   concern-resolution / no-result rate. Re-do the DB counts rigorously. (Optional flag-gated
   persisted `drive_total_pressures` is a P2 add, not a blocker.)
1. **Contract fixes first (D1 + D2):** envelope/provenance normalization + threaded
   concern/target key through discharge with exactly-once settlement. Gated + e2e tested
   through real emitters. *Nothing concern-based works until this lands.*
2. **Recall/abandonment diagnosis (D6):** promote ahead of any new producer — recall churn can
   consume the sole arbiter slot and invalidate every intake experiment. Design a target-keyed
   negative-result/backoff policy.
3. **Pressure→action→completion taxonomy (D3 + D4 + D5):** per drive/target-kind, define the
   actionable target, an action that actually reduces the generating state, an outcome
   predicate that changes source state, and a standing-pressure representation. This is the
   controller contract everything else depends on.
4. **Target-specific competence (D7 + D3):** `is_new` transitions + capability-specific
   action + recovery/resolve event + stable assessment identity. After 1 + 3.
5. **Calibrated uncertainty producer (old Fix #1):** bounded, mirrored, aggregate/cluster-
   targeted standing signal with generator backpressure — built ONLY after 3 gives it a real
   verifier. Model *eligible, actionable* hypotheses (age/priority-weighted, throughput-
   normalized), not a raw 6k count (which rewards hypothesis overproduction).
6. **Curiosity overlap (old Fix #4):** preserve trigger semantics in the concern-kind→action
   contract (not just the drive label); dedup against #5 (carry hypothesis/cluster identity);
   enable one uncertainty source at a time.
7. **Integration:** role decision — document N/A for a non-sensory agent (only truly
   behaviour-identical option), or wire a real grounding-revoke lifecycle with a working
   `ground_sensory` (currently a no-op, bridge.py:3574). Lowest.
8. **Goal-event map:** leave inert + documented; do NOT route (`resolve_impasse` already
   injects novelty+competence directly, goals.py:887 → double-count; `goal.created` fires
   before the handler). Delete only behind an API-compat decision.

**Central reframe (both):** *homeostasis currently measures pressure, not verified reduction
of the state that generates it.* Repair the pressure→action→verified-completion controller
before adding intake — otherwise every new producer becomes a permanent high-pressure source
feeding no-op or generative work.

---

## 6. Contract design-of-record (steps 0-3) — DESIGN-ONLY, for codex round 2

Founder decision (2026-09-10): design the controller contract (steps 0-3) and codex-review the
design before any code. This section is that design. **Guiding invariant:** a drive discharges
only when the *state that generated its pressure* verifiably changed — never on "the handler
returned success." Everything below is default-OFF / additive; michelle is the proving ground;
DJ-AI stays frozen until a coordinated lib update.

### 6.0 — Step 0: Baseline measurement (no behavior change)
- **Use the EXISTING API, don't build first.** `DriveAccumulator.state()` (drives.py:1438)
  already returns per-drive `diffuse`, `concern_pressure`, `total`, cooldown, and concern
  snapshots, reachable via `bridge.drive_state()`. Capture a live baseline through it NOW.
- **Record the full vector per drive**, because a single "total" hides the failure modes the
  reviewers named: `diffuse` · `concern_aggregate` · `total` (saturating) · **`actionable`**
  (guard-excluded, `_fire_pressure`, drives.py:1000 — high total with zero actionable is
  legitimate and must be visible) · `over_threshold?` · `on_cooldown?` · `in_flight_count` ·
  **unclipped concern count** (totals saturate at `max_pressure`) · firing-share over a window
  · handler-outcome (verified/non-finding/no-op) · concern-resolution vs decay-eviction.
- **Re-run the DB counts rigorously** (the v1 numbers used inconsistent windows — 147 lifetime
  vs 400/406 last-day). Every query states: absolute time window, owner-scope, and whether it
  measures creation / current-status / in-window resolution. Deliverable: a `baseline.sql` +
  a captured snapshot committed alongside this doc.
- **Optional persisted field (P2, flag-gated):** add `drive_total_pressures` +
  `drive_actionable_pressures` to `emotional_states.source_signals` behind
  `NMEM_SYM_INTEROCEPTION_RICH_SIGNALS` (default off → byte-identical; the field changes
  serialized `source_signals`). **Do NOT** fold totals into `drive_pressure_mean` (feeds
  arousal, interoception.py:326). Success metrics (per Q5) are behavioral — firing-share,
  admitted-goals, verified source-state change, no-result/backoff rate, retry counts — not
  pressure or goal-share alone.

### 6.1 — Step 1a: Event-envelope contract (fixes D1)
- **Defect:** `drive_emit` emits flat (`{**data, 'type'}`, drive_events.py:77);
  `_on_drive_event` forwards flat (bridge.py:791); `on_event` reads `event['data']`
  (drives.py:674) → concern provenance is always empty → no `drive_emit` event mints a concern.
- **Fix (localized, at the adapter):** `_on_drive_event(type, payload)` reconstructs the nested
  envelope `{'type': type, 'data': {k:v for k,v in payload.items() if k!='type'}}` before
  `feed_event`. Preferred over touching `on_event` (which also serves correctly-nested direct
  callers). Gate: **`NMEM_SYM_DRIVE_EVENT_ENVELOPE=1`** (default off → byte-identical).
- **What turning it ON activates** (the only `drive_emit` events with a ConcernSpec):
  `extraction.contradiction` → coherence/edge_pair, `hypothesis.disputed` → coherence/hypothesis,
  `self_model.limitation_discovered` → competence/capability. Other `drive_emit` events
  (`extraction.triple`, `plasticity.*`, `dreamstate.*`, `analogy.found`, `schema.*`,
  `prediction.failed`, `outcome.surprising`) have no ConcernSpec — unaffected except where they
  also carry data-dependent branches.
- **Subtle behavior change to call out for codex:** once a concern mints, `on_event` **withholds
  the positive diffuse delta** for that drive (drives.py:707). So any event that has BOTH a
  ConcernSpec AND a positive same-drive delta in EVENT_PRESSURE_MAP will move pressure from
  diffuse→concern (not net-new). Enumerate that intersection in the PR.
- **Tests:** e2e **through the real emitter** — `extract.py` calls `drive_emit` → bridge adapter
  → `on_event` → assert a coherence `edge_pair` concern exists (NOT a unit test that hand-builds
  nested data, which is exactly what masked the bug). Flag-off path asserts byte-identical.
- ⚠️ This is a genuine shared-lib bug: DJ-AI has never seen these concerns mint. Keep OFF for
  DJ-AI; enable on michelle only.

### 6.2 — Step 1b: Completion-attribution contract (fixes D2)
- **Defect:** `actuation.py:63` calls `discharge_drive(name, 1.0)` with **no `concern_key`** →
  `discharge()` settles whichever concern is highest *now* (drives.py:950), possibly one
  dispatched for a different target; can resolve unrelated concerns and double-relieve.
- **The seam already exists** — no nmem-sym change needed: `discharge_drive(..., *, concern_key)`
  (bridge.py:1084) forwards to `discharge(concern_key=)`, and the goal already persists the key
  at `source_ref.target_key` (goals.py:283). The gap is entirely the caller.
- **Fix (agent_core + nmem-act plumbing):** carry `target_key` from the goal → into nmem-act
  `GoalPursuit` observations → into `build_experiential_sink` (actuation.py) → pass as
  `concern_key` to `discharge_drive`. Add **exactly-once settlement**: idempotent per
  `(proposal attempt id, concern_key)` so a late/duplicate completion can't relieve twice.
- **Non-verified outcomes:** a non-finding must NOT discharge (unchanged) but MUST feed the D6
  backoff (record target-level futility) rather than silently dropping the goal.
- **Tests:** dispatch for concern A, make B highest, complete A → assert A settled, B untouched;
  duplicate completion → single settlement; flag-off → legacy top() behavior.
- Open: whether the key should be the concern key or the richer `context['target']` — codex Q7.

### 6.3 — Step 2: Recall/abandonment backoff contract (fixes D6, generalized)
- **Defect (general, not recall-specific):** verified success removes pressure; failure/abandon
  removes the goal's admission barrier **without reducing the source or recording futility** →
  unmet needs stay repeatedly eligible → effort concentrates on what the agent can't do. recall
  (88% abandon) is the visible case: a no-surface `_do_recall` reports 0.0, the mirrored
  `recall_query` concern persists/restores, the drive re-fires; the drive_intent goal abandons.
  recall IS driven (agent_core/recall.py + `seed_recall` + proactive-retrieve) — not a mystery.
- **Fix — a target-keyed negative-result ledger.** On a non-finding outcome, record
  `(target_key | query_fingerprint, source_version, no_result_count, first_seen, next_retry_at)`.
  The **producer** (curiosity mirror, recall seeding, and any future producer) consults it and
  **suppresses re-minting/re-seeding** a concern/goal for a target under active backoff until
  `next_retry_at` (exponential) OR an external state-change bumps `source_version` (new evidence
  reopens it). This **separates two things the current code conflates**: "need still unresolved"
  (the concern may persist at reduced firing eligibility) vs "another attempt is worth making"
  (gated by backoff). Abandonment is NOT evidence the need vanished.
- **Where it lives:** a small ledger keyed by target; consulted at mint/seed time. Recall's
  query fingerprint is the natural key; drive concerns use `target_key`.
- **Tests:** repeated no-surface for the same query → backoff grows, re-mint suppressed;
  `source_version` bump → reopened; a different query unaffected; verified success clears it.
- Open: ledger as a new table vs reuse of concern metadata; per-target vs per-(target,action);
  interaction with `resolve_on_action` mirrored concerns — codex Q8.

### 6.4 — Step 3: Pressure→action→completion taxonomy (fixes D3/D4/D5) — the core contract
For every `(drive, target_kind)` the system must define a **4-tuple** and refuse to mint
pressure that lacks one:
1. **Eligible target** — a concrete, actionable object (a specific hypothesis/cluster/capability/
   query), never a raw scalar count. (Ungrounded-hypothesis *count* is a symptom, not a target.)
2. **Action that reduces the source** — repair today's mismatches:
   - **uncertainty/verify:** the fired handler must actually ground the *named* speculative
     hypothesis, not return 0.0 (bridge.py:3535) and not run abductive generation for a
     *disputed* one (bridge.py:3478, which creates more hypotheses). Define a real
     "ground this hypothesis" verify action with a status-changing outcome.
   - **curiosity_signal routing (D3b):** a mirrored curiosity concern currently ALWAYS routes to
     `explore` (CONCERN_KIND_RELIEF['curiosity_signal']=explore, relief.py) regardless of the
     underlying need. Fix by **carrying the trigger's semantics into the concern's `target_kind`**
     at mirror time (contradiction→`edge_pair`/`hypothesis`→reconcile; unusual_pattern→a verify-
     eligible kind; gap→`region`→explore) — so the *action* matches the *need*, not the label.
   - **competence/extract:** `_do_extraction` only handles `ltm_entry` and otherwise batch-
     extracts + falsely reports success (bridge.py:3556). Either make extraction
     capability-scoped or route capability concerns to an action that can actually move the
     capability's success-rate; add a **capability recovery/resolve event** (absent from
     `EVENT_CONCERN_RESOLVE`).
3. **Outcome predicate** — relief counts only on an **observable source-state change**
   (hypothesis status→grounded/refuted; prediction resolved; capability success-rate up; query
   surfaced N results) — never "handler returned success." This is the invariant that kills
   false discharge.
4. **Standing-pressure representation (fixes D5):** `on_event` currently applies **fixed map
   constants and ignores `data['pressure']`** (drives.py:705). A producer that needs a magnitude
   must set a standing level via `mirror`/`reinforce` to a computed value, and `on_event` must be
   taught to honor a computed pressure for those producer events. Additive constants can't
   represent "current backlog = X" and leave residual pressure when the backlog empties.
- **D4 corollary (targeted intents only):** a producer that should create a *pursuit* must emit a
  **targeted** intent carrying `context['target']['key']` — `_maybe_create_goal_from_intent`
  returns without a target key (bridge.py:2544), so diffuse-only producers never create goals
  (why uncertainty made ~13 goals ever). "Raise a drive's diffuse pressure" is NOT a way to
  create work.

### 6.5 — Flags, invariants, sequencing, test matrix
- **Flags (all default-off, additive, dep-mapped in capabilities.py):**
  `NMEM_SYM_DRIVE_EVENT_ENVELOPE` (6.1) · completion-key threading is agent_core/nmem-act plumbing
  gated by a runtime flag `NMEM_DISCHARGE_CONCERN_KEY` (6.2) · `NMEM_SYM_NEGATIVE_RESULT_BACKOFF`
  (6.3) · the taxonomy repairs are per-fix flags (6.4) · `NMEM_SYM_INTEROCEPTION_RICH_SIGNALS`
  (6.0). OFF ⇒ byte-identical, verified by a flag-off e2e.
- **Hard invariants:** (I1) a drive discharges only on a verified source-state change;
  (I2) no double relief (exactly-once settlement); (I3) no pressure without a 4-tuple;
  (I4) OFF = byte-identical; (I5) never manufacture a `self_limitation`/futility from *absence*
  of evidence (mirror the A7 honesty invariant — a backoff is "not now," not "impossible").
- **Sequencing:** 6.0 (measure) → 6.1+6.2 (contract) → 6.3 (backoff, before producers) →
  6.4 (taxonomy). Steps 4-8 (§5.3) come after and are out of scope here.
- **Rollout discipline:** codex diff review each stage (astra + terra), michelle-only enable,
  re-measure vs the 6.0 baseline, DJ-AI stays frozen.

### 6.6 — Open questions for codex round 2
- **Q7 (D2):** thread the concern `key` alone, or the full `context['target']`? Is exactly-once
  best keyed on proposal-attempt-id, and where does that id live across the nmem-act seam?
- **Q8 (D6):** ledger as a new table vs concern metadata? per-target vs per-(target,action)?
  What exactly bumps `source_version` to reopen (new edge/evidence touching the target)?
- **Q9 (D5):** teach `on_event` to honor `data['pressure']` for a whitelisted set of producer
  events, or introduce a distinct `set_standing_pressure` path separate from event intake?
  Which avoids destabilizing the existing fixed-constant events?
- **Q10 (D3 curiosity):** is re-typing the mirrored concern's `target_kind` (so action matches
  need) safe given dedup keys on kind, or does it need a separate action-override field on the
  concern?
- **Q11 (scope):** is 6.1's envelope fix better done narrowly (adapter re-nest, per above) or as
  a repo-wide envelope contract with a normalization helper used by every emitter — and does the
  wider version risk activating latent behavior in events beyond the three ConcernSpec ones?
- **Q12 (ordering):** should 6.3 (backoff) precede 6.1/6.2? If envelope+attribution land first
  without backoff, does activating coherence/competence concern minting worsen churn before the
  backoff exists to contain it?

---

## 7. Codex round-2 reconciliation — must-change-before-coding (v3)

Both reviewers on §6: **build-with-changes** (up from R1's redesign — the contract addressed the
structural objections). astra reviewed all four repos in-workspace (nmem-sym `e71f98a`, nmem
`e5654e4`, nmem-act `6508cbc`, michelle `97f27f4`); terra saw nmem-sym only. They converge on the
same must-changes. Transcripts: `scratchpad/codex2_astra.md`, `codex2_terra.md`. The §6 direction
holds; it is **not yet a safe build spec**. Do NOT code until the following are specified.

### 7.1 New/sharpened P1s (beyond §6 as written)
- **Attribution loses the DRIVE, not just the target (§6.2 "gap is entirely the caller" is false).**
  `SymbolGoalStore.actionable()` drops `source_ref` (goal_store.py:68); `PursuitGoal` has no
  source field (pursuit.py:48); michelle labels **every** drive-intent proposal `drive:novelty`
  (cognition.py:215). So `discharge_drive` is always called with `drive_name='novelty'` — threading
  only `target_key` would hand a e.g. recall concern to the novelty drive, and `discharge()` uses
  the *named* drive's satisfaction constant without validating the concern's drive (drives.py:945/954).
  **Implication for the whole investigation:** the discharge/attribution layer collapses all drives
  to novelty — part of the "novelty domination" appearance is this artifact, not only intake. Fix:
  carry+validate {owner, drive, action, target, source-version} end-to-end; the accumulator must
  reject mismatched attribution.
- **`verified` is not source-state verification.** michelle derives it from sandbox status +
  absence of negative phrases (cognition.py:157) — "done"→achieved, never reading the generating
  hypothesis/capability/recall state. I1 needs a **typed, per-target source-transition predicate**,
  not the boolean-with-a-key.
- **Idempotency doesn't cover the lifecycle.** `id=f"pursue:{gid}"` is a goal id, not an attempt
  id (cognition.py:217); the goal is created *before* the internal handler runs (bridge.py:2679);
  internal settlement, host discharge, and resolve events are **separate payment paths** a sink
  can't coordinate; the sink runs before GoalPursuit resolves + before salvage (a sink-recorded
  non-finding can later be salvaged to achievement, runner.py:139). Needs one durable,
  transactionally-unique attempt-settlement record + dedup of **source-transition credit**, not
  callback delivery.
- **Backoff must gate eligibility everywhere, not just minting (§6.3).** A live recall/mirrored
  concern keeps firing after cooldown (drives.py:1301); durable goals stay actionable
  independent of minting (goal_store.py:60). Backoff must participate in actionable aggregation,
  target selection, `peek_ready`/`next_deadline`, goal admission + existing-goal claim, AND
  reseeding — plus a retry wake-deadline. Trap: skipping a backed-off signal without adding its key
  to `seen` makes reconciliation *remove* it and write "addressed" back to nmem with no source
  change (bridge.py:1385/1401).
- **Backoff conflates outcomes.** `_do_recall` returns false for missing wiring AND empty query;
  nmem returns false when autonomy disabled or search throws (autonomy.py:164/203); abandonment can
  happen with no pursuit/sink call (goals.py:590). Define distinct outcomes — searched/no-match,
  unsupported-action, infra-failure, cancellation, timeout, abandonment, verified — and increment
  `no_result_count` **only** on a real no-result (preserves I5: never assert futility from absence).
- **§6.4 still has live false-discharge paths.** verify runs abductive-gen then returns `None`→
  coerced to `1.0` under honest discharge (bridge.py:3478/2824); prediction-verify returns `None`
  on missing plugin/caught failure (bridge.py:3494); extract batch-runs + reports success
  (bridge.py:3556); explore returns success on activation (bridge.py:2879); curiosity
  `resolve_on_action` settles on one handler result (drives.py:1284). Also: the hypothesis negative
  transition is `disputed`, not `refuted` — define which transition retires uncertainty.
- **Re-typing curiosity concerns breaks identity/cleanup/routing/write-back (Q10).** mirror+cleanup
  enumerate `curiosity_signal`; the resolve callback rejects other kinds; retyping strands guards,
  drops it from the goal-dedup allowlist (goals.py:258), and a contradiction trigger carries **no
  edge/hypothesis id** to route to reconcile/verify. Keep provenance stable; add a *separate*
  validated action-target/need field, and only after nmem supplies a concrete typed target.
- **Standing pressure is incompatible with mirror settlement (§6.4/Q9).** `reinforce` adds;
  `mirror` sets a level but marks new concerns `resolve_on_action`, so downstream relief writes
  "addressed" upstream → circular (the relief mechanism's own label mistaken for source evidence).
  Needs a **distinct typed standing-pressure API** — source-derived projection, versioned,
  idempotent, explicit zero/removal/stale-read/wake, independent of `resolve_on_action`; do NOT make
  `on_event` honor `data['pressure']`.
- **I1/I3 cannot be unconditional while I4 preserves legacy paths.** Start-credit (drives.py:1157),
  reconciliation acceptance strength 0.6 (bridge.py:3301), self-deception concern removal
  (bridge.py:3070), no-handler full relief (drives.py:1237), generic negative deltas
  (dreamstate.complete), and keyless `record_comms_response` discharge (bridge.py:891) all relieve
  without a source transition. Scope I1/I3 to **contract-enabled needs** and forbid legacy
  settlement from mutating them. Note: concern decay + cap eviction also fade pressure without a
  source change — report separately, never count as success.

### 7.2 Factual corrections to §6 (fix in the spec)
- **6.0:** `state()` does NOT expose actionable/cooldown/in-flight/uncapped counts; its `ready`
  ignores concern pressure (drives.py:153); and an actionable read via `_fire_pressure`→`is_guarded`
  **mutates** state (clears expired guards). Need a non-mutating, settled-tick snapshot; label each
  metric available-now / derivable / needs-new-instrumentation.
- **6.1:** `extraction.contradiction` has **no** EVENT_PRESSURE_MAP entry → minting it is *new*
  coherence pressure, not a diffuse transfer; `self_model.limitation_discovered` **still won't mint**
  (no `capability` in payload); enabling also activates `hypothesis.confirmed` resolution + omission-
  guilt damping for the two contradiction events. `concern_key()` concatenates unescaped values →
  collision-prone as a cross-repo id.

### 7.3 Required changes before coding (merged astra + terra)
1. **Define contract-mode scope**; isolate contract needs from legacy acceptance/suppression/
   start-credit/generic-relief; scope I1/I3 there; separate verified-reduction from affect
   regulation, decay, admission-deferral, and administrative retirement.
2. **Full cross-repo attribution schema + durable settlement** — {owner, drive, action/contract-
   version, canonical source id, concern generation, source version, target} + attempt UUID at
   claim; transactionally-unique settlement; dedup source-transition credit. Fix `actionable()`/
   `PursuitGoal` dropping source_ref and michelle's hardcoded `drive:novelty`.
3. **Replace the `verified` boolean** as discharge authority with per-target source-transition
   evidence; repair the false-success handlers (verify/prediction/extract/explore/resolve_on_action).
4. **Extend backoff to eligibility everywhere** (aggregation/selection/peek/deadline/admission/claim/
   reseed) + typed outcome taxonomy; durable owner-scoped ledger table (not concern metadata) keyed
   by (owner, canonical target, action/contract-version) + source version; reopen only on registered
   state revisions.
5. **Preserve curiosity provenance separately from action target**, incl. dedup aliases + verified
   upstream write-back; gate on a nmem typed-target contract.
6. **Separate standing-pressure lifecycle** (decay/eviction/stale/version-ordering/removal).
7. **Correct 6.0/6.1 claims + the enablement dependency + test matrix** (existing-ON × new-OFF,
   mixed, timer/event, old goals, restart/replay, concurrent completion, host-version support).

### 7.4 Revised enablement order (both reviewers)
baseline → define attribution + typed outcomes + invariant scope → implement settlement + dispatch/
claim **backoff** → validate each per-target contract → **then** enable envelope intake *selectively*
(per qualified event with a valid 4-tuple) → later producers (uncertainty backlog, curiosity
diversity). **Q12 resolved:** plumbing (envelope adapter, key threading) may LAND early but stay
DISABLED; backoff + valid taxonomy/settlement must exist **before enabling** the new concern types —
and backoff alone is insufficient because false-positive discharges never enter backoff.

---

## 8. Contract design v3 (resolving §7) — DESIGN-ONLY, for codex review

The foundation (§6.0/§6.1) is committed (`07758b0`): `interoception_rich_signals` is ON by
default (pure observability), `drive_event_envelope` is disabled. This section specifies the
controller contract that must exist before the envelope (or any producer) is enabled. Organising idea: a
**"contract need"** — a drive pressure that carries a full typed attribution record and is the
ONLY thing the new settlement/backoff/predicate machinery touches. Legacy needs keep today's
behaviour untouched (I4). Everything here is gated behind `NMEM_SYM_DRIVES_CONTRACT` (default
off); it composes with — does not replace — the relief engine.

### 8.1 Contract scope + invariant isolation (§7-1)
- A concern/firing is a **contract need** iff it was minted by a contract-enabled producer and
  carries an `Attribution` (8.2). Non-contract needs are legacy; the new code is a no-op on them.
- **Isolate I1/I3 to contract needs.** The legacy relief paths that discharge without a source
  transition — start-credit (drives.py:1157), reconcile acceptance strength 0.6 (bridge.py:3301),
  self-deception concern removal (bridge.py:3070), no-handler full relief (drives.py:1237),
  generic negative diffuse deltas, keyless `record_comms_response` (bridge.py:891) — must **skip**
  a contract need: each checks `concern.is_contract` and refuses to settle/relieve it (the only
  settlement path for a contract need is 8.2). Decay/cap-eviction may still *drop* a contract
  concern, but that is reported as `lapsed`, never `resolved` (8.3).
- Deliverable: an explicit table of every pressure-relief site × {legacy, contract} behaviour,
  proving no legacy path can move a contract need.

### 8.2 Attribution schema + durable exactly-once settlement (§7-2)
- **`Attribution`** (immutable, travels goal→pursuit→sink→discharge): `{owner, drive, action,
  contract_version, target_kind, target_id (canonical), concern_generation, source_version,
  attempt_uuid}`. Replaces the bare `source_ref.target_key` and the collision-prone
  `concern_key()` (concerns.py:59) as the cross-repo identity (canonical, escaped, typed).
- **Thread it** end-to-end, fixing the drops astra found: `SymbolGoalStore.actionable()` must
  carry `source_ref`/attribution (goal_store.py:68 drops it); `PursuitGoal` gains an
  `attribution` field (pursuit.py:48); michelle must stop hardcoding `drive:novelty`
  (cognition.py:215) and pass the goal's real drive/action.
- **`attempt_uuid`** generated when execution is *claimed* (not the `pursue:<gid>` goal id,
  cognition.py:217); stable across delivery retries, new on a genuinely new execution.
- **Durable settlement:** a `drive_settlements` table, `attempt_uuid` UNIQUE. `discharge()` in
  contract mode: validate `drive` matches the concern's drive (reject mismatch — kills the
  novelty-collapse cross-settlement), validate `source_version` current, INSERT the settlement
  row (ON CONFLICT DO NOTHING → exactly-once), then relieve. Credit is per **source transition**,
  not per callback — a late/duplicate completion, a re-minted concern generation, or an
  internal-then-host double payment all collapse to one settlement.
- Contract-mode missing key ⇒ **fail closed** (no legacy `top()` fallback).

### 8.3 Typed outcome predicate replacing the `verified` boolean (§7-3)
- The discharge authority becomes a **per-(drive,target_kind) predicate over the source's
  before/after state**, not michelle's sandbox-status boolean (cognition.py:157):
  - hypothesis → status moved to `grounded`/`refuted` (note: negative transition is `disputed`,
    hypothesis.py:1010 — define which retires uncertainty vs creates a coherence obligation);
  - prediction → the named prediction resolved (before/after), NOT `None`-on-missing-plugin
    (bridge.py:3494);
  - capability → measured success-rate delta on the named capability;
  - recall → a surface receipt: relevant results actually returned for the query;
  - coverage/region → measured coverage change, not "explore activated text" (bridge.py:2879).
- **Repair the false-success handlers** so an unmet need returns strength 0.0 instead of a
  coerced 1.0 (bridge.py:2824): verify must not run abductive generation as "success"
  (bridge.py:3478); extract must be capability-scoped or 0.0 (bridge.py:3556); curiosity concerns
  must be predicate-gated, not `resolve_on_action` one-shot (drives.py:1284).
- Predicate returns `{achieved | no_change | infra_fail}`; only `achieved` discharges; the rest
  route to 8.4.

### 8.4 Backoff ledger gating firing eligibility (§7-4)
- **`drive_backoff`** table, owner-scoped, keyed `(owner, target_kind, target_id, action,
  contract_version)` + `{source_version, no_result_count, first_seen, next_retry_at}`. Durable
  (survives restart/eviction — unlike concern metadata, concerns.py:340).
- **Typed outcomes** (from 8.3 + the pursuit lifecycle) decide the ledger write:
  `searched_no_match` → increment `no_result_count`, push `next_retry_at` (exponential);
  `infra_fail`/`unsupported`/`cancelled`/`timeout` → admission delay only, **no** futility
  increment (I5 — never assert "impossible" from a non-attempt; bridge.py:2843/autonomy.py:164);
  `abandoned` (lifecycle, goals.py:590, no sink) → admission delay only; `achieved` → clear.
- **Gate everywhere** (not just minting): actionable aggregation (`aggregate`/`_fire_pressure`),
  `peek_ready`/`next_deadline`, goal admission + existing-goal claim
  (`get_actionable_goals`/`mark_goal_pursuing`), and producer reseed. A backed-off target's
  concern is *suspended* (excluded from selection) without being *resolved*. Retry expiry sets a
  wake deadline. Trap to avoid: a producer that skips a backed-off signal must keep its key in the
  reconciliation `seen` set (bridge.py:1385), else the mirror cleanup calls `store.resolve()`
  directly (bridge.py:1397), dropping local state/guards. (Correction per review: that resolve
  emits NO callback — it does not itself write "addressed" upstream; write-back happens only on
  completion via `_emit_concern_resolved`. The hazard is lost guard state + a silently-retired
  need, not a false upstream write.)
- **This resolves the recall churn** (65% abandon): a no-surface recall query backs off by
  fingerprint instead of re-firing; reopens only on a `source_version` bump.

### 8.5 Curiosity provenance vs. action target (§7-5)
- Do **not** re-type the mirrored concern (breaks identity/cleanup/dedup/write-back —
  bridge.py:1378/1387/1403, goals.py:258). Instead add two optional fields on `Concern`:
  `need_kind` and `action_target` (a validated graph target), distinct from the identity
  `target_kind='curiosity_signal'`. `select_relief_action` reads `need_kind` when present, else
  falls back to today's `target_kind` route.
- **Blocked on a nmem typed-target contract:** a curiosity signal must supply a *validated*
  graph target (entity ref → node/edge/hypothesis id, types.py:306) before its concern can carry
  `action_target`; a `contradiction` trigger with no edge/hypothesis id stays `explore`. Until
  nmem supplies typed targets, uncertainty/coherence curiosity signals cannot route to
  verify/reconcile — spec the nmem side (`list_pending_curiosity` gains a typed target) as a
  prerequisite, not an assumption.

### 8.6 Standing-pressure lifecycle (§7-6)
- A distinct **`set_standing_pressure(drive, target, level, source_version)`** — a source-derived
  *projection*, not an additive event and not `mirror`'s `resolve_on_action` (concerns.py:274).
  Idempotent (re-setting the same version is a no-op), explicit zero/removal, stale-read ordering
  by `source_version` (a late lower version never overwrites a newer one), and it does **not**
  decay to eviction (it refreshes from source; absence-of-refresh ≠ zero — a missing item from a
  bounded top-K query must not read as resolved).
- Do **not** teach `on_event` to honour `data['pressure']` (drives.py:705) — keep fixed event
  deltas intact; this is the separate channel the future uncertainty-backlog producer uses.

### 8.7 Emotion→drive injection regulation (D9 — new, from the baseline)
- Baseline shows diffuse novelty pinned at ~2.99 because `regulation.py:260` injects
  `novelty +0.1` every approach-mode tick (clamped at max_pressure — it pins at ~3.0, not
  unbounded growth); with the outward-action config making `explore` retain pressure and diffuse
  pressure unable to create a goal (D4), relief can't keep pace → saturation + churn. (D9 is a
  plausible mechanism for the measured 2.99, not proven sole cause; the rich-signals gauge post-
  restart will show whether novelty lives in the diffuse or concern channel.)
- The contract must treat emotion injection as a **regulated source**: either cap the standing
  emotion contribution (a set_standing_pressure projection from affect, 8.6, that saturates and
  is *replaced* not *accumulated* each tick), or gate the injection on a discharge headroom so it
  can't pin a drive at max with no actionable outlet. Decide: is approach-mode novelty meant to be
  a *mood* (bounded standing bias) or an *event* (one-shot)? Today it is neither — it is an
  unbounded accumulator.

### 8.8 Flags, dependency map, test matrix (§7-7)
- **Flags** (default off, additive, registered in `agent_core/capabilities.py` with `requires`):
  `NMEM_SYM_DRIVES_CONTRACT` (master) → requires relief_engine; per-piece sub-flags for
  settlement / predicate / backoff / curiosity-target / standing-pressure so each lands + is
  validated independently. `drive_event_envelope` (already shipped, off) gains `requires:
  drives_contract` in the map so it *cannot* be enabled before the contract exists.
- **Test matrix** (not a single flag-off emitter test): existing-flags-ON × new-flags-OFF byte
  identity; each new flag in isolation; mixed combinations; timer AND event wake modes; old
  persisted goals lacking attribution (fail-closed, not legacy-fallback); restart/replay
  (durable settlement + backoff survive); concurrent completion (exactly-once); and host
  implementation/version support (michelle/nmem-act carry the attribution field).

### 8.9 Build sequence (each stage: astra codex diff-review, michelle-only enable, re-measure vs the baseline)
1. Attribution schema + threading (8.2) — no behaviour change yet (data plumbed, unused).
2. Durable settlement + drive-match validation (8.2) — fixes cross-drive mis-settlement.
3. Typed outcome predicate + false-success handler repair (8.3).
4. Backoff ledger + eligibility gating + typed outcomes (8.4) — **enable, watch recall churn drop**.
5. Contract-scope invariant isolation (8.1) — legacy paths skip contract needs.
6. Standing-pressure API (8.6) + emotion-injection regulation (8.7).
7. Curiosity typed-target (8.5, needs the nmem side) — then, and only then,
8. Enable `drive_event_envelope` **selectively** per qualified event, and add the uncertainty
   backlog producer (old Fix #1) on the standing-pressure channel.

### 8.10 Open questions for codex (round on §8)
- **Q13:** is `drive_settlements` (attempt_uuid UNIQUE) the right exactly-once primitive, or does
  the internal-handler-then-host double-payment (bridge.py:2679 goal created before handler) need
  a settlement claimed at *dispatch* rather than at *completion*?
- **Q14:** `source_version` per target_kind — what concretely bumps it (a new edge/evidence
  touching the target; a capability-stat update; a new hypothesis in the cluster)? Enumerate per
  kind; is there a cheap change-detection hook, or must producers stamp it?
- **Q15:** 8.1 isolation — is a boolean `is_contract` on the concern sufficient, or do the legacy
  relief sites need a positive allowlist of what they MAY touch (safer against a missed site)?
- **Q16:** 8.7 — should emotion injection become a standing-pressure projection (bounded mood) for
  ALL drives it touches (novelty approach, coherence avoid), and does that change the affect
  dynamics the A7b/regulation loops depend on?
- **Q17:** sequencing — can stages 1-3 land + enable on michelle while the envelope stays off, so
  the attribution/predicate machinery is validated on the EXISTING drive_intent pursuits (which
  already discharge) before any new concern types are activated?

### Appendix A — baseline snapshot (2026-09-10 14:17 UTC, pre-restart, pre-rich-signals)
- Diffuse drive_pressures: **novelty 2.99 (saturated ~max)**, all others 0.0; affect=boredom;
  valence 0.038 / arousal 0.26 / dominance 0.651. Saturation source = `regulation.py:260`
  approach-mode novelty injection (D9).
- drive_intent goals (lifetime, by true origin drive): novelty 439 ach / 49 aband / 19 fail
  (9.7% aband); **recall 160 ach / 356 aband / 30 fail (65.2% aband — the live churn, ~all
  last-24h)**; uncertainty 13 ach / 2 fail; coherence 3 ach; guilt 1 ach / 3 fail; NULL-drive
  150 ach.
- Substrate: 6,272 speculative hypotheses (27 grounded); predictions 187 confirmed / 173 pending
  (0 overdue-pending) / 63 refuted / 4 expired; self_capability_stats = 2; symbol_concerns table
  empty (concerns in-memory). Verified-yield (pursuit journal, 24h) = 84% (69 fact / 13 obs).
  All 1381 goals owner_agent NULL (isolated ✓). Queries: `scratchpad/baseline.sql`.

---

## 9. Codex review of §8 (astra) — reconciliation + v4 direction

**Verdict: build-with-changes.** Architecture viable; §8 does not yet *close* §7's seven
must-changes — identity, settlement, source-evidence, and enablement order need concrete
decisions before any stage-1 code. Transcript: `scratchpad/codex4_astra.md`. (Factual
corrections it caught are folded into §8 inline.)

### 9.1 The load-bearing P1s (what §8 under-specified)
- **8.1 isolation is caller-side, must be boundary-enforced.** More legacy mutation paths bypass
  the settlement boundary than §8 listed: `scale_all()` affect-suppression eviction
  (concerns.py:287), `on_event→resolve_target` (drives.py:695), `_do_reconcile` direct removal
  (bridge.py:3074), ordinary handler-completion mutation (drives.py:1263), curiosity cleanup
  (bridge.py:1397), persistence away-decay/target-validation drops (bridge.py:1462). Also generic
  negative deltas touch only DIFFUSE pressure (no concern to flag) → contract pressure must never
  mix into that scalar. **Fix:** positive mutation *authorization at the store boundary* +
  a **persisted** contract marker (never infer "legacy" from a missing field — a malformed
  contract row must stay contract + fail closed).
- **8.2 `attempt_uuid UNIQUE` dedups deliveries, not transition credit.** Internal-vs-host work,
  retries, re-minted concerns, and two goals can each carry a different UUID for the *same* source
  transition. And goal creation precedes internal execution (bridge.py:2776), so internal
  settlement can precede host settlement. Plus a **crash gap**: settlement row is durable but
  concern relief is in-memory + debounced-persist → a crash between them leaves a "paid" row and
  an unpaid concern (or restore of stale pressure). **Fix — three identities, not one:**
  (1) immutable *need* attribution ≠ a claim-time *attempt/lease*; (2) provenance ≠ action-target
  ≠ source-revision; (3) attempt-uniqueness ≠ **transition-credit uniqueness** (an authoritative
  transition id). Settlement must be transactional + recoverable; write-back via an outbox. Owner
  identity needs isolated-owner normalization (`owner_agent=None` reads as "unrestricted" in
  existing SQL, not `IS NULL`). `Concern.key`'s ambiguous concatenation still bites locally even
  if the cross-repo id is replaced.
- **8.3 "validate source_version current" contradicts before/after.** A success *changes* the
  revision; comparing claim-old vs post-current would reject success, comparing vs a producer's
  newer in-memory version races. **Fix:** durable before-state + expected revision + authoritative
  after-state **transition receipt**. And the per-kind predicates are still incomplete: hypothesis
  still routes to `reconcile` regardless of drive (relief.py:64 — routing needs the same
  drive/need/action contract as the verifier); coherence needs a competitor-set predicate, not
  just the named hypothesis; prediction "resolved" conflates expiry(retirement) with
  confirm/refute; capability success-rate is **circular** (the sink writes its boolean → stats →
  reads the stat back as proof, actuation.py:44→bridge.py:2374); extract/explore returning 0.0
  doesn't help because the caller `_safe()`-swallows it and the primary handler coerces to 1.0
  (bridge.py:2811/2925). `{achieved,no_change,infra_fail}` is too few states.
- **8.4 backoff needs a loaded eligibility projection + outcome idempotency.** The synchronous
  accumulator can't query an async ledger inside every `aggregate()`/`top()` — needs an in-memory
  eligibility projection refreshed out-of-band. Negative outcomes need idempotency + ordering (a
  late failure mustn't recreate backoff after a newer achievement); claim/eligibility/attempt need
  a transactional relationship (current claim is a bare boolean, no fencing token —
  goal_store.py:98). Recall can't implement the taxonomy without a **typed retrieval receipt**
  (today `_do_recall` returns bare False for missing-wiring/disabled-autonomy/no-match alike).
- **8.8/8.9 sequence is unsafe.** Enabling settlement/predicates/backoff (stages 2-4) *before*
  isolation (stage 5) lets legacy paths still pay/remove contract needs; and with no producer
  minting contract needs, those stages can't demonstrate anything. The capability map only *warns*
  by default — it does not *prevent* premature enablement. **Fix:** runtime-**enforced**
  prerequisites at the contract producer/admission boundary; selective envelope needs an explicit
  event allowlist (the shipped flag normalizes ALL events).

### 9.2 Resolved open questions (astra)
- **Q13:** durable claim/lease at dispatch; settlement credit only at completion; separate ops;
  transition-credit uniqueness + recoverable application.
- **Q14:** split **source-state revision** / **retry-relevant-input revision** / **transition
  identity** — one field can't serve all three. Per-kind evidence contract (use writer-stamped
  *monotonic* revisions where ordering matters; snapshot hashes give equality only):
  hypothesis = authoritative revision + evidence ids + status + competitor-set changes (transition
  receipt from the writer; `evaluated_at` misses evidence-only updates); edge-contradiction = the
  contradiction-set identity + both sides' grounding/weakening before/after; prediction =
  definition/deadline/status revision + evidence-input revision (confirm/refute achieves, expiry
  retires); capability = stable assessment→capability map + independently-evaluated deduped trial
  ids; recall = full normalized query + owner/scope + retrieval-policy version + corpus revision →
  a durable receipt {attempt, query id, result ids, completeness}; coverage = stable region
  metric + committed evidence revision (activation counts aren't evidence); curiosity = signal
  revision + separate typed graph-target revision; affect = explicit affect-state revision, no
  epistemic credit.
- **Q15:** persisted contract marker **and** store-boundary mutation authorization; malformed
  contract rows fail closed.
- **Q16:** regulate approach/novelty AND avoid/coherence as **bounded affect bias** — modulates
  eligible work, does NOT create goals or earn settlement credit; clear/replace on strategy change
  (incl. calm/none); it changes arousal input (drive_pressure_mean) so validate with suppression +
  A7b on.
- **Q17:** landing + **shadow** validation yes; authoritative validation on *existing* unattributed
  pursuits **no** (they lack generation/before-state/source-revision/claim-attempt). A real canary
  is possible only via **newly-minted** contract needs (recall/prediction bypass the flat-event
  adapter) once their typed contracts + all guards exist.

### 9.3 v4 direction — narrow to one vertical slice (my recommendation)
Astra's ordered must-fixes (1 boundary+marker → 2 identity separation → 3 durable claim/settlement/
transition-credit/outbox → 4 per-kind revision+receipt+predicate for a SMALL allowlist → 5 typed
outcomes end-to-end → 6 standing/affect lifecycle → 7 enforced enablement order) describe a real
schema+lifecycle project, not a quick contract. Rather than build the generic machinery first,
**pick one drive and build its complete vertical contract as the canary — recall.** Rationale:
it is the live 65%-churn problem (highest payoff), it is a *newly-minted contract need* so it
satisfies Q17's canary condition, and its evidence contract (a typed retrieval receipt) is
self-contained. The recall slice exercises every layer once — attribution+claim/lease, transition
receipt, store-boundary isolation, backoff eligibility projection, typed outcomes — on a single
drive with the envelope OFF and no other producer touched. Generalize to the other drives only
after the recall slice is proven on michelle against the Appendix-A baseline. This is the v4
proposal to spec + review next.

---

## 10. v4 — the RECALL vertical slice (the canary contract)

Founder-approved direction: build ONE drive's full contract end-to-end as the canary, not the
generic machinery first. Recall is chosen (live 65% churn; newly-minted contract need per Q17;
self-contained evidence). Astra's 7 must-fixes are applied *as they bite recall*; generic items
that don't affect this slice are noted deferred, not solved here.

### 10.1 The recall churn is COMPOUND (grounded, not just "missing backoff")
Baseline: recall 160 achieved / 356 abandoned (65%). Mechanism, from the code:
1. **Mis-routing.** With `drives_create_goals` on, a fired recall drive becomes a `drive_intent`
   goal. michelle's `_build_pursuit_proposal` (cognition.py) turns **every** goal — including
   recall-origin ones — into a **sandbox web-research** ActionProposal; it does not route by
   `source_ref.action`. So a goal whose real action is `recall` (`_do_recall`→`request_surface`,
   an internal nmem retrieval) is handed to the computer-use sandbox, which cannot surface nmem
   memory → flails → abandons. The internal `_do_recall` handler never runs for a recall goal.
2. **Re-seed pump.** `_build_pursuit_proposal` calls `seed_recall(obj)` on **every** pursuit
   (bridge.py:1137, mirror/idempotent but re-set each pursuit), continuously refreshing recall
   pressure regardless of whether prior recalls surfaced anything.
3. **No typed outcome.** `_do_recall` and nmem `surface_now` return a **bare bool**
   (bridge.py:2940, autonomy.py:236) conflating no-nmem / disabled-autonomy / no-query / no-match
   / raised. Nothing can distinguish "searched, nothing there" from "couldn't search."
4. **No backoff.** A dead query re-seeds and re-fires indefinitely; `resolve_on_action` mirror
   clears on any "success," and abandonment (goals.py:590) retires the goal without recording
   futility.

### 10.2 The recall contract (vertical slice)
Gated behind `NMEM_SYM_DRIVES_CONTRACT_RECALL` (requires relief_engine + recall_drive; default
off; envelope stays OFF). Pieces, smallest-first:

- **(P0, prerequisite — nmem side) typed retrieval receipt.** `surface_now`/`request_surface`
  return a `RetrievalReceipt{outcome: surfaced|no_match|unavailable, result_ids, completeness,
  corpus_revision, query_fingerprint}` instead of `bool` (legacy callers get `bool(receipt.outcome
  == surfaced)` via a shim → byte-identical off). This is the evidence contract; nothing else in
  the slice is sound without it. Distinguishes **no_match** (searched, empty — the only outcome
  that accrues backoff) from **unavailable** (no nmem / disabled / raised — admission delay only,
  never futility, preserving I5).
- **(R1) route recall to its real action.** A recall-origin need must dispatch to
  `_do_recall`/`request_surface`, NOT the sandbox. Cleanest for michelle: gate recall goal
  *creation* off (let the recall drive run its internal handler on its own schedule) OR add
  action-based routing in `_build_pursuit_proposal` (recall → an internal-surface proposal, not a
  sandbox one). Decide during spec (Q18); both keep the sandbox for novelty untouched.
- **(R2) contract identity + persisted marker.** The `recall_query` concern carries a persisted
  `Attribution{owner(normalized isolated-owner), drive=recall, action=recall,
  target=query_fingerprint (full normalized query + retrieval scope + policy version, NOT the
  200-char truncation at bridge.py:1147), source_version=corpus_revision}` and an `is_contract`
  marker. A malformed contract concern stays contract + fails closed (never silently legacy).
- **(R3) claim/lease + transition-credit settlement.** A durable claim at dispatch; settlement
  credited only on a `surfaced` receipt (a real retrieval transition), exactly-once by
  `(query_fingerprint, corpus_revision)` transition id — not by attempt delivery. no_match/
  unavailable never settle.
- **(R4) backoff ledger.** `drive_backoff` keyed `(owner, query_fingerprint, action=recall,
  corpus_revision)`; `no_match` → increment + exponential `next_retry_at`; `unavailable`/
  cancelled/abandoned → admission delay only. Consulted at **re-seed** (`seed_recall` skips a
  backed-off fingerprint — kills the pump) AND firing eligibility (a loaded in-memory projection,
  not an async query inside `aggregate()`). Reopens only on a `corpus_revision` bump (new memory
  ingested that could match). Bounded retry at expiry.
- **(R5) isolation.** The recall contract concern skips the legacy relief paths (start-credit,
  reconcile-accept, self-deception, no-handler relief, `scale_all` eviction, `resolve_target`) via
  store-boundary authorization; only R3 settlement or R4 backoff-suspend may move it.

### 10.3 Enablement + validation (envelope stays OFF)
Sub-flags land inactive → shadow → enable on michelle only. **Success = recall abandonment drops
from 65% toward the no_match-backoff floor, recall goal-creation rate falls (pump gated), and
verified recall surfacing rises** — measured against Appendix A via the rich-signals gauge +
goal-outcome queries. No other drive/producer touched; envelope off throughout.

### 10.4 Explicitly deferred (generic, not this slice)
The full Attribution/settlement machinery for OTHER drives; the typed source-transition predicate
for hypothesis/prediction/capability/coverage (Q14 table); standing-pressure API + emotion-affect
regulation (8.6/8.7); curiosity typed-target (8.5); the envelope event allowlist. These land only
after the recall slice is proven — recall reuses the *minimal* shared primitives (Attribution row,
backoff table, receipt pattern) so they generalize, but the slice does not build them out.

### 10.5 Open questions for astra (recall slice)
- **Q18:** R1 — gate recall goal-creation entirely (drive runs internal handler) vs action-route
  in build_proposal? The former is simpler + kills the sandbox mis-route outright; does anything
  depend on recall producing a durable goal?
- **Q19:** `corpus_revision` — what concretely bumps it (any LTM/skill write for the owner? a
  scoped counter?) and is a global monotonic counter cheap enough, or must it be scope-partitioned
  so an unrelated write doesn't reopen every backed-off recall query?
- **Q20:** is the RetrievalReceipt the right minimal nmem-side change, and does `_maybe_surface`
  already have the information (result count, completeness) to populate it without a deeper
  retrieval refactor?
- **Q21:** exactly-once by `(query_fingerprint, corpus_revision)` — can the same corpus_revision
  legitimately satisfy the query twice (re-ask after the results decayed from working memory)?
