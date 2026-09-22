# nmem-sym / nmem — unified findings tracker

**Single source of truth** for remediation. Merges the two independent audits:

- **Claude** — `docs/claude_findings/` ([index](claude_findings/99-index.md)). Rounds R1–R5, refs like `#1`, `R2-3`, `R3-2`, `R4-8`, `R5-4`.
- **Codex** — `docs/codex_findings/` ([index](codex_findings/99-index.md)). 51 findings, refs like `HYP-001`, `PRED-002`, `FEED-003`.

Ordered by severity, then by subsystem. Overlaps are collapsed into one row citing **both** refs. Each row carries the code location to fix and a one-line **observable signal on Michelle** so a live deployment can confirm improvement vs regression after each fix.

> Compiled 2026-09-22 by cross-reading both audits' detail docs (not just their indices). Every ref links back to a detail doc with full evidence + test guidance. **`git log` before trusting any hypothesis/schema finding** — the repo moved during the audit and two findings were corrected in place.

## How to use this file

1. Pick the top open **P1** row. Open its Claude/Codex detail doc(s) via the refs for evidence, repro, and fix/test guidance.
2. Apply the fix in the **repo** named in *Fix location* (`sym` = nmem-sym, `host` = nmem/agent_core, `core` = nmem core substrate).
3. Set **Status** → `fixing` → `fixed` (or `wontfix` / `deferred` with a note).
4. Hand the **Michelle signal** to Michelle: it is the behaviour that is present *while the bug is live*. After the fix, that signal should disappear; if it reappears later, the fix regressed.

**Status key:** `open` · `fixing` · `fixed` · `verifying` (fixed, awaiting Michelle confirmation) · `wontfix` · `deferred`
**Severity:** `P1` = incorrect learning / blocked cognition / lost cognitive state · `P2` = incomplete loop or conditional-reliability defect · `P3` = low / latent / cosmetic.
**‡** on a severity = the two audits disagreed; the higher is used and the split noted in the row.
**Repo:** `sym` nmem-sym · `host` nmem agent_core (the host that drives sym) · `core` nmem memory substrate below the host.

**Deployment fact:** nmem-sym always runs behind the nmem agent_core host, never standalone. `host`-tagged rows are dead in *production* because the host doesn't call the hook — their fix lives in the `nmem` repo, not nmem-sym.

Process - Each fix must go through a codex review and committed once codex four eyes reviewed issues have been corrected. The fixes should be committed.

---

## P1 — incorrect learning, blocked cognition, or lost cognitive state

### Interoception / self-model / affect bridge

| ID | Status | Sev | Finding | Refs (C / X) | Fix location | Michelle signal |
|----|--------|-----|---------|--------------|--------------|-----------------|
| T001 | verifying | P1 | **The flagship dead loop.** `update_cached_stats` has **zero callers**, so learned prediction-accuracy / hypothesis-hit-rate / procedure-match-rate stay frozen at 0.5 / 0.2 / 0.0 and bake a constant ~+0.175 into every valence; appraisal's secondary inputs are hard literals for the same reason. | C `#1` / `R4-1` / doc12 · X — | host (call site) + sym `interoception.py:100 update_cached_stats`, `:366 _compute_valence` | Emotional appraisal never shifts with how well she actually predicts; honesty-metric suite reads flat forever. |
| T002 | verifying | P1 | `procedure_match_rate` is **permanently 0.0** — no writer computes it, yet it feeds the emotion/competence formula at weight 0.30 as a constant 0. | C doc11 · X — | sym `interoception.py:335/407`, `procedural.py:943 procedure_stats` | Dominance/competence emotion term pinned low; interoception under-reports procedural competence regardless of skill. |
| T003 | open | P1‡ | Regulation's cognitive-control effects (`threshold_scale`/`max_hops`/`goal_simplification`) are **write-only** — mutated into `_activation_params` but the traversal reads a separate dataclass. *(sev split C:HIGH / X:P2)* | C `R2-3` / X `SELF-002` | sym `regulation.py:252 _apply_strategy`, `activation.py:322`, `bridge.py:347 _activation_params` | Under stress she reports "widening/narrowing retrieval" but recall depth/threshold never actually change. |
| T004 | open | P1 | The one wired emotion→activation broaden hook is **never fed** (`emotion=None`) and off by default, so emotion never widens the metacog gate. | C `R2-4` · X — | sym `metacog.py:418 activation_params_for`, `api.py:302` | Activation is identical regardless of her emotional state. |
| T005 | open | P1 | Regulation's scoring window **never matures** — `_last_action*` reset every call, so strategy age is always 1 and `_score_previous` never fires; regulation never learns. | C — · X `SELF-001` | sym `regulation.py:118 regulate` (167-172,193-194), `:210 _select_strategy` | Emotional-strategy rows accumulate unscored; strategy selection stuck on default-zero strengths. |
| T006 | open | P1‡ | Coarse-capability writer folds non-execution (`error` / governance-`blocked`) into `success=0.0`, minting false incompetence; the host collapses `error`/`blocked` → `status="failure"` before it even reaches sym. *(sev split C:MED / X:P1)* | C `#15` / `R4-8` · X `SELF-003` | host `actuation.py:47`, `actors/__init__.py:111`; sym `bridge.py:4223 record_action_outcome` | She "feels" incompetent at things she was blocked from ever trying; blocked/errored actions drag `mean_task_success` down. |
| T007 | open | P1 | `mean_task_success` is a **non-decaying cumulative mean** → needs ~N successes to erase N failures; recovery is arithmetically unreachable for long-weak capabilities. | C `#12` · X — | sym `capability.py:64-70 _UPSERT_SQL` | A now-succeeding capability keeps standing competence pressure for a very long time. |
| T008 | open | P1 | `self_capability_scoped` written every outcome but **never read** — no host supplies `scope_node_id` and the metacog read path is off by default. | C `#6` / `R4-1` · X — | sym `capability.py record/assess_scoped_capability`, `metacog.py:355`; host (no `scope_node_id`) | Table grows every task; per-node competence never differentiates a decision. |

### Hypothesis evaluation & generation

| ID | Status | Sev | Finding | Refs (C / X) | Fix location | Michelle signal |
|----|--------|-----|---------|--------------|--------------|-----------------|
| T009 | open | P1‡ | **Hypotheses become their own grounding evidence** — journal→LTM dual-write feeds speculations back as confirmations with no provenance filter. *(sev split C: logged as observation / X:P1)* | C obs (config.py:214) · X `HYP-001` | sym `hypothesis.py:1614 _check_ltm_observation`, `bridge.py:6987`; core `consolidation.py:847` | Beliefs "grounded" on her own prior hypotheses; self-confirmation rate ~90%+. |
| T010 | open | P1 | Exact-type edge tests can **never reach** the default 3-evidence threshold (one edge id, deduped). | C — · X `HYP-005` | sym `hypothesis.py:1729`; `schema.sql:105`, `graph.py:120` | A correctly, repeatedly observed exact relationship stays speculative indefinitely. |
| T011 | open | P1 | Negative evidence tagged for one hypothesis **refutes other** topically-similar hypotheses. | C — · X `HYP-006` | sym `hypothesis.py:1686` (+LLM `:1535`), `api.py:983` | Refuting "X lowers Y" also disputes the correct competitor "X raises Y". |
| T012 | open | P1 | A single grounding pass can **re-ground a competitor it just superseded** (stale in-batch snapshots). | C — · X `HYP-007` | sym `hypothesis.py:1181 auto_ground_hypotheses`, `:1029 update_hypothesis_status` | Two mutually-competing beliefs both end `grounded`; `superseded_by` disagrees with status. |
| T013 | open | P1 | Path hypotheses collect **all incoming edges** of path nodes, including off-path ones (also affects predictions). | C — · X `HYP-009` | sym `hypothesis.py:575 find_novel_paths` | The hypothesis edge sequence doesn't match its node sequence; unrelated edges get reinforced/weakened. |
| T014 | open | P1 | **Compatible** (non-exclusive) claims are treated as competitors and superseded on node overlap. | C — · X `HYP-010` | sym `hypothesis.py:3900 detect_competitors`, `supersede_competitors` | Grounding one true claim silently removes another compatible true claim over the same nodes. |
| T015 | open | P1 | A single `posterior` column **can't represent overlapping/non-transitive competitor sets** → order-dependent probabilities and experiment ordering. | C — · X `HYP-011` | sym `hypothesis.py:3770` (norm) → `:3830` (selection) | Competitor probabilities and next-experiment picks change with update order; a set can sum ≠ 1. |

### Prediction & world model

| ID | Status | Sev | Finding | Refs (C / X) | Fix location | Michelle signal |
|----|--------|-----|---------|--------------|--------------|-----------------|
| T016 | open | P1‡ | Explicit LLM **"refuted" verdict silently downgraded to `expired`** with no LTD — refute/expire is re-derived from action embedding-sim + age, and `apply_ltd` sits inside the `action_mentioned>0` branch. *(sev split C:MED / X:P1)* | C `#9` · X `PRED-001` | sym `prediction.py:1531-1536`, `:1604-1699 ground_predictions`, `:1657 apply_ltd` | Judge-refuted predictions land as `expired`, no `prediction.failed`, no LTD; the wrong causal path is never corrected. |
| T017 | open | P1 | **Age fallback overrides future explicit deadlines** — the age arm is OR'd in with no `expected_by IS NULL` guard, so slow effects expire before their own deadline. | C — · X `PRED-002` | sym `prediction.py:1605-1616`, `config.py:1055`, `:971-977` | A prediction due at 96h can expire/LTD at 49h; slow causal effects penalized early. |
| T018 | open | P1 | Interventional `do()` activation **removes the intervened seed's own downstream effects** (leaves it in `activated`, drops it from frontier); incoming-edge query isn't even restricted to causal edges. | C — · X `PRED-003` | sym `activation.py:261-271`, `:295-297` | `predict_causal(mode="do")` omits the very effect of the proposed intervention; action comparisons misleading. |
| T019 | verifying | P1‡ | **World model is write-only** — `predict_transition`/`predict_next_state` have zero in-repo consumers while `symbol_transitions` fills by default; writer/reader also omit `agent_id` (all owners share one partition). *(sev split C:HIGH / X:P2)* | C `R2-5` · X `WORLD-001` | sym `bridge.py:4360 predict_transition` → `world_model.py:95-112` | Action selection never changes after repeated verified outcomes; `capabilities.py` overstates "Learn P(S′\|S,A)". |

### Graph extraction / procedural / episodic / structural learning

| ID | Status | Sev | Finding | Refs (C / X) | Fix location | Michelle signal |
|----|--------|-----|---------|--------------|--------------|-----------------|
| T020 | open | P1 | **Transient extraction failure** (`[],[]` from an LLM outage/parse error) is marked as completed extraction → source memory permanently skipped in the normal sweep. | C — · X `GRAPH-001` | sym `extract.py:678-718, 985-992, 1128-1135` | A memory ingested during an outage is never re-extracted; a permanent knowledge/causal-link hole. |
| T021 | open | P1 | **Cached existing nodes never receive new source evidence** (upsert only on cache miss) → provenance/groundedness frozen at first source. | C — · X `GRAPH-002` | sym `extract.py:999-1063`, `graph.py:80-85` | Frequently-mentioned entities keep original-source-only provenance; groundedness-weighted recall underweights them. |
| T022 | open | P1 | Node-id cache lacks `WHERE NOT archived` / alias resolution → new knowledge **reconnects to archived (merged-away) nodes**. | C — · X `GRAPH-003` | sym `extract.py:1000`, `cluster.py:164`, `activation.py:115/159/178` | After an entity merge, new facts attach to the dead node → invisible to activation; knowledge silently lost. |
| T023 | open | P1 | **Real activation traces cannot compile procedures** — the collector drops `node_type`, the compiler requires it → empty sequences; no new procedure ever compiles from live reasoning. | C — · X `PROC-001` | sym `procedural.py:226-282`, `self_model_types.py:12`, `api.py:338` | Skill library stagnant; only seeded procedures ever exist. |
| T024 | open | P1 | **Repeated compilation re-counts old traces as new trials/successes** (window re-read, no per-source attribution). | C — · X `PROC-002` | sym `procedural.py:582-612 _promote_to_procedure` | Procedure reliability/trials inflate purely from dream frequency, not new experience. |
| T025 | verifying | P1 | **Myelination is a one-way ratchet** — the failure branch never clears `myelinated`, and retrieval sorts `myelinated DESC` first, so a skill gone bad stays pinned atop retrieval. | C `R2-1` · X — | sym `procedural.py:928-936 reinforce_procedure`, sort `:785` | She stubbornly re-uses a once-reliable habit that now consistently fails. |
| T026 | verifying | P1 | **LTP/LTD reinforcement is decoupled from retrieval ranking** (never ordered by `ltp/ltd_score`; incl. nmem `reinforce_skill`) — only the separate A2 reward EWMA moves order. | C `R2-2` · X — | sym `procedural.py:71/785`; core `skills.py:422` | Explicitly reinforcing/penalizing a skill changes nothing retrievable unless myelination flips. |
| T027 | open | P1‡ | **Consolidation ledger** (`symbol_consolidated_patterns`) written nightly, **no production reader** consumes it before acting. *(sev split C:HIGH / X:P2)* | C `#2` · X `EPISODE-001` | sym `consolidation.py:241 fetch_patterns`, `:280 lookup_pattern` | She repeats the same losing strategy for a given (action, goal) forever despite nightly "distills failures". |
| T028 | verifying | P1 | **Consolidation ignores episode ownership** (shared DB) — claims all agents' episodes, attributes the batch to the caller. | C — · X `EPISODE-002` | sym `consolidation.py:78-85, 187` | On a shared DB one agent's consolidation swallows another's opposite-outcome episodes. |
| T029 | open | P1 | **Schema support inflates every cycle** — `promote_patterns` adds the full candidate count on conflict; refuted sources never subtract. | C — · X `STRUCT-001` | sym `schema_induction.py:223 promote_patterns` | Schema "support" climbs nightly with no new evidence; schema-gating fires on inflated corroboration. |

### Goals / planning / failure adaptation

| ID | Status | Sev | Finding | Refs (C / X) | Fix location | Michelle signal |
|----|--------|-----|---------|--------------|--------------|-----------------|
| T030 | open | P1 | `decompose_goal` dedup path can **resurrect a terminal goal** (flips it back to `pursuing`) and steal another parent's child (no `parent_id` scoping). | C `#4` · X — | sym `goals.py:238-258 _find_duplicate_goal`, `:501-525 decompose_goal` | A failed/achieved/abandoned goal flips back to `pursuing`; a sub-goal counts toward the wrong parent. |
| T031 | open | P1 | Finding a matching procedure marks a decomposed child **`pursuing` with no executor**, hiding it from both actionable and planning queues. | C — · X `GOAL-001` | sym `goals.py:512-526 find_matching_procedures` | A child with a known procedure sits `pursuing` forever, never run; having a procedure makes it *less* actionable. |
| T032 | open | P1 | Decomposition runs **outgoing** causal activation, so downstream consequences become "Establish:" prerequisites and an observed effect can spuriously complete the parent. | C — · X `GOAL-002` | sym `goals.py:466-506` decompose, `:579-582 update_goal_progress` | Parent marked achieved from an observed effect reached by another cause, without the enabling action. |
| T033 | open | P1‡ | Plan steps are written & validated but **never executed** — the host pursues the objective, not the bound steps; `goal_plan_steps.state` read by nothing. *(sev split C:MED / X:P1, conditional on planned-pursuit enabled)* | C `#7` · X `PLAN-001` | sym `planning.py:549-564 try_plan_goal`; host `goal_store.py:84-98`, `runtime.py:746-756` | `goal_plans` stay `accepted`, steps `pending` forever; interoception's steps-`done` count is permanently 0. |
| T034 | open | P1 | Wrong-strategy remedy reopens goals to **`(pending, assessing)` — a state no path advances** (decompose needs `plan_state='none'`; assess needs active/decomposed/pursuing). | C `#5` · X — | sym `remedy.py:134-147`; `goals.py` selectors 820/1171/1315 | Reopened goals park permanently: never re-planned, pursued, or abandoned. |
| T035 | verifying | P1 | **Failure-memory owner-scope write≠read split** — raw write uses `agent_id=''` while distillation/recall/`_surface_analogous_failures` use `effective_owner()`; `symbol_failures` is also absent from `owner_normalize._TABLES`. | C `R3-2` / `R3-7` / `R5-5` · X — | sym `failures.py:48/68/187`, `bridge.py:4460/7405`; core `owner_normalize.py:31` | Even isolated Michelle never folds her `''` rows to owner; distilled lessons never reach recall; hive failures leak. |
| T036 | open | P1 | **Reopened-goal lesson stash is write-only** — `source_ref.postmortem` rule fields are never read by `try_plan_goal`/`plan_goal_llm`, so the remedy loop retries the same failed strategy. | C `R3-3` · X 010 note | sym `remedy.py:139-154 _retry_differently`, `planning.py:398-531` | Reopened goals are re-planned without their attached lesson. |
| T037 | open | P1 | Undistilled failures processed newest-first but the upsert **overwrites distilled fields unconditionally** (no episode-time guard) → older diagnoses clobber newer lessons. | C — · X `FAIL-001` | sym `postmortem.py:73` selection, `failures.py:62` upsert | An already-fixed prerequisite is re-diagnosed; a remedy addresses a satisfied cause. |

### Drives / concerns / scheduling (persistence & shared-DB)

| ID | Status | Sev | Finding | Refs (C / X) | Fix location | Michelle signal |
|----|--------|-----|---------|--------------|--------------|-----------------|
| T038 | open | P1‡ | `scale_all`/`decay_all` evict at floor **without the `is_contract` guard** that `relieve`/`resolve`/`_enforce_cap` honor → a contract concern can silently vanish. *(sev split C:MED / X:P1)* | C `R2-12` · X `DRIVE-003` | sym `concerns.py:343 scale_all`, `:511 decay_all` | A recall/competence contract concern disappears at floor without authorized settlement. |
| T039 | open | P1 | **Concern persistence crosses owner boundaries** on a shared DB (no owner in the identity/PK; flush prunes rows absent from the local store). | C — · X `DRIVE-001` | sym `bridge.py:2786 load`/`:2848 flush`, `concerns.py:35 identity` | Agent A's flush deletes agent B's concerns; A reloads B's concerns as its own. |
| T040 | open | P1 | **Restart re-applies already-accounted decay** (subtracts `now − last_reinforced` even for pressure saved just before restart; flush stores no snapshot timestamp). | C — · X `DRIVE-002` | sym `bridge.py:2819-2832 load` | Frequent restarts erase still-actionable concerns faster than wall-clock warrants. |
| T041 | open | P1 | Dreamstate **early-exits on zero budget / no exploration targets before running surfacing outcome-credit**, so earned feedback never updates edges. | C — · X `SCHED-001` | sym `dreamstate.py:800 _run_cycle` vs `:1044` | On a young/low-groundedness graph, completed-work feedback never lands; learning stalls. |
| T042 | open | P1 | **Contributor failures get no scheduled postmortem** (shared graph) — non-keeper early-returns; keeper distillation reads only its own owner's episodes. | C — · X `SCHED-002` | sym `bridge.py:6746 _do_dreamstate`, `:6824 _run_postmortem_distillation` | On a shared graph a non-keeper's failures are never diagnosed/remedied. |

### Relational / comms / feedback writeback (host wiring)

| ID | Status | Sev | Finding | Refs (C / X) | Fix location | Michelle signal |
|----|--------|-----|---------|--------------|--------------|-----------------|
| T043 | open | P1 | Deference producer `record_approval_interaction` has **no host caller** → `self_defers_to` never grounds; authority-weighted obligations run on stranger defaults forever. | C `#18` · X — | host caller missing; sym `bridge.py:3101`, consumer `obligation_extraction.py:207` | She treats long-known authorities exactly like strangers when weighting obligations. |
| T044 | open | P1‡ | Host **bypasses sym's `dispatch_pending_utterances`** entirely (own SQL delivery) → worth-gate, `present_now`, compose-at-delivery, and the `social` producer are all dead. *(seen twice; C doc08 MED / C doc25 HIGH)* | C `#19` / `R4-3` · X — | sym `dispatch.py dispatch_pending` (0 callers); host `comms.py:290` | Utterance ordering ignores learned worth/interrupt-cost; `self_relates_to` never accrues from her outreach. |
| T045 | open | P1 | **comms-value EWMA is trained but never read** on the host path (only the bypassed `dispatch.py` reads it). | C `R4-4` · X — | sym `bridge.py:1017 record_comms_response`; host `comms.py:294` | Being ignored vs answered never changes which utterance she delivers next. |
| T046 | open | P1 | **Recipients are never registered** → `present_now` is structurally always false; sym's delivery path couldn't deliver even if wired. | C `R4-5` · X — | sym `recipients.py:81 present_now` (no setter caller) | (Latent) every utterance would be dropped as "no recipient present" if routed through sym. |
| T047 | open | P1 | **Conversation/converse turns are never graded** — `record_surfacing_outcome` fires only on goal/action turns, so chat ledger rows stay `outcome=NULL` and surfacing-echo plasticity is dark for chat-first agents. | C `R4-2` / `R3-5` · X — | host `actuation.py:74` sole caller; `chat.py:331` leaves outcome NULL | Hypotheses surfaced into conversation never strengthen/weaken from how the chat went. |
| T048 | open | P1 | Empty attribution (`used_ids=[]`) is truthiness-tested, so a **fully-unused surface receives full credit** on every surfaced edge. | C — · X `FEED-001` | sym `surfacing_echo.py:157`, `plasticity.py:227 credit_surfacing` | Hypotheses that contributed nothing to an answer get strengthened as if used. |
| T049 | open | P1 | **Outcome credit and its completion marker are not atomic** — rows read unclaimed, edge updates swallow exceptions, stamped afterward → partial/duplicate credit. | C — · X `FEED-002` | sym `plasticity.py:182 credit_surfacing`, `:58 apply_ltp/ltd` | A failed edge update is still stamped complete; concurrent readers double-apply feedback. |
| T050 | open | P1 | Default proposal id `pursue:{gid}` is **reused across retries** while scoped competence dedups per id → improvement across attempts at one goal is never learned. | C — · X `FEED-003` | host `proposal.py:99`; sym `bridge.py:4240` | A goal she fails then succeeds at records only the first attempt; retries look like duplicates. |
| T051 | open | P1 | Drive discharge carries only the drive **name**, so a completed goal relieves whichever concern is now top-pressure, not the one whose work actually finished. | C — · X `FEED-004` | sym `goals.py:403`, `drives.py:685 discharge`; host `actuation.py:94` | Finishing work for concern A relieves concern B and leaves A guarded/unresolved. |

### nmem core substrate (skills / commitments / hive)

| ID | Status | Sev | Finding | Refs (C / X) | Fix location | Michelle signal |
|----|--------|-----|---------|--------------|--------------|-----------------|
| T052 | verifying | P1 | **Skills `find()` ranks by attempts + cosine, never success/salience** — a 0/10 skill outranks a 1/1; the `salience` column is never in `ORDER BY`; decay can retire one-offs but never demote a bad skill. | C `R5-2` · X — | core `skills.py:305 find`, `:493` | She keeps surfacing a skill that always fails ("reliability: 0/10" printed, still ranked first). |
| T053 | open | P1 | The **autonomous act→learn loop never reinforces** (only manual MCP / dedup); `reinforce()` also overwrites `worked` with the last outcome, making a failed skill retirement-exempt forever. | C `R5-3` / `R4-9` · X — | core `autonomy.py:180`, `skills.py:395/490/422` | Every auto-captured skill sits at 1/1 forever; a proven skill flips to `worked=false` on one bad run yet is never retired. |
| T054 | open | P1 | **Chat commitment extraction is default-OFF**, so no commitments are ever extracted from chat — root cause of the empty commitment store / starved relational lane. | C `R5-1` · X — | core `obligation_extraction.py:84 enabled`, `chat.py:358` | The relational "remember and return" lane produces 0 threads. |
| T055 | verifying | P1 | **Hive concern-persistence prune is globally unscoped** and `concern_key` has no owner component → each agent's flush deletes every other agent's concerns; keys collide across agents. | C `R5-4` · X — | sym `bridge.py:2890 _maybe_flush_concerns`; core `concerns.py:64 concern_key` | In a hive, agent A's flush wipes agent B's concerns; shared-node concern rows reassign to the last writer. |
| T056 | open | P1(scope) | `CognitiveEngine` deja-vu / counterfactual **delegation layer is dead code** (zero callers) — the "learn from a similar past delegation" loop never runs. | C `R5-8` · X — | core `cognitive.py:86/181` | Counterfactuals never generated; she never learns from a similar past delegation. |
| T057 | open | P1(code)/MED(impact) | Core `ltm.save()` has **no `metadata` param/column** but sym calls it with `metadata=` → `TypeError`; the raw-SQL fallback then bypasses `ltm.saved`, so evidence rows skip sym extraction. | C `R5-6` · X — | core `tiers/ltm.py:51 LTMTier.save`; sym `api.py:985`, `:707 _ltm_fallback_insert` | Hypothesis-evidence mem-path throws; evidence/outcome rows never trigger graph extraction. |

---

## P2 — incomplete loops & conditional-reliability / compute defects

| ID | Status | Sev | Finding | Refs (C / X) | Fix location | Michelle signal |
|----|--------|-----|---------|--------------|--------------|-----------------|
| T058 | open | P2 | Grounded beliefs never acquire fresh refutation → **temporal lapse / regime-change revalidation is structurally dead** (`auto_ground_hypotheses` fetches speculative-only). | C `#3` / `R3-1` · X `HYP-003` | sym `hypothesis.py:1076 lapse_hypotheses_no_longer_holding` | A belief true-then-false stays `grounded` forever; zero `lapsed_regime_change` closures ever. |
| T059 | open | P2 | On the **successful LLM-judge branch the explicit refuting observation is never searched** (early return before counterexample search). | C — · X `HYP-002` | sym `hypothesis.py:1789-1798`, `:1606` | A counterexample outside the confirming query never refutes the belief. |
| T060 | open | P2 | The accepted `prediction_outcome` **watcher does nothing** — returns no evidence immediately, so the hypothesis never earns a verdict. | C — · X `HYP-004` | sym `hypothesis.py:1574 _check_via_predicate` | A `prediction_outcome` hypothesis is "checked" yet stays speculative. |
| T061 | open | P2 | Retried explicit confirm/refute **reapplies LTP/LTD each call** — reinforcement is not idempotent per verdict. | C — · X `HYP-008` | sym `api.py:898/924`, `plasticity.py:57` | A transport retry strengthens/weakens a path multiple times from one verdict. |
| T062 | open | P2 | Diffuse verification **selects a claim but only spawns more explanations**, never tests the selected claim. | C — · X `HYP-012` | sym `bridge.py:5983 _do_verification(target=None)` | Uncertainty verification burns compute on alternatives while the chosen claim stays unevaluated. |
| T063 | open | P2 | An unfalsifiable speculation's uncertainty-concern **can never reach a terminal state** (default config; give-up off, horizon unbuilt). Set `uncertainty_giveup_attempts` ~5-10. | C `#8` · X — | sym `config.py:356`; `_retire_unfalsifiable` | Uncertainty drive pinned at max pressure; the same dead goal re-minted repeatedly. |
| T064 | open | P2 | Re-extraction resets edge `weight` to `GREATEST(existing, confidence)`, **erasing LTD-learned weakness**; groundedness/source counts not idempotent. | C — · X `GRAPH-004` | sym `graph.py:122`, `plasticity.py:122-131` | Re-reading an old memory restores an edge weight that negative outcomes had lowered. |
| T065 | open | P2 | Consolidated experience **has readers but no checked-in decision caller** — aggregate outcomes never change a decision. *(fix after T028 ownership)* | C — · X `EPISODE-001` | sym `consolidation.py` readers | Outcome history is queried but never alters a proposal choice. |
| T066 | open | P2 | Gap detection only inspects the **first & last edge** → false gaps in ≥3-edge schemas → misdirected exploration & spurious novelty. | C — · X `STRUCT-002` | sym `schema_induction.py:305-331` | False structural gaps reported for complete longer chains. |
| T067 | open | P2 | **Every analogy pass re-stores the same pairs** (unconditional insert, no unique key) and re-emits `analogy.found`. | C `#14`-adjacent · X `STRUCT-003` | sym `analogy.py:261, 380-404` | Same analogy pair re-stored each cycle → artificial novelty; duplicates crowd the 5 surface slots. |
| T068 | open | P2 | Analogies **never transition candidate→confirmed**, so the retention TTL deletes every analogy (`confirmed_analogies` structurally 0; gated off by default). | C `#14` · X — | sym `dreamstate.py:353` retention; `analogy.py` status | No accumulating analogy library; analogies surface then all age out. |
| T069 | open | P2 | 2 of 3 advertised schema uses unimplemented — **no prediction-confidence boost; gap list discarded** (only the count survives). | C `#13` · X — | sym `schema_induction.py:430`, `:280 find_schema_gaps` | Schemas promote but never sharpen prediction confidence; exploration seeded only by vague gap-pressure. |
| T070 | open | P2 | `resolve_goal` has **no prior-status/attempt guard** → a repeated terminal transition **rewards the same procedures twice** (parent propagation revisits terminal ancestors). | C — · X `GOAL-003` | sym `goals.py:616-630 resolve`, `:645-660 _reward_goal_procedures` | Procedure trial/reward EWMA inflates from one achievement, skewing retrieval ranking. |
| T071 | open | P2 | A parent with **any failed/abandoned sub-goal can never auto-achieve** (progress credits only `achieved`). | C `#16` · X — | sym `goals.py:565-566 update_goal_progress` | Parent lingers `decomposed`, re-impasses, exits only via stale-abandon. |
| T072 | open | P2 | **Goal-runaway backlog** (225 dup + 368 pending) is drained by no code; dedup only suppresses new mints. | C `#17` · X — | sym `goals.py` dedup; no bulk-delete in migrations ≤035 | Large stale `symbol_goals` backlog persists; duplicates bleed down only slowly. |
| T073 | open | P2 | `distill_failures` marks the episode **processed even when the remedy returns `error`**, dropping it from future selection. | C — · X `FAIL-002` | sym `postmortem.py:252`, `remedy.py:64 apply_remedy` | After a transient remedy failure the goal is unchanged yet the episode is retired and never retried. |
| T074 | open | P2 | Failed first concern load leaves `_concerns_loaded=True`, so a later successful **flush prunes the durable snapshot**. | C — · X `DRIVE-004` | sym `bridge.py:2796-2810 load` | A transient startup read failure followed by recovery wipes the persisted concern snapshot. |
| T075 | open | P2 | Competence discharge is keyed on the original weak capability, but the remedy produces a workaround/acquisition that **never re-attempts it** — recovery is incidental, not caused. | C `#11` · X — | sym `bridge.py:1713 discharge`, `remedy.py:416-450` | Competence pressure lingers after "remediation" unless she independently re-tries the weak action. |
| T076 | open | P2 | 3-layer **appraisal never influences the emotion category** — `_classify` reads only the 5 raw dimensions. | C `R2-6` · X — | sym `appraisal.py:225/316 _classify` | Same arousal always maps to the same emotion regardless of appraised context. |
| T077 | open | P2 | `drive_pressure_mean` (scale 0–3) fed **unnormalized** into arousal → saturation/pinning. | C `R2-7` · X — | sym `interoception.py:352 _compute_arousal`, `config.py:728` | A pressured Michelle pins arousal at max; arousal loses resolution (same class as the fixed `dead_end_rate`). |
| T078 | open | P2 | **Uncertainty backoff is durably written but never re-read** — `suspended_until` absent from row (de)serialization; suspension lost on restart. | C `R2-13` · X — | sym `bridge.py:6112 _settle_uncertainty_backoff`, `concerns.py:166-196` | After restart the uncertainty concern re-fires `verify` (LLM cost) once, then re-suspends. |
| T079 | open | P2 | **Magnitude-scaled temporal pressure is computed then discarded**; `drives.on_event` injects flat `EVENT_PRESSURE_MAP` constants — urgency doesn't scale with lateness. | C `R2-8` · X — | sym `temporal.py:197-205/341-350`, `drive_registry.py:465/504/540` | A 1-second-overdue and a 3-day-overdue item inject identical pressure. |
| T080 | open | P2 | **3 of 5 temporal signals** (`silence`/`knowledge_stale`/`processing_backlog`) carry no object-bound spec, so no handler acts — diffuse pressure with no actuator. | C `R2-9` · X — | sym `bridge.py:5908-5924` | Novelty/coherence/competence pressure rises but nothing re-activates stale nodes or drains backlog. |
| T081 | open | P2 | Explicit prediction-grounding API (`observe_outcome`/`confirm_prediction`/`refute_prediction`) is **entirely dead** — predictions resolve only via the dreamstate scan. | C `R2-10` · X — | sym `api.py` (see doc 15) | No host-driven prediction grading; all resolution is offline. |
| T082 | open | P2 | Host plasticity hooks `report_useful`/`report_unused` are **dead** — the host-driven LTP/LTD path is never closed. | C `R2-11` · X — | sym `api.py` / host (see doc 15) | Explicit "that was/ wasn't useful" never reaches edge plasticity. |
| T083 | open | P2 | Concurrent `note_thread`/`resolve_thread` do **read-modify-write on the `open_threads` JSON array with no lock/version** → follow-ups silently lost; `resolve_thread` ignores persistence failure. | C — · X `REL-001` | sym `relationships.py:514 note_thread`, `:714 resolve_thread` | An outstanding social commitment silently vanishes (or a resolved thread reopens) under concurrent events. |
| T084 | open | P2 | Dispatch selects oldest `LIMIT` rows **before checking recipient presence/worth**, so an undeliverable/low-worth prefix **blocks ready messages** (no fairness/progress). | C — · X `COMMS-001` | sym `dispatch.py:132` | A message to an absent recipient at the queue head starves a deliverable message behind it. |
| T085 | open | P2 | Dispatch reads pending rows **without a claim/lease**, then marks delivered — a mark failure or concurrent dispatch **re-delivers** the same utterance. | C — · X `COMMS-002` | sym `dispatch.py:132-235` | Duplicate outreach sent; also pollutes response attribution and learned comms value. |
| T086 | open | P2 | Emotion's reported **retrieval adjustments have no retrieval consumer** (companion of T003/T004). *(Bound/reset params when wiring.)* | C `SELF-002`-adjacent · X `SELF-002` | sym `regulation.py`/`activation.py` | Reported depth/threshold changes never affect actual reasoning. |
| T087 | open | P2 | **Voice-delivered `communicate` ASK/TELL never discharges its drive** (reciprocation callback armed only for `relate`); relate discharge itself is behind a default-off flag. | C `R4-10` · X — | host `voice_sink.py:133`, `comms.py:143`; sym `bridge.py:1045` | After speaking a business ASK/TELL she keeps re-raising the same communicate pressure. |
| T088 | open | P2 | **Metacog directive computes 5+ levers; host actuates only `reasoning_effort`** — and that maps only for the Qwen family, so on Claude/Opus it's a silent no-op (metacog doubly inert). | C `#10` / `R4-6` · X — | sym `bridge.py control_recommendations`; host `chat.py:492`, `backend.py:129/256` | `model_tier`/`retrieval`/`defer`/`seek_corroboration`/`invoke_specialist` never change behaviour; on Opus even effort is inert. |
| T089 | open | P2 | **Grounding-LOSS transition silently dropped on gradual decay** — `confirmed→promoted-band` erases the "confirmed" memory, so the `<REVOKE` branch never fires. | C `R3-4` · X — | sym doc 20 (embedding-sensory-interoception-sql) | The "grounding lost" percept rarely triggers; a decayed belief isn't noticed as lost. |
| T090 | open | P2 | Reconciler scan `ORDER BY confidence DESC LIMIT 512` **truncates exactly the low-confidence clusters that revoke** — on >512-cluster stores their loss is never observed. | C `R3-6` · X — | sym doc 20 | On a large store, low-confidence belief loss is never surfaced. |
| T091 | open | P2 | The single **drive-tick task runs handlers inline incl. LLM calls** (verify/extract/remedy) — a slow handler stalls all homeostatic maintenance for its duration. | C `R3-8` · X — | sym doc 17 (concurrency) | Obligation deadlines / decay / temporal sweeps freeze while a slow LLM handler runs. |
| T092 | open | P2 | Active relational actuator **truncates enrichment to `attend_k`=16 even with zero relational signal**, re-ranking by base salience — contradicts the "inert until beliefs form" claim. | C `R3-9` · X — | sym `bridge.py:7530 _apply_relational_attention` | On ordinary turns enrichment silently drops to 16 salience-ranked nodes for no relational reason. |
| T093 | open | P2 | `memory_hypothesis_explain` returns **double-encoded JSON** for every JSONB field (bare `dict(row)`; pool has no jsonb codec) — lineage fields reach the agent as strings. | C `R3-10` · X — | sym doc 21 (mcp-viz-status-surfacing) | Hypothesis-lineage explain output is unparseable strings, not structured fields. |
| T094 | open | P2 | Delegation producer `record_delegation_outcome` **never fed / never records who delivered** → `self_collaborates_with` edges never form; peer reputation earned but never spent. | C `#20` / `R5-12` · X — | sym `bridge.py:3250`; core (peer path) | Her "My world" narrative never mentions collaborators even after repeated joint work. |
| T095 | verifying | P2 | **Salience decays every cycle but recall ranking ignores it** by default (`salience_rank_weight=0`); importance never enters the relevance score. | C `R5-7` · X — | core `search.py:159`, `consolidation.py:2078` | The decay loop runs every cycle and changes nothing about what surfaces. |
| T096 | open | P2 | **Trust is landed but never spent** — the agent-trust tiebreaker can't fire under default (all 0.5) and `learned_trust` is off; belief revision's trust axis is dormant. | C `R5-9` · X — | core `conflicts.py:553/620` | Conflicts always resolve by recency; "who to believe" is never learned. |
| T097 | open | P2 | Entity-tier conflict resolution writes `superseded`, but `EntityMemory.search` has **no status filter** — a superseded entity belief keeps surfacing. | C `R5-10` · X — | core `conflicts.py:601`, `tiers/entity.py:311` | A corrected entity belief keeps resurfacing in recall. |
| T098 | verifying | P2 | Skills dedup/coalescing **ignores `agent_id` while `find()` enforces it** → cross-agent skill contamination (third owner-scope split). | C `R5-11` · X — | core `skills.py:695 _find_by_canonical_key` | In a shared/hive DB, agent A's record coalesces into agent B's skill. |
| T099 | open | P2 | Chat commitment cue pre-filter requires **both a request AND a deadline cue**, and the bootstrap is wired to the wrong producer (breach-bearing obligations, not casual threads; the correct `note_self_undertaking` is also default-off). | C `R5-1`(parts b/c) · X — | core `obligation_extraction.py:94`, `commitments.py:245`, `self_undertaking.py:154` | Even with extraction on, "I'll get back to you" never becomes a thread. |
| T100 | open | P2 | Two parallel bridge wirings (`AgentRuntime` vs `wire_into_mcp`) enable **different loop sets**; an MCP-only deploy silently loses comms/continuity/metacog/prediction/goal-lifecycle; the goal-lifecycle cutover needs two switches to flip together or `impasse_cycles` double-increments. | C `R4-11` / doc22 · X — | host `runtime.py:474/954`; sym `mcp_integration.wire_into_mcp` | Feature set silently depends on entrypoint; a half-enabled cutover escalates/abandons goals at 2×. |
| T101 | open | P2 | All chat-time graph enrichment (C1–C9) is gated behind the **instrumentation flag** `surfacing_ledger_enabled` rather than a value flag — disabling "measurement" blinds live-chat cognition. | C `R4-7` · X — | host `chat.py:165 _assemble_grounded_system` → `augment_search` | Turning off instrumentation silently removes all grounded context from the prompt. |
| T102 | open | P2 | Host drive loop is a fixed `sleep(tick)` poll; event-wake cadence and `min_maintenance_interval` cap are unused. | C doc22 · X — | host `runtime.py:929 _drive_loop` | Homeostatic latency is coarse at large `drive_tick_seconds`; drives never wake early on projected pressure. |
| T103 | open | P2 | Gain-budget `run_times` appended only on the measured-conflict branch → **generation cost denominator undercounts real runs** (cold-start/first-insert omitted). | C — · X `SCHED-003` | sym `gain_budget.py:132/187-210/279` | Value-per-run overstated → expensive generation prolonged. |
| T104 | open | P2 | **Diminishing-return multiplier applied twice** (budget pre-multiplied, then again in target selection) → learning throttles quadratically. | C — · X `SCHED-004` | sym `dreamstate.py` effective_budget + `:99 select_exploration_targets` | Budget 16 × 0.5 yields 4 exploration targets instead of the intended 8. |

---

## P3 — low / latent / cosmetic (checklist)

Grouped; each has a code pointer. Check off opportunistically or when touching the file.

**Hypothesis / prediction**
- [ ] `L01` Verdict-yield → generation throttle wired but gated off (`dreamstate_gain_yield_from_verdicts=False`) — generation volume unbounded by learning yield. `dreamstate.py:553`. C doc03.
- [ ] `L02` `PredictionPlugin.setup()` schema (`PREDICTIONS_SCHEMA`) omits `expected_by`; only migration 005 adds it → fresh-DB `setup()` path silently swallows every INSERT. `prediction.py:224-265`. C doc04.
- [ ] `L03` `PredictionPlugin.prediction_stats()` diagnostic has zero consumers. `prediction.py:1027`. C doc04.
- [ ] `L04` LLM `causal_reasoning.adjusted_outcomes` never applied (stored before reasoning; no consumer). `prediction.py:777-789`. X PRED-003 note.
- [ ] `L05` Silence pressure ratchets uncertainty (+0.1) with no `silence_ended` recovery feed. `drive_registry.py:503`. C doc13.
- [ ] `L06` Temporal T2/T3/T4 checks self-disable silently on schema drift (`except: return`). `temporal.py:180/252/293/333`. C doc13.
- [ ] `L07` `outcome.surprising` → utterance loop doubly-gated off by default. `config.py:441`, `episodes.py:170`. C doc13.
- [ ] `L08` MCP status docs omit `unfalsified`; dead API wrappers. C doc15.

**Graph / procedural / structural**
- [ ] `L09` Schema `instance_ids` LIMIT-100 is a no-op (LIMIT on single-row aggregate); JSONB grows unbounded. `schema_induction.py:228-236`. C `#46` / X STRUCT-001 aside.
- [ ] `L10` Schema pattern corruption when a path edge was deleted (edge-type list shortens, node-type list preserved → misaligned key). `schema_induction.py:177`. C `#53`.
- [ ] `L11` `edge_type_sequence == node_type_sequence` — the "edge pattern" abstraction is a fiction; surfaced "edge type sequence" is mislabeled node types. `procedural.py:242-282`. C `#48` / X PROC-001 note.
- [ ] `L12` Compile-time "confidence" gate is actually path-diversity, not correctness. `procedural.py:217/573`. C `#57`.
- [ ] `L13` Reliability can render >100% (success/trial incremented on two paths, no invariant). `procedural.py:594/684`. C doc11.
- [ ] `L14` `superseded`/`retired` procedure statuses are write-only (outcome silently dropped). `procedural.py:755`. C doc11.
- [ ] `L15` `min_seed_similarity` gated against groundedness-boosted score, not raw cosine. `activation.py:133/239`. C doc10.
- [ ] `L16` Symbolic edges get no passive/time-decay LTD (docstring promises it) → monotonic-upward weight bias over months. `plasticity.py:1-8/24`. C doc10.
- [ ] `L17` Activation values unbounded above 1.0 (informational). `activation.py:243`. C doc10.

**Drives / concerns / self-model**
- [ ] `L18` `concern_signals()` doesn't exclude suspended concerns → backed-off targets still drive the metacog uncertainty reading. `concerns.py:352`. C doc14.
- [ ] `L19` Gain-budget SKIP path blends yield with no replace-vs-blend guard. `gain_budget.py:218-232`. C doc14.
- [ ] `L20` Discharge-success EWMA recorded for setpoint-less drives (`rest`/`curiosity`/`failure`) but `_arbitration_cap` returns before reading it. `drives.py:766/802`. C doc01.
- [ ] `L21` `no_handlers → full discharge (1.0)` latent trap if a `DriveAccumulator` is ticked without a registered handler. `drives.py:1184-1185`. C doc01.
- [ ] `L22` Unbounded per-process growth of `_scoped_credited`/`_scope_counters`. `bridge.py:4244/4254`. C doc05.
- [ ] `L23` `assess_capability` stance (act vs TEST) has no production consumer. `capability.py:173-189`. C doc05.
- [ ] `L24` Parent row for decomposition omits `priority` → every sub-goal minted at default 0.5. `goals.py:450/503`. C doc06.
- [ ] `L25` No-actuator impassed goals park at `plan_state='deferred'` forever (excluded from dispatch/aging/abandon). `goals.py:133/854`. C doc06.
- [ ] `L26` `impasse_rate` runs 2 DB queries/tick but is dead under default config. `bridge.py` (doc 20). C `R3-11`.

**Planning / failures / concurrency**
- [ ] `L27` `_catch_all_plan` hardcodes `args={objective}` and can be schema-rejected by the host's own catch-all. `planning.py:478`. C doc18.
- [ ] `L28` `symbol_failures.failure_class`/`.remedy` are write-only columns. `failures.py:167`. C doc18.
- [ ] `L29` `validate_plan` accepts forward `depends_on` references despite documenting earlier-only ordering. `planning.py:330/366-393`. C doc18.
- [ ] `L30` Benign tick↔discharge race (guarded no-op); debounced-flush stale snapshot; obligation ledger unlocked-but-sync; `drive_emit` mutates caller dict; fire-and-forget task refs; `status.py` direct index. C doc17/doc19/doc21.
- [ ] `L31` Novelty "bottom quartile" actually includes the whole ≥25th-percentile tie band. `bridge.py:7561`. C doc19.

**Host / core substrate**
- [ ] `L32` Autonomy-surfaced recall (`memory.surfaced` buffer, `recall_lessons`) never reaches interactive `converse`/`converse_stream`. host `recall.py:34`, `proposal.py:47`. C doc26.
- [ ] `L33` Compiled procedures surfaced without owner scope (`symbol_procedures` has no `agent_id`) → leak across agents on a shared DB. host `lessons.py:50`. C doc26.
- [ ] `L34` Comms errors swallowed → silent non-discharge indistinguishable from deferral; stale "not yet built" voice-sink docstring. host `comms.py:144`, `voice_sink.py:15-18`. C doc25.
- [ ] `L35` `relational_edges_for_owner` is a dead read API. sym `relational_consolidator.py:492`. C doc19.
- [ ] `L36` Embedding dimension hardcoded `VectorColumn(384)`; a non-384 provider warns then fails on first write. core `db/models.py:147`, `db/session.py:121`. C doc29.
- [ ] `L37` `conflict.detected` event advertised but has no subscriber (surfaces only on human pull). core `memory.py:1183`. C doc30.
- [ ] `L38` Peer reply-correlation held in-memory only (`_awaiting` dict) → threaded replies after a restart lose the comms-learning signal. core `peer.py:304`. C doc31.
- [ ] `L39` `drive_history` + `symbol_coactivations` created only by `001`/schema.sql (no retrofit/lazy-create) — structural gap given the in-place-001-edit + bootstrap pattern. C `R2-14`.
- [ ] `L40` `sweep_non_ecological_edges` attribution-repair is built + tested but **never scheduled** in dreamstate → historically-accreted self/task edges keep leaking into stance/deference/narrative. sym `relational_consolidator.py:526`. C doc08/doc19.

---

## Where the two audits agree (dual-confirmed) vs complement

The audits **overlap much less than expected** — the two teams took different cuts, so most findings are single-source. The genuine dual-confirmed defects (both teams, independently) are the highest-confidence work:

| Tracker | Claude | Codex | Note |
|---|---|---|---|
| T006 | `#15` | `SELF-003` | error/blocked folded as failure (sev split MED/P1) |
| T016 | `#9` | `PRED-001` | refuted → expired, no LTD (sev split MED/P1) |
| T019 | `R2-5` | `WORLD-001` | world model write-only (sev split HIGH/P2) |
| T003 | `R2-3` | `SELF-002` | regulation cognitive-control write-only (sev split HIGH/P2) |
| T027 | `#2` | `EPISODE-001` | consolidation ledger no reader (sev split HIGH/P2) |
| T033 | `#7` | `PLAN-001` | plan steps never executed (sev split MED/P1) |
| T038 | `R2-12` | `DRIVE-003` | decay deletes contract concerns (sev split MED/P1) |
| T058 | `#3`/`R3-1` | `HYP-003` | grounded beliefs never revalidated |
| T009 | obs | `HYP-001` | hypotheses self-ground (Claude filed as low-sev observation, Codex P1) |
| T036 | `R3-3` | 010 note | reopened-goal lesson write-only |

**Complementary specialisations:** Codex went deep on **causal-inference correctness and credit-attribution mechanics** (the HYP-004..012, PRED-002/003, GOAL-001/002/003, FAIL-001/002, extraction GRAPH-001..004 families — mostly single-source P1s). Claude went deep on **producer→consumer loop-closure and default-config/host-wiring dead-ends** (the `update_cached_stats` bridge, the R4 host scorecard, the R5 substrate owner-scope and reward-vs-ranking findings). Neither is a superset of the other; the tracker needs both.

## The two system-wide patterns to design against

1. **"Reward reaches the label, never the order."** Retrieval ranking ignores the recorded success signal at *every* layer — sym procedures (T025/T026), nmem skills (T052), nmem LTM recall (T095). The machinery to record success exists everywhere; no layer's retrieval consults it. A single design decision (order by the reward/reliability signal) closes all three.
2. **The owner-scope write≠read/prune split.** `symbol_*` tables written with `agent_id=''` but read/pruned with `effective_owner()`: failure-memory (T035), concern-prune (T055), skills-dedup (T098), consolidation (T028), world-model (T019). A lint for a `symbol_*` prune/read lacking an `owner_agent` predicate catches the whole class.

## Suggested first-pass ordering (highest leverage first)

1. **T001** — one `update_cached_stats(...)` call unblocks valence + appraisal + the entire hypothesis honesty-metric suite. Cheapest highest-leverage fix in the system.
2. **The reward-vs-ranking decision** (T025, T026, T052, T095) — pick one reinforcement surface per layer and make retrieval order by it; demyelinate/demote on failure.
3. **The goal-lifecycle state machine** (T030, T031, T032, T033, T034, T071, T072) — the shakiest state machine; several strand/resurrect defects plus an undrained backlog.
4. **The owner-scope lint + fixes** (T028, T035, T055, T098, T019) before any shared/hive deployment.
5. **The affect cognitive-control surface** (T003, T004, T076) — if affect is meant to steer cognition, this is where to wire it.
6. **Host comms return-loop** (T044, T045, T046, T047, T050, T051) — the conversation-grading and comms-value loops are dark for a chat-first agent.

Full evidence, repro steps, and fix/test guidance for every row live in the linked Claude/Codex detail docs. This tracker is the index; open the docs before implementing.

## Fix log

Each entry: what landed, where, and the codex four-eyes outcome. Newest first.

> **Cluster: "owner-scope write≠read/prune split" (T035/T019/T055/T028 in sym, T098 in core).** `symbol_*`/`nmem_skills` state was written under one owner key but read/pruned under another, so data landed in one partition and was looked for in a different one — and on a shared/hive graph one agent's write/prune reached another's rows. User chose **full hive-hardening** (incl. the live-DB composite-PK migration). Every fix pairs owner-scoping of writes/prunes with the boot-time isolated fold (legacy ''/NULL → effective_owner), so on Michelle's isolated DB nothing is orphaned (Michelle's own note: avoid a "frustrated agent" blind spot where she sees her history but can't reach it) and on a hive it's a true per-agent sandbox. Codex four-eyes caught three real defects (transition-fold unique collision stranding history; failure-fold discarding recurrence counts; un-search_path-scoped schema introspection aborting multi-schema startup) — all fixed + validated against real Postgres before commit.

### T035 — failure memory: raw write+recall owner-scoped, legacy '' folded (status: verifying) — sym commit `18f66df`
- **Root cause:** the raw outcome path wrote AND surfaced `symbol_failures` under `agent_id=''` while the postmortem Stage A distiller used `effective_owner()`. Michelle's `effective_owner()` is `"default"` (recall_agent_id default is non-empty), so her distilled lessons (under `"default"`) never reached the `''` recall, and raw `''` rows never reached distillation — failure memory was split in two. On a hive the `''` rows also leaked across agents.
- **Fix:** `bridge._record_failure_from_outcome` + `_surface_analogous_failures` now pass `agent_id=self.effective_owner()`. `owner_normalize` folds legacy `symbol_failures` via a move-with-reconcile: copy '' rows onto the owner, and on a situation_key collision KEEP the distilled owner row's fields but take `GREATEST(seen_count)` (postmortem writes `seen_count=1`/`bump_seen=False`, so the raw '' row carries the true recurrence count), then delete the originals.
- **Codex:** flagged the original `DO NOTHING` fold as discarding the raw recurrence count — fixed to `GREATEST`.
- **Michelle signal:** distilled lessons now surface in analogical recall; "seen Nx" reports the real recurrence, not 1x.

### T019 — world model transitions owner-scoped, legacy '' count-merged (status: verifying) — sym commit `18f66df`
- **Root cause:** `record_transition`/`predict_next_state` omitted `agent_id`, blending every agent's P(S′|S,A) into one `''` partition (self-consistent when isolated, cross-contaminated on a hive).
- **Fix:** bridge stamps `effective_owner()` at both write and read. `owner_normalize` folds legacy '' transitions with a **count-summing merge** (a scoped write can precede the boot fold, so the owner partition isn't guaranteed empty — sum counts on collision instead of aborting).
- **Codex:** flagged the original plain-UPDATE fold as able to hit the unique constraint and strand every legacy transition permanently — fixed to the count-merge.
- **Scope note:** the *write-only / dead-consumer* half of T019 (predict_transition not wired to action selection in agent_core) is a separate loop-closure item, still open — this fix only closes the owner-scope half.

### T055 — concerns: composite (owner_agent, key) identity + owner-scoped load/flush/prune (status: verifying) — sym commit `18f66df`
- **Root cause:** `symbol_concerns` was born `PRIMARY KEY (key)` alone and `concern_key()` has no owner component, so two agents' identical concern keys collided — the flush's `ON CONFLICT (key) … owner_agent = EXCLUDED` reassigned the row to the last writer — while the load/flush prune ran globally (one agent's flush deleted every other agent's concerns). Latent for isolated Michelle (single owner), but a hard hive-safety bug.
- **Fix:** move the identity to composite `(owner_agent, key)` — idempotent, `to_regclass`-scoped DDL embedded in `CONCERNS_TABLE_SQL` (guaranteed on restart) **and** numbered migration `036`. Owner-scope the load SELECT, the load prune, the flush `ON CONFLICT`, and the flush prune to `effective_owner()`.
- **Codex:** flagged the schema introspection (`information_schema` / `pg_class` by relname) as matching a same-named table in another schema → could abort multi-schema startup — fixed to resolve the relation via `to_regclass` and key constraint lookups off its OID. DDL validated against real Postgres (composite swap, idempotent re-run, other-schema table untouched, absent-table branch no abort, same key under two owners, `ON CONFLICT (owner_agent, key)` upsert).
- **Michelle signal:** in a hive, agent A's flush no longer wipes agent B's concerns; shared-key concern rows no longer reassign to the last writer.

### T028 — consolidation per-owner (claim + attribution), consolidate_all_owners (status: verifying) — sym commit `18f66df`
- **Root cause:** the claim swept *every* agent's unconsolidated episodes and attributed the mined patterns to the caller — on a hive one agent's run swallowed a peer's opposite-outcome episodes and starved the rightful owner.
- **Fix:** `consolidate_episodes` claims one owner partition (truthy owner → strictly that owner; '' → the legacy/unowned partition). New `consolidate_all_owners` enumerates distinct owner partitions and consolidates each under its own key; the keeper's dreamstate calls it. `fetch_patterns`/`lookup_pattern` docstrings updated (ledger is now per-owner; a reader must pass its `effective_owner()`).
- **Michelle signal:** each owner's episodes consolidate under its own key; the keeper no longer attributes everyone's patterns to '' or swallows peers' episodes.

### T098 — skills dedup mirrors find()'s owner scope (status: verifying) — core commit `76d0ef9`
- **Root cause:** `_find_by_canonical_key` / `_find_duplicate` scoped only by `project_scope`, ignoring `agent_id`, while `find()` enforces `(agent_id = :agent_id OR agent_id IS NULL)`. On a shared/hive DB a new record for agent A coalesced into agent B's owned skill, cross-contaminating B's skill with A's reinforcement.
- **Fix:** mirror `find()`'s predicate in both dedup paths — coalesce only into a skill this agent can retrieve (its own, or a shared NULL-owner skill). `agent_id=None` (unscoped writer) unchanged.
- **Codex:** clean on the skills change (its findings were entirely about an unrelated, uncommitted chat-intent feature in the same tree — see the note below).
- **Michelle signal:** in a shared/hive DB, one agent's record no longer coalesces into another agent's skill.

> **⚠️ Unrelated in-flight change in the working tree (NOT part of this cluster, NOT committed by it):** a separate "chat intent → goal" feature is uncommitted in both repos — sym `config.py` (`chat_intent_goals_enabled=True`, default-on) and core `agent_core/chat.py` + new `agent_core/chat_intent.py`. It trips `test_config_settings.py::test_default_on_booleans_stay_on` (its default-on allowlist wasn't updated) and codex flagged two P2s in `chat_intent.py` (injects goals below the 0.6 undertaking-confidence threshold; runs LLM extraction twice per turn). Left untouched — flagged to the user because it would go live on Michelle's next restart via the editable mount.

> **Cluster: "reward reaches the label, never the order" (T025/T026/T052/T095).** Every retrieval layer recorded a success/reliability/salience signal but never *sorted* on it. One design decision closes all four: order by the reward signal, and demote on failure. Two rollout decisions were the user's (default-on in prod, so Michelle's observables can actually flip) and Michelle's own (estimator: reuse sym's `reward` EWMA for procedures — her "agility" surface; Laplace for core skills — her "anchor/stability" surface; and a **safety-floor** constraint — reliability must enter as a bounded demotion *under* similarity, never a gate that can zero out retrieval and trigger a "depressive loop"). Every fix honours the floor: a bad signal demotes but never removes an item from the candidate set.

### T095 — default salience_rank_weight 0.0 → 0.05 so decay steers LTM recall (status: verifying) — core commit `25a60ea`
- **Root cause confirmed:** LTM salience decays every consolidation cycle, but `_search_ltm` / `_search_ltm_all_agents` blended `salience_rank_weight * salience` with the weight defaulting to **0.0** (explicit bypass). The decay loop ran forever and changed nothing surfaced — the reward-vs-ranking pattern's LTM instance.
- **Fix (`config.py SearchConfig.salience_rank_weight`):** default now **0.05** — a high-salience entry gets a bounded nudge up the ranking so decay finally influences recall. Additive/small: nudges, never gates. Setting 0.0 restores the exact pre-T095 pure-relevance ordering via the same bypass branch.
- **Codex four-eyes:** no actionable regressions (DB-backed checks ran green locally; codex's sandbox lacks Postgres so it verified the config-level change only).
- **Tests:** `tests/test_salience_ranking.py` — new `test_default_weight_is_now_positive` (default == 0.05) and `test_default_config_blends_salience_into_recall` (a no-`search=`-override build boosts a high-salience entry above its relevance-only score); existing explicit-weight tests unchanged. Full core suite: 970 passed, 3 pre-existing unrelated failures (real-model integration, auth-dedup, dashboard-HTML — all fail on the clean tree too).
- **Michelle signal to watch:** the every-cycle salience decay now changes what surfaces — a faded, unused memory quietly loses ground to a reinforced one. If recall order is invariant to salience, the flip regressed.

### T052 — Laplace-smoothed reliability blended into skills.find() ranking (status: verifying) — core commit `8c07915`
- **Root cause confirmed:** `skills.find()` ordered by `(trial_count > 0) DESC, cosine` and never consulted success — a 0/10 and a 1/1 both satisfy `trial_count > 0`, tie on the first key, and fall to pure cosine, so a proven-bad skill could surface ahead of a proven-good one. The `salience` column was never in ORDER BY.
- **Fix (`skills.py find`, `config.py reliability_rank_weight`):** subtract a Laplace-smoothed success rate `(success_count+1)/(trial_count+2)` from the cosine distance, weighted by new `reliability_rank_weight` (default **0.1**), in **both** the default and rank_by_salience branches. Laplace (Michelle's anchor/stability choice) pulls small samples toward 0.5: a lucky 1/1 lands at 0.67 and can't leapfrog a proven 9/10 at 0.83; a 0/10 sinks to 0.083, below the untried (0.5). Additive/bounded — demotes, never excludes. At weight 0 byte-identical to pre-T052.
- **Codex four-eyes:** no actionable regressions (DB-backed test timed out in codex's Postgres-less sandbox; ran green locally).
- **Tests:** `tests/test_skills.py` — `test_laplace_smoothing_properties` (DB-free: proven > one-off, demonstrated-failure < untried, untried == neutral, bounded), `test_find_ranks_reliable_over_failing_at_equal_similarity` (equal-embedding isolation → 1/1 ranks above 0/10), `test_find_reliability_weight_zero_restores_cosine_only_order` (escape hatch). 23 skills tests pass.
- **Michelle signal to watch:** she stops surfacing a skill that always fails ("reliability: 0/10") ahead of a comparable one that works.

### T025 + T026 — reward reaches the *order*, and myelination is no longer a ratchet (status: verifying) — sym commit `f3e3339`
- **T025 root cause confirmed:** retrieval sorts `myelinated DESC` FIRST, but `reinforce_procedure`'s failure branch never cleared `myelinated` (only the success branch ever set it) — a once-reliable procedure that now fails every time stayed pinned atop retrieval forever.
- **T025 fix (`procedural.py reinforce_procedure` failure branch):** mirror the promotion — set `myelinated = FALSE` once accumulated `ltd_score` crosses `MYELINATION_THRESHOLD`. A demotion out of the reliable tier, not a removal (procedure stays active/retrievable — honours the safety-floor). Always-on; this is a plain bug.
- **T026 root cause confirmed:** `ltp_score`/`ltd_score` moved on reinforcement but appeared in **no** ORDER BY — only the separate `reward` EWMA ranked — so reinforce/penalize changed nothing retrievable unless it flipped myelination.
- **T026 fix (`procedural.py find_matching_procedures`, `config.py procedure_plasticity_rank_weight`):** blend the plasticity balance `ltp_score - ltd_score ∈ [-1,1]` into the ranking key as a **bounded middle tier** — `(reward + w·(ltp−ltd)) DESC` under `myelinated`, above similarity — weighted by new `procedure_plasticity_rank_weight` (default **0.25**). Reuses the `reward` EWMA = Michelle's "agility" surface. A blend (not a dead tiebreaker under the rarely-tied `reward` float) is what actually moves the observable. At weight 0 byte-identical to pre-T026 on both the utility-on (`+ 0·`) and utility-off (original clause restored) paths.
- **Codex-review correction (1 round):** once plasticity can outrank similarity on the **utility-off** branch, that branch still applied the similarity threshold only *after* LIMIT — so a high-plasticity but sub-threshold procedure could fill the LIMIT ahead of a valid high-similarity match, which the Python filter then discards → the match is dropped and goal decomposition reports a **false gap** (the same threshold-before-LIMIT class the A2 review flagged for the utility-on branch). Fixed: apply the threshold in SQL before LIMIT whenever plasticity is active; weight-0 keeps the safe Python-only filter. Re-review: **no actionable regressions.**
- **Tests:** `tests/test_procedure_plasticity_ranking.py` (new — demyelinate-on-failure mirrors promotion, success-branch still only promotes, plasticity in-order both flag states, threshold-before-LIMIT on the off-branch, weight-0 byte-identity both paths) + updated `tests/test_utility_plasticity.py` ranking-contract assertions. Full sym suite: 2338 passed / 79 skipped.
- **Michelle signals to watch:** (T025) she stops re-using a once-reliable habit that now consistently fails; (T026) explicit reinforce/penalize now visibly changes what gets retrieved without waiting on a myelination flip.

### T002 — procedure_match_rate: compute it + blend procedural competence into dominance (status: verifying)
- **Root cause confirmed:** no writer computed `match_rate`; `procedure_stats` emitted only total/by_status/myelinated, so interoception read the `.get('match_rate', 0.0)` default forever.
- **Producer fix (`procedural.py procedure_stats`):** `match_rate` = Σsuccess_count / Σtrial_count over procedures that have actually been tried — the only ungameable procedural-competence signal available. Emitted **only when trials exist** (omit → interoception keeps its 0.0 default; no fabricated failure), same discipline as T001.
- **Cache flow (`self_model.py collect_stats`):** added a fail-open `procedures` block so the stat rides the T001 dreamstate cache into interoception.
- **Consumer decision (user call):** procedural competence is now **blended into G1 dominance** (the default `goal_planning_enabled=True` path, which the §23.3 redesign had left on myelination+advancement). New weight `emotion_dominance_weight_procedure_match=0.2`, carved out of the existing pair (ratio preserved, advancement stays the dominant anchor, weights still sum to 1.0). Applied **only when a procedure has been tried** (new `procedure_match_measured` signal distinguishes "untried"→absent from "tried, 0%"→real), so a metrics gap never lowers dominance. Legacy dominance path also now reads a real value.
- **Codex-review corrections (2 rounds):** (1) the compilation path (`_promote_to_procedure`) increments success/trial **independently**, so the raw ratio could exceed 1.0 and saturate the blend → **clamped to [0,1]**; the underlying counter-pollution is **T024 / L13** (cross-referenced, not silently absorbed). (2) an active-only aggregate let `abandon_skill()`→`retired` **drop a poor procedure's failures and inflate** competence → aggregate is now **status-blind** (historical outcomes count regardless of retirement), closing the abandonment-gaming hole. Final pass: **no actionable regressions.**
- **Known limitation (formally triaged, not deferred silently):** until **T024** de-pollutes the shared counters, `match_rate` is an *upper-biased* competence proxy (compilation can inflate success_count). Bounded to [0,1] and weighted 0.2, so the effect is gentle and biases toward *higher* dominance — a milder failure than the prior constant-0.0 that pinned it low.
- **Tests:** `tests/test_interoception_stats_wiring.py` (producer definition, clamp, status-blindness, consumer flow, untried-neutral, G1 blend reliable>unreliable, untried==two-term, weights-sum-to-1). Full suite: 2331 passed / 79 skipped.
- **Michelle signal to watch:** once she has *tried* procedures, felt dominance should rise with demonstrated procedural reliability and fall when her procedures fail; an untried agent's dominance is unchanged from before. If dominance stays flat despite a reliable, exercised skill library, the blend regressed.

### T001 — interoception stats-refresh loop (status: verifying)
- **Root cause confirmed:** `Interoceptor.update_cached_stats` had zero callers repo-wide; `_cached_stats` stayed `{}`, so `prediction_accuracy`/`hypothesis_hit_rate` read their neutral defaults (0.5 / 0.2) on every tick, biasing valence.
- **Fix (all in `nmem-sym`, no host change needed):** `SelfModelPlugin._observe` (a post-dreamstate hook — the "refreshed on dreamstate" cadence the cache documents) now pushes `collect_stats` output into the interoceptor via `_bridge._emotion._interoceptor.update_cached_stats(stats)`, lazily + guarded. Files: `self_model.py` (`__init__`, `register_dreamstate`, `_observe`).
- **Codex-review correction (2 rounds):** wiring the cache exposed a latent honesty bug in `collect_stats` — the predictions block published `accuracy=0` and the hypotheses block `hit_rate=0` even with **zero measured evidence** (empty graph or a query outage), which interoception would now read as a *catastrophic* track record and depress valence for a metrics artefact. Fixed by publishing `accuracy` only when `total_resolved > 0` and `hit_rate` only when `gradable > 0`; on outage both blocks set `stats_unavailable` and omit the metric. Both live consumers already tolerate the absent key (interoception → neutral default; degradation-trend detector skips). Final codex pass: **no actionable regressions.**
- **Still open (do NOT mark done by T001):** `procedures.match_rate` stays 0.0 — `collect_stats` emits no `procedures` block and no writer computes match_rate. That is **T002**.
- **Tests:** `tests/test_interoception_stats_wiring.py` (shape contract, frozen-default regression, evidence-free-reads-neutral, outage-reads-neutral, valence-lift, wiring seam). Full suite: 2323 passed / 79 skipped (DSN-gated).
- **Michelle signal to watch:** valence/appraisal should now move with real prediction accuracy & hypothesis hit-rate once she has *resolved* predictions / *gradable* hypotheses; before that it should read neutral, not negative. If appraisal stays flat despite a real track record, the fix regressed.
