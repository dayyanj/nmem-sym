# 99 — Findings index & cross-cutting summary (Rounds 1 + 2)

Audit of nmem-sym with three lenses: **BUGS** (breaks cognition), **UNCLOSED LOOPS** (written but
never consumed), **LEARNING** (does compute move the system toward behavioural change). Code is the
source of truth; sibling repos (`nmem`, `nmem-act`, `nmem-companion`) were read to trace consumers.
`.md`/dev-notes were treated as possibly stale.

**Coverage:** Round 1 = docs 00–08 (drives, metacog, hypothesis, prediction, self-model, goals,
extraction/consolidation, relational). Round 2 = docs 10–15 (activation/plasticity/graph substrate,
procedural, affect loop, temporal/world-model/reward, drive economics, api/mcp/schema surface).
Round 3 = docs 16–21 (dreamstate orchestration, concurrency/transactions, planning/remedy/failures,
relational internals, embedding/sensory/interoception-SQL, mcp/viz/status/surfacing).
Round 4 = docs 22–26 (the **nmem HOST** / agent_core that drives nmem-sym: bridge wiring, the
host-side loop-closure synthesis, feedback writeback, comms/delivery, perception/enrichment).
Round 5 = docs 27–31 (the **nmem CORE substrate** below agent_core: commitments/relational-bootstrap,
skills lifecycle, LTM/search/recall, trust/conflicts/cognitive, hive/delegation/peer owner-scoping).
Every HIGH claim was independently re-verified against the code before being written here.

**Round 4 reframes the whole audit:** Rounds 1–3 kept concluding "this loop closes only if the host
calls X." Doc 23 is the scorecard — of ~14 host-integration hooks nmem-sym exposes, the production host
wires ~5, and 2 of those are behind opt-in gates. The rest are **dead in production because the host
never calls them**, not because nmem-sym is broken. Fixes are in the `nmem` repo.

**⚠️ The repo changed during the audit.** HEAD moved `c91fe41` (R1 baseline) → `9dd1296` (R3). Two
findings were **corrected in place** as a result — R1 #3 (hypothesis migration-035: was "unbuilt," now
built with a new lapse bug) and R2 doc 15 (schema drift: was real, fixed mid-audit by 9dd1296). Always
`git log` before trusting a hypothesis/schema finding here.

Read [00-architecture-and-tick-loop.md](00-architecture-and-tick-loop.md) first.

**Deployment fact (confirmed):** nmem-sym **always** runs behind the nmem agent_core host, never
standalone. Every "dead consumer / unwired producer" finding here is judged against agent_core's
actual wiring — so the ones dead *because agent_core doesn't wire them* (#6 scope_node_id, #10
metacog levers, #18 deference, #19 dispatch delivery, #20 delegation) are confirmed production
dead-ends whose **fix is host-side in nmem agent_core**, not nmem-sym. There is no other host that
might close them.

## The two dominant patterns

**R1 pattern — producer with no consumer:** a table/signal is written by a healthy producer that no
consumer ever reads, so the compute never becomes behaviour. The existing `healthcheck` "feedback
channels" catch *empty producers*; they do **not** catch *dead consumers*, which is the majority of R1.

**R2 pattern — rich signal, flattened/null actuation:** the subtler cousin. A subsystem *computes* a
rich signal but wires only a **flattened or null** version into behaviour. It clusters in the
newest/most speculative subsystems:
- **World model** (doc 13) — accumulates P(S′|S,A) correctly; `predict_transition` has **zero
  consumers**. Write-only.
- **Temporal** (doc 13) — computes magnitude-scaled `overdue_factor`/backlog pressure, then discards
  it and injects a **flat constant**; 3 of 5 temporal signals have no targeted handler.
- **Regulation** (doc 12) — computes `threshold_scale`/`max_hops` into a dict the traversal path
  **never reads**; only the drive-pressure half of regulation actuates.
- **Appraisal** (doc 12) — computes 3 appraisal layers that **never feed** the emotion category
  (`_classify` reads only the 5 raw dimensions).
- **Procedural** (doc 11) — maintains an LTP/LTD reinforcement surface that **retrieval never orders
  by**; only the separate A2 `reward` EWMA moves ranking.

The healthy exceptions are the **substrate** (doc 10 — activation/plasticity/graph, fully closed) and
**drive economics** (doc 14 — concerns/backoff/gain-budget, no HIGH defect).

## The R1 dominant pattern (detail)

The core **drive → action → outcome-gated discharge** loop is excellent and tightly closed
(doc 01). Almost every R1 problem is the same shape one level out: **a producer writes a table /
signal that no consumer reads** — the write path is healthy, the loop never closes, so the compute
does not change behaviour. The existing `healthcheck` "feedback channels" catch *empty producers*;
they do **not** catch *dead consumers*, which is the majority of what's below.

## Ranked findings (highest impact first)

| # | Sev | Subsystem | Finding | Doc |
|---|-----|-----------|---------|-----|
| 1 | HIGH | prediction/self-model | `update_cached_stats` has **zero callers** → learned prediction-accuracy / hypothesis-hit-rate never re-enter valence or appraisal (frozen at 0.5 / 0.2 forever). | [04](04-prediction-surprise-appraisal.md) |
| 2 | HIGH | extraction/consolidation | Consolidation ledger (`symbol_consolidated_patterns`) written nightly, **no non-test reader** — strategy/failure memory dead-ends. | [07](07-extraction-consolidation-dreamstate.md) |
| 3 | ~~HIGH~~ → **CORRECTED (R3)** | hypothesis | R1 said migration 035 was unbuilt. **Code moved mid-audit** (commit 5f3b43f): refute-by-silence is now built + wired. NEW bug: the **lapse (`lapsed_regime_change`) half is structurally dead** (`evidence_refuting` can't accumulate on a grounded row). See doc 03 R3 correction + R3-1. | [03](03-hypothesis.md) |
| 4 | HIGH | goals | `decompose_goal` can **resurrect a terminal goal** (dedup returns an existing/terminal id; UPDATE flips it back to `pursuing`). | [06](06-goals-planning.md) |
| 5 | HIGH | goals | Remedy "wrong-strategy" reopen strands goals at `(pending, assessing)` — **no path advances that state**; failure-learning dead-ends. | [06](06-goals-planning.md) |
| 6 | HIGH | self-model | `self_capability_scoped` written by default every outcome but **never read** (no host supplies `scope_node_id`; metacog read path off). | [05](05-self-model-capability.md) |
| 7 | MED | goals | Goal plans/steps written & validated but **never executed or advanced**; `interoception` counts `steps WHERE state='done'` which is **permanently 0**. | [06](06-goals-planning.md) |
| 8 | MED | hypothesis | Unfalsifiable speculation's concern can **never discharge** by default (D4 give-up off; horizon unbuilt); dedup stops goal spam but not the pressure pin. Set `uncertainty_giveup_attempts` ~5-10. | [03](03-hypothesis.md) |
| 9 | MED | prediction | Explicit LLM **"refuted" verdict downgraded to `expired`** (no LTD) when action text isn't embedding-similar — strongest refutation signal lost. | [04](04-prediction-surprise-appraisal.md) |
| 10 | MED | metacog | Directive computes 5+ levers; host consumes **only `reasoning_effort`** — `model_tier/retrieval/defer/seek_corroboration/invoke_specialist` never actuated. | [02](02-metacognition.md) |
| 11 | MED | self-model | Competence discharge gated on the weak capability recovering, but the **remedy arm never re-attempts that capability** — recovery is incidental, not caused. | [05](05-self-model-capability.md) |
| 12 | MED | self-model | `mean_task_success` is a non-decaying cumulative mean → competence recovery becomes **arithmetically unreachable** for long-weak capabilities. | [05](05-self-model-capability.md) |
| 13 | MED | extraction | 2 of 3 advertised schema uses (gap-guided exploration, schema-guided prediction) **not implemented**; only analogy search + recall surfacing exist. | [07](07-extraction-consolidation-dreamstate.md) |
| 14 | MED | extraction | Analogies **never confirmed** → retention deletes all of them (`confirmed_at`/`confirmed_analogies` structurally dead). | [07](07-extraction-consolidation-dreamstate.md) |
| 15 | MED | self-model | `record_action_outcome` folds `status="error"` into coarse capability stats as a **failure**, minting false competence pressure (mitigated: live sink filters `infra`). | [05](05-self-model-capability.md) |
| 16 | MED | goals | A parent with any failed/abandoned sub-goal **can never auto-achieve** (progress credits only `achieved`). | [06](06-goals-planning.md) |
| 17 | MED | goals | Goal-runaway backlog (225 dup + 368 pending) is **not drained** by any code; dedup only suppresses new mints. | [06](06-goals-planning.md) |
| 18 | HIGH | relational | Deference producer `record_approval_interaction` has **no caller** → `self_defers_to` never grounds; authority-weighted obligations run on stranger defaults forever. | [08](08-relational.md) |
| 19 | MED | relational | Pending-utterance **delivery path** (`dispatch_pending_utterances`) has **no host caller** in these repos → the `social` producer never fires and the worth-gated dispatch machinery is dormant. | [08](08-relational.md) |
| 20 | MED | relational | Delegation producer `record_delegation_outcome` never fed → `self_collaborates_with` edges never form; non-ecological edge-repair sweep never scheduled. | [08](08-relational.md) |
| 21 | LOW-MED | drives | Host-actuated drives (`communicate`/`socialize`/`ground_sensory`) are silent no-ops **without a host subscriber**; not enforced by nmem-sym. | [01](01-drives-arbiter.md) |
| — | LOW | (various) | schema `instance_ids` LIMIT no-op; schema pattern corruption on deleted edge; `PredictionPlugin.setup()` schema drift; unbounded `_scoped_credited` set; discharge EWMA dead for setpoint-less drives; `no_handlers→1.0` latent trap. | [03](03-hypothesis.md)/[05](05-self-model-capability.md)/[07](07-extraction-consolidation-dreamstate.md)/[01](01-drives-arbiter.md) |

## Ranked findings — Round 2 (R2-#)

| # | Sev | Subsystem | Finding | Doc |
|---|-----|-----------|---------|-----|
| R2-1 | HIGH | procedural | Myelination is a **one-way ratchet** — the failure branch never clears `myelinated`, and retrieval sorts `myelinated DESC` first, so a skill that goes bad stays pinned atop retrieval forever. | [11](11-procedural-skills.md) |
| R2-2 | HIGH | procedural | LTP/LTD reinforcement (incl. nmem's `reinforce_skill`) is **disconnected from retrieval ranking** (never ordered by `ltp/ltd_score`); only the separate A2 `reward` EWMA moves ranking. | [11](11-procedural-skills.md) |
| R2-3 | HIGH | affect/regulation | Regulation's cognitive-control effects (`threshold_scale`/`max_hops`/`goal_simplification`) are **write-only** — the traversal path never reads `bridge._activation_params`. | [12](12-affect-regulation.md) |
| R2-4 | HIGH | affect/metacog | The one wired emotion→activation hook is **never fed** (`emotion=None`) and off by default — so even if R2-3 were wired, this consumer wouldn't apply it. | [12](12-affect-regulation.md) |
| R2-5 | HIGH | world-model | World model is **write-only** — `predict_transition`/`predict_next_state` have zero consumers; P(S′\|S,A) accumulates but changes no decision. | [13](13-temporal-worldmodel-reward.md) |
| R2-6 | MED | affect | 3-layer appraisal **never influences the emotion category** — `_classify` reads only the 5 raw dimensions; the "construction" layers are observability-only. | [12](12-affect-regulation.md) |
| R2-7 | MED | affect | `drive_pressure_mean` (scale 0–3) fed **unnormalized** into arousal → saturation/pinning (same class as the already-fixed `dead_end_rate`). | [12](12-affect-regulation.md) |
| R2-8 | MED | temporal | Magnitude-scaled temporal pressure (`overdue_factor`, backlog) is **computed then discarded**; a flat constant is injected — urgency doesn't scale with lateness. | [13](13-temporal-worldmodel-reward.md) |
| R2-9 | MED | temporal | 3 of 5 temporal signals (`silence`/`knowledge_stale`/`processing_backlog`) have **no targeted handler** — diffuse pressure with no actuator. | [13](13-temporal-worldmodel-reward.md) |
| R2-10 | MED | api-surface | Explicit prediction-grounding API (`observe_outcome`/`confirm_prediction`/`refute_prediction`) is **entirely dead** — predictions resolve only via the dreamstate scan. | [15](15-api-mcp-schema.md) |
| R2-11 | MED | api-surface | Host plasticity hooks `report_useful`/`report_unused` are **dead** — the host-driven LTP/LTD path is never closed (explains doc 10's no-passive-LTD observation). | [15](15-api-mcp-schema.md) |
| R2-12 | MED | drive-econ | `scale_all`/`decay_all` **bypass the R5 `is_contract` eviction guard** that `relieve`/`resolve`/`_enforce_cap` honor — can silently delete a contract concern (latent today). | [14](14-drive-economics.md) |
| R2-13 | MED | drive-econ | Uncertainty backoff is **durably written but never re-read** — suspension lost on restart (recall/competence reload every tick; uncertainty doesn't). | [14](14-drive-economics.md) |
| R2-14 | LOW-MED | migrations | `drive_history` + `symbol_coactivations` are created only by `001`/schema.sql (no retrofit/lazy-create) — structural gap given the in-place-`001`-edit + bootstrap pattern. | [15](15-api-mcp-schema.md) |
| — | LOW | (various) | edge-pattern is really node-types (procedural); path-diversity mislabeled "confidence"; reliability can print >100%; silence ratchets uncertainty (no recovery feed); temporal checks self-disable silently on schema drift; `outcome.surprising` doubly-gated off; MCP status docs omit `unfalsified`; dead API wrappers. | [11](11-procedural-skills.md)/[13](13-temporal-worldmodel-reward.md)/[15](15-api-mcp-schema.md) |

> R2 monotonic-weight note (doc 10): symbolic edges have LTP but no passive/time-based LTD or decay
> (only relational edges decay), so edge weights drift upward over a long deployment — the first place
> to look if recall selectivity degrades over months.

## Ranked findings — Round 3 (R3-#)

Round 3 = internals + concurrency + a mid-audit code correction. **The repo was under active
development during R3**: HEAD moved `c91fe41 → 9dd1296`; two earlier findings were corrected in place
(see docs 03 and 15).

| # | Sev | Subsystem | Finding | Doc |
|---|-----|-----------|---------|-----|
| R3-1 | HIGH | hypothesis | Lapse/`lapsed_regime_change` sweep is **structurally dead** — a grounded hypothesis can never accumulate `evidence_refuting` (grounding watcher is speculative-only; no re-open path), so `lapse_hypotheses_no_longer_holding`'s predicate matches zero rows. (Refute-by-silence half works.) | [03](03-hypothesis.md) |
| R3-2 | HIGH | failures/goals | Failure-memory **`agent_id` write≠read split** — raw write uses `''`, distillation/recall use `effective_owner()`; for hive agents distilled lessons never merge with raw rows and recall misses them. | [18](18-planning-remedy-failures.md) |
| R3-3 | HIGH | remedy/planning | Reopened-goal **lesson stash is write-only** — `source_ref.postmortem` rule fields are never read by `try_plan_goal`/`plan_goal_llm`; the wrong-strategy remedy loop doesn't carry its lesson into the next plan. | [18](18-planning-remedy-failures.md) |
| R3-4 | HIGH/MED | integration | Grounding-LOSS transition **silently dropped on gradual decay** — `confirmed→promoted-band` erases the "confirmed" memory, so the `<REVOKE` branch never fires; the "grounding lost" percept rarely triggers. | [20](20-embedding-sensory-interoception-sql.md) |
| R3-5 | MED | surfacing/learning | **Converse-only turns are never graded** (`record_surfacing_outcome` only fires on goal/action turns); a conversation-only deployment keeps `outcome=NULL`, so the surfacing-echo + credit plasticity loop is dark. | [21](21-mcp-viz-status-surfacing.md) |
| R3-6 | MED | integration | Reconciler scan `ORDER BY confidence DESC LIMIT 512` **truncates exactly the low-confidence clusters that revoke** — on >512-cluster stores their loss is never observed. | [20](20-embedding-sensory-interoception-sql.md) |
| R3-7 | MED | failures | `_surface_analogous_failures` reads the **wrong owner bucket** (`agent_id=''`) — the two negative-transfer read paths disagree; distilled lessons invisible to this one. | [18](18-planning-remedy-failures.md) |
| R3-8 | MED | drives/latency | The single drive-tick task runs handlers **inline incl. LLM calls** (verify/extract/remedy) — a slow handler stalls all homeostatic maintenance (obligation deadlines, decay, temporal) for its duration. | [17](17-concurrency-transactions.md) |
| R3-9 | MED | relational | Active relational actuator **truncates enrichment to `attend_k`=16 even with zero relational signal**, re-ranking by base salience — contradicts the "inert until beliefs form" graduation-safety claim. | [19](19-relational-internals.md) |
| R3-10 | MED | mcp/api | `memory_hypothesis_explain` returns **double-encoded JSON** for every JSONB field (bare `dict(row)`; pool has no jsonb codec) — lineage fields reach the agent as strings. | [21](21-mcp-viz-status-surfacing.md) |
| R3-11 | MED | interoception | `impasse_rate` runs **2 DB queries per tick but is dead** under default config (consumed only in the legacy dominance branch). | [20](20-embedding-sensory-interoception-sql.md) |
| — | LOW | (various) | benign tick↔discharge race (guarded no-op); debounced-flush stale snapshot; obligation ledger unlocked-but-sync; write-only `failure_class`/`.remedy`; `_catch_all_plan` schema self-reject; `validate_plan` forward-ref not enforced; novelty quartile is a band; `drive_emit` mutates caller dict; fire-and-forget task refs; `status.py` direct index; viz emit/consume drift (~85 types, many unhandled). | [17](17-concurrency-transactions.md)/[18](18-planning-remedy-failures.md)/[19](19-relational-internals.md)/[21](21-mcp-viz-status-surfacing.md) |

> **R3 concurrency verdict (doc 17):** no data-corruption race — asyncio single-thread + synchronous
> concern-store critical sections + row-atomic SQL upserts make shared-state races benign. The one real
> structural property is R3-8 (inline handlers couple homeostatic timekeeping to LLM latency).

## Ranked findings — Round 4 (the nmem HOST; R4-#)

**These fixes live in the `nmem` repo, not nmem-sym.** See doc 23 for the full host-integration scorecard.

| # | Sev | Area | Finding | Doc |
|---|-----|------|---------|-----|
| R4-1 | HIGH | closure | **~9 of ~14 nmem-sym host hooks are never called** — incl. `update_cached_stats` (R1 #1), deference/delegation producers, all explicit prediction/hypothesis grading + `report_useful/unused`, `scope_node_id`, extra metacog levers. Dead in production. | [23](23-host-loop-closure-synthesis.md) |
| R4-2 | HIGH | writeback | **Conversation turns never graded** — `record_surfacing_outcome` fires only on pursuit turns; chat ledger rows keep `outcome=NULL`, so surfacing-credit plasticity is dark for chat-first agents (host root of R3-5). | [24](24-host-feedback-writeback.md) |
| R4-3 | HIGH | comms | Host **bypasses sym's `dispatch`** entirely (own SQL delivery) → worth-gate, `present_now`, comms-value, compose-at-delivery, and the social producer are all skipped. | [25](25-host-comms-delivery.md) |
| R4-4 | HIGH | comms | **comms-value EWMA is trained but never read** on the host path (only `dispatch.py` reads it, which the host bypasses) — communicating + getting a response changes nothing. | [25](25-host-comms-delivery.md) |
| R4-5 | HIGH | comms | **Recipients never registered** → `present_now` structurally always false; sym's delivery path couldn't deliver even if wired. | [25](25-host-comms-delivery.md) |
| R4-6 | MED | metacog | **`reasoning_effort` only actuates Qwen** — Claude/generic backends discard it. On a Claude/Opus deployment the one wired metacog lever is a no-op (metacog doubly inert). | [26](26-host-perception-enrichment.md) |
| R4-7 | MED | perception | **All chat enrichment (C1–C9) is gated behind an instrumentation flag** (`surfacing_ledger_enabled`) — disabling "measurement" silently blinds the whole cognition layer in live chat. | [26](26-host-perception-enrichment.md) |
| R4-8 | MED | writeback | Host **collapses `error`/`blocked` into coarse `status="failure"`** → pollutes coarse capability stats (host cause of R2 doc 05 B1), failure-memory, and the world model (scoped loop is clean). | [24](24-host-feedback-writeback.md) |
| R4-9 | MED | writeback | **`reinforce_skill` never called autonomously** — only manual MCP / dedup; reused skills are never reinforced on success or failure. | [24](24-host-feedback-writeback.md) |
| R4-10 | MED | comms | Voice-delivered `communicate` ASK/TELL **never discharges its drive** (the reciprocation callback is armed only for `relate`). | [25](25-host-comms-delivery.md) |
| R4-11 | MED | wiring | **Two parallel bridge wirings** (`AgentRuntime` vs `wire_into_mcp`) enable different loop sets; the goal-lifecycle cutover is a two-repo footgun. | [22](22-host-bridge-wiring-lifecycle.md) |
| — | LOW | (various) | runtime drive loop is fixed-poll (event-mode unused); procedures surfaced without owner scope; autonomy recall dead for chat; comms errors swallowed → silent non-discharge; stale voice-sink docstring. | [22](22-host-bridge-wiring-lifecycle.md)/[24](24-host-feedback-writeback.md)/[25](25-host-comms-delivery.md)/[26](26-host-perception-enrichment.md) |

> **R4 verdict:** the host's **pursuit/goal writeback and the perception (context→LLM) paths are genuinely
> wired**; the **conversation-turn grading, the comms return-loop, and the optional relational/feedback
> producers are not.** The single highest-leverage fix remains R1 #1 / R4-1: call `update_cached_stats`.

## Ranked findings — Round 5 (the nmem CORE substrate; R5-#)

**Fixes live in the `nmem` repo.** Round 5 audited the memory layer *below* agent_core (commitments,
skills, LTM/search, trust/conflicts, hive) — the substrate the cognition stands on. Docs 27–31.

| # | Sev | Area | Finding | Doc |
|---|-----|------|---------|-----|
| R5-1 | HIGH | commitments | The relational lane is **starved by construction**: chat commitment extraction is default-OFF, requires a deadline cue even when on, and is wired to the wrong producer for casual threads — all three bootstraps off/mismatched. Root-causes "0 rows / lane starved." | [27](27-nmem-commitments-relational-bootstrap.md) |
| R5-2 | HIGH | skills | `find()` ranks by **attempts + cosine, never success rate or salience** — a 10/10-failed skill outranks a 1/1 success; decay can't demote; reward reaches the prompt text but never the order. | [28](28-nmem-skills-lifecycle.md) |
| R5-3 | HIGH | skills | The autonomous act→learn loop **never reinforces** (only manual MCP / dedup); `reinforce` overwrites `worked` with the last outcome, making a failed skill retirement-**exempt** forever. | [28](28-nmem-skills-lifecycle.md) |
| R5-4 | HIGH | hive | **Concern-persistence prune is globally unscoped** — in a hive, each agent's flush deletes every other agent's concerns; concern keys collide across agents (last-writer reassigns owner). | [31](31-nmem-hive-delegation-peer.md) |
| R5-5 | HIGH | hive | **Failure-memory `agent_id` split (R3-2) extended** — `symbol_failures` isn't in `owner_normalize._TABLES`, so even isolated agents never fold their `''` rows; in a hive, raw failures leak across agents and distilled lessons never reach the proposer. | [31](31-nmem-hive-delegation-peer.md) |
| R5-6 | HIGH/MED | LTM | Core `ltm.save()` has **no `metadata` param** → sym's hypothesis-evidence mem-path `TypeError`s; the raw-SQL fallback bypasses `ltm.saved`, so evidence rows skip sym extraction. (MED impact: API barely used.) | [29](29-nmem-ltm-search-substrate.md) |
| R5-7 | MED | LTM | Salience decays every cycle but **recall ranking ignores it by default** (`salience_rank_weight=0`); importance never enters the relevance score — recall order doesn't adapt to reinforcement. | [29](29-nmem-ltm-search-substrate.md) |
| R5-8 | HIGH(scope) | cognitive | The `CognitiveEngine` deja-vu/counterfactual **delegation layer is dead code** (zero callers) — the "learn from a similar past delegation" loop never runs. | [30](30-nmem-trust-conflicts-cognitive.md) |
| R5-9 | MED | trust | **Trust is landed but never spent**: the agent-trust tiebreaker can't fire under default (all 0.5), and `learned_trust` is off by default — the whole trust axis of belief revision is dormant. | [30](30-nmem-trust-conflicts-cognitive.md) |
| R5-10 | MED | conflicts | Entity-tier conflict resolution writes `superseded`, but `EntityMemory.search` has **no status filter** — a superseded entity belief keeps surfacing. | [30](30-nmem-trust-conflicts-cognitive.md) |
| R5-11 | MED | skills/hive | Skills dedup ignores `agent_id` while `find()` enforces it → **cross-agent skill contamination** (third instance of the owner-scope split class). | [28](28-nmem-skills-lifecycle.md) |
| R5-12 | MED | hive | Delegation outcome never records **who** delivered → `record_delegation_outcome` has no organic caller; peer reputation earned but never spent (hive-angle confirm of R1 #20). | [31](31-nmem-hive-delegation-peer.md) |
| — | LOW | (various) | embedding dim hardcoded 384 (non-384 provider warns then fails); `conflict.detected` event no subscriber; peer reply-correlation in-memory only (lost on restart); commitment flush depends on a live drive loop. | [29](29-nmem-ltm-search-substrate.md)/[30](30-nmem-trust-conflicts-cognitive.md)/[31](31-nmem-hive-delegation-peer.md)/[27](27-nmem-commitments-relational-bootstrap.md) |

> **R5 verdict — two system-wide patterns confirmed at the substrate:**
> 1. **"Reward reaches the label, never the order."** Retrieval ranking ignores the success signal at
>    *every* layer — sym procedures (R2 doc 11), nmem skills (R5-2), nmem LTM recall (R5-7). The
>    machinery to record success exists everywhere; no layer's retrieval consults it.
> 2. **The owner-scope write≠read/prune split** recurs — 3 of 5 owner-scoped subsystems have it
>    (concern-prune R5-4, failure-memory R5-5, skills R5-11). A `symbol_*`-without-`owner_agent`-predicate
>    lint would catch all three.

## What is genuinely closed and working (so it isn't re-audited)

- **Drives/arbiter/discharge** — pressure→intent→outcome-gated relief; discharge-success EWMA →
  setpoint → arbitration. The strongest loop. (doc 01)
- **Hypothesis grounding → LTP/LTD → activation**; "disputed" reachable via LLM judge (default on). (doc 03)
- **Prediction grounding → plasticity → activation**; somatic markers → activation + valence. (doc 04)
- **Outcome-surprise EWMA → pending-utterance delivery** (gated off by default). (doc 04)
- **Procedure plasticity** — goal outcome → procedure reward EWMA → retrieval ranking. (doc 06)
- **Postmortem** — `distill_failures` → `symbol_failures` → surfaced in recall. (doc 07)
- **Clustering → alias edges → activation.** (doc 07)
- **Obligation ledger** (extrinsic motivation) — fully wired into the meta-arbiter. (doc 04)
- **Metacog `reasoning_effort`** actuation (when enabled). (doc 02)
- **Relational engagement → attention boost** + narrative "My world" snapshot (default on). (doc 08)
- **Activation/plasticity/graph substrate** (R2) — spreading activation, degree-scaled firing
  thresholds, traversal counts → exploration/novelty, co-activation → Hebbian shortcuts, outcome →
  LTP/LTD → activation, surfacing-credit with anti-collapse diversity guard. Fully closed. (doc 10)
- **Drive economics** (R2) — gain-budget skip/recover, recall/competence backoff + recovery, neglect
  loop. No HIGH defect. (doc 14)
- **A2 procedure utility loop** — outcome → reward EWMA → retrieval order (the *other* procedural
  reinforcement path is dead; this one works). (doc 11)
- **Affect → self-deception conscience brake** + **regulation drive-pressure** side effects. (doc 12)
- **Outcome-surprise EWMA maths** + **extrinsic obligation ledger**. (doc 13)
- **Dreamstate orchestration** (R3) — well-sequenced, crash-isolated per step, correct ordering
  (grounding before retention; temporal sweeps after grounding). (doc 16)
- **Concurrency/transactions** (R3) — no data-corruption race; sync critical sections + row-atomic
  upserts. (doc 17)
- **Surfacing-echo → credit plasticity** (R3) — closed for graded (goal/action) turns; `used_ids`
  filled by nmem-sym's own `attribute_used_ids`. (doc 21)
- **Embedding dimension guarding** + **interoception source-signal SQL arithmetic** + **relational
  decay/attunement/budget maths** — all verified correct. (docs 19, 20)
- **Host pursuit/goal writeback** (R4) — `record_action_outcome`/`discharge_drive` on every pursuit
  outcome with correct args; competence/procedure/world-model/failure loops get real data. (doc 24)
- **Host perception path** (R4) — `augment_search` C1–C9 + continuity reach the LLM prompt; control
  seam forwards `reasoning_effort` to the backend. (doc 26)
- **Host `request_action` delegation loop** (R4) — delivered as a durable task, discharged on the
  terminal result via `record_request_result`. (doc 25)
- **nmem conflict detection+resolution** (R5) — runs by default; loser → superseded → filtered from
  LTM/shared recall (entity tier excepted). (doc 30)
- **nmem keeper election / delegation transport** (R5) — robust advisory-lock failover; durable
  transactional-outbox + idempotent-inbox task delivery. (doc 31)
- **Goals + coarse/scoped capability owner-scoping** (R5) — consistently owner-scoped end-to-end. (doc 31)
- **`memory.surfaced` + normal-save `ltm.saved` → sym extraction** (R5) — closed. (doc 29)

## Cross-cutting recommendations for the next engineer

1. **The self-model snapshot → interoception bridge is the single highest-leverage fix** (finding
   #1): one missing `interoceptor.update_cached_stats(...)` call blinds valence *and* appraisal
   *and* strands the entire hypothesis Phase-0 honesty metric suite (finding in doc 03).
2. **Add a "dead consumer" dimension to the healthcheck.** It already flags empty producers; a
   symmetric check ("this table is written but had 0 reads / this setter has 0 callers") would have
   caught findings #1, #2, #6, #7 automatically.
3. **Finish or revert migration 035's temporal machinery** (finding #3) — schema + index exist for
   a sweep that doesn't run; it reads as an unfinished feature.
4. **The goal lifecycle has three separate strand/resurrect defects** (#4, #5, #16) plus an
   undrained backlog (#17); the failure→remedy→re-plan loop is the shakiest state machine in the
   system and deserves a focused pass.

A recurring relational sub-pattern (findings #18–20): the **producers** are the dead link, not the
consumers — `nmem-sym` exposes `record_*` bridge methods that the host is expected to call but
doesn't. A "declared producer with 0 call-sites" check (in nmem-sym's own healthcheck, or a host
wiring test) would catch these.

5. **Two procedural reinforcement systems, one wired to nothing** (R2-1, R2-2): pick one. Either make
   retrieval order by `ltp/ltd_score` and demyelinate on failure, or drop the LTP/LTD surface and keep
   the A2 reward EWMA. Today a skill that goes bad is unlearnable.
6. **The affect cognitive-control surface is inert** (R2-3, R2-4, R2-6): regulation doesn't modulate
   retrieval, emotion doesn't widen the metacog gate, appraisal doesn't construct the category. If
   affect is meant to steer cognition (not just voice tone + self-deception), this is where to wire it.
7. **Decide the world model's fate** (R2-5): it's write-only. Either consume `predict_transition` in a
   planner/predictor or stop accumulating `symbol_transitions`.
8. **Two agent-facing surfaces overstate capability**: `capabilities.py` advertises "Learn P(S′\|S,A)"
   (write-only) and the explicit prediction/plasticity APIs (R2-10, R2-11) are dead. Align the
   declared capabilities with what actually closes.

The **R2 "rich signal, flat/null actuation" pattern** (world-model, temporal magnitude, regulation
breadth, appraisal construction, procedural LTP/LTD) is worth a single design decision: for each, the
computation exists and is correct — only the last wire to behaviour is missing or flattened. These are
cheap, high-leverage fixes precisely because the hard part (the signal) is already built.

## Coverage
Rounds 1+2 cover the cognition-bearing subsystems. **Audited & documented:** drives/arbiter, metacog,
hypothesis, prediction/surprise/appraisal, self-model/capability, goals/planning, extraction/
consolidation/dreamstate, relational, activation/plasticity/graph, procedural, affect/regulation,
temporal/world-model/reward, drive economics, api/mcp/schema.

**Round 3 covered:** dreamstate orchestration, relational internals, mcp/viz/status, embedding/sensory,
planning/remedy/failures internals, and concurrency (static). 

**Round 4** covered the nmem host integration surface (docs 22–26). **Round 5** covered the nmem core
memory substrate (docs 27–31). Between them the audit now spans the full stack: nmem-sym cognition
(R1–R3) → the host that drives it (R4) → the memory substrate under both (R5).

**Still open (Round-6 candidates):**
- **Live/stress harness** — R3 doc 17 (concurrency) and much of R5 are static reads; the hive
  owner-scope bugs (R5-4/5) and the reward-ignored-by-ranking claims should be confirmed against a
  running multi-agent deployment.
- **nmem consolidation.py** (95k lines) — the core consolidation engine, audited only at its seams
  (salience decay, conflict resolution, importance rescoring); its clustering/promotion internals are
  unread.
- **nmem search.py hybrid ranking** internals + `continuity.py`/`continuity_ab_eval.py` (the nmem-level
  continuity, distinct from the sym continuity_inputs).
- **nmem-viz** emit/consume reconciliation (R3 informational — ~85 emit types, many unhandled).
- The **broader agent shell** off the cognition path — `speaker.py`, `studio_server.py`,
  `visual_memory.py`, `auth.py`, `self_engineering.py`.
