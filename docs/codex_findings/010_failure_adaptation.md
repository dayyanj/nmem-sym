# Pass 010: failure adaptation and obligations

2026-09-22 · base commit `c91fe4104b4c436584319d1f959f0ca21c0c2c2e` · documentation only · findings open.

Scope: raw failure capture, postmortem selection/upsert, remedy dispatch, acquisition goals and obligation lifecycle. P1 = stale diagnosis drives correction; P2 = corrective action lost after transient failure.

## FAIL-001 — P1: older diagnoses overwrite newer lessons for the same goal

**Evidence:** [postmortem selection](../../src/nmem_sym/postmortem.py#L73) processes undistilled failures newest-first. [Failure identity/upsert](../../src/nmem_sym/failures.py#L62) keeps one row per `(agent, action_type|goal_id)` and unconditionally replaces nonempty distilled fields and episode ID. There is no episode-time comparison.

**Case:** a goal first fails for missing credentials, then fails with a wrong strategy after credentials are fixed. If both episodes await distillation, the newer strategy lesson is written first; the older credential diagnosis overwrites it afterward. The same ordering occurs across batches. Older episodes can also trigger obsolete remedies after newer evidence has arrived.

**Impact:** later analogical retrieval sees a stale reason/recovery instruction, and remedy work may address a prerequisite already satisfied.

**Fix/test:** retain episode-level lessons or guard the current summary/remedy with evidence chronology. Test multiple failure classes for one goal, both within and across batches. This is a SQL/control-flow finding; no live database reproduction was run.

## FAIL-002 — P2: successful diagnosis retires an episode even when correction fails

**Evidence:** [distill_failures](../../src/nmem_sym/postmortem.py#L252) sets `persisted=True` after writing the lesson. Remedy failure does not clear that flag; the episode is then stamped `postmortem_at`. [apply_remedy](../../src/nmem_sym/remedy.py#L64) catches exceptions and returns `error`, which the caller only logs. Searches found no separate pending-remedy consumer.

**Reproduction:** real `distill_failures()` with mocked successful lesson persistence and remedy result `error` still executes the processed stamp. A transient reopen/acquisition write failure leaves the goal unchanged and removes this episode from future selection. Analogical recall may still surface its lesson; that does not retry the missing state transition.

**Fix/test:** checkpoint diagnosis separately from actionable remedy completion, with idempotent retries. Test successful diagnosis followed by a database outage during the remedy and recovery on the next cycle.

## Learning closure / validation

Failure lessons have an actual consumer in core `agent_core/lessons.py`, used by the default proposal builder. Remedy retry can reopen goals; capability gaps can emit acquisition/workaround goals. Those goal executions inherit PLAN-001's default-adapter limitation. `source_ref.postmortem` itself has no direct planner/default-builder reader found; lesson injection relies on separate analogical retrieval, so a reopened goal is not guaranteed to receive its exact attached lesson.

Obligation deadline/grace transitions, fulfillment and pressure have consumers. No additional defect is asserted from the bounded lifecycle inspection. Existing failure, postmortem, remedy and extrinsic tests: **74 passed**. External acquisition effectiveness and live obligation reconciliation were not exercised.
