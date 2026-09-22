# 05 — Self-model / capability / competence

Files: [self_model.py](../../src/nmem_sym/self_model.py), [self_model_types.py](../../src/nmem_sym/self_model_types.py),
[capability.py](../../src/nmem_sym/capability.py), [capability_canon.py](../../src/nmem_sym/capability_canon.py),
[remedy.py](../../src/nmem_sym/remedy.py); competence projection in
[bridge.py](../../src/nmem_sym/bridge.py) (`_refresh_competence_projection`,
`record_action_outcome` → `_record_capability_from_outcome`).

Gate state: `self_capability_enabled=True`, `metacog_scoped_competence_enabled=True`,
`metacog_scope_source_enabled=True` (all default-on **writes**); `metacog_enabled=False`,
`metacog_recommend_mode="off"` (the **read** path is off by default).

> Cross-ref: the self-model *also* computes prediction/hypothesis accuracy that never reaches
> interoception — see the HIGH finding in `04-prediction-surprise-appraisal.md` (`update_cached_stats`
> has zero callers). That is arguably the single biggest self-model dead-end.

## Findings

### UNCLOSED LOOP — HIGH — `self_capability_scoped` is written by default but never read
The write path is on by default and fires on every goal-linked outcome:
`record_action_outcome` → `_record_scoped_capability_from_outcome`
([bridge.py:4239-4255](../../src/nmem_sym/bridge.py#L4239)) → `record_scoped_capability_outcome`
([capability.py:330](../../src/nmem_sym/capability.py#L330)). The **only** reader is
`assess_scoped_capability` ([capability.py:362](../../src/nmem_sym/capability.py#L362)), called
only from `metacog.gather_signals` ([metacog.py:355](../../src/nmem_sym/metacog.py#L355)), which
needs `ctx.scope_node_id`. **No host ever supplies `scope_node_id`:** the sole builder of the
`control_recommendations` context ([nmem chat.py:489-493](../../../nmem/src/nmem/agent_core/chat.py#L489))
passes only `agent_id`/`task`/`actuators`; `scope_node_id` appears nowhere in `nmem`/`nmem-act`
(verified by grep). And the whole metacog read path is off by default anyway. The code admits it
([metacog.py:349](../../src/nmem_sym/metacog.py#L349) — "no live consumer supplies scope_node_id
yet … this read path is dormant"). So the entire scoped-competence feature (accrual + node-merge
fold in `cluster.py`) is **inert** while still writing rows every outcome.

### BUG — MED — `status="error"` is folded into coarse capability stats as a failure
`record_action_outcome` records the coarse stat for `status in ("success","failure","error")`
([bridge.py:4223](../../src/nmem_sym/bridge.py#L4223)) with `success=(status=="success")`, so an
**infra/error** outcome lands as `task_success=0.0`. The coarse table is exactly what the
competence drive reads ([bridge.py:1658](../../src/nmem_sym/bridge.py#L1658)
`SELECT mean_task_success FROM self_capability_stats`), so an error mints competence pressure as if
the capability were weak. The **scoped** path 20 lines down applies the opposite, correct rule
("error is NOT incompetence" → `counters["ineligible"]`, [bridge.py:4234-4247](../../src/nmem_sym/bridge.py#L4234)).
Asymmetric. Mitigated in production because the live sink
([nmem actuation.py:32-45](../../../nmem/src/nmem/agent_core/actuation.py#L32)) early-returns on
`infra` and only sends `success`/`failure` — so `error` rarely reaches here. Hence MED.

### LEARNING — MED — competence discharge is gated on a metric the remedy arm doesn't move
The recovery path is correct and one-shot: the contract concern resolves + records the discharge
when `measured[cap] >= threshold` ([bridge.py:1713-1719](../../src/nmem_sym/bridge.py#L1713)). But
discharge keys on the **original** capability (=`action_type`) recovering, while `improve_capability`
delegates to `remedy.apply_capability_remedy`, which produces either a workaround sub-goal bound to
a **different** owned capability `alt` or an acquisition chain for a **new** capability name `acq`
([remedy.py:416-450](../../src/nmem_sym/remedy.py#L416)). Neither re-attempts the weak `action_type`,
so neither raises its `mean_task_success`. The drive discharges only if the agent *independently*
re-attempts the weak action and succeeds — recovery is **incidental, not caused** by the remedy.

### LEARNING — MED — `mean_task_success` is a non-decaying cumulative mean → recovery gets arithmetically unreachable
`mean_task_success = (mean*sample_size + new)/(sample_size+1)`
([capability.py:64-70](../../src/nmem_sym/capability.py#L64)) — no window/decay/EWMA. A capability
with N accumulated failures needs ~N successes to cross the 0.3 limitation threshold, so a
capability that has *started* succeeding keeps competence pressure standing for a very long time.
Unlike the drives' own EWMA elsewhere, this signal is sticky. Consider a windowed/EWMA variant.

### UNCLOSED LOOP — MED — the metacognitive `assess_capability` (stance/known/confidence) has no consumer
`capability.assess_capability` + its `viz_emit("capability.assessed")`
([capability.py:173-189](../../src/nmem_sym/capability.py#L173)) — the function the module markets
("act confidently where known-strong, TEST where unfamiliar") — is called from nowhere in
production (only tests + two comments). The coarse table is *not* dead (it is surfaced as prose via
`format_capability_context` and read structurally by the competence projection's raw SQL), but the
**stance assessment** is never wired to any decision.

### BUG — LOW — unbounded per-process growth of `_scoped_credited` / `_scope_counters`
`bridge._scoped_credited` (idempotency guard on proposal_ids) is only ever `.add`-ed, never trimmed
([bridge.py:4244,4254](../../src/nmem_sym/bridge.py#L4244)) — a slow memory leak on a long-running
agent.

## Checked clean
Incremental running-mean arithmetic in `_UPSERT_SQL`/`_SCOPED_UPSERT_SQL` is correct; the
atomic fold-and-delete merge is sound; `RemedyLLMUnavailable` correctly routes transient LLM
outages to `error` (non-attempt); tables are lazily created (no unused-migration-table issue).
