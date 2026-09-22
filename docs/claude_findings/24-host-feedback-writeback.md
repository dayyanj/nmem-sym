# 24 — nmem host: feedback / actuation writeback (Round 4)

Files (nmem repo): [actuation.py](../../../nmem/src/nmem/agent_core/actuation.py) (the "experiential
sink"), [goal_store.py](../../../nmem/src/nmem/agent_core/goal_store.py),
[lessons.py](../../../nmem/src/nmem/agent_core/lessons.py), [skills.py](../../../nmem/src/nmem/skills.py),
[actors/__init__.py](../../../nmem/src/nmem/agent_core/actors/__init__.py).

## Verdict: the pursuit (goal/drive) writeback is well-closed; the conversation and skill loops are not.

**Closed & correct (verified):** `record_action_outcome` fires on **every** pursuit outcome (success
and failure, [actuation.py:44](../../../nmem/src/nmem/agent_core/actuation.py#L44)) with correctly-shaped
args — `goal_id`, `action_type`, `source` (per-drive via `proposal_source`,
[goal_store.py:36](../../../nmem/src/nmem/agent_core/goal_store.py#L36)), `procedure_ids`,
`outcome_status`/`error`/`block_kind`; all awaited. `discharge_drive` fires on verified `drive:`
outcomes only ([actuation.py:87](../../../nmem/src/nmem/agent_core/actuation.py#L87)). `infra` outcomes
are correctly dropped (actuator never ran, [actuation.py:32](../../../nmem/src/nmem/agent_core/actuation.py#L32)).
So competence / procedure-reward / world-model / failure loops get real data **for pursuit turns**.

## Findings

### UNCLOSED LOOP — HIGH — conversation turns never report a surfacing outcome (chat surfacing-credit is dead)
`record_surfacing_outcome` has **exactly one caller** repo-wide: the pursuit sink
([actuation.py:74](../../../nmem/src/nmem/agent_core/actuation.py#L74)), gated on a pursuit `turn_id`.
Chat turns take a different path: `chat.py:167` mints `surf_turn_id`, `augment_search` writes a ledger
row, and `chat.py:331` calls `record_surfacing_answer` — which records only the answer and **leaves
`outcome` NULL** ("graded later by affect/feedback", [bridge.py:4336](../../src/nmem_sym/bridge.py#L4336)).
**Nothing ever grades them** — no `record_surfacing_outcome` caller in `affect.py`/`voice.py`/anywhere.
So every chat ledger row keeps `outcome IS NULL`, and the offline `surfacing_credit`/`attribute_used_ids`
(both filter `outcome IS NOT NULL`) can never reinforce hypotheses surfaced into conversation. This is
the host-side root of R3-5 — for a chat-first deployment the entire surfacing-echo plasticity loop is
dark. **Fix: grade converse turns** (even a coarse affect/thumbs signal → `record_surfacing_outcome`).

### UNCLOSED LOOP — MED — `reinforce_skill` is never called from the autonomous act→learn loop
`bridge.reinforce_skill` (LTP/LTD on a mirrored procedure) is reached only via `mem.skills.reinforce`
([skills.py:422](../../../nmem/src/nmem/skills.py#L422)), whose only callers are dedup coalescing
([skills.py:222/231](../../../nmem/src/nmem/skills.py#L222)) and the **manual** `memory_skill_reinforce`
MCP tool. The reflective sink only *records* new skills, never reinforces a **reused** one. So on a real
pursuit, existing skill rows + their mirrored procedures are **never reinforced on success or failure** —
salience just decays. (Compiled *procedures* recalled via `recall_lessons` ARE rewarded through the
separate A2 `procedure_ids` path — but skills proper are not.) This is the host-side companion to R2's
procedural findings: the LTP/LTD surface is disconnected *and* never driven.

### BUG — MED — host collapses `error`/`blocked` into coarse `status="failure"`, mis-training three loops
[actuation.py:47](../../../nmem/src/nmem/agent_core/actuation.py#L47): `status = "success" if verified
else "failure"`, and `verified = (outcome.status == SUCCESS)` ([actors/__init__.py:111](../../../nmem/src/nmem/agent_core/actors/__init__.py#L111)),
so **gate-blocked and errored runs both arrive as coarse `"failure"`.** On the sym side the coarse
status drives three loops that then mis-learn:
- coarse capability: `success=(status=="success")` → an infra error / gate-block counts as **incompetence**
  ([bridge.py:4382](../../src/nmem_sym/bridge.py#L4382)) — this is the host-side cause of R2 doc 05 B1;
- failure-memory: fires on `status in ("failure","error")` → a gate-block is distilled as a real failure lesson;
- world-model: `next_state=status` → records coarse `failure`, never the true `blocked`/`error`.

**Mitigation the host does provide:** it forwards `outcome_status`/`error`/`block_kind`
([actuation.py:58](../../../nmem/src/nmem/agent_core/actuation.py#L58)), and sym's **scoped** competence
path correctly gates on `outcome_status` (blocked/error = ineligible). So the newer scoped loop is clean;
the coarse capability / failure / world-model loops are polluted because they read the flattened `status`.
Fix: pass the true status to the coarse loops too (sym already accepts it).

## Checked clean / low
- `SymbolGoalStore.resolve` only updates goal status ([goal_store.py:102](../../../nmem/src/nmem/agent_core/goal_store.py#L102)) —
  correct division of labor; goal outcomes reach sym via the episode's `goal_id`.
- Every writeback is `try/except log.warning` (fail-open) — acceptable, but a persistently broken
  `record_action_outcome` would surface only as a warning, not a failure (LOW).
- Default pursuits use `action_type="llm_tool_call"` ([runtime.py:717](../../../nmem/src/nmem/agent_core/runtime.py#L717)),
  so coarse capability/world-model buckets are one generic bucket per drive rather than per-tool (design, LOW).
