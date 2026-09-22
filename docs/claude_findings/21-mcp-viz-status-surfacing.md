# 21 — MCP tools / viz / drive events / status / surfacing-echo (Round 3)

Files: [mcp_tools.py](../../src/nmem_sym/mcp_tools.py), [viz_events.py](../../src/nmem_sym/viz_events.py),
[drive_events.py](../../src/nmem_sym/drive_events.py), [status.py](../../src/nmem_sym/status.py),
[surfacing_echo.py](../../src/nmem_sym/surfacing_echo.py).

## REFUTED SUSPICION (recorded) — the surfacing_echo → credit loop IS closed
The "used hypotheses" credit path is **not** always empty. Full chain verified:
1. `_write_surfacing_ledger` writes the row with `used_ids='[]'`, `outcome=NULL` ([bridge.py:7363](../../src/nmem_sym/bridge.py#L7363)).
2. host stamps `produced_answer` (`record_surfacing_answer`, [nmem chat.py:331](../../../nmem/src/nmem/agent_core/chat.py#L331)).
3. host stamps `outcome` (`record_surfacing_outcome`, [nmem actuation.py:74](../../../nmem/src/nmem/agent_core/actuation.py#L74)).
4. **nmem-sym's own offline pass** fills `used_ids`: `attribute_used_ids`
   ([surfacing_echo.py:157](../../src/nmem_sym/surfacing_echo.py#L157)), called from
   [dreamstate.py:1055](../../src/nmem_sym/dreamstate.py#L1055) right before `credit_surfacing`.
5. `credit_surfacing` consumes `used_ids` → path_edges → LTP/LTD ([plasticity.py:223](../../src/nmem_sym/plasticity.py#L223)).
Both flags default on. So for **graded (goal/action) turns** the echo-back credit is real — doc 10's
"substrate closed" holds. The caveat is which turns get graded → finding below.

## Findings

### UNCLOSED LOOP — MED — converse-only turns are never graded, so their surfacing credit loop is dark
`record_surfacing_outcome` — the **only** writer of the ledger `outcome` column — is called from exactly
one production site: the experiential sink for goal/action turns ([nmem actuation.py:74](../../../nmem/src/nmem/agent_core/actuation.py#L74)).
Verified: no other caller in any repo. `record_surfacing_answer`'s docstring claims converse turns are
"graded later by affect/feedback" ([bridge.py:4327](../../src/nmem_sym/bridge.py#L4327)) and
`relational_eval.py:263` repeats it — **but no such affect/feedback grading path exists.** Since both
`attribute_used_ids` and `credit_surfacing` filter on `outcome IS NOT NULL`, a **conversation-only
deployment** (no goal actuation firing) keeps every ledger row at `outcome=NULL` and the entire
surfacing-echo + credit loop is **dark**. The surfacing-plasticity learning only works to the extent the
agent runs goal/action turns.

### BUG — MED — `memory_hypothesis_explain` returns double-encoded JSON for every JSONB field
The graph pool is created with no jsonb codec (`asyncpg.create_pool(dsn, …)` with no `init=`/
`set_type_codec` anywhere), so asyncpg returns JSONB columns as **raw JSON strings**. The codebase
handles this everywhere via defensive `raw if isinstance(raw, list) else json.loads(raw)` — but
`mcp_tools.py:216` does a bare `dict(row)`:
```python
return _dumps({"hypothesis": dict(row)})
```
So `path_nodes`, `path_edges`, `evidence_ids`, `competes_with`, `grounded_by`, `seed_node_ids` reach the
agent as strings (`"path_edges": "[1, 2, 3]"`), not arrays — the lineage view's structured fields arrive
opaque. (`memory_hypothesis_list` is unaffected — no JSONB columns in its SELECT.) Fix: `json.loads` the
JSONB fields before returning, or register a jsonb codec on the pool.

### BUG — LOW — `drive_emit` mutates the caller's dict
`drive_events.py:78` `payload.setdefault('type', event_type)` mutates the passed dict by reference. At
[surprise.py:196-197](../../src/nmem_sym/surprise.py#L196) the same `payload` is handed to `drive_emit`
then `viz_emit`, leaking a redundant `'type'` key into the viz event. Cosmetic.

### ROBUSTNESS — LOW — fire-and-forget viz/drive tasks keep no reference; status.py direct index
- `viz_events.py:85`/`drive_events.py:83` do `asyncio.create_task(result)` without retaining the task
  (GC-cancellation + swallowed-exception risk). **Inert in production** — the live viz + drive handlers
  are both sync, so no task is created; only an async third-party handler would hit it.
- `status.py:213` uses `health["subsystems"].get("emotion", {})`... actually indexes `subsystems`
  directly where every other access uses `.get`; safe today (healthcheck always sets the key) but a gap
  in the diagnostic-of-last-resort.

### INFORMATIONAL — emit/consume drift between nmem-sym viz events and nmem-viz
nmem-sym emits ~85 distinct `viz_emit` types; `nmem-viz`'s `EventHandler.ts` has no `case` for a large
subset (e.g. `affect.reckon`, `affect.self_deception`, `competence.remedy`, `hypothesis.unfalsified`,
`goal.deduped/failed`, `utterance.delivered`, `relationship.created`, `outcome.surprising`). They no-op
in the frontend. Not a functional defect (viz is best-effort, bounded queue, drop-on-full) but the sets
have drifted — worth a reconcile if the dashboard is meant to show the newer subsystems.

## Checked clean
The other 6 MCP tools' arg parsing/coercion (`limit` clamp handles None/0/float; verdict validation;
`int(hypothesis_id)` inside try); `viz_emit`/`drive_emit` per-handler failure isolation (never raise into
callers); `drive_emit` delivery into `feed_event`→`EVENT_PRESSURE_MAP`.
