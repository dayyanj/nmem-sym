# 31 — nmem hive / delegation / peer: multi-agent cognition & owner-scoping (Round 5)

Files: [delegation.py](../../../nmem/src/nmem/agent_core/delegation.py), [peer.py](../../../nmem/src/nmem/agent_core/peer.py),
[hive.py](../../../nmem/src/nmem/agent_core/hive.py); owner-scoping in nmem-sym `bridge.py` /
`owner_normalize.py` / `concerns.py`. In a hive, N agents share one graph DB and must be owner-scoped by
`agent_id`. Default flags are all on (`failure_memory_enabled`, `postmortem_mode="active"`,
`self_capability_enabled`, `concern_persistence_enabled`, `relational_self_enabled`), so these splits are
**live, not dormant.**

## Findings

### BUG — HIGH (hive) — concern-persistence prune is globally unscoped: agents delete each other's concerns
`_maybe_flush_concerns` writes owner-scoped (`owner_agent = self.effective_owner()`,
[bridge.py:2887](../../src/nmem_sym/bridge.py#L2887)) but the prune is **not**:
```python
keep = store.native_keys()                                    # THIS agent's live concerns
existing = await pool.fetch("SELECT key FROM symbol_concerns") # ← no owner scope
stale = [row["key"] for row in existing if row["key"] not in keep]
await pool.execute("DELETE FROM symbol_concerns WHERE key = ANY($1::text[])", stale)
```
([bridge.py:2890-2895](../../src/nmem_sym/bridge.py#L2890)). On a shared graph, agent A's flush deletes
**every** concern row whose key A doesn't currently hold — i.e. **all of agent B's concerns.** Each
agent's flush nukes the others'. Compounded by key collision: `symbol_concerns.key` is a global
`TEXT PRIMARY KEY` with no owner component (`concern_key() = f"{drive}:{target_kind}:{…}"`,
[concerns.py:64](../../src/nmem_sym/concerns.py#L64)), so two agents concerned about the same shared
node produce the **same key** → `ON CONFLICT (key) DO UPDATE … owner_agent=EXCLUDED` silently reassigns
the row to the last writer. **Fix:** scope both the prune SELECT/DELETE and the key by `owner_agent`.

### BUG — HIGH — failure-memory `agent_id` split (R3-2) confirmed + extended
Re-confirms R3-2 with the full three-key picture: raw write → `''`
([bridge.py:4460](../../src/nmem_sym/bridge.py#L4460)); proposer-time surface read → also `''`
([bridge.py:7405](../../src/nmem_sym/bridge.py#L7405)); postmortem distillation → `effective_owner`
([postmortem.py:219-268](../../../nmem/src/nmem/agent_core/../../../nmem-sym/src/nmem_sym/postmortem.py#L219)).
**New detail:** `symbol_failures` is **not** in `owner_normalize._TABLES`
([owner_normalize.py:31-48](../../src/nmem_sym/owner_normalize.py#L31)), so even an isolated agent that
sets `recall_agent_id` (e.g. michelle) never folds its `''` rows onto its owner — the one-time
normalization that fixes this for other tables skips failures. Contrast the sibling **capability** path,
which was fixed to use `effective_owner()` ([bridge.py:4384,4441](../../src/nmem_sym/bridge.py#L4384)).
So in a hive: (1) raw failures leak across agents (all under `''`), and (2) distilled lessons land under
owner but the proposer reads `''` → distillation never reaches the actor.

### UNCLOSED LOOP — MED — delegation outcome never feeds peer-collaboration learning
The requester's completion path (`on_task_complete` → `record_request_result`
[bridge.py:1244](../../src/nmem_sym/bridge.py#L1244)) marks the row terminal and resolves the acquisition
goal, but never records **who** delivered it. `record_delegation_outcome` — the seam that would build
"who I can count on" relational evidence toward the peer (correctly `effective_owner()`-scoped,
[bridge.py:3250](../../src/nmem_sym/bridge.py#L3250)) — has **no organic caller** (only its def + a
comment). So an agent learns "I got capability X" but never "peer P is reliable at task T." **Peer
reputation is earned but never spent** — the hive-angle confirmation of R1 #20.

### BUG — LOW — peer reply-correlation is in-memory only; lost across restart
`PeerExchangeSink._awaiting` ([peer.py:304](../../../nmem/src/nmem/agent_core/peer.py#L304)) holds
`msg_id → (Utterance, sent_time)` in a dict. A threaded peer `response` arriving after a restart finds
nothing (`correlate_reply` returns False) and falls through to plain journaling — the
`record_response`/`record_comms_response` learning for that delivered utterance is dropped. The durable
comms request row survives; the comms-skill learning signal does not.

## Verified SOUND (no split / no bug — recorded so it isn't re-audited)
- **Goals** are consistently owner-scoped end-to-end (every `create_goal`/`resolve_goal`/
  `update_goal_progress` passes `owner_agent=effective_owner()`; reads filter `($N IS NULL OR
  owner_agent=$N)`). No split.
- **Capability** (coarse + scoped), **concern write**, **relational A/B arm**, delegation-event/conflict
  producers all use `effective_owner()` at write.
- **Keeper election / failover** is robust: dedicated non-pooled connection holding a session advisory
  lock, per-cycle gate on live-lock possession, watch loop that `verify()`s + revokes on silent drop then
  re-acquires atomically. Residual split-brain window only under a silent partition `is_closed()` misses,
  bounded by the watch interval — documented.
- **Delegation transport** (delegation.py) is durable end-to-end: transactional outbox resend +
  idempotent inbox on `task_id` + token-conditioned terminal write + lease/heartbeat crash recovery. No
  dropped-result or double-execute path found; startup-window retries are reserved out of cognitive memory.

## Owner-scoping scorecard (the "systemic attribution bug" class)
| Subsystem | Write | Read/Prune | Status |
|---|---|---|---|
| Goals | owner | owner | ✅ sound |
| Capability (coarse+scoped) | owner | owner | ✅ sound (was fixed) |
| Concern **persist** | owner | **unscoped prune + unscoped key** | ❌ HIGH (this doc) |
| **Failure memory** | `''` raw / owner distilled | `''` surface / owner distilled | ❌ HIGH (R3-2) |
| Skills dedup vs find | ignores agent_id | `find` enforces agent_id | ❌ MED (doc 28 B4) |

Three of five owner-scoped subsystems have a write≠read/prune split. The pattern the `effective_owner`
docstring warns about is real and recurs; a lint that flags any `symbol_*` prune/read without an
`owner_agent` predicate would catch all three.
