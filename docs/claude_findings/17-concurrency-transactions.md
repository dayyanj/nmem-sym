# 17 — Concurrency & transaction isolation (Round 3)

Cross-cutting static analysis of the two-pool architecture and the shared in-memory state between the
autonomous drive-tick task and host-driven MCP/actuation calls. (A live stress harness would be
needed to *observe* races; this is a reasoned read of where they could occur.)

## The execution model (established by reading the wiring)
- **One** background task runs the whole autonomous loop: `_drive_tick_loop` → `bridge.tick_drives`
  ([mcp_integration.py:311](../../src/nmem_sym/mcp_integration.py#L311)). `tick_drives` is awaited then
  the loop sleeps — **it never overlaps itself**.
- Host calls (`record_action_outcome`/`discharge_drive`/`augment_search`/`impose_obligation`/MCP tools)
  run on **other** asyncio tasks, concurrently with an in-flight `tick_drives`.
- Shared mutable in-memory state: the `DriveAccumulator` (drives dict, concern store, `_discharge_ewma`,
  `_starved_ticks`, `_winners`), the obligation ledger, `_activation_params`, various caches.
- asyncio is single-threaded/cooperative → interleaving happens **only at `await` points**.

## Verdict: no data-corruption race found; the shared-state critical sections are synchronous.

- **The concern store's mutating methods are all synchronous** (`relieve`/`resolve`/`boost`/`decay_all`/
  `scale_all`/`mark_acting`/`clear_acting`, [concerns.py](../../src/nmem_sym/concerns.py)) — no `await`
  inside them, so each mutation is atomic against other tasks. `feed_event`→`on_event`
  ([bridge.py:840](../../src/nmem_sym/bridge.py#L840)) is also sync. So the classic "dict changed size
  during iteration" can't be triggered by a concurrent `on_event`/`discharge` — the iterations at
  [concerns.py:327/486/543/…](../../src/nmem_sym/concerns.py#L327) run to completion within one slice.
- **DB counter updates are row-atomic single-statement upserts** (`SET x = f(x, EXCLUDED)`): capability
  stats, procedure reward, somatic markers, outcome expectations. Concurrent writes to the same row
  serialize on the Postgres row lock — correct (verified across R2 self-model/procedural).
- **Cross-pool reads are eventual-consistency-safe:** nmem-sym reads `nmem_long_term_memory` (written by
  nmem's pool) only for grounding/evidence — no cross-pool transactional invariant is assumed.

## Findings

### OBSERVATION — MED — a slow drive handler stalls ALL homeostatic maintenance (single-task, inline LLM)
Because the whole loop is one task and `_handle_drive_intent` runs **inline**, a handler that makes a
blocking LLM call holds the entire drive system for its duration. Handlers that do this:
- `verify` → `_do_verification` → `auto_ground_hypotheses` with the LLM judge
  ([bridge.py:6041](../../src/nmem_sym/bridge.py#L6041)),
- `extract` → `_do_extraction` → `extract_triples_llm`,
- `improve_capability`/`restore_capability` → `remedy.apply_capability_remedy` (LLM)
  ([bridge.py:5061,5148](../../src/nmem_sym/bridge.py#L5061)).

While such a call is in flight, nothing else in `tick_drives` advances: temporal awareness, obligation
deadline/grace/breach checks (`ledger.tick`), concern decay, curiosity mirroring, the belief-fall audit.
An obligation could cross its deadline seconds late because a verify intent was mid-LLM. This is a
*latency-coupling* property, not a correctness bug (event-mode is intentionally one-action-at-a-time),
but it means **LLM latency directly delays homeostatic timekeeping**. If deadline precision matters,
the obligation ledger tick should run on a cadence independent of the intent-dispatch task.

### RACE — LOW (benign) — tick-selected concern vs concurrent host `discharge` on the same key
`tick()` selects `top_concern`, `mark_acting`s it, then `await`s the handler; a concurrent host
`discharge(concern_key=…)` can `clear_acting` + `resolve`/`relieve` that same concern during the await.
When `tick()` resumes and settles by `top_concern.key`, the key may already be gone → `concerns.relieve`/
`resolve` on a missing key is a **no-op** (verified: lookups are `.get`-guarded, e.g.
[concerns.py:690](../../src/nmem_sym/concerns.py#L690) `discharge` returns on missing key). So the
outcome is a harmless double-settle, not corruption. The in-flight guard + `is not` revalidation pattern
(used in `_audit_damped_stamps`) is the intended coordination; the residual window is benign. Flagged so
a future refactor doesn't turn the no-op into an unconditional decrement.

### OBSERVATION — LOW — debounced persistence can write a slightly stale snapshot
`_maybe_flush_concerns`/`_maybe_flush_obligations`/`_maybe_flush_maturity` snapshot in-memory state then
`await` the DB write. A concurrent mutation during that await isn't reflected until the next flush.
Self-healing (debounced, re-flushed) and only matters across a crash in the window — low.

### OBSERVATION — LOW — obligation ledger mutated by both the tick and host lifecycle calls
`ledger.tick`/`_sync_obligation_goals` (tick task) and `impose_/confirm_/abandon_/renegotiate_obligation`
(host) both mutate the in-memory ledger. As with concerns, the mutating operations are synchronous, so
no mid-iteration corruption — but there is no explicit lock, so this relies on the sync-critical-section
property holding as the code evolves. Worth an invariant comment.

## What I verified
- `tick_drives` is awaited sequentially in the loop (never re-entrant); host paths are separate tasks.
- Concern-store mutators + `on_event`/`feed_event` are synchronous (no `await` in the critical section).
- DB EWMA/stat updates are single-statement upserts (row-atomic).
- `discharge` on a missing/renamed concern key is a guarded no-op.
