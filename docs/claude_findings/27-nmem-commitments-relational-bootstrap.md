# 27 — nmem core: commitment extraction & the relational-lane bootstrap (Round 5)

Round 5 audits the **nmem core memory substrate** (`/mnt/nas_projects/apps/nmem`, `src/nmem/`) that
nmem-sym reads/writes. Fixes here are in the `nmem` repo.

Files: [commitments.py](../../../nmem/src/nmem/commitments.py) (`CommitmentManager`),
[obligation_extraction.py](../../../nmem/src/nmem/agent_core/obligation_extraction.py) (the extractor).

## This doc resolves a standing mystery: *why the relational lane is starved / commitment extraction produced 0 rows.*

The relational thread producer `_sync_relational_threads_from_commitments`
([nmem-sym bridge.py](../../src/nmem_sym/bridge.py)) projects nmem's **open commitments** into the
relationships lane's `open_threads`. So the lane's supply of "remember + return" threads is exactly
nmem's commitment store. That store is empty by default, for **three stacked reasons**:

### FINDING — HIGH (root cause) — chat commitment extraction is default OFF
`maybe_impose_from_chat` (called per turn at [chat.py:358](../../../nmem/src/nmem/agent_core/chat.py#L358))
returns immediately unless `enabled()` is true — and `enabled()` is gated on
`NMEM_CHAT_OBLIGATIONS_ENABLED`, **default OFF**
([obligation_extraction.py:84-86](../../../nmem/src/nmem/agent_core/obligation_extraction.py#L84)). So
in a stock deployment **no commitment is ever extracted from conversation** → the commitment store stays
empty → the relational thread producer has nothing to project → the relational lane never bootstraps.
This is the base cause of the "0 rows / lane starved" observation.

### FINDING — MED — even when enabled, the cue pre-filter requires a DEADLINE, excluding the threads the lane wants
`looks_like_commitment` requires **both** a request cue AND a deadline cue in the same turn
([obligation_extraction.py:94](../../../nmem/src/nmem/agent_core/obligation_extraction.py#L94)):
```python
return bool(_REQUEST_CUE.search(message) and _DEADLINE_CUE.search(message))
```
Ordinary relational commitments ("I'll look into that", "let me get back to you") carry **no deadline**,
so they never clear the pre-filter and never reach the LLM. Only deadline-bearing requests become
commitments. So even with the flag on, the store fills only with formal, breach-bearing obligations.

### FINDING — MED (design mismatch) — the relational bootstrap is wired to the wrong producer
A deadline-bearing commitment becomes a **breach-bearing obligation** (mirrored into sym via
`commitments.impose` → `_mirror`, [commitments.py:245](../../../nmem/src/nmem/commitments.py#L245)). But
the relational lane wants the deadline-**less** "remember + return" thread — which nmem-sym's own config
explicitly says the obligation path "deliberately does NOT cover" and names the relational lane's
**missing bootstrap** (`companion_self_undertaking_enabled`, R1 doc 08 / config §13.1). That intended
bootstrap — `note_self_undertaking` — is wired in the host ([self_undertaking.py:154](../../../nmem/src/nmem/agent_core/self_undertaking.py#L154))
but is **also default OFF** (R4 scorecard). So **both** possible bootstraps are off by default, and the
one that's wired-to-the-producer (commitments) is a category mismatch: it can only ever supply formal
deadlined commitments, never the casual threads the "remember + return" lane is built for.

**Net:** the relational lane is starved by construction in a default deployment. To bootstrap it you must
either (a) set `NMEM_CHAT_OBLIGATIONS_ENABLED` **and** rely on users stating deadlines (which yields
obligations, not casual threads), or (b) enable `companion_self_undertaking_enabled` so volunteered
promises become threads. (a) alone will not populate the "things that matter" lane.

## Findings — commitments.py internals

### OBSERVATION — LOW — `flush_pending` belt-and-suspenders mirror is correct but depends on a live loop
`flush_pending` ([commitments.py:228](../../../nmem/src/nmem/commitments.py#L228)) re-mirrors commitments
queued before the sym bridge attached. nmem-sym's `_run_meta_arbiter` calls it once on the first tick
([bridge.py:2970-2974](../../src/nmem_sym/bridge.py#L2970)). Correct — but if drives are disabled the
meta-arbiter never runs, so a commitment queued pre-attach would never mirror. Edge case; low.

### Checked clean
`impose`/`confirm`/`abandon`/`renegotiate`/`record_event` correctly mirror status transitions into the
sym obligation ledger and back; `_scope`/owner handling is consistent; the authority gate
(`deference_gate` when `deference_authority_enabled`, else `open_gate`) is correctly threaded and its
weight feeds the obligation `authority`. No maths/owner-scope bug found in the manager itself — the
starvation is entirely in the **gating + producer choice** above, not the commitment plumbing.
