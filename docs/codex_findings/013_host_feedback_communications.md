# Pass 013: host feedback and communication delivery

2026-09-22 · `nmem-sym` inspected from base `c91fe4104b4c436584319d1f959f0ca21c0c2c2e` through `9dd12960833d629c2f2cd78f1206e4e197c4026b`; core `nmem` through `8e6266fdbb4f381849f8b799ad793e8b7dab4cc6`; `nmem-act` `187b0d1ce8affa1d0b55143f9cd9fb27d05d0a32` · documentation only · findings open.

Scope: default proposal/outcome adapters, scoped competence credit, drive settlement, surfacing attribution/plasticity and pending-utterance dispatch. P1 = incorrect or lost learning; P2 = conditional communication starvation/duplication. Custom host adapters can differ.

## FEED-001 — P1: “nothing was used” receives full credit

**Evidence:** [echo attribution](../../src/nmem_sym/surfacing_echo.py#L157) persists a valid empty `used_ids=[]` when the answer used no hypothesis. [credit_surfacing](../../src/nmem_sym/plasticity.py#L227) tests the list's truthiness, so both explicit empty attribution and missing attribution credit every surfaced edge at full strength.

**Reproduction:** real credit function with `used_ids=[]`, positive outcome and surfaced edge 9 calls LTP on edge 9. A fully unused surface receives more credit than unused edges accompanying one genuinely used hypothesis (which get the reduced refresh factor).

**Fix/test:** distinguish unattempted/failed attribution from a successful empty result. Test all three states through echo→credit; explicit non-use must not receive full use credit.

## FEED-002 — P1: outcome credit and its completion marker are not atomic

**Evidence:** [credit_surfacing](../../src/nmem_sym/plasticity.py#L182) reads uncredited rows without claiming them, applies graph changes and only afterward stamps them (`:289–297`). [apply_ltp/apply_ltd](../../src/nmem_sym/plasticity.py#L58) swallow update exceptions; the caller cannot distinguish success.

**Reproduction:** inject an exception only for `UPDATE symbol_edges` and allow the ledger update. The real credit function reports one credited row/one LTP edge and stamps completion despite the failed edge update. Conversely, a marker failure or two concurrent readers can apply the same feedback again. Somatic-marker failure is also followed by stamping.

**Fix/test:** transactional claim→apply→checkpoint on one connection, or durable per-outcome idempotency keys. Test edge failure, checkpoint failure and concurrent consumers. Count actual committed changes rather than attempted edge IDs.

## FEED-003 — P1 for default goal pursuit: retries share the deduplication identity

**Evidence:** core [default proposal](../../../nmem/src/nmem/agent_core/proposal.py#L99) always assigns `id=f"pursue:{gid}"`. [Scoped competence](../../src/nmem_sym/bridge.py#L4240) credits a proposal ID only once per bridge process, assuming each retry has a new ID.

**Reproduction:** real bridge calls for a failure then a successful retry, both `proposal_id='pursue:7'`, produce `scoped_ok=1, duplicate=1`; only the first result reaches the scoped capability writer. A failed first write also adds the ID to this set, preventing retry. The set is not durable, so restarting can instead admit a replay as new evidence.

**Impact:** learning cannot recognize improvement across attempts at the same goal, precisely where adaptation matters.

**Fix/test:** separate stable goal ID, unique execution-attempt ID and delivery ID; persist credit idempotency with the update. Test retry success, duplicate delivery, failed persistence and process restart together.

## FEED-004 — P1 for targeted outward work: default completion relieves whichever concern is now on top

**Evidence:** [goal creation](../../src/nmem_sym/goals.py#L403) preserves the originating concern as `source_ref.target_key`. Core [experiential sink](../../../nmem/src/nmem/agent_core/actuation.py#L94) calls `discharge_drive` with only the drive name. [Drive discharge](../../src/nmem_sym/drives.py#L685) consequently chooses the current top concern, rather than the concern whose work finished.

**Case:** concern A launches a goal; before completion, concern B becomes highest-pressure for that drive. A's success relieves B and leaves A unresolved or guarded. Target-specific discharge authorization protects some contract concerns, but ordinary concerns still permit this wrong-target relief.

**Fix/test:** carry the originating key through proposal and completion and pass it to discharge. Test changing concern priorities while an action is in flight and duplicate late completions. This finding is source-traced, not a live host reproduction.

## COMMS-001 — P2: an undeliverable queue prefix blocks ready messages

**Evidence:** [dispatch query](../../src/nmem_sym/dispatch.py#L132) selects the oldest `LIMIT` pending rows before checking recipient presence or worth. Skipped rows remain pending at the front.

**Reproduction:** batch size 1, oldest row addressed to an absent recipient, second row addressed to a present recipient. Three real dispatch calls deliver nothing. A low-worth oldest row has the same effect. Expiry may eventually clear a prefix if separately enabled; the dispatcher has no fairness/progress mechanism itself.

**Fix/test:** filter eligible recipients in the query, paginate through skipped candidates, or maintain next-attempt scheduling. Test a full batch of blocked rows ahead of a deliverable row.

## COMMS-002 — P2: concurrent or incompletely checkpointed delivery repeats messages

**Evidence:** `dispatch.py:132–235` reads pending rows without a claim, calls the host delivery function, then marks delivered. A mark failure leaves the row pending despite successful delivery; no delivery token or state prevents its next delivery.

**Reproduction:** synchronize two real dispatch calls before their delivery callbacks return. Both callbacks receive the same row; both then mark it delivered.

**Fix/test:** claim with a lease and use recipient-side idempotency tied to utterance ID; a database transaction alone cannot atomically commit external delivery. Test concurrent dispatch and “delivery succeeded, checkpoint failed.” Duplicate outreach can also pollute response attribution and learned communication value.

## Validation / remaining boundary

Five isolated probes reproduced FEED-001/002/003 and COMMS-001/002. Existing dispatch, pending utterance/decay, comms return-loop, competence-contract and drive-surface tests: **96 passed**, with one unawaited-`AsyncMock` warning in the existing competence test setup. No message was sent and no live outcome recorded.

The return loop is present: host outcomes reach episodes, procedure rewards, surprise and graph credit. These defects affect its attribution, exactly-once behavior and execution identities. The MCP/API surface is not evidence of autonomous use by itself. This pass does not claim exhaustive coverage of every MCP endpoint, custom executor, transport or deployment configuration.
