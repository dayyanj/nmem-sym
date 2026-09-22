# Pass 008: drives, concerns and persistence

2026-09-22 · base commit `c91fe4104b4c436584319d1f959f0ca21c0c2c2e` · documentation only · findings open.

Scope: concern identity, decay, suspension, restart persistence, relief and drive arbitration. P1 = loss/misattribution of outstanding work; P2 = conditional persistence failure. Concurrent edits in other source files were present; none were made by this review.

## DRIVE-001 — P1 on shared databases: concern persistence crosses owner boundaries

**Evidence:** [load](../../src/nmem_sym/bridge.py#L2786) reads every `symbol_concerns` row. [Flush](../../src/nmem_sym/bridge.py#L2848) writes `owner_agent`, but then reads all keys and deletes those absent from its own store. The [primary key and identity](../../src/nmem_sym/concerns.py#L35) contain no owner.

**Case:** agents A and B have different concerns. A's flush deletes B's rows; restarting A can instead load B's concerns and rewrite them as A-owned. Same-target concerns collide directly.

**Fix/test:** scope load, prune and uniqueness by owner. Exercise alternating flushes and restarts of two agents against one database, including the same target.

## DRIVE-002 — P1: restart applies already-accounted decay again

**Evidence:** load computes `away = now - last_reinforced` and subtracts that interval from saved pressure (`bridge.py:2819–2832`). Flush saves the current, already-decayed pressure without a snapshot timestamp. Reinforcement time is not the time pressure was saved.

**Reproduction:** mocked load with saved pressure 0.5, last reinforcement at t=10, restart at t=110 and decay 0.001 returns 0.4, even if that 0.5 was saved immediately before restart. Frequent restarts can erase still-actionable concerns. Durable guilt is exempt.

**Fix/test:** persist the pressure's accounting timestamp and decay only unaccounted time; compare uninterrupted ticking with save/restart at the same wall clock.

## DRIVE-003 — P1 for contract concerns: ordinary decay bypasses settlement protection

**Evidence:** [relief and explicit resolution](../../src/nmem_sym/concerns.py#L415) protect `is_contract`; [decay_all](../../src/nmem_sym/concerns.py#L474) evicts any non-acting, non-durable concern at the floor without that protection. Suspension skips only calls made before expiry; the first event-driven decay after expiry can include the entire backoff interval.

**Reproduction:** a real `ConcernStore(floor=.01, max_per_drive=10, decay_rate=.01)` containing a recall query at pressure .5 with `is_contract=True` loses it after `decay_all(100)`, without authorized settlement. A once-seeded pending need can disappear before retry. A host that re-mirrors a still-open external need may restore it; that does not make this store transition settlement-safe.

**Fix/test:** preserve unresolved contract identity at the floor and account for suspended intervals. Test a single seeded query, a long event-wake gap and retry after backoff.

## DRIVE-004 — P2: one failed startup read can be followed by destructive pruning

**Evidence:** `bridge.py:2796–2810` sets `_concerns_loaded=True` before fetching, and leaves it set after failure. A later successful flush treats missing local concerns as departed and deletes their persisted keys.

**Case:** transient database read failure during startup, then database recovery. Loading is never retried; an empty local store can delete the durable snapshot.

**Fix/test:** distinguish successful load from attempted load; prohibit snapshot pruning until successful rehydration. Test failed first fetch followed by healthy persistence.

## Learning closure / validation

Object-targeted pressure, in-flight guards and authorized relief have consumers and focused tests; these findings concern loss of identity/state around them. Two isolated probes reproduced DRIVE-002/003; DRIVE-001/004 are SQL/control-flow traces. Existing concern, backoff, relief, honest-discharge, pressure-heartbeat and drive-registry tests: **152 passed, 8 skipped**. No live concern or database was changed.
