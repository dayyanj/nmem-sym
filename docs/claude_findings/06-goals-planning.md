# 06 — Goals / planning / strategy

Files: [goals.py](../../src/nmem_sym/goals.py), [planning.py](../../src/nmem_sym/planning.py),
[strategy.py](../../src/nmem_sym/strategy.py), [remedy.py](../../src/nmem_sym/remedy.py),
[proposals.py](../../src/nmem_sym/proposals.py); host consumer
[nmem goal_store.py](../../../nmem/src/nmem/agent_core/goal_store.py).

Gate state (all default-**on** unless noted): `goal_dedup_enabled`, `goal_planning_enabled`,
`goal_registry_enabled`, `utility_plasticity_enabled`, `postmortem_remedy_goals`,
`strategy_memory_enabled`; `goal_lifecycle_external=False`.

## Findings

### BUG — HIGH — decompose can resurrect a terminal goal (dedup return path)
`create_goal` returns an **existing** goal id on a dedup hit ([goals.py:334-340](../../src/nmem_sym/goals.py#L334)),
and `_find_duplicate_goal` counts a goal as a duplicate when it is open **or ended within
`goal_dedup_terminal_cooldown_hours`**, with **no parent scoping**
([goals.py:238-258](../../src/nmem_sym/goals.py#L238) — verified: the query filters owner +
objective/embedding + `alive`, never `parent_id`). `decompose_goal` then treats any positive
id as a freshly-created child and UPDATEs it to `pursuing`
([goals.py:501-525](../../src/nmem_sym/goals.py#L501)). Sub-objectives are
`f"Establish: {node.label}"` (highly recurring), so dedup hits are likely. **Effect:** a
`failed`/`achieved`/`abandoned` goal inside the cooldown gets flipped back to `pursuing`, and a
goal belonging to a *different* parent is counted as this parent's sub-goal while keeping its old
`parent_id` (so it never counts toward that parent's progress denominator). Corrupts the
failure-learning loop.

### UNCLOSED LOOP — HIGH — remedy "wrong-strategy" reopen strands goals at `(pending, assessing)`
`remedy.py` reopens a failed *planned* goal to `status='pending', plan_state='assessing'`
([remedy.py:134-147](../../src/nmem_sym/remedy.py#L134)). **No path advances `(pending,
assessing)`:** the decompose step selects `status='pending' AND plan_state='none'`
([goals.py:1315,1479](../../src/nmem_sym/goals.py#L1315)); `assess_and_defer_goals` selects
`status IN ('active','decomposed','pursuing')` ([goals.py:820](../../src/nmem_sym/goals.py#L820));
`get_actionable_goals` plan_states are `('none','executing')`/`('planned','executing')`
([goals.py:1171](../../src/nmem_sym/goals.py#L1171)). `try_plan_goal` would accept it but is only
called from `assess_and_defer_goals`, which never selects a `pending` row. Net: the reopen arm of
the failure→remedy loop is a **dead-end** for any goal whose `plan_state` was not `'none'`.

### UNCLOSED LOOP — MED — plans/steps are written & validated but never executed or advanced
`try_plan_goal` writes `goal_plans` (`'accepted'`) + `goal_plan_steps` (`'pending'`) with bound
`capability_id`/`expected_hash`/args ([planning.py:549-561](../../src/nmem_sym/planning.py#L549)).
There is **no** `UPDATE goal_plans SET` and **no** update to `goal_plan_steps.state` anywhere in
nmem-sym/nmem/nmem-act, and `expected_hash` is read by nothing. Planned goals are drained by the
host `SymbolGoalStore` pursuing the goal *objective*, not the bound steps. Worse, the one reader of
step state — `interoception.py:313-317` counting steps `WHERE state='done'` for its
dominance-advancement metric — is **permanently 0** because nothing ever sets `'done'`. (G2b
execution is documented as unbuilt; the interoception term is a live, silently-wrong input.)

### UNCLOSED LOOP — MED — pre-existing goal-runaway backlog is not drained by any code
Confirms prior memory ([goal-runaway-and-dedup]). Dedup only suppresses **new** mints; it never
touches existing rows. No `DELETE FROM symbol_goals`/bulk-cleanup exists in src or migrations
(stop at 035). The 225 duplicate + 368 pending rows drain only through the normal lifecycle
(activate 5/tick → decompose → impasse → defer/abandon); duplicates that stay `pending` never
impasse-tick until activated. The backlog will bleed down slowly at best.

### UNCLOSED LOOP — MED — deferred goals with no actuators park forever
`assess_and_defer_goals` parks impassed no-route goals at `plan_state='deferred'`
([goals.py:854](../../src/nmem_sym/goals.py#L854)); deferred goals are excluded from dispatch,
from impasse-aging/visibility, and from abandon (`PLAN_ABANDON_OK` lists `'deferred'`,
[goals.py:133](../../src/nmem_sym/goals.py#L133)). On an agent with no registered actuators
`try_plan_goal` returns `(False, [])`, so re-assessment is always UNKNOWN and the goal is parked
forever — never pursued, never abandoned, never learned from. Intended "defer, never self-limit,"
but unbounded accumulation with no exit.

### BUG — MED — a parent with any failed/abandoned sub-goal can never auto-achieve
Progress credits only `achieved` sub-goals: `progress = achieved/total`
([goals.py:565-566](../../src/nmem_sym/goals.py#L565)) and `resolve_goal(...,'achieved')` fires
only at `progress >= 1.0`. One `failed`/`abandoned` sub-goal caps progress < 1.0 permanently, so
the parent lingers in `decomposed`, re-impasses, and exits only via `abandon_stale_goals`.

### BUG — LOW/MED — decomposed sub-goals never inherit parent priority (always 0.5)
The parent row fetched at [goals.py:450](../../src/nmem_sym/goals.py#L450) selects
`objective, objective_embedding, depth, owner_agent` — **not** `priority`. Then
`priority=goal.get("priority", 0.5)` ([goals.py:503](../../src/nmem_sym/goals.py#L503)) returns the
default because the column isn't in the Record. Every decomposed sub-goal is minted at 0.5.

## Learning-closure

- **Closed (works):** procedure plasticity — `resolve_goal` → `_reward_goal_procedures` →
  `procedural.reward_procedures` ([goals.py:640-703](../../src/nmem_sym/goals.py#L640)), default-on;
  achieve/fail/abandon updates the procedure reward EWMA that feeds retrieval ranking.
- **Advisory-only:** strategy memory (`induce_strategies` → `format_strategy_context`) injects
  prose into proposer context ([bridge.py:7391](../../src/nmem_sym/bridge.py#L7391)) — it never
  gates goal selection, priority, or drive pressure.
- **Partially dead:** failure→remedy — the workaround/acquisition arm closes; the wrong-strategy
  reopen arm is broken by the HIGH unclosed-loop above.

## Deployment footgun (LOW)
`goal_lifecycle_external` (config, default False) and nmem `goal_lifecycle.loop_enabled` (default
off) are two switches that must flip together, else `impasse_cycles` double-increments (the tick
runs in both `_dreamstate_goals` and `run_goal_lifecycle`). Documented atomic-cutover requirement.
