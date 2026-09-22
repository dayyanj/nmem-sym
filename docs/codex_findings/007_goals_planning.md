# Pass 007: goals, planning and executor handoff

2026-09-22 · `nmem-sym` commit `c91fe4104b4c436584319d1f959f0ca21c0c2c2e`; core `nmem` boundary at `6a42edabb1f5866e3cfef62b4a6c5ed69943a57d` · documentation only · findings open.

Scope: decomposition, actionable/claim/resolve states, feasibility plans, and the checked-in default pursuit adapter/builder. `nmem-act` pursuit was inspected read-only to follow claim/recovery. P1 = blocked or misdirected goal execution; P2 = conditional outcome-credit defect.

## GOAL-001 — P1: finding a procedure strands a child as already in flight

**Evidence:** `goals.py:512–526` marks a decomposed child `status='pursuing'` as soon as `find_matching_procedures()` returns a match. It only stores procedure IDs; it starts no executor. `get_actionable_goals()` excludes pursuing rows (`:1147–1158`), and planning's transition also excludes them (`planning.py:543`).

**Concrete case:** decompose a parent, obtain one matching procedure, and then poll either actionable queue. The child is absent although nobody claimed or executed it. Lifecycle can eventually defer it, but still cannot plan it because its status remains pursuing. Core startup recovery resets some orphaned pursuits; it does not repair this while the process remains running.

**Impact:** having a known procedure can make a goal less actionable than having none, leaving its parent unresolved.

**Fix/test:** store the match without claiming the child. Only a live executor should enter pursuing. Test decomposition→queue→claim→execution with a matched procedure, not just that `procedure_ids` were saved.

## GOAL-002 — P1: decomposition treats downstream consequences as prerequisites

**Evidence:** `goals.py:466–506` runs **outgoing** causal activation from the desired goal and creates “Establish: …” subgoals from every non-seed result. It does not traverse prerequisites toward the goal. `update_goal_progress()` then declares the parent achieved when those children all achieve (`:579–582`).

**Concrete case:** goal A with graph A→B (“exercise causes sweating”). Decomposition makes “Establish: sweating” a child of “exercise.” Observing sweating from another cause can complete the child and therefore the exercise goal, without evidence exercise occurred. Negative/preventive consequences are not excluded either.

**Impact:** work can target consequences rather than enabling actions, and parent success can be inferred from effects that do not entail the objective.

**Fix/test:** distinguish prerequisite/action plans from consequence predictions. Verify the parent objective independently unless child completion logically entails it. Test asymmetric causal relations and effects reachable by alternative causes. PRED-003 separately affects the intervention mode used here.

## PLAN-001 — P1 when planned pursuit is enabled: accepted step bindings never reach the default executor

**Evidence:** `planning.py:551–564` persists actuator names, invocation arguments, expected descriptor hashes and dependencies in `goal_plan_steps`. Core `agent_core/goal_store.py:84–98` returns only goal identity/objective/origin. `agent_core/runtime.py:746–756` wires planned pursuit to the **same generic proposal builder** as ordinary pursuit. `agent_core/proposal.py:99–105` builds a configured action from the objective/context, without reading the accepted plan. Searches of the checked-in source found no execution reader of `goal_plan_steps`.

**Concrete case:** accept a validated two-step plan bound to actuators A then B. Enabling the default planned pursuit dispatches one generic objective proposal; the accepted arguments, dependencies and registry hashes have no effect. Goal resolution changes the goal's plan state but does not advance the saved steps/plan.

**Impact:** the plan can appear validated and executed while a different operation was run. A custom host builder may implement the missing contract; this finding applies to the checked-in default integration, not all possible hosts.

**Fix/test:** provide a plan-step execution adapter that reads bindings and checks live descriptors/dependencies, or explicitly expose this path as whole-goal replanning. Test that a two-step accepted plan invokes the bound actuators with the saved arguments in order and records step outcomes.

## GOAL-003 — P2: duplicate terminal resolution repeats procedure credit

**Evidence:** `goals.py:616–630` updates by ID/owner without a prior-status guard; `:645–660` rewards procedures on every achieved/failed/abandoned call. Parent propagation can revisit already-terminal ancestors as children are resolved again.

**Reproduction:** call `resolve_goal(id, 'achieved')` twice for a goal with stored procedures. Both calls reach `_reward_goal_procedures()`, increasing the procedure trial/reward history from the same achievement. No new evidence or attempt identifier is required.

**Fix/test:** terminal transition and credit must be idempotent per attempt; support explicit revisions separately. Test repeated child/parent resolution and retries after the status update but before feedback completion. This is the goal analogue of HYP-008.

## Learning closure / validation

Registry-backed planning has real deterministic checks and atomic plan creation. Goal outcomes update procedure rewards, which later retrieval consumes. The defects are in decomposition and the execution/credit handoff, not absence of all planning or learning.

These findings are source/control-flow traces. Existing tests: **92 passed** (`test_goal_planning_g1.py`, `test_goal_planning_g2a.py`, `test_actionable_goals.py`, `test_drive_goals.py`, `test_utility_plasticity.py`; `.venv/bin/python -m pytest -q -p no:cacheprovider`). No live goal was created, claimed or run. Custom-host behavior and full actuator reliability remain outside this pass.
