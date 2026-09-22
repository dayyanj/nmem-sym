# Pass 009: introspection, self-model and emotional regulation

2026-09-22 · `nmem-sym` base `c91fe4104b4c436584319d1f959f0ca21c0c2c2e`; core `nmem` `6a42edabb1f5866e3cfef62b4a6c5ed69943a57d` · documentation only · findings open.

Scope: self-observation/assessment consumers, interoception/appraisal, regulation learning, metacognitive signal gathering and outcome-to-capability attribution. P1 = systematically corrupted feedback; P2 = enabled behavior with an unclosed loop.

## SELF-001 — P1 when regulation learning is enabled: the scoring window never matures

**Evidence:** [regulate](../../src/nmem_sym/regulation.py#L118) increments the tick counter and scores only if the prior action is at least five ticks old. Both the calm branch and normal branch replace `_last_action` and reset `_last_action_tick` on every call (`:167–172`, `:193–194`). The next call therefore always sees an age of one.

**Reproduction:** 20 real `regulate()` calls with non-calm emotion and mocked storage/strategy selection produced zero `_score_previous()` calls. Rows are inserted, but no normal call scores effectiveness or LTP/LTD. [Selection](../../src/nmem_sym/regulation.py#L210) consequently cannot learn from these rows' default zero strengths.

**Fix/test:** retain pending interventions until their evaluation horizon, independently of the current action. Test sustained emotion and a transition to calm through the public tick path.

## SELF-002 — P2: emotion's retrieval adjustments have no retrieval consumer

**Evidence:** [bridge initialization](../../src/nmem_sym/bridge.py#L347) creates `_activation_params`; the emotion loop passes that dictionary to the regulator (`:7873–7874`). [Strategies](../../src/nmem_sym/regulation.py#L244) mutate `threshold_scale` and `max_hops`. Searches across checked-in `nmem*/src` found only construction, passing and mutation of this dictionary—no activation call consumes it. `goal_simplification` is only written to the action's report.

**Impact:** approach/avoid/reappraise/seek-safety can report modified reasoning parameters without changing retrieval depth or thresholds. Drive-pressure effects do execute; this finding does not claim emotion is wholly disconnected. Repeated dictionary multiplication also accumulates adjustments without a reset, which must be addressed when connecting it.

**Fix/test:** define a bounded per-decision parameter handoff to actual activation/planning. Test the resulting traversal under different emotional strategies, rather than just dictionary mutations.

## SELF-003 — P1 with coarse capability learning: blocked actions teach incompetence

**Evidence:** the [default experiential sink](../../../nmem/src/nmem/agent_core/actuation.py#L27) maps unverified outcomes to coarse `status='failure'`, preserving the actual executor status separately. [Bridge coarse learning](../../src/nmem_sym/bridge.py#L4223) checks only the coarse status; [_record_capability_from_outcome](../../src/nmem_sym/bridge.py#L4368) records a failed attempt. The nearby scoped writer explicitly filters actual `outcome_status`, but the coarse writer does not.

**Case:** governance blocks a proposal before execution. Repeated blocks lower its learned capability success rate even though the capability was never tried. Capability assessments can then discourage future feasible work.

**Fix/test:** share execution-eligibility semantics between coarse and scoped credit, distinguishing denied, unknown/error and executed failure. Test through the actual sink→bridge contract.

## Learning closure / validation

Self-assessments are persisted and surfaced as context; neglected concerns receive boosts; metacognitive pressure can modify activation when its gate is active. These are real behavioral consumers, not evidence that every assessment improves outcomes. Counterfactual/causal synthesis quality and calibration remain unmeasured.

SELF-001 was reproduced with isolated calls; SELF-002/003 are cross-module source traces. Existing metacog, concept-cluster, emotion-coupling and obligation-emotion tests: **111 passed**. No live outcomes were recorded.
