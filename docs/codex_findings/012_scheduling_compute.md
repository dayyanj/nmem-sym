# Pass 012: scheduling and compute allocation

2026-09-22 · base commit `c91fe4104b4c436584319d1f959f0ca21c0c2c2e` · documentation only · findings open. Concurrent external edits to `dreamstate.py` were present during this pass; references describe the inspected working tree.

Scope: dreamstate early exits, bridge/keeper scheduling, postmortem ownership and gain bookkeeping. P1 = pending learning never runs in a supported configuration; P2 = inaccurate compute allocation.

## SCHED-001 — P1: no exploration targets also suppresses pending outcome credit

**Evidence:** [cycle early exits](../../src/nmem_sym/dreamstate.py#L800) return when the graph budget is zero or target selection is empty. [Surfacing credit](../../src/nmem_sym/dreamstate.py#L1044), salience decay and later maintenance are below those exits. Target eligibility requires `groundedness >= 2` and an embedding, which is unrelated to whether resolved outcomes await credit.

**Reproduction:** real `_run_cycle(1)` with budget 4, no selected targets and `surfacing_credit_enabled=True` makes zero credit calls. A young graph or transient target-selection error can prevent already-earned outcome feedback from changing edges. GRAPH-002 makes the low-groundedness case more likely.

**Fix/test:** schedule outcome consumption independently of exploratory work. Test pending resolved ledger rows with no eligible targets and with a target-selection exception. Bridge post-dreamstate hooks still run after a normal scheduler early return; this finding concerns the work inside the scheduler, not every learning plugin.

## SCHED-002 — P1 on a shared graph: contributor failures have no scheduled postmortem

**Evidence:** [bridge _do_dreamstate](../../src/nmem_sym/bridge.py#L6746) returns immediately for a non-keeper. Its later call is the only checked-in runtime caller of `_run_postmortem_distillation`. [That method](../../src/nmem_sym/bridge.py#L6824) passes `effective_owner()` to distillation, whose SQL selects only that owner's episodes.

**Case:** keeper A and contributor B share a database. B records failures owned by B. B cannot run the wrapper; A's postmortem reads only A. B's diagnoses/remedies therefore never run through this scheduling path. Raw failure memory may still exist.

**Fix/test:** separate owner-local learning from graph-global maintenance, or have the keeper explicitly process each owner with preserved attribution. Test a two-owner database through actual nightly/drive entry points. A custom host directly invoking the owner-local pass can work around this; none was found in the checked-in source search.

## SCHED-003 — P2: generation cost omits some real runs

**Evidence:** [gain bookkeeping](../../src/nmem_sym/gain_budget.py#L132) appends `run_times` only in the measured-run **conflict-update** branch. The first insert uses the empty-array default; the entire unmeasured-run path (`:187–210`) increments `runs` without appending a timestamp. [runs_in_window](../../src/nmem_sym/gain_budget.py#L279) counts only that array, and dreamstate divides harvested verdicts by this count.

**Case:** ten real generation runs with unavailable yield measurement cost ten runs, but contribute no timestamps to the cost denominator. Once verdicts become measurable, the fallback denominator can be 1, overstating value per run and prolonging expensive generation.

**Fix/test:** record the timestamp of every actual run, regardless of measurement availability or insert/update branch. Test the denominator through cold start, measurement outages and recovery. Timestamp serialization/casting also needs a PostgreSQL integration check; no local PostgreSQL executable was available here.

## SCHED-004 — P2: diminishing-return multiplier is applied twice

**Evidence:** `_run_cycle()` computes `effective_budget = int(budget * multiplier)` and passes both that value and the multiplier to [select_exploration_targets](../../src/nmem_sym/dreamstate.py#L99), which multiplies again.

**Case:** base budget 16 and multiplier .5 selects 4 targets instead of 8. Learning throttles quadratically, with additional truncation, rather than according to the configured multiplier.

**Fix/test:** apply the multiplier once and test the caller→selector handoff with a non-unit multiplier.

## Validation

SCHED-001 has an isolated call-path reproduction; the other findings are source/SQL traces. Existing gain-budget, dreamstate-backlog and keeper-gate tests: **23 passed**. No scheduler was started and no live maintenance ran. Opportunity cost and long-term cognitive gain were not benchmarked.
