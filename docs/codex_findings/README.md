# Progressive cognition review

For the finding-by-finding remediation order, see [99-index.md — severity and remediation benefit](99-index.md).

Documentation-only review, 2026-09-22. Code is authoritative; existing Markdown and historical claims in comments were not accepted as evidence. Findings cover cognition-breaking bugs, unconsumed outputs and whether learned state changes later behavior. No implementation changes, live database mutations or outward messages were made by this review.

## Completed bounded passes

| Pass | Scope | Findings | Existing focused checks |
| --- | --- | --- | --- |
| [001](001_hypothesis_evaluation.md) | Hypothesis evidence, verdicts and immediate learning | HYP-001–008 | 75 passed; 8 original isolated probes |
| [002](002_hypothesis_generation.md) | Generation, competition, posterior and verification selection | HYP-009–012 | 76 passed; isolated path/competition probes |
| [003](003_predictions_world_model.md) | Prediction grounding, intervention, transition model | PRED-001–003; WORLD-001 | 23 passed, 4 skipped; 2 grounding probes |
| [004](004_graph_extraction_retrieval.md) | Extraction, graph formation, retrieval and plasticity | GRAPH-001–004 | Shares the 85-test check below; extraction probes |
| [005](005_procedural_episodic_learning.md) | Trace compilation, procedures, episodes and strategies | PROC-001–002; EPISODE-001–002 | 85 passed, 2 skipped; 2 compilation probes |
| [006](006_structural_learning.md) | Schemas, gaps and analogy | STRUCT-001–003 | Source/SQL tracing; no dedicated test run |
| [007](007_goals_planning.md) | Decomposition, plans, executor handoff and resolution | GOAL-001–003; PLAN-001 | 92 passed; cross-repo source tracing |
| [008](008_drives_concerns.md) | Concern decay, relief, persistence and ownership | DRIVE-001–004 | 152 passed, 8 skipped; 2 isolated probes |
| [009](009_introspection_self_model.md) | Self-assessment, metacognition and regulation | SELF-001–003 | 111 passed; regulation probe |
| [010](010_failure_adaptation.md) | Failure distillation, remedies and obligations | FAIL-001–002 | 74 passed; failed-remedy probe |
| [011](011_relational_cognition.md) | Interaction evidence, stance, threads and attunement | REL-001 | 232 passed; concurrent-thread probe |
| [012](012_scheduling_compute.md) | Dreamstate gates, owner-local learning and compute gain | SCHED-001–004 | 23 passed; scheduler early-exit probe |
| [013](013_host_feedback_communications.md) | Outcome attribution, host identities and communication delivery | FEED-001–004; COMMS-001–002 | 96 passed; 5 isolated probes |

**51 findings total; 43 added after pass 001.** HYP-002/003 are partially addressed by concurrent external commits and have explicit reconciliation notes; the remaining conditions are still open. “Completed” means the documented bounded pass, not exhaustive verification of every function or deployment. Passing existing tests does not invalidate the reproduced gaps. Counts overlap across runs and must not be summed as unique test coverage. Skipped database checks were not replaced by live production testing; two focused runs emitted existing unawaited-`AsyncMock` warnings, recorded in their reports.

## Suggested repair order

1. **Restore learning producers and consumers:** PROC-001 (real traces cannot compile), SELF-001/002 (unscored regulation and unused retrieval parameters), WORLD-001 and EPISODE-001 (learned summaries without decision callers).
2. **Correct belief and reward attribution:** HYP-001/006/007/009/010, PRED-001/002/003, GRAPH-004, FEED-001/002/003. These can reinforce unsupported beliefs, penalize the wrong evidence or miss improvement after retry.
3. **Keep intended work executable and persistent:** GOAL-001/002, PLAN-001, GRAPH-001/002/003, DRIVE-001/002/003/004, SCHED-001/002 and FEED-004.
4. **Make repeated/concurrent work safe:** PROC-002, STRUCT-001/003, GOAL-003, FAIL-001/002, REL-001 and COMMS-001/002. Address shared-owner attribution before connecting unused aggregate-learning consumers.

Priorities inside reports are conditional: P1 describes significant cognitive/learning failure when the cited path is enabled, not measured production incidence. Each finding includes evidence, a concrete failure case and a fix/test direction.

## Snapshot and validation limits

The review began at `nmem-sym c91fe4104b4c436584319d1f959f0ca21c0c2c2e`. Other work changed the repository during review; the closing check saw `9dd12960833d629c2f2cd78f1206e4e197c4026b`. Concurrent hypothesis changes were inspected against HYP-002/003; older reports retain original revision/line references. No claim is made that all original probes were rerun unchanged against the closing revision.

Core `nmem` was inspected from `6a42edabb1f5866e3cfef62b4a6c5ed69943a57d` through `8e6266fdbb4f381849f8b799ad793e8b7dab4cc6`; its intervening changes did not modify the cited proposal/outcome adapters. `nmem-act` boundary revision: `187b0d1ce8affa1d0b55143f9cd9fb27d05d0a32`. Other contributors' source changes and `docs/claude_findings/` were left untouched.

Checks used `.venv/bin/python -m pytest -q -p no:cacheprovider` on the report's named subsets and isolated Python probes with mocked storage/model/transport boundaries. No live LLM calls were needed. SQL/control-flow findings are distinguished from executed reproductions. Temporary probes were not added as implementation tests.

## Deeper follow-ups

The original subsystem queue now has an initial pass for every entry. Useful next passes are PostgreSQL transaction/restart reproductions; lifecycle tests spanning collector→compiler→proposal→outcome; actual per-step planned execution; graph merge/retention interactions; grounded-belief revalidation and all validity readers; recipient/identity merging; and custom host/MCP/transport consumers. Statistical calibration, external evidence quality and longitudinal behavioral improvement remain unmeasured. Telemetry alone is not counted as an unclosed cognition loop.
