# 16 — Dreamstate orchestration (Round 3)

File: [dreamstate.py](../../src/nmem_sym/dreamstate.py) (`DreamstateScheduler._run_cycle`
[L708](../../src/nmem_sym/dreamstate.py#L708), `run_retention` [L296](../../src/nmem_sym/dreamstate.py#L296)).

## Verdict: the offline orchestrator is well-sequenced and crash-isolated. No structural defect.

Every step is wrapped in its own try/except so one failure can't abort the cycle
([dreamstate.py:711](../../src/nmem_sym/dreamstate.py#L711)). Ordering is deliberate and correct:
- Consolidation / strategy-induction / relational engagement+consolidation+decay run **before** the
  `budget==0` early return ([L730-799](../../src/nmem_sym/dreamstate.py#L730)) — they read persisted
  rows, not this cycle's exploration, so they still learn when the graph is quiet.
- The shared LLM client spans hypothesis generation + the Stage-D shape generators and is closed once
  in a `finally` (a past bug closed it too early — noted in-code).
- **Temporal verdict sweeps run AFTER grounding accumulates** ([L1104-1120](../../src/nmem_sym/dreamstate.py#L1104))
  so a hypothesis confirmed this cycle isn't then refuted by a silence that's no longer true — correct.
- Retention runs after grounding so newly-grounded rows survive the sweep
  ([L1122](../../src/nmem_sym/dreamstate.py#L1122)); orphaned verify-goal reaping is skipped when an
  external goal-lifecycle owns it ([L1142](../../src/nmem_sym/dreamstate.py#L1142)) — no double-run.

The Hebbian pass, salience decay, and surfacing-credit (with echo-back attribution) are all wired
here — see doc 10 (substrate) for their closure, which holds.

## ⚠️ The repo moved during this audit — re-verify hypothesis findings against HEAD
The session started at `c91fe41`; by Round 3, HEAD was **9dd1296**. `git diff --stat c91fe41 HEAD`
shows only four files changed: `hypothesis.py`, `dreamstate.py`, `schema.sql`, and a new test. Three
commits landed **mid-audit**:
- `5f3b43f` — the A1 watcher (refute-by-silence + lapse), wired into `_run_cycle` step 8.5.
- `9dd1296` — added the migration-035 temporal columns to `schema.sql`.

**Consequence:** two earlier findings were corrected in place — R1 doc 03 #3 ("refute-by-silence
unbuilt" → now built, with a *new* structural bug on the lapse side) and R2 doc 15 (schema drift was
real, then fixed by 9dd1296). See those docs. Nothing outside `hypothesis.py`/`dreamstate.py`/
`schema.sql` changed, so docs 01/02/04–08/10–14 remain valid as written.

## Findings

### OBSERVATION — LOW — retention `_delete_batched` is the only unbounded-growth backstop
`run_retention` ([dreamstate.py:296](../../src/nmem_sym/dreamstate.py#L296)) is status/deadline-aware
across hypotheses, predictions, analogies, coactivations, and pending utterances — it supersedes the
old blanket `archive_stale_hypotheses`. This is the sole pruner of the generative tables; it runs only
inside a dreamstate cycle. If dreamstate is disabled or wedged, these tables grow unbounded (there is
no independent TTL job). Worth a healthcheck on last-successful-retention age.

> Cross-ref: the analogy-never-confirmed → all-analogies-age-out finding (R1 doc 07) is a *retention*
> interaction — retention correctly deletes `status='candidate'` analogies; the bug is upstream (no
> confirm path), not in retention.
