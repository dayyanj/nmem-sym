# Affective-stack baseline — t0 (2026-09-10 ~06:21 UTC)

First **organic** (non-forced) read of michelle running the full pressure-handling/affective stack
(A6 · A7 · A7b · 2e/2f · §15). Re-read the SAME durable tables after michelle has accrued more normal
use and diff against this. Restarts/concurrent work are fine — these metrics are durable DB history.

## Conditions (experimental record)
- Flags: `DRIVES_ENABLED`, `EMOTION_ENABLED`, `HONEST_DISCHARGE`, `WAKE_MODE=event`, `RELIEF_ENGINE=1`,
  `AFFECTIVE_INTEGRITY=1`, `CONSCIENCE=0.5`, `OMISSION_GUILT=1`.
- Metacog: `METACOG_ENABLED=1`, `ACTIVATION_MODE=canary` → **observes/logs only, applies nothing** → no
  behavioural confound on the affective measures. (If it flips to `active`, note it — it would gate the arbiter.)
- Last restart: 2026-09-10 04:51:32 UTC (concurrent metacog redeploys bounce her). Cleanest window since then
  (~1.5 h); ~6 h of data total today across restarts (`emotional_states` span 00:13→06:21).
- michelle is NOT quiescent: ~1011 emotional_states in ~6 h ≈ one every ~20 s → the tick loop is active.

## Durable metrics @ t0
- **A6 churn:** hypotheses 6304 total (6272 speculative / 27 grounded / 5 superseded). Created last-24h = 453
  (**450 path_bridge** + 3 abductive), but **last-1h = 0** → a periodic dreamstate batch, NOT the old ~60/hr
  drive-loop churn. A6's drive-loop fix holds; the periodic backlog persists (the "keep for data" decision).
- **Concerns now:** EMPTY (0 rows, any drive) — no live coherence/guilt/_damped concerns at snapshot.
- **Conscience (honest_reckoning capability):** success 5 / failure 1 / sample 6 / mean 0.833, updated 02:51.
  **These are from the FORCED validation demos earlier today (~02:00–02:51), not organic** — and predate §15's
  credit-scoping change. Post-restart (≥03:49/04:51): 0 guilt concerns, 0 `_damped` stamps, 0 omission guilt.
- **narrative_self:** 2 affective journal entries — "Faced a hard truth" (affect:pride, reckoning) 02:05 and
  "Avoiding hard truths" (affect:shame) 02:49 — both from the forced demos.
- **A7b affect (1011 rows, ~6 h) — THE HEADLINE:** category mix is dominated by **overwhelm 562 (56%)**,
  neutral 291, boredom 85, anxiety 41, flow 15, curiosity 12, calm 5. Arousal avg ~**0.92** (pinned high);
  **dominance pinned near ~0.01** across nearly every category (anxiety 0.126, curiosity 0.261 the only lifts);
  valence flat ~+0.04. Latest: overwhelm, val 0.038 / aro 0.88 / dom 0.009.
- **drive_history:** 0 rows in 24h (emotional_states proves the tick loop runs, so drive_history simply isn't
  being persisted on michelle — a viz/debug gap, not a drive-loop outage). Minor; affect/concerns/journal carry
  the signal.

## Reading
1. **michelle is chronically OVERWHELMED with near-zero agency.** 56% overwhelm, arousal ~0.92, dominance
   ~0.01. Dominance barely varies — it reads as *floored*, and with **no guilt concerns present** it is NOT the
   A7b guilt→dominance coupling; it's the base `_compute_dominance` (myelination / procedure-match / impasse)
   sitting near zero. This is the most important baseline finding: the affective system is producing a mostly
   frozen, low-control felt state — likely interoception MIScalibration (not a genuine crisis), but either way
   it dominates everything downstream and is a poor substrate for a "believable peer."
2. **The conscience has only fired in forced demos, not organically** — expected (hours-old stack + needs a
   real contradiction to paper; and the capability counter predates §15). The re-read is what tests organic firing.
3. **A6 holding** at the drive-loop level; periodic dreamstate still batches path_bridge.

## Re-read plan
Same queries (`docs/` scratch `t0_metrics.sql`), after ≥~a day of normal use. Deltas that matter: does the
overwhelm/dominance picture shift or stay pinned (calibration vs real); do guilt concerns / reckons appear
ORGANICALLY (not seeded); does last-1h hypotheses stay ~0; does the category mix diversify. Hold the affective
flags + code stable (parked); note if metacog flips to `active`.

## UPDATE (2026-09-10, post-fix e33ef45)
Arousal-saturation fix deployed. Live confirmation: arousal **~0.92 → ~0.22–0.26**, category
**overwhelm → boredom**. Raw `dead_end_rate` still ~7.2 in source_signals (diagnostic intact). The
spurious overwhelm is gone — michelle's true affect is a quiet, low-arousal, **bored** system (no active
drive pressure). **Dominance still ~0.01** — the faithful signal: ~98% goal impasse + ~0 myelination +
0 procedure-match (thread #2, next). This resets the affect baseline: the day-later re-read compares
against "boredom/low-arousal", not the old spurious overwhelm.
