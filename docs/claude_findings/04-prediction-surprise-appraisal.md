# 04 — Prediction / surprise / appraisal (the learning signal)

Files: [prediction.py](../../src/nmem_sym/prediction.py), [surprise.py](../../src/nmem_sym/surprise.py),
[appraisal.py](../../src/nmem_sym/appraisal.py), [interoception.py](../../src/nmem_sym/interoception.py),
[plasticity.py](../../src/nmem_sym/plasticity.py), [activation.py](../../src/nmem_sym/activation.py),
[self_model.py](../../src/nmem_sym/self_model.py).

## Loops that ARE closed (verified — recorded so the next engineer knows what works)

- **Prediction grounding → plasticity → activation.** `ground_predictions` confirm/refute
  applies `apply_ltp`/`apply_ltd` ([prediction.py:1582,1657](../../src/nmem_sym/prediction.py#L1582))
  → mutates `symbol_edges.weight/ltp_score/myelinated` ([plasticity.py:57](../../src/nmem_sym/plasticity.py#L57))
  → read by `spread_activation` ([activation.py:301](../../src/nmem_sym/activation.py#L301)). Real feedback.
- **Somatic markers.** EWMA in `_update_somatic_markers` → `symbol_edges.somatic_marker`
  → modulates activation signal ([activation.py:306](../../src/nmem_sym/activation.py#L306)) and valence. Closed.
- **Outcome-surprise EWMA** (`symbol_outcome_expectations`) → fires `outcome.surprising`
  (consumed by pending-utterance path) and boosts/suppresses delivery
  ([dispatch.py:116](../../src/nmem_sym/dispatch.py#L116)). Closed. (Gated off by default:
  `outcome_surprise_enabled=False`.)

## Findings

### UNCLOSED LOOP — HIGH — learned track record never re-enters emotion/appraisal
`SelfModelInteroceptor.update_cached_stats` ([interoception.py:100](../../src/nmem_sym/interoception.py#L100))
is the **only** way `_cached_stats` is ever populated, and it has **zero callers anywhere**
in the workspace (verified: `grep -rn update_cached_stats` across nmem-sym, nmem, nmem-act,
nmem-companion → the definition only). Therefore `_cached_stats` is always `{}` and:
```
signals['prediction_accuracy'] = ....get('accuracy', 0.5)   # always 0.5
signals['hypothesis_hit_rate'] = ....get('hit_rate', 0.2)    # always 0.2
signals['procedure_match_rate'] = ....get('match_rate', 0.0) # always 0.0
```
([interoception.py:328-337](../../src/nmem_sym/interoception.py#L328)). These frozen constants
feed `_compute_valence`: `0.25*prediction_accuracy + 0.25*hypothesis_hit_rate`
([interoception.py:366-367](../../src/nmem_sym/interoception.py#L366)) — a **constant 0.175**
valence contribution no matter how the agent actually performs.

The producer runs: `self_model.collect_stats` computes real accuracy/hit-rate
([self_model.py:676](../../src/nmem_sym/self_model.py#L676)) and persists to
`self_model_snapshots`. But **nothing bridges snapshot → interoceptor.** The comment at
[self_model.py:538](../../src/nmem_sym/self_model.py#L538) even asserts the flow
`collect_stats -> self_model_snapshot -> interoception.signals['hypothesis_hit_rate']` —
which does not exist in code. Net: "am I getting better at predicting / hypothesizing?"
cannot influence valence or coping appraisal. **This is the highest-value learning fix in
this subsystem.** Fix = call `interoceptor.update_cached_stats(collect_stats_result)` after
each `collect_stats`/dreamstate refresh.

### BUG — MED — an explicit LLM "refuted" verdict can be silently downgraded to `expired` (no LTD)
[prediction.py:1533-1536](../../src/nmem_sym/prediction.py#L1533): on `verdict in ("refuted","unknown")`
the code sets `confirming=[]`, which only *blocks confirmation*. The refute-vs-expire decision
at [prediction.py:1626-1698](../../src/nmem_sym/prediction.py#L1626) is then re-derived from
`action_mentioned` (embedding sim > 0.6) + the age gate, and `apply_ltd` ([:1657](../../src/nmem_sym/prediction.py#L1657))
lives **inside** the `action_mentioned > 0` branch. So when the LLM says "refuted" but the
action text isn't embedding-similar enough (abstract action labels frequently aren't), the
prediction becomes `expired` and **LTD is never applied** — the strongest refutation signal
never reaches plasticity. Confidence: high on the path, medium on frequency.

### BUG — LOW (latent) — `PredictionPlugin.setup()` schema is drifted from the code's reads/writes
`PREDICTIONS_SCHEMA` ([prediction.py:224-265](../../src/nmem_sym/prediction.py#L224)) has no
`expected_by` column, but `store_predictions` inserts it and `ground_predictions` reads it
([:985,:1608](../../src/nmem_sym/prediction.py#L985)). `expected_by` is added only by
`migrations/005_prediction_expected_by.sql`. Production (migration path) is fine; but any path
that runs `setup()` against a fresh DB (tests/standalone) makes every INSERT throw, and the
`except` at [prediction.py:1020](../../src/nmem_sym/prediction.py#L1020) swallows it as "Failed
to store prediction" — the loop looks alive but persists nothing.

### UNCLOSED LOOP — LOW — `PredictionPlugin.prediction_stats()` has no consumers
[prediction.py:1027](../../src/nmem_sym/prediction.py#L1027) computes total/by_status/hit_rate;
zero callers in the workspace. Dead diagnostic (interoception uses `self_model`'s separate
accuracy metric — which is itself frozen, per the HIGH finding).

### OBSERVATION — appraisal secondary inputs are hard constants
`appraisal._secondary_appraisal` uses `"knowledge"=0.5` / `"track_record"=0.2` as literals
([appraisal.py:285](../../src/nmem_sym/appraisal.py#L285)) rather than live stats. Same root
cause as the HIGH finding (no track-record signal is wired), so coping appraisal is
performance-blind too.

## What I verified
- `update_cached_stats` zero callers — grep across all four repos.
- `_cached_stats` only assigned in the dead setter; read at three signal lines.
- `_compute_valence` weights the two frozen signals — [interoception.py:361-369](../../src/nmem_sym/interoception.py#L361).
- Closed loops above traced producer→store→consumer (plasticity/activation/dispatch).
