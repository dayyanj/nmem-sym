# Prediction runaway generation — findings & fix

**Date:** 2026-09-06
**Scope:** `nmem_sym` prediction plugin (shared by DJ-AI and spwig-refinery via editable install)

## Symptom

`symbol_predictions` in `spwig_refinery` had **272k pending** rows, growing ~14k/day
(generation ~30k/day vs grounding ~17k/day). The `uncertainty` drive was pinned at max
pressure (2.998/~3.0), firing `verify` intents every ~7 minutes; each fired a full
dreamstate cycle (~55s). Downstream, DJ-AI's `llm_tool_call` loop thrashed `query_db`
trying to "verify" predictions whose outcomes aren't in the DB.

## Root causes

1. **No novelty gate on generation.** `store_predictions()` was a blind `INSERT` — no
   check for an existing open prediction. The dreamstate's three exploration modes
   (`reflective`, `retrospective`, `imaginative`) re-select the same high-salience nodes
   every cycle and re-derive the same `(action, outcome)` pairs. One action,
   `"hypothetical action: Deprioritizing outreach"`, was minted **68,530 times** against
   only **121 distinct outcomes**, at ~320/hour. By `source`, **99.8%** of predictions were
   machine exploration (retrospective/reflective/imaginative); genuine `deep_cycle`
   reasoning produced 434.
2. **Confidence floor too low.** `PREDICTION_MIN_CONFIDENCE_TO_STORE = 0.1` stored
   10%-confidence speculation.
3. **Amplifier (separate fix, deferred):** `SymbolBridge._do_verification` has a surgical
   fast-path only for `kind == 'hypothesis'` targets; a `kind == 'prediction'` target falls
   through to a full `_do_dreamstate()`. So a prediction-overdue verify intent launches a
   whole dreamstate instead of resolving its specific prediction. Tracked separately.

It is self-reinforcing: no dedup → duplicate predictions pile up as `pending` → uncertainty
drive saturated → verify intents every ~7 min → each runs a dreamstate → re-mints duplicates.

## Fix (this change — items 1 & 2; item 3 deferred to a follow-up)

Principle: **a prediction is only worth the compute if it's a question the system can't
already answer.** Re-deriving an action whose predictions are still `pending` is a spinlock,
not cognition. Once grounding resolves them (→ no longer `pending`), the action becomes
genuinely re-predictable — we actually learned the outcome.

1. **Novelty gate at target selection** (`prediction.py`) — `_pending_action_descriptions()`
   loads the set of actions with open pending predictions once per exploration pass; the
   three generation sites skip actions already in it. This saves the `predict()` compute,
   not just the row. Gated by `PREDICTION_NOVELTY_GATE` (default on); fail-open.
2. **Store-time backstop** (`store_predictions`) — skip any `(action, outcome_node)` that
   already has an open pending row (and dedup within the same batch). Catches anything past
   the selection gate.
3. **Confidence floor** `0.1 → 0.3` (`config.PREDICTION_MIN_CONFIDENCE_TO_STORE`),
   env-tunable.

All changes are fail-open and revert instantly via `NMEM_SYM_PREDICTION_NOVELTY_GATE_ENABLED=0` /
`NMEM_SYM_PREDICTION_MIN_CONFIDENCE_TO_STORE`.

## Amplifier fix (follow-up — DONE)

`_do_verification` (bridge) had a surgical fast-path only for `kind == 'hypothesis'` targets;
a `kind == 'prediction'` target (the `temporal.prediction_overdue` concern) fell through to a
full `_do_dreamstate()` (15 targets, 1,500 nodes, hypotheses, hebbian…). Because the
uncertainty drive is pinned while predictions are pending, that pinned the **dreamstate to a
~7-minute cadence** and never actually resolved the specific overdue prediction.

Fix:
- `ground_predictions(prediction_ids=…)` — new scoped param: guarantee the given predictions
  are in the batch (ordered first, exempt from the 24h age gate), then fill with the oldest
  overdue pending. One cheap grounding pass resolves the driver *and* drains the backlog.
- `_do_verification` — a `kind == 'prediction'` branch grounds that prediction directly via
  the plugin (`bridge._prediction_plugin`, set in `register_dreamstate`) and **always returns**;
  a prediction verify never escalates to a dreamstate again.

Net: the drive resolves its own driver cheaply (LTM-matching, seconds — not a 55s dreamstate),
the backlog keeps draining (~100/verify pass), and the **full dreamstate returns to its
intended nightly cadence**. Picked up on the next service restart (editable install).

## Backlog cleanup (run while services are stopped, before restart)

Dedup existing pending rows to one per `(action_description, outcome_node_id)`, keeping the
oldest (preserves `expected_by`); resolved rows (confirmed/refuted/expired) are untouched.
Dry-run: 272,859 pending → keep 31,124, delete 241,735; 86,747 resolved preserved. No FKs
reference `symbol_predictions`. Snapshot (`pg_dump -t symbol_predictions`) first.

After the dedup delete, add the DB-level backstop — it makes `store_predictions`'
`ON CONFLICT DO NOTHING` an atomic cross-process race guard (djai + refinery share this
table via editable install) and also indexes the gate's `pending` lookups:

    CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS ux_pred_pending_action_outcome
      ON symbol_predictions (action_description, outcome_node_id)
      WHERE status = 'pending' AND outcome_node_id IS NOT NULL;

`ON CONFLICT DO NOTHING` is a harmless no-op until this index exists; the in-code SELECT
precheck carries dedup in the meantime. (Codex review flagged the SELECT-then-INSERT race,
the NULL-node dedup hazard — now guarded in code — and the lookup-perf need; this index
plus the code guards resolve them.)

## Verification (after restart)

- Prediction generation rate (`created_at`/hour) collapses toward genuine-only volume.
- Dreamstate cadence drops from ~8–9/hr back toward its nightly design.
- `pending` count declines (grounding now exceeds genuine generation).
- Uncertainty-drive pressure relaxes below the 2.998 ceiling.
- `llm_tool_call` query_db thrash reduces.
