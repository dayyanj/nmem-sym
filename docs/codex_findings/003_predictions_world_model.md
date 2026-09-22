# Pass 003: predictions, causal reasoning and transition learning

2026-09-22 · commit `c91fe4104b4c436584319d1f959f0ca21c0c2c2e` · documentation only · findings open.

Scope: prediction formation/storage/grounding, causal intervention, surprise appraisal and world-model producer/consumer wiring. Code and mocked probes; no live DB/model. P1 = incorrect causal learning; P2 = incomplete learning loop.

## PRED-001 — P1: an explicit refutation can expire without negative learning

**Evidence:** `prediction.py:1531–1536` collapses LLM verdicts `refuted` and `unknown` into the same empty confirmation list. The later branch (`:1604–1699`) independently decides refuted versus expired using age and similarity of memories to the *action*. It does not use the judge's refutation.

**Reproduction:** real `ground_predictions()` with a mocked judge returning `refuted`. Before the age gate, the prediction stays pending. After the gate, if no memory clears the separate action-similarity threshold, it becomes **expired**, with `refuted=0`, no LTD and no `prediction.failed` event. Both cases reproduced locally.

**Impact:** clear evidence against an outcome can be discarded as “no evidence,” preventing correction of its causal path. Conversely, an `unknown` judgment plus a topical action mention can produce a refutation without evidence that the action occurred or the outcome failed.

**Fix/test:** preserve the tri-state judgment; attach evidence to confirmed/refuted transitions and reserve expiry for genuinely unresolved cases. Test refuting evidence whose wording is dissimilar to the action, and `unknown` evidence that merely discusses an action.

## PRED-002 — P1: the age fallback overrides future explicit deadlines

**Evidence:** the enabled deadline branch at `prediction.py:1605–1616` uses `(expected_by passed + grace) OR (created_at older than max_age)`. The age arm is not restricted to `expected_by IS NULL`. Default max age is 48h (`config.py:1055`); generated deadlines are 48h **per causal-chain edge** (`prediction.py:971–977`, `config.py:687`).

**Concrete case:** a two-edge prediction is 49h old and due at 96h. With no matching outcome yet, the age arm is true despite 47h remaining. It can expire or be refuted/LTD if an action mention exists. This is established by the SQL predicate; not exercised against PostgreSQL in this review.

**Impact:** slow causal effects are penalized or abandoned before the system's own expected time. The same OR also bypasses the intended grace period for sufficiently old rows.

**Fix/test:** use deadline-plus-grace when a deadline exists, and age only for deadline-less rows. Test old predictions with future deadlines and old rows still inside grace, not only young deadline cases.

## PRED-003 — P1: intervention suppresses the intervened seed's downstream effects

**Evidence:** `activation.py:261–271` implements `interventional=True` by removing from the expansion frontier every seed that is a target of another seed. It does not remove incoming causal edges while preserving the intervention node's outgoing effects. The seed remains in `activated`, so another seed cannot reactivate it (`:295–297`).

**Reproduction by control flow:** seeds U and X, edges U→X and X→Y. Ordinary activation expands X and can predict Y. Intervention removes X from the frontier, leaves U, and skips U→X because X is already activated. X→Y is never traversed. Any unrelated U effects still propagate. The incoming-seed query does not even restrict edge types to causal ones.

**Impact:** `predict_causal(mode="do")` can omit the very effect of the proposed intervention, yielding misleading action comparisons.

**Fix/test:** represent the intervention target explicitly; cut its incoming causal influences while retaining downstream propagation. Test a confounder U→X, U→Y, X→Y and a non-causal seed-to-seed edge. Merely renaming this heuristic would clarify the API but would not provide interventional reasoning.

## WORLD-001 — P2: learned transition distributions have no in-repo decision consumer

**Evidence:** `bridge.py:4259` records outcomes through `_record_transition_from_outcome()` (`:4349`), and `world_model.py:95–112` increments transition counts. The reader is exposed only through `SymbolBridge.predict_transition()` (`bridge.py:4360`). Searches of the available `nmem*/src` Python trees found no calls to that bridge method and no other calls to `predict_next_state()`.

**Impact:** with the current default `world_model_enabled=True`, outcomes train P(next-state | source, action), but no checked-in planner, proposer or dispatcher uses that distribution to change action selection. An external host may consume the API; that is unverified, not assumed absent.

**Fix/test:** connect the distribution to a concrete decision with a fallback for sparse evidence. Demonstrate that otherwise identical proposals rank differently after repeated verified outcomes. Also resolve ownership: both bridge writer and reader omit `agent_id`, so all owners currently use the empty-string partition even though the table supports per-agent models.

## Learning assessment and validation

Prediction verdicts do affect edge weights, somatic markers, retrospective exploration and failure-triggered abduction; surprise EWMAs also feed events. These are functioning consumers, subject to verdict correctness above. Prediction path collection has the same off-path-edge defect as HYP-009 (`prediction.py:270–292`).

LLM causal adjustments are returned in `result.causal_reasoning.adjusted_outcomes`, but do not update the outcome confidences; `store=True` stores graph predictions **before** this reasoning (`:777–789`). No checked-in consumer applies the adjustments. Treat them as advisory output, not demonstrated calibrated prediction learning.

Focused validation: **23 passed, 4 skipped** (PostgreSQL tests require a disposable DSN):

```bash
.venv/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_world_model.py tests/test_outcome_surprise.py \
  tests/test_prediction_deadline_resolution.py tests/test_tz_naive_grounding.py
```

Two mocked grounding cases reproduced PRED-001. Remaining findings are source/SQL traces; model quality and live deadline behavior were not measured.
