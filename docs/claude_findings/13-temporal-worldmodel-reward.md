# 13 — Temporal awareness / world model / surprise / reward (Round 2)

Files: [temporal.py](../../src/nmem_sym/temporal.py), [world_model.py](../../src/nmem_sym/world_model.py),
[surprise.py](../../src/nmem_sym/surprise.py), [extrinsic.py](../../src/nmem_sym/extrinsic.py).

## Findings

### UNCLOSED LOOP — HIGH — the world model is write-only
Transitions are recorded on every outcome (`_record_transition_from_outcome` →
`world_model.record_transition`, [bridge.py:4258](../../src/nmem_sym/bridge.py#L4258)) and
`world_model_enabled=True` by default, so `symbol_transitions` fills in production. But the read-back
`bridge.predict_transition` → `world_model.predict_next_state`
([bridge.py:4360-4366](../../src/nmem_sym/bridge.py#L4360)) is called by **nothing** — verified: grep
across nmem/nmem-act/nmem-companion for `predict_transition`/`predict_next_state` returns only the
bridge's own wrapper; `symbol_transitions` is SELECTed only inside `world_model.py`. So P(S′|S,A) is
accumulated (Laplace-smoothed counts, correct maths) but **never influences any decision**. The
`agent_core/capabilities.py` declaration "Learn P(S′|S,A) state transitions" overstates a write-only
store. Either wire a planner/predictor to consume it or stop accumulating it.

### BUG — MED — magnitude-scaled temporal pressure is computed then discarded
`temporal.py` computes `pressure = 0.05*(1+overdue_factor)` for `prediction_overdue`
([temporal.py:197-205](../../src/nmem_sym/temporal.py#L197)) and `pressure = min(backlog*per_entry,
0.5)` for `processing_backlog` ([temporal.py:341-350](../../src/nmem_sym/temporal.py#L341)). **Neither
is read.** `drives.on_event` applies the flat constant delta from `EVENT_PRESSURE_MAP`
([drive_registry.py:465,504,540](../../src/nmem_sym/drive_registry.py#L465)) and the concern amounts
are fixed too. Net: a 1-second-overdue and a 3-day-overdue prediction inject **identical** pressure;
overdue-ness and backlog size don't modulate urgency at all. Dead computed field.

### UNCLOSED LOOP — MED — 3 of 5 temporal signals have no targeted handler
Only `temporal.prediction_overdue` and `temporal.speculation_backlog` mint object-bound concerns that
route to a real `verify` handler ([bridge.py:5908-5924](../../src/nmem_sym/bridge.py#L5908)). The
other three — `temporal.silence`, `temporal.knowledge_stale`, `temporal.processing_backlog` — carry
`delta` only (no `ConcernSpec`), raising diffuse novelty/coherence/competence pressure that nothing
targets: nothing re-activates the stale node-types, nothing extracts the measured backlog, nothing
acts on silence. This is exactly the "diffuse pressure → verify honest-0 → pressure persists" pattern.
Temporal awareness produces behavioural change for ~2 of 5 signals; the rest are perception without
an actuator.

### BUG — LOW — silence pressure ratchets uncertainty with no recovery feed
`temporal.silence` → uncertainty +0.1 ([drive_registry.py:503](../../src/nmem_sym/drive_registry.py#L503))
but there is **no `temporal.silence_ended` feed for uncertainty** (novelty has both +0.2/−0.1). Each
silence episode leaves a permanent +0.1 on uncertainty, relieved only by passive decay. Asymmetric.

### BUG — LOW — temporal checks self-disable silently on schema drift
Every T2/T3/T4 check wraps its query in `except Exception: log.debug(...); return`
([temporal.py:180,252,293,333](../../src/nmem_sym/temporal.py#L180)). A renamed column/missing table
turns the signal into a permanent silent no-op with no WARNING. Columns currently exist (verified), so
not firing today — but the failure mode is invisible. (Same swallow-at-debug pattern worth a healthcheck.)

### UNCLOSED LOOP — MED — `outcome.surprising` → utterance loop is doubly-gated off by default
`outcome_surprise_enabled=False` ([config.py:441](../../src/nmem_sym/config.py#L441)): with it off,
`episodes.py:170` skips `appraise_outcome` entirely — no baseline training, no emission. The consumer
is correctly wired (`pending.py`, [bridge.py:710-716](../../src/nmem_sym/bridge.py#L710)) but is *also*
independently gated by `pending_utterances_enabled=False`. So the surprise→"desire to communicate"
loop is doubly-dead by default; genuinely closed only when both flags are on.

## Checked clean / working
- **Outcome-surprise EWMA maths** (`surprise.py:163-172`) is correct: folds every observation,
  first-sight seeds without firing, per-key z-gate. It's the *gating* that's off, not the math.
- **Extrinsic obligation ledger** (`extrinsic.py`) — pure in-memory arithmetic, lifecycle transitions
  consumed by the meta-arbiter ([bridge.py:2985](../../src/nmem_sym/bridge.py#L2985)) + emotion layer.
  No dead loop. (Corroborates R1 doc 04.)
