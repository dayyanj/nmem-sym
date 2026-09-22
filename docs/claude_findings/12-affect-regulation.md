# 12 — Affect loop: interoception / appraisal / regulation / emotion (Round 2)

Files: [interoception.py](../../src/nmem_sym/interoception.py), [appraisal.py](../../src/nmem_sym/appraisal.py),
[regulation.py](../../src/nmem_sym/regulation.py); emotion facade `_EmotionFacade`
([bridge.py:7815](../../src/nmem_sym/bridge.py#L7815)).

## Where affect DOES change behaviour (verified — so it isn't dismissed)
- **Self-deception conscience brake** (default on): `current_emotion.category in ('shame','guilt')`
  raises effective conscience ([bridge.py:5399](../../src/nmem_sym/bridge.py#L5399)) → gates
  `_should_self_deceive` + perception-time damping. The one genuine internal affect loop.
- **Regulation drive-pressure side effects:** `_apply_strategy` calls `inject_pressure` /
  `drive.pressure *= 0.5` / `concerns.scale_all(0.5)` ([regulation.py:270-297](../../src/nmem_sym/regulation.py#L270))
  — these feed arbitration → intents → actions. This is the *real* actuation half.
- **Emotion → TTS voice register** (companion only): `emotion_state()` → nmem `affect_to_register` →
  TTS tone. Sets tone only; does **not** enter the LLM prompt or change reply content.

## Findings

### UNCLOSED LOOP — HIGH — regulation's cognitive-control effects are write-only
`_apply_strategy` mutates `activation_params['threshold_scale'/'max_hops']` and sets
`goal_simplification=True` for approach/avoid/reappraise/seek_safety
([regulation.py:252-321](../../src/nmem_sym/regulation.py#L252)). That dict is `bridge._activation_params`
— referenced **only** at [bridge.py:347](../../src/nmem_sym/bridge.py#L347) (init), 726/7829/7874
(passed to + stored in the emotion facade). **The activation/traversal path never reads it**:
`spread_activation` takes its `threshold_scale`/`max_hops` from the `ActivationParams` dataclass
([activation.py:322,273](../../src/nmem_sym/activation.py#L322)), a completely separate object.
So regulation's headline lever — "widen/narrow retrieval under stress" — is inert. Only the
drive-pressure half of `_apply_strategy` (above) actually does anything.

### UNCLOSED LOOP — HIGH — the one wired emotion→activation hook is never fed and is off by default
`metacog.activation_params_for(directive, emotion=…)` applies a broaden-wins merge
([metacog.py:418](../../src/nmem_sym/metacog.py#L418)), but its only caller
([api.py:302](../../src/nmem_sym/api.py#L302)) passes **no** `emotion=` (always None — the docstring
concedes "step 1 emotion is always None"). And `metacog_activation_mode="off"` by default. Doubly
dead — so even if the regulation dict (above) were wired, this consumer wouldn't apply it.

### UNCLOSED LOOP — MED — the 3-layer appraisal never influences the emotion it "constructs"
`appraise` computes primary/secondary/tertiary dicts ([appraisal.py:216-222](../../src/nmem_sym/appraisal.py#L216))
but `category, intensity, action_tendency = _classify(state)`
([appraisal.py:225](../../src/nmem_sym/appraisal.py#L225)) — and `_classify(state)`
([appraisal.py:316](../../src/nmem_sym/appraisal.py#L316)) reads **only the 5 interoceptive
dimensions**, never the appraisal layers. The dicts are stored to `emotional_states.appraisal` JSONB
and returned in `as_dict`, nothing more. This directly contradicts the module's constructionist claim
("same arousal becomes fear/excitement/anger depending on context and appraisal") — context does not
modulate category. Observability only.

### BUG — MED — `drive_pressure_mean` fed to arousal is not normalized (saturation, same class as the fixed `dead_end_rate`)
`_compute_arousal` does `emotion_arousal_weight_drives(0.3) * drive_pressure_mean`
([interoception.py:352](../../src/nmem_sym/interoception.py#L352)), but `drive_pressure_mean` is built
from `drive.pressure` whose scale is `[0, max_pressure=3.0]` ([interoception.py:173](../../src/nmem_sym/interoception.py#L173)),
**not** [0,1] — despite the docstring asserting every term except `dead_end_rate` is a [0,1] rate.
A pressured state contributes 0.3–0.9 from this term alone; with `weight_instability*(1-stability)`
(0.35) it can push raw arousal past 1.0 and pin it at the clamp. Weights already sum to 1.2
([config.py:728-732](../../src/nmem_sym/config.py#L728)), so saturation is easy. This is the same
saturation bug they already fixed for `dead_end_rate` — apply the same `min(1.0, …)` normalization.

### BUG — HIGH (shared root) — frozen self-model signals bias valence by a constant
Same root as R1 finding #1 (`update_cached_stats` zero callers): `prediction_accuracy=0.5`,
`hypothesis_hit_rate=0.2` are frozen → a constant **+0.175** baked into every valence
([interoception.py:366-367](../../src/nmem_sym/interoception.py#L366)). `procedure_match_rate=0.0` is
frozen *and* feeds only the legacy `_compute_dominance` branch that is unreachable because
`goal_planning_enabled=True` selects the G1 branch ([interoception.py:387-408](../../src/nmem_sym/interoception.py#L387))
— doubly dead. `_secondary_appraisal` also hard-reads the frozen stats
([appraisal.py:284-286](../../src/nmem_sym/appraisal.py#L284)) but those never reach `_classify` anyway.

### OBSERVATION — MED — regulation learns from a confounded outcome
`_score_previous` / `_select_strategy` ([regulation.py:326,210](../../src/nmem_sym/regulation.py#L326))
form a closed LTP/LTD learning loop over strategy effectiveness — but since each strategy's cognitive
half is inert (HIGH #1), the learned effectiveness reflects only the drive-injection half plus ambient
drift. The preference learning attributes outcomes to partially-dead actions.

## Net
Affect is not a global dead-end — it closes through the self-deception conscience brake and
drive-pressure regulation. But its **cognitive-control surface is entirely inert**: regulation
doesn't modulate retrieval (write-only dict), emotion doesn't widen the metacog gate (unfed + off),
and appraisal doesn't construct the emotion category (unread layers). Fixing R1 #1
(`update_cached_stats`) and normalizing `drive_pressure_mean` are the two cheapest real wins here.
