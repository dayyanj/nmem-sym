# Emotional Architecture

Three-stage pipeline that gives the system an affective state: interoception senses internal signals, appraisal constructs an emotional category, and regulation applies strategies to modulate processing parameters. Requires the drive system to be enabled.

## Modules

| Module | Purpose |
|--------|---------|
| `interoception.py` | Synthesize internal signals (drives, somatic markers, self-model metrics, system metrics) into a 5-dimensional state vector with EWMA smoothing |
| `appraisal.py` | Three-layer appraisal (primary/secondary/tertiary) maps 5D state to named emotion categories with intensity and action tendencies |
| `regulation.py` | Select and apply regulation strategies based on emotion. Learns via LTP/LTD which strategies work for which emotions |

## Pipeline

```
Drives + Somatic Markers + Self-Model + System Metrics
    |
    v
[Interoceptor.sense()]
    |
    ├── Collect signals:
    |     Drive pressures (5 floats)
    |     Somatic marker average
    |     Myelination ratio
    |     Dead-end rate
    |     Novelty rate
    |     Impasse rate (from goals)
    |     Error rate (from bridge)
    |     Prediction accuracy
    |     Hypothesis hit rate
    |     Procedure match rate
    |
    ├── Compute 5 dimensions:
    |     arousal (0-1): activation level
    |     valence (-1 to +1): positive/negative
    |     dominance (0-1): control vs helplessness
    |     energy (0-1): resource availability
    |     stability (0-1): low=turbulent, high=calm
    |
    └── EWMA smoothing to prevent oscillation
    |
    v
[Appraiser.appraise()]
    |
    ├── Primary: relevance, valence, surprise
    ├── Secondary: coping potential, knowledge adequacy
    ├── Tertiary: trend, importance, goal-relevance
    |
    └── Map to nearest emotion region → AppraisalResult
    |
    v
[Regulator.regulate()]
    |
    ├── Check: calm/satisfied + low intensity → no action
    ├── Query learned preferences (LTP/LTD) from last 7 days
    ├── Fallback: action_tendency → default strategy
    └── Apply strategy → modify activation params / drive thresholds
```

## Five Interoceptive Dimensions

| Dimension | Range | Computed From |
|-----------|-------|---------------|
| Arousal | 0-1 | 0.3 x drive_pressure_mean + 0.2 x error_rate + 0.15 x dead_end_rate + 0.35 x (1-stability) |
| Valence | -1 to +1 | (0.3 x somatic_marker + 0.25 x pred_accuracy + 0.25 x hyp_hit_rate - 0.2 x error_rate - 0.15) / 0.65 |
| Dominance | 0-1 | (0.35 x myelination_ratio + 0.30 x procedure_match_rate - 0.35 x impasse_rate + 0.35) / 1.0 |
| Energy | 0-1 | 0.5 x (1-error_rate) + 0.5 x novelty_rate |
| Stability | 0-1 | 1 - min(avg_variance x 10, 1.0) from history window |

## 11 Emotion Categories

| Emotion | Arousal | Valence | Key Signal | Action Tendency |
|---------|---------|---------|-----------|----------------|
| anxiety | high | negative | low dominance | avoid |
| frustration | high | negative | high dominance | persist |
| curiosity | moderate-high | positive | novelty drive | approach |
| excitement | high | positive | high energy | approach |
| satisfaction | low | positive | good outcomes | consolidate |
| flow | moderate-high | positive | high energy + stability | continue |
| resignation | low | negative | low energy | seek |
| boredom | low | slightly negative | moderate energy | approach |
| calm | very low | neutral-positive | high stability | consolidate |
| melancholy | low-moderate | negative | low stability | seek |
| overwhelm | very high | negative | low energy | freeze |

## Six Regulation Strategies

| Strategy | Effect | When Used |
|----------|--------|-----------|
| approach | Lower thresholds 0.8x, inject novelty +0.1 | curiosity, boredom |
| avoid | Raise thresholds 1.3x, inject coherence +0.1 | anxiety |
| suppress | Dampen all drives (and concerns, 0.8.0) 0.5x for 5 ticks | overwhelm |
| reappraise | Increase hops +1, lower thresholds 0.7x | frustration |
| seek_safety | Raise thresholds 1.5x, reduce complexity | anxiety (severe) |
| none | No intervention | calm, satisfaction |

## Strategy Learning (LTP/LTD)

After 5 ticks, the regulator evaluates effectiveness:
```
effectiveness = 0.4 x delta_valence - 0.3 x delta_abs(arousal-0.5) + 0.3 x delta_dominance

if effectiveness > 0.3 → LTP (+0.1) for this strategy+emotion pair
if effectiveness < -0.1 → LTD (+0.1) for this strategy+emotion pair
```

The system learns which strategies work for which emotions over time.

## Links to Other Components

- **bridge.py** (Bridge): `_EmotionFacade` orchestrates the pipeline per tick. Emotion modifies `_activation_params` (shared with activation engine)
- **drives.py** (Drives): drive pressures are the primary input to interoception
- **self_model.py** (Self-Model): dead-end rate and myelination ratio feed interoception
- **plasticity.py** (Plasticity): somatic marker average feeds valence computation
- **goals.py** (Goals): impasse rate feeds dominance computation
- **viz_events.py** (Viz): emits `emotion.state` and `emotion.shift` events

## Database Tables

| Table | Purpose |
|-------|---------|
| `emotional_states` | arousal, valence, dominance, energy, stability, category, intensity, action_tendency, appraisal (JSONB), source_signals (JSONB) |
| `regulation_history` | strategy, emotion_category, state_before, state_after, effectiveness, ltp_score, ltd_score, params_modified |

## Key Config

```
NMEM_SYM_EMOTION_ENABLED = 0|1
NMEM_SYM_DRIVES_ENABLED = 1  (required dependency)
EMOTION_STATE_HISTORY_LIMIT = (max rows kept)
```
