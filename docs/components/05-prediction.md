# Prediction

Causal-forward activation projects outcomes of proposed actions before they are taken. The system answers "what happens if...?" by traversing causal edges forward from the action, classifying outcomes, and optionally applying Pearl's do-operator to isolate true causal effects.

## Modules

| Module | Purpose |
|--------|---------|
| `prediction.py` | PredictionPlugin: causal-forward activation, outcome classification, adaptive depth, counterfactual comparison, cross-turn deliberation, imagination, LLM-mediated causal reasoning |

## Data Flow

```
"What if we prescribe metformin?"
    |
    v
[predict(action)]
    |
    ├── 1. Encode action ──> 384-dim vector
    ├── 2. Coarse scan (2 hops, 15 nodes)
    |       If uncertain outcomes exist → deep scan
    ├── 3. Deep scan (4 hops, 30 nodes)
    |       edge_type_filter = CAUSAL_EDGE_TYPES only
    |       Optional: interventional=True (do-operator)
    ├── 4. Classify outcomes by edge type:
    |       causes → effect
    |       triggers → effect
    |       increases_risk → risk
    |       prevents → benefit
    |       resolves → benefit
    |       decreases_risk → protective
    |       temporal_after → sequela
    ├── 5. Score: activation_strength × path_reliability × confidence
    └── 6. Optional: LLM causal reasoning phase
            Confounder detection, adjusted confidence

PredictionResult
    ├── benefits: [PredictedOutcome]
    ├── effects: [PredictedOutcome]
    ├── risks: [PredictedOutcome]
    ├── protective: [PredictedOutcome]
    ├── cascades: outcomes reached via 3+ hops
    └── elapsed_ms
```

## Causal Edge Types

Prediction traverses ONLY these edge types:
`causes`, `prevents`, `increases_risk`, `decreases_risk`, `triggers`, `resolves`, `temporal_after`

## Adaptive Depth

Two-phase scanning prevents wasted work:
1. **Coarse scan**: 2 hops, 15 nodes -- fast check
2. **Deep scan**: 4 hops, 30 nodes -- only if coarse results contain uncertain outcomes

## Counterfactual Comparison

```python
with_action = await predictor.predict("prescribe metformin")
baseline = await predictor.predict_baseline("patient current state")
delta = predictor.compare(with_action, baseline)
# delta.caused_by_action: outcomes unique to the action
# delta.pre_existing: outcomes present regardless
# delta.prevented_by_action: baseline risks absent with action
```

## Cross-Turn Deliberation

Persistent sessions that span multiple agent turns:
- `deliberation_id`: UUID linking predictions across turns
- TTL: `PREDICTION_DELIBERATION_TTL_HOURS` (72h)
- Enables iterative "what if A? okay, then what if B?" reasoning

## Pearl's do-operator

`predict_causal(action, mode="do")` severs incoming edges to the action node, isolating true causal effects from confounding co-occurrence. The activation engine's `interventional=True` flag implements this.

## LLM Causal Reasoning

Optional second phase invokes vLLM for:
- Confounder triangle detection
- Condition analysis (when does this causal path hold?)
- Adjusted confidence scores
- Natural language reasoning explanation

## Dreamstate Integration (Self-Improving)

During dreamstate, the prediction grounding hook:
1. Finds pending predictions whose expected_by has passed
2. Searches LTM for outcome evidence
3. **Confirmed**: LTP on causal path edges, update somatic markers (+1.0)
4. **Refuted**: LTD on causal path edges, update somatic markers (-1.0)
5. **Expired**: mark as expired (no evidence either way)

The system gets better at predicting over time.

## Imagination (Dreamstate)

During dreamstate, the imagination hook:
- Finds causal-rich graph regions with no prior predictions
- Generates hypothetical actions
- Runs predictions for never-taken actions
- Stores results for future reference

## Links to Other Components

- **activation.py** (Activation): uses causal-filtered activation with optional do-operator
- **bridge.py** (Bridge): registers as post-dreamstate hook for grounding
- **plasticity.py** (Plasticity): confirmed/refuted predictions trigger LTP/LTD and somatic marker updates
- **dreamstate.py** (Dreamstate): grounding, imagination, confounder detection run as plugins
- **goals.py** (Goals): goal decomposition leverages causal-forward activation
- **drives.py** (Drives): prediction outcomes feed drive pressure

## Database Tables

| Table | Purpose |
|-------|---------|
| `symbol_predictions` | action, outcome, causal_chain, confidence, status (pending/confirmed/refuted/expired), deliberation_id |

## Key Config

```
PREDICTION_MAX_HOPS = 4
PREDICTION_DECAY_FACTOR = 0.7
PREDICTION_MAX_NODES = 30
PREDICTION_THRESHOLD_SCALE = 0.7
PREDICTION_DELIBERATION_TTL_HOURS = 72
PREDICTION_COARSE_HOPS = 2
PREDICTION_COARSE_NODES = 15
PREDICTION_DEEP_HOPS = 4
PREDICTION_DEEP_NODES = 30
```
