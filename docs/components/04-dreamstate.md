# Dreamstate

Autonomous offline exploration of the knowledge graph. The system "dreams" -- revisiting underexplored regions, detecting structural holes, generating hypotheses, decaying salience, and running plugin hooks for prediction grounding, procedure compilation, and more.

## Modules

| Module | Purpose |
|--------|---------|
| `dreamstate.py` | DreamstateScheduler: scheduled or drive-triggered cycles with convergence gating. Hole detection, salience decay, exploration targeting |
| `hypothesis.py` | Three-stage hypothesis generation: novelty filtering, structural analysis, LLM plausibility scoring. Status lifecycle: speculative -> grounded -> disputed -> archived |

## Dreamstate Cycle

```
DreamstateScheduler.run_once()
    |
    ├── 1. SALIENCE DECAY
    |       All node salience *= DREAMSTATE_SALIENCE_DECAY_FACTOR (0.9)
    |       Floor: DREAMSTATE_SALIENCE_FLOOR (0.1)
    |       High-salience nodes are prioritized in activation
    |
    ├── 2. STRUCTURAL HOLE DETECTION
    |       Find node pairs where:
    |         - Both well-grounded (groundedness >= 3)
    |         - Embedding similarity > 0.5
    |         - No direct edge exists
    |       These are "holes" -- connections the graph should have
    |
    ├── 3. EXPLORATION
    |       For each hole: run spreading activation (EXPLORATION_PARAMS)
    |       Deep traversal: 5 hops, 0.8 decay, 100 nodes, 10s timeout
    |       Record activation traces for self-model
    |
    ├── 4. HYPOTHESIS GENERATION
    |       Three-stage cascade on activated subgraphs:
    |         Stage 1: Novelty filter (novel paths only)
    |         Stage 2: Structural analysis (path plausibility)
    |         Stage 3: LLM plausibility scoring (optional)
    |       Store as symbol_hypotheses
    |
    ├── 5. HEBBIAN PASS
    |       Create shortcut edges from coactivation data
    |
    └── 6. POST-DREAMSTATE PLUGINS (via bridge)
            Topological order, dependency-aware:
            ├── prediction_grounding
            ├── procedure_compilation
            ├── schema_induction
            ├── analogy_search
            ├── confounder_detection
            ├── coverage_analysis
            └── imagination
```

## Convergence-Gated Sessions

`run_session()` runs multiple cycles until convergence:
- Track hypotheses generated per cycle
- Stop when delta falls below threshold or max cycles reached
- Default max: `DREAMSTATE_MAX_SESSION_CYCLES` (10)

## Hypothesis Lifecycle

```
speculative ──> grounded    (matched against new LTM entries)
            ──> disputed    (contradicted by evidence)
            ──> archived    (stale, low salience)
```

Hypotheses are surfaced during `augment_search()` when their `path_nodes` overlap the activated subgraph. This gives the LLM speculative inferences alongside factual context.

## Hypothesis Generation (Three-Stage Cascade)

1. **Novelty Filter**: score paths by novelty (new connections not previously seen)
2. **Structural Analysis**: filter by graph structure (are endpoints well-grounded? are intermediate nodes plausible?)
3. **LLM Plausibility**: optional vLLM call scores the hypothesis text for real-world plausibility

## Links to Other Components

- **activation.py** (Activation): uses `EXPLORATION_PARAMS` for deep traversal
- **bridge.py** (Bridge): dreamstate runs as nightly consolidation hook; plugins register via `register_post_dreamstate()`
- **drives.py** (Drives): coherence drive triggers dreamstate when pressure exceeds threshold
- **plasticity.py** (Plasticity): Hebbian pass creates shortcuts from coactivation data
- **prediction.py** (Prediction): grounding hook confirms/refutes past predictions
- **procedural.py** (Procedures): compilation hook scans traces for recurring patterns
- **schema_induction.py** (Schemas): induction hook discovers edge patterns
- **self_model.py** (Self-Model): traces stored for self-observation

## Database Tables

| Table | Purpose |
|-------|---------|
| `symbol_hypotheses` | description, path_nodes, path_edges, novelty_score, plausibility, confidence, status, grounded_by |
| `symbol_nodes` | salience field decayed each cycle |
| `activation_traces` | traces recorded during exploration |
| `self_model_snapshots` | capability snapshots per dreamstate cycle |

## Key Config

```
DREAMSTATE_INTERVAL_HOURS = 8
DREAMSTATE_HOUR_UTC = 3
DREAMSTATE_MAX_SESSION_CYCLES = 10
DREAMSTATE_SALIENCE_DECAY_FACTOR = 0.9
DREAMSTATE_SALIENCE_FLOOR = 0.1
EXPLORATION_MAX_HOPS = 5
EXPLORATION_DECAY_FACTOR = 0.8
EXPLORATION_MAX_NODES = 100
EXPLORATION_TIMEOUT_MS = 10000
```
