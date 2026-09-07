# Drives

Homeostatic intrinsic motivation system. Five core drives accumulate pressure from events and decay when satisfied. When pressure exceeds threshold, a winner-take-all arbiter selects the most urgent drive and emits an intent to act. Replaces scheduled timers with need-based autonomy.

## Modules

| Module | Purpose |
|--------|---------|
| `drives.py` | DriveAccumulator: five core drives with event-pressure mapping, passive accumulation, cooldown, winner-take-all arbiter, external pressure injection |

## The Five Drives

```
COHERENCE (threshold: 0.7)
    "The graph has contradictions or gaps"
    → dreamstate (resolve contradictions, bridge holes)

NOVELTY (threshold: 0.8)
    "Nothing new is happening"
    → explore (seek new information in underexplored regions)

UNCERTAINTY (threshold: 0.6)
    "Too many speculative hypotheses"
    → verify (ground hypotheses, run rechallenge)

COMPETENCE (threshold: 0.7)
    "There are unprocessed LTM entries"
    → extract (more triples from memory)

INTEGRATION (threshold: 0.8)
    "Sensory clusters lack symbolic grounding"
    → ground_sensory (link clusters to symbols)

COMMUNICATION (threshold: 0.8, optional)
    "I see something I know the name of"
    → communicate (produce speech via nmem-sym-sensor)
    Only activates with NMEM_SYM_COMMUNICATION_DRIVE_ENABLED=1
```

## Drive Mechanics

```
Each drive has:
  pressure: 0.0 → max_pressure (1.0)
  threshold: minimum pressure to fire
  decay_rate: how fast pressure drops when not fed
  satisfaction: how much pressure drops when action completes
  cooldown: minimum seconds between firings

Tick cycle (every dt seconds):
  1. Passive accumulation: pressure += passive_rate × dt
  2. Decay: pressure *= (1 - decay_rate × dt) for unfed drives
  3. Cooldown check: time since last firing > cooldown?
  4. Ready check: pressure >= threshold AND not cooling down?
  5. Arbiter: highest-pressure ready drive wins
  6. Emit Intent: (drive_name, action, pressure, context)
  7. Satisfy: winner.pressure -= satisfaction
```

## Event-Pressure Mapping

| Event | Drive Effects |
|-------|-------------|
| `extraction.triple` | novelty -0.05, coherence +0.02 |
| `activation.complete` | competence -0.03 |
| `dreamstate.complete` | coherence -0.4, novelty -0.2, uncertainty -0.15 |
| `self_model.capability_discovered` | competence -0.1 |
| `self_model.limitation_discovered` | competence +0.2 |
| `procedure.compiled` | competence -0.15, coherence -0.05 |
| `temporal.silence` | novelty +0.2, uncertainty +0.1 |
| `goal.impasse` | competence +0.15, novelty +0.1 |

Negative values = pressure decrease (need satisfied).
Positive values = pressure increase (need growing).

## Passive Accumulation

Drives accumulate pressure over time even without events:

| Drive | Rate (per second) |
|-------|-------------------|
| novelty | 0.002 |
| coherence | 0.001 |
| uncertainty | 0.001 |
| integration | 0.0005 |
| competence | 0.0005 |
| communication | 0.001 |

## External Pressure Injection

Human operators can direct the system's attention without commanding it:

```python
bridge.inject_pressure('competence', 0.8, "investigate medication interactions")
bridge.inject_pressure('novelty', 1.0, "explore new treatment protocols")
```

The system weighs injected pressure against its internal state and acts when the combined pressure is highest.

## Links to Other Components

- **bridge.py** (Bridge): initializes drives on `connect()`, ticks via `tick_drives(dt)`, executes intents
- **temporal.py** (Temporal): emits `temporal.silence`, `temporal.knowledge_stale`, `temporal.processing_backlog` events
- **emotion** (Emotional Architecture): interoceptor reads drive pressures as input signals
- **goals.py** (Goals): `goal.impasse` events increase competence/novelty pressure
- **prediction.py** (Prediction): prediction outcomes feed events that adjust drive pressure
- **sensory_context.py** (Sensory): integration drive fires `ground_sensory` intent

## Database Tables

| Table | Purpose |
|-------|---------|
| `drive_history` | drive_name, pressure, fired (boolean), competing (JSONB of all pressures at decision time) |

## Key Config

```
NMEM_SYM_DRIVES_ENABLED = 0|1
```

Drive parameters (threshold, decay, cooldown, etc.) are set in code as `DriveParams` dataclass instances per drive. No environment variable overrides -- tune in code.
