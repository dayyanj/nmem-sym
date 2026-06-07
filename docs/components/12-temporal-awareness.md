# Temporal Awareness

Makes time a first-class pressure source. The system perceives silence, approaching deadlines, knowledge staleness, and processing backlogs -- converting temporal signals into drive pressure that triggers autonomous action.

## Modules

| Module | Purpose |
|--------|---------|
| `temporal.py` | TemporalAwareness: four temporal signals (silence, deadlines, staleness, backlog) that emit events and inject drive pressure |

## Four Temporal Signals

```
T1: EVENT SILENCE
    Rolling window of event timestamps
    Compare current event rate to average
    If current/avg < threshold → emit temporal.silence
    Drive pressure: novelty +0.2, uncertainty +0.1
    "Nothing is happening — go look for something"

T2: PREDICTION DEADLINES
    Query pending predictions with expected_by dates
    If past deadline → emit temporal.prediction_overdue
    If approaching (>50% of window elapsed) → counter
    "This prediction was supposed to resolve by now"

T3: KNOWLEDGE STALENESS
    Find well-grounded nodes not activated recently
    Group by node_type, aggregate staleness
    If stale_hours > threshold → emit temporal.knowledge_stale
    Drive pressure: coherence +0.1, novelty +0.05
    "This knowledge hasn't been touched in 48 hours"

T4: PROCESSING BACKLOG
    Count LTM entries not yet extracted
    Drive pressure: competence +0.01 per entry (capped at 0.5)
    Emit temporal.processing_backlog
    "There are unprocessed memories waiting"
```

## Observable State

`TemporalState` exposes:
- `event_rate_per_min`: current rate
- `avg_event_rate_per_min`: rolling average
- `silence_active`: boolean
- `overdue_predictions`: count
- `approaching_predictions`: count
- `stale_regions`: list of (node_type, count, avg_staleness_hours)
- `backlog_size`: unprocessed LTM entries
- `last_check`: timestamp

## Tick Behavior

Temporal awareness ticks are throttled by `TEMPORAL_CHECK_INTERVAL_S` (30s) to avoid excessive DB queries. The bridge calls `temporal.tick()` before `drives.tick()` so temporal pressure is available for the same arbiter pass.

## Links to Other Components

- **bridge.py** (Bridge): initializes temporal awareness, ticks before drives
- **drives.py** (Drives): temporal events inject pressure into novelty, uncertainty, coherence, competence
- **prediction.py** (Prediction): deadline tracking for pending predictions
- **interoception.py** (Interoception): temporal signals contribute to arousal computation

## Database Tables

No dedicated tables. Temporal awareness queries:

| Table | Query |
|-------|-------|
| `symbol_predictions` | Pending predictions with `expected_by` dates |
| `symbol_nodes` | Well-grounded nodes with `last_activated` timestamps |
| `symbol_extraction_log` | LTM entries not yet extracted |

## Key Config

```
NMEM_SYM_TEMPORAL_AWARENESS_ENABLED = 0|1
NMEM_SYM_DRIVES_ENABLED = 1  (required dependency)
TEMPORAL_CHECK_INTERVAL_S = 30
TEMPORAL_SILENCE_WINDOW_S = 300
TEMPORAL_SILENCE_THRESHOLD = 0.5
TEMPORAL_STALENESS_HOURS = 48
TEMPORAL_STALENESS_MIN_GROUNDEDNESS = 3
TEMPORAL_BACKLOG_PRESSURE_PER_ENTRY = 0.01
```
