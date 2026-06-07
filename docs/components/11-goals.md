# Goals

Goal-directed reasoning: decompose objectives into sub-goals using causal graph structure, track progress, detect impasses, and resolve them through targeted exploration or re-decomposition.

## Modules

| Module | Purpose |
|--------|---------|
| `goals.py` | Goal creation, decomposition via causal activation, progress tracking, impasse detection and resolution, procedure matching, LLM context formatting |

## Goal Lifecycle

```
pending ──> active ──> decomposed ──> pursuing ──> achieved
                                              ──> abandoned
```

## Decomposition Algorithm

```
create_goal("reduce patient readmission rate")
    |
    v
decompose_goal()
    |
    ├── Encode objective as embedding
    ├── Run causal activation (CAUSAL_EDGE_TYPES only)
    |       Only traverses: causes, prevents, increases_risk,
    |       decreases_risk, triggers, resolves
    |
    ├── For each activated node at hop > 0:
    |       Create sub-goal (stepping stone toward objective)
    |       Link to parent via parent_id
    |       Track depth (max configurable)
    |
    ├── Match procedures to each sub-goal:
    |       Find procedures whose trigger_embedding matches
    |       Attach procedure_ids to sub-goal
    |
    └── Identify gaps:
            Sub-goals with no matching procedure
            These represent skill gaps → drive pressure events

GoalDecomposition result:
    sub_goals_created: int
    procedures_matched: int
    gaps: [sub-goals without procedures]
```

## Impasse Detection

Goals that stall are detected and resolved:

```
Every tick / dreamstate cycle:
    |
    ├── Find goals with impasse_cycles >= 3
    |
    ├── Classify impasse:
    |       "no_procedure": no procedure exists for this sub-goal
    |       "stalled": procedure exists but progress stuck
    |
    └── Resolution strategies:
            no_procedure → inject exploration + competence pressure
            stalled + high priority → re-decompose (break into smaller goals)
            stalled + low priority → abandon
```

## Goal Sources

| Source | Description |
|--------|-------------|
| `external` | Human-created via `create_goal()` |
| `drive_intent` | Drive system fires intent that becomes a goal |
| `decomposition` | Sub-goal created during parent decomposition |

## Context Surfacing

During `augment_search()`, the bridge surfaces active goals (C6):
- Goals whose `objective_embedding` matches the query
- Formatted with status, progress, sub-goals, impasses
- Gives the LLM awareness of what the system is working toward

## Links to Other Components

- **activation.py** (Activation): causal-filtered activation for decomposition
- **prediction.py** (Prediction): causal-forward activation informs sub-goal creation
- **procedural.py** (Procedures): procedures matched to sub-goals; gaps trigger drive events
- **drives.py** (Drives): `goal.impasse` events increase competence/novelty pressure; `goal.achieved` satisfies drives
- **bridge.py** (Bridge): goals surfaced in search augmentation (C6)
- **interoception.py** (Interoception): impasse rate feeds dominance computation

## Database Tables

| Table | Purpose |
|-------|---------|
| `symbol_goals` | objective, objective_embedding (vector 384, HNSW indexed), priority, deadline, parent_id, depth, status, progress, impasse_cycles, impasse_type, procedure_ids, source_type, source_ref |

## Key Config

```
NMEM_SYM_GOALS_ENABLED = 0|1
```
