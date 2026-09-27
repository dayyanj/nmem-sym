# Plasticity

Synaptic plasticity for the knowledge graph. Edges strengthen when useful, weaken when unused, and develop fast paths when frequently traversed. The system learns from experience, not just from data.

## Modules

| Module | Purpose |
|--------|---------|
| `plasticity.py` | LTP (long-term potentiation), LTD (long-term depression), myelination, Hebbian shortcut creation, somatic marker updates, plasticity statistics |

## Three Plasticity Mechanisms

```
1. LTP / LTD (use-dependent)
   Agent uses result → edges get LTP (+0.1)
   Agent ignores result → edges get LTD (+0.05)
   Applied to traversed_edge_ids from ActivationResult

2. MYELINATION (frequency-dependent)
   Edge LTP score > 0.8 → myelinated = true
   Myelinated edges are fetched first during activation
   They become "fast paths" in the graph

3. HEBBIAN SHORTCUTS (co-activation)
   Two nodes fire together 3+ times → create direct edge
   "Neurons that fire together wire together"
   Shortcut bypasses intermediate hops
   Edge type: "hebbian_shortcut"
```

## Data Flow

```
Surfacing credit (plasticity.credit_surfacing, T048/T049 — the live "was it useful" loop)
    |   per-turn participation ledger + echo-back used_ids + resolved outcome
    ├── positive outcome ──> apply_ltp()
    |       |
    |       ├── ltp_score += LTP_INCREMENT (0.1)
    |       ├── Check myelination threshold (0.8)
    |       └── Update last_traversed, traversal_count
    |
    ├── negative outcome ──> apply_ltd()
    |       |
    |       └── ltd_score += LTD_INCREMENT (0.05)
    |
    |   (T082: the old explicit report_useful()/report_unused() API hooks were removed —
    |    dead + superseded by credit_surfacing above; apply_ltp/apply_ltd are also driven by
    |    prediction confirm/contradict, self-model, hypothesis grounding, and the circuit breaker.)
    |
    └── (during dreamstate) ──> run_hebbian_pass()
            |
            ├── Query symbol_coactivations (count >= 3)
            ├── Filter: no existing edge between pair
            ├── Create hebbian_shortcut edges
            └── Emit plasticity.hebbian viz events
```

## Somatic Markers

Edges carry a `somatic_marker` float (-1 to +1) updated via EWMA:

```
new_marker = 0.7 * old_marker + 0.3 * outcome_signal

outcome_signal:
  +1.0  prediction confirmed
  -1.0  prediction refuted
   0.0  no feedback
```

During activation, somatic markers modulate signal strength:
- Positive marker: signal amplified (good path)
- Negative marker: signal dampened (bad path)

## Coactivation Tracking

Every time two nodes fire in the same activation pass, their coactivation count increments:

```sql
INSERT INTO symbol_coactivations (node_a, node_b, count, last_seen)
VALUES ($1, $2, 1, NOW())
ON CONFLICT (node_a, node_b)
DO UPDATE SET count = symbol_coactivations.count + 1, last_seen = NOW()
```

## Links to Other Components

- **activation.py** (Activation): records traversals and coactivations during spread
- **api.py** (SymbolGraph): exposes `report_useful()`, `report_unused()`, `run_hebbian()`
- **bridge.py** (Bridge): LTP/LTD applied based on whether agent used the context
- **dreamstate.py** (Dreamstate): runs Hebbian pass during each cycle
- **prediction.py** (Prediction): confirmed predictions trigger LTP on causal paths; refuted trigger LTD
- **procedural.py** (Procedures): procedures have their own LTP/LTD scores

## Database Tables

| Table | Purpose |
|-------|---------|
| `symbol_edges` | `ltp_score`, `ltd_score`, `myelinated`, `somatic_marker`, `traversal_count`, `last_traversed` |
| `symbol_coactivations` | `node_a`, `node_b`, `count`, `last_seen` (PK: node_a, node_b) |

## Key Config

```
LTP_INCREMENT = 0.1
LTD_INCREMENT = 0.05
MYELINATION_THRESHOLD = 0.8
HEBBIAN_MIN_COACTIVATIONS = 3
```
