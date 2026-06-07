# Schema Induction

Schema induction discovers recurring edge patterns in the symbol graph and promotes them to named abstract templates. When the graph has 50 instances of `[drug]→treats→[condition]→causes→[symptom]`, the system recognizes "treats-causes" as a reusable structural pattern.

## Why This Matters

Without schemas, each connection is concrete and isolated. The system knows "aspirin treats headache" and "ibuprofen treats inflammation" but can't see they share the same structural relationship. Schemas enable:

1. **Gap-guided exploration**: Find partial matches and fill in missing positions
2. **Analogy search**: Find structurally similar subgraphs via shared schemas
3. **Schema-guided prediction**: Boost confidence for paths matching confirmed patterns
4. **Cross-domain transfer**: The pattern `[X]→treats→[Y]` applies in any domain

## How It Works

### Pattern Extraction

During dreamstate, the plugin gathers multi-hop paths from two sources:

1. **Hypothesis paths** (`symbol_hypotheses.path_edges`) — speculative connections with novelty scores
2. **Prediction causal chains** (`symbol_predictions.causal_chain`) — validated cause-effect sequences

For each path with 2+ edges, it extracts the canonical signature:
- Edge type sequence: `["treats", "causes"]`
- Node type sequence: `["entity", "condition", "symptom"]`

Paths are grouped by their signature. Groups with 5+ instances (configurable) are promoted to named schemas.

### Schema Storage

```sql
symbol_schemas:
  edge_pattern    ["treats", "causes"]           -- the abstract pattern
  role_types      ["entity", "condition", "symptom"]  -- node type constraints
  instance_count  47                              -- how many concrete instances
  confidence      0.81                            -- mean confidence across instances
  instance_ids    [{path_nodes, path_edges, ...}] -- up to 100 tracked instances
```

### Gap Detection

For each active schema, the system searches for partial matches — node chains that match the first N-1 edges but lack the final edge. These are "schema gaps" that become exploration targets during dreamstate.

Example: schema `["treats", "causes"]` finds `Drug X →treats→ Condition Y` but Condition Y has no outgoing `causes` edge. The system explores from Condition Y to discover what it causes.

## Dreamstate Integration

Schema induction runs as a post-dreamstate hook:

```
1. prediction_ground     (existing)
2. prediction_explore    (existing)
3. prediction_imagine    (existing)
4. schema_induction      ← extract patterns, promote, find gaps
5. analogy_search        (depends on schema_induction)
```

## Drive Integration

Schema events feed the drive system:
- `schema.promoted` → reduces coherence and novelty pressure (structural understanding gained)
- `schema.gap_found` → increases uncertainty and coherence pressure (incomplete pattern needs investigation)

## Configuration

```bash
export NMEM_SYM_SCHEMAS_ENABLED=1         # enable (default: off)
export NMEM_SYM_SCHEMA_MIN_INSTANCES=5    # minimum instances to promote
export NMEM_SYM_SCHEMA_MIN_CONFIDENCE=0.3 # minimum confidence
export NMEM_SYM_SCHEMA_MAX_PATTERN_LENGTH=5  # max edges per pattern
export NMEM_SYM_SCHEMA_MAX_PATTERNS_PER_CYCLE=20  # cap per dreamstate
```

## Files

- `src/nmem_sym/schema_induction.py` — extraction, promotion, gap detection, plugin
- `src/nmem_sym/schema.sql` — `symbol_schemas` table definition
