# Analogy Engine

The analogy engine finds structurally similar subgraphs across different regions of the symbol graph. Using schemas discovered by schema induction, it identifies pairs of concrete instances that share the same edge pattern but involve different nodes — that's an analogy.

## Example

Schema: `["treats", "causes"]`

| Source instance | Target instance |
|----------------|----------------|
| Metformin →treats→ T2D →causes→ Hypoglycemia | Insulin →treats→ T1D →causes→ Hypoglycemia |

These share the same structural pattern but involve different drugs and conditions. The analogy tells the system: "Metformin's relationship to T2D is like Insulin's relationship to T1D."

## How It Works

### Schema-Indexed Search

The engine does NOT perform brute-force subgraph isomorphism (which is NP-complete). Instead, it uses schemas as a pre-computed index:

1. For each active schema, fetch its stored instances (concrete paths)
2. Find pairs of instances with **no shared nodes** (disjoint = different scenarios)
3. Score each pair on three dimensions:
   - **Structural** (40%): Edge pattern match quality (1.0 for exact match)
   - **Semantic** (40%): Embedding cosine similarity between aligned node pairs
   - **Weight** (20%): Edge weight alignment across corresponding edges
4. Store pairs scoring above threshold (default 0.6)

### Performance

The search is bounded by schema count and instance count:
- S = active schemas (capped at 20 per cycle)
- I = instances per schema (capped at 50 for pairwise comparison)
- O(S x I^2) comparisons, each with a few DB lookups
- Total: ~200-500ms per dreamstate cycle

### Node Alignment

Alignment is position-based: node at position i in source maps to position i in target. This is simple but correct for schemas discovered from consistent edge patterns — the node roles are determined by their position in the pattern.

## Scoring

```
overall = 0.4 * structural + 0.4 * semantic + 0.2 * weight

structural: 1.0 for exact schema match (always 1.0 for within-schema comparisons)
semantic:   mean cosine similarity of aligned node embedding pairs (pgvector)
weight:     mean(1 - |weight_a - weight_b|) across aligned edge pairs
```

All component scores are clamped to [0, 1] to prevent negative values from cosine distances or weight differences.

## Analogy Storage

```sql
symbol_analogies:
  schema_id         FK to symbol_schemas
  source_nodes      [1, 2, 3]           -- node IDs in source subgraph
  target_nodes      [4, 5, 6]           -- node IDs in target subgraph
  alignment         {"1": 4, "2": 5}    -- node mapping
  structural_score  1.0
  semantic_score    0.72
  weight_score      0.85
  overall_score     0.83
  status            candidate|confirmed|rejected
```

## Search Augmentation

When the LLM activates a concept, the bridge surfaces relevant analogies:

```
[Symbol Graph — Associated Concepts]
- metformin (entity) (relationship: treats)

=== Analogies ===
- [Analogy: Metformin→T2D→Hypoglycemia ~ Insulin→T1D→Hypoglycemia (score=0.83)]
```

This tells the LLM: "this scenario is structurally similar to that one" — enabling cross-domain reasoning.

## Dreamstate Integration

The analogy engine runs as a post-dreamstate hook **after** schema induction:

```
4. schema_induction      ← discovers patterns
5. analogy_search        ← finds analogies using those patterns (depends_on schema_induction)
```

## Drive Integration

- `analogy.found` → reduces novelty pressure (-0.1) and coherence pressure (-0.05)

Cross-domain insights satisfy the system's hunger for new information and structural consistency.

## Configuration

```bash
export NMEM_SYM_ANALOGY_ENABLED=1       # enable (default: off)
export NMEM_SYM_ANALOGY_MIN_SCORE=0.6   # minimum overall score to store
export NMEM_SYM_ANALOGY_MAX_PER_CYCLE=10 # cap per dreamstate cycle
```

Weight distribution (hardcoded in config.py, tunable):
```python
ANALOGY_STRUCTURAL_WEIGHT = 0.4
ANALOGY_SEMANTIC_WEIGHT = 0.4
ANALOGY_WEIGHT_WEIGHT = 0.2
```

## Files

- `src/nmem_sym/analogy.py` — scoring, matching, storage, plugin
- `src/nmem_sym/schema.sql` — `symbol_analogies` table definition
