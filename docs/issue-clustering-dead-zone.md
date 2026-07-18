# Issue: entity-resolution dead zone emits permanent false-positive curiosity signals

**Status:** **fixed** in nmem-sym (fixes 1-3, 2026-07-18). Original report: confirmed against live `spwig_refinery` DB on 192.168.68.68, 2026-07-18.
**Severity:** medium — no data loss, but generated unresolvable founder-facing escalations indefinitely
**Repo:** `nmem-sym` (fixes 1–3). A separate rendering/routing bug in `spwig-refinery` is tracked separately.

## Resolution summary

All three fixes shipped:

| Fix | Where | What changed |
|---|---|---|
| **1. Exhaustive partition** | `cluster.py::run_clustering` | Anything ≥ `alias_threshold` that wasn't actually merged (either type mismatch or `SKIP_MERGE_TYPES`) now becomes an alias edge. The merge and alias branches are now exhaustive over `pairs`. |
| **2. Hole detection upper bound** | `dreamstate.py::detect_structural_holes` | Added `max_similarity` parameter defaulting to new `config.DREAMSTATE_HOLE_MAX_SIMILARITY = MERGE_THRESHOLD` (0.90). Pairs at or above are clustering's turf, not holes. |
| **3. Real plausibility for hole hypotheses** | `dreamstate.py::_hypothesize_holes` | `plausibility` now = `similarity` instead of hardcoded `0.0`. This makes `uncertainty_score = 1.0 - similarity` discriminate properly (0.87 sim → 0.13 uncertainty, not 1.0). |

9 regression tests in `tests/test_issue_clustering_dead_zone.py` cover
each fix.

### Draining the existing backlog

Fix 1 stops new dead-zone pairs from accumulating, but the 70
duplicate-label groups already in the DB were evaluated by the
incremental clustering path (`since=<last consolidation>`) and never
get reconsidered. One-off full-graph pass:

```bash
# From nmem-sym's venv, run against your DB
python -m nmem_sym.cluster --db-dsn "$NMEM_SYM_DB_DSN"
```

The CLI defaults `since=None` (unlike the bridge's incremental call
via `_do_cluster`) so this evaluates every pair in the graph. Use
`--dry-run` first if you want to see what would change without
mutating.

After the drain, the verification query at the bottom of this doc
should return zero rows.

## Original report (below)
---

---

## Symptom

The refinery drive engine escalated a curiosity signal to the founder:

> `[escalated_pending] (concept)` and `[escalated_pending] (entity)` have 1.00 semantic similarity but no graph connection.

The investigating agent could not resolve it, wrote entity memory about it, and raised a quality-alert directive. There are 5 such signals, all created 2026-07-16 23:12:25, all still stuck in `investigating`:

| id | summary |
|----|---------|
| 3 | `[outreach_conductor] (entity)` ↔ `(concept)` |
| 4 | `[qualify_targets] (concept)` ↔ `(property)` |
| 5 | `[escalated_pending] (concept)` ↔ `(entity)` |
| 6 | `[qualify_targets] (concept)` ↔ `(entity)` |
| 7 | `[route_after_critic] (entity)` ↔ `(concept)` |

Every one is **the same label under two different `node_type`s**. That is not a coincidence — it is the signature of the bug.

## Root cause: pairs ≥ MERGE_THRESHOLD with mismatched `node_type` are silently dropped

In `src/nmem_sym/cluster.py::run_clustering` (~lines 202–231):

```python
merge_pairs = [p for p in pairs if p["similarity"] >= merge_threshold]        # >= 0.90
alias_pairs = [p for p in pairs if alias_threshold <= p["similarity"] < merge_threshold]  # 0.80–0.90

SKIP_MERGE_TYPES = {"temporal", "event"}
uf = UnionFind()
for p in merge_pairs:
    if p["type_a"] == p["type_b"] and p["type_a"] not in SKIP_MERGE_TYPES:   # <-- type guard
        uf.union(p["id_a"], p["id_b"])
```

A pair at similarity ≥ 0.90 with **mismatched types**:

- fails the `type_a == type_b` guard, so it is **never merged**;
- is excluded from `alias_pairs` by the `< merge_threshold` upper bound, so it **never gets an alias edge**.

It falls through both branches. No edge is ever created between the two nodes.

`detect_structural_holes` (`dreamstate.py:138-156`) looks for exactly that condition — high cosine similarity plus `NOT EXISTS` any edge — so it re-flags the pair on every cycle it is sampled. The signal is **unresolvable by design**: the only mechanism that could create the missing edge is the one that skipped it.

The same dead zone applies to `temporal`/`event` pairs at ≥ 0.90 via `SKIP_MERGE_TYPES`.

### Compounding: incremental clustering never revisits

`bridge.py::_do_cluster` passes `since=<last consolidation>`, and `find_similar_pairs` uses that to seed **only newly created nodes**. So a dead-zone pair is evaluated once — on the cycle its newer half appeared — and never reconsidered. Fixing the threshold logic alone will not repair the existing backlog; it needs a one-off full pass (`since=None`).

## Live evidence

```
-- the pair
  id  |       label       | node_type | groundedness | activation_count | archived
 431  | escalated_pending | entity    |            1 |                0 | f
 1517 | escalated_pending | concept   |            3 |                0 | f

-- cosine similarity
 431 (entity) ↔ 1517 (concept):  1.000000

-- edges between them
 0
```

Both have `activation_count = 0`, which is precisely why `detect_structural_holes` samples them — it orders by `activation_count ASC`.

### Scale

```
 active_nodes | dup_label_groups | hole_hyps
         2302 |               70 |         5
```

**70 duplicate-label groups** currently sit in the dead zone; only 5 have surfaced as signals so far because the detector samples 50 nodes per cycle and bridges only the top 5 holes. Expect a steady drip of new unresolvable escalations until all 70 are exhausted.

Worst offenders:

| label | types |
|---|---|
| `outreach` | concept#137, entity#900, property#1863, event#2091 |
| `stale deals` | entity#1129, concept#1131, event#1909 |
| `enrich_targets` | concept#138, entity#898, property#1864 |
| `prospect_agencies` | concept#328, entity#896, property#2134 |
| `qualify_targets` | concept#136, property#643, entity#899 |
| `deep_decision` | concept#522, entity#1479, agent#1692 |

## Upstream question worth answering

The graph holds `outreach` as concept **and** entity **and** property **and** event, with byte-identical embeddings. That is an extraction problem: the same string is being minted as a fresh node under whatever type the current extraction pass infers, with no type-reconciliation step. Closing the dead zone stops the *noise*, but the duplicates themselves are the real defect — worth deciding whether these should be one node with a type, or genuinely distinct nodes that need a `same_as` edge.

Note that several duplicated labels (`qualify_targets`, `enrich_targets`, `route_after_critic`, `outreach_conductor`) are LangGraph node names from the outreach conductor — so the extractor is likely ingesting code/state-machine identifiers and typing them inconsistently across runs.

---

## Suggested fixes

**1. Close the dead zone (`cluster.py::run_clustering`)** — any pair ≥ `alias_threshold` that is not merged should get an alias edge, rather than being dropped. Roughly:

```python
merged_pairs = set()
for p in merge_pairs:
    if p["type_a"] == p["type_b"] and p["type_a"] not in SKIP_MERGE_TYPES:
        uf.union(p["id_a"], p["id_b"])
        merged_pairs.add((p["id_a"], p["id_b"]))

# everything above alias_threshold that wasn't merged gets an alias edge
alias_pairs = [p for p in pairs
               if p["similarity"] >= alias_threshold
               and (p["id_a"], p["id_b"]) not in merged_pairs]
```

This makes the two branches exhaustive over `pairs`, which is the invariant that was missing.

**2. Cap hole detection at the merge threshold (`dreamstate.py::detect_structural_holes`)** — the query has a lower bound (`> 0.5`) but no upper bound. A ≥ 0.90 cosine is a duplicate, which is clustering's job, not a structural hole worth bridging. Add an upper bound so the two subsystems stop overlapping. This is defence-in-depth: with fix 1 in place the edge would exist anyway, but the cap keeps the detector honest if clustering lags.

**3. Derive real `plausibility` for hole hypotheses (`dreamstate.py::_hypothesize_holes`)** — the INSERT hardcodes `plausibility = 0.0`. `bridge.py:1175` then computes `uncertainty_score = 1.0 - plausibility = 1.0` for every hole hypothesis, so they all score identically and rank high regardless of merit. Confirmed live: all 5 signals have `novelty = 1.000, uncertainty = 1.000`.

**4. One-off full re-cluster** — after fix 1, run `run_clustering(since=None)` once to drain the existing 70-group backlog. The incremental path will not pick them up.

## Verification

After fixing, this should return zero rows:

```sql
SELECT a.id, a.node_type, b.id, b.node_type,
       round((1 - (a.embedding <=> b.embedding))::numeric, 4) AS sim
FROM symbol_nodes a
JOIN symbol_nodes b ON a.label = b.label AND a.id < b.id
WHERE NOT a.archived AND NOT b.archived
  AND 1 - (a.embedding <=> b.embedding) >= 0.80
  AND NOT EXISTS (
      SELECT 1 FROM symbol_edges e
      WHERE (e.source_id = a.id AND e.target_id = b.id)
         OR (e.source_id = b.id AND e.target_id = a.id)
  );
```

Baseline today: 70 duplicate-label groups, 0 edges between any of them.
