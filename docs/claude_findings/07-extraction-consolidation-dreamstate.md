# 07 — Extraction / consolidation / dreamstate / clustering / schema / analogy

Files: [extract.py](../../src/nmem_sym/extract.py), [consolidation.py](../../src/nmem_sym/consolidation.py),
[dreamstate.py](../../src/nmem_sym/dreamstate.py), [cluster.py](../../src/nmem_sym/cluster.py),
[schema_induction.py](../../src/nmem_sym/schema_induction.py), [analogy.py](../../src/nmem_sym/analogy.py),
[postmortem.py](../../src/nmem_sym/postmortem.py), [episodes.py](../../src/nmem_sym/episodes.py).

This is the offline "sleep" learning path. **Write paths are healthy; the gaps are all on the
read/consumption side** — the classic unclosed-loop shape.

## Findings

### UNCLOSED LOOP — HIGH — the consolidation ledger is written nightly and never read in production
`consolidate_episodes` runs every dreamstate cycle ([dreamstate.py:732](../../src/nmem_sym/dreamstate.py#L732))
and writes `symbol_consolidated_patterns` (per-`(action_type, goal)` strategy/failure ledger). The
module's own read side — `fetch_patterns` ([consolidation.py:241](../../src/nmem_sym/consolidation.py#L241))
and `lookup_pattern` ([consolidation.py:280](../../src/nmem_sym/consolidation.py#L280)) — has **no
non-test callers anywhere** (verified: grep of `fetch_patterns|lookup_pattern|symbol_consolidated_patterns`
across all four repos returns only definitions inside consolidation.py + `tests/`). The module comment
concedes it: "distilling episodes into a ledger changes nothing until a proposer READS it before
acting." The strategy/failure-memory learning **dead-ends in a table nothing queries.** Highest-value
fix in this subsystem: wire a proposer/goal-selector to `lookup_pattern` before acting.

### UNCLOSED LOOP — MED — 2 of 3 advertised schema uses are not implemented
`schema_induction.py:5-9` claims schemas enable (1) gap-guided exploration, (2) analogy search,
(3) schema-guided prediction confidence. Only (2) exists (`get_active_schemas` → analogy + passive
recall surfacing at [bridge.py:7620](../../src/nmem_sym/bridge.py#L7620)).
- **(3) prediction boost:** no code in `prediction*.py`/`hypothesis.py`/`activation.py` reads
  `get_active_schemas`/`symbol_schemas` to boost confidence. Absent.
- **(1) gap-guided exploration:** `find_schema_gaps` ([schema_induction.py:280](../../src/nmem_sym/schema_induction.py#L280))
  computes rich targets (`partial_nodes`, `missing_edge_type`) but `_dreamstate_induction`
  ([schema_induction.py:430-433](../../src/nmem_sym/schema_induction.py#L430)) only logs `len(gaps)`
  and discards the list. Only the *count* survives (as `schema.gap_found` drive pressure); nothing
  seeds exploration from a specific gap.

### UNCLOSED LOOP / BUG — MED — analogies are never confirmed, so retention deletes all of them
`symbol_analogies.status` defaults to `'candidate'` and **no code transitions it to `'confirmed'`**
(verified: grep `UPDATE symbol_analogies` / `status='confirmed'` — the analogy table is never
updated; `api.py:828`'s `status='confirmed'` is `symbol_predictions`, not analogies). Retention
deletes `status='candidate'` after `retention_analogy_ttl_days`
([dreamstate.py:353-358](../../src/nmem_sym/dreamstate.py#L353)), so **every analogy ages out**. The
"confirmed are kept" comment, the `confirmed_at` column, and `analogy_stats.confirmed_analogies`
(structurally always 0) are dead. Either add a confirmation path or the analogy store is write-only
churn. (Gated: `analogy_enabled` default off.)

### BUG — LOW — schema `instance_ids` 100-cap is a no-op (LIMIT on the wrong clause)
[schema_induction.py:228-236](../../src/nmem_sym/schema_induction.py#L228): the ON CONFLICT update
wraps `jsonb_agg(DISTINCT elem)` in a subselect with `LIMIT 100`, but that LIMIT applies to the
outer aggregate SELECT which already returns exactly one row — it caps nothing. Distinct instance
dicts accumulate unbounded in the JSONB across upserts (the `[:50]` at `:215` bounds only the
incoming batch, not the merged total). Slow row bloat.

### BUG — LOW/MED — schema pattern corruption when a path edge was deleted
`_resolve_edge_types` drops unresolved ids (`[... for eid in edge_ids if eid in type_map]`,
[schema_induction.py:177](../../src/nmem_sym/schema_induction.py#L177)) while `_resolve_node_types`
preserves length with `.get(nid, '*')` ([:189](../../src/nmem_sym/schema_induction.py#L189)). A path
with one deleted edge yields a shortened edge sequence that (a) mis-aligns with the node-type list
and (b) can collide with a genuine shorter pattern's grouping key, inflating the wrong schema's
`instance_count`. Reachable because clustering `merge_nodes` deletes edges
([cluster.py:141](../../src/nmem_sym/cluster.py#L141)) between extraction and induction.

## Learning-closure — what IS closed (verified, recorded so it's not re-flagged)
- **Clustering → activation:** `merge_nodes` archives duplicates + `create_alias_edge` writes
  `related_to` edges ([cluster.py:190](../../src/nmem_sym/cluster.py#L190)) that `spread_activation`
  traverses. Closed.
- **Postmortem:** `distill_failures` ([postmortem.py:190](../../src/nmem_sym/postmortem.py#L190))
  writes `symbol_failures`; `_surface_analogous_failures` ([bridge.py:7396](../../src/nmem_sym/bridge.py#L7396))
  reads them back into recall (`failure_memory_enabled`). Closed.
- **Drive-pressure events:** `schema.promoted`/`analogy.found`/`schema.gap_found`/`dreamstate.hypothesis`
  feed `EVENT_PRESSURE_MAP` ([drive_registry.py:461-498](../../src/nmem_sym/drive_registry.py#L461)),
  so these events change drive behaviour even where the row detail is unused.
- **Extraction** persists correctly; per-chunk `except` is deliberate isolation, not a swallow.
