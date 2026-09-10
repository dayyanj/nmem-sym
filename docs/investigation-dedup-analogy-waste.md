# Investigation handoff — near-duplicate nodes → wasted analogy/schema compute

**Status:** investigation note (not a fix). Written 2026-09-06 after nmem-viz started
surfacing analogy/schema nodes with real detail and the pattern became visible.
**Owner:** DJ. **Scope:** `nmem-sym` symbol graph (feeder graph is `spwig_refinery` DB).

---

## TL;DR

The viz revealed a large population of **trivially-true analogies** — e.g. 500 nodes all
labelled `causes-causes`, every one pairing a node with its own near-duplicate
(`Pipeline failures` ↔ `Pipeline failure`, `sparse coverage of process nodes` ↔
`sparse coverage of process`). These carry **zero cross-domain information** — they're the same
scenario spelled two ways — yet they score ~0.96 and consume dreamstate compute, DB rows, and
analogy-search time every cycle.

Root cause is a **chain**, not a single bug:

1. **Ingest dedup is exact-match only** → morphological variants become separate nodes.
2. **Offline clustering aliases instead of merging** them (0.90 cosine too strict) → they persist
   as distinct node IDs linked by `related_to`.
3. **The analogy engine's disjointness test is ID-based and its semantic score rewards
   node similarity** → near-duplicate pairs look like "different scenarios" AND score highest.
4. **Schema induction over-produces** from a `causes`-dominated graph (low confidence floor).

The highest-leverage single fix is **(2b) a semantic-distance guard in the analogy engine** — but
the cleanest long-term fix is **(1) stronger label normalization at ingest**.

---

## Evidence (all reproducible from the live viz endpoints)

Live stats (`GET https://192.168.68.68:5174/api/stats`, 2026-09-06):

| metric | value |
|---|---|
| symbol_nodes | **26,285** |
| symbol_edges | **325,657** |
| hypotheses | 56,107 |

Near-duplicate analysis over a 4,000-node sample (`/api/graph?limit_nodes=4000`), crude
normalization (lowercase, strip punctuation, singularize):

- **245 near-dup groups**, **288 nodes collapsible** into a smaller set — **~7% of sampled
  active nodes are redundant**. Extrapolated to 26k: **~1,800+ redundant nodes**.
- Worst offenders: `pipeline failure` (×5), `agent failure` (×4), `escalatedeep`/`escalate_deep`
  (×4), `founder directive` (×4), `deep decision` (×4). Note `pipeline failure` (×5) **and**
  `pipelinefailure` (×4) both exist — snake/spaced/concatenated variants all separate.

Cognition population (`/api/cognition?limit=500`):

- **500 analogies, 100% labelled `causes-causes`**, all with fully-resolved labels, overall
  scores clustered ~0.90–0.96. Spot-checks are all near-duplicate pairings.
- **500 schemas**, names are permutations of two relations: `causes-causes`,
  `causes-causes-causes`, `resolves-causes-resolves`, `resolves-resolves-causes-causes`, …

Edge-type mix (4k-node/8k-edge sample — skewed toward the self-model region, treat as directional):

- `related_to` = **21.8%** of sampled edges. `related_to` is the **alias edge** clustering emits
  when it finds a similar pair it does *not* merge → strong signal that near-dupes are being
  **aliased, not merged**. `causes` is the dominant *real* relation (18–28% depending on sample).

---

## The mechanism (with code locations)

### 1. Ingest dedup only catches exact case-insensitive matches
- `graph.py:34` — `normalize_label(label) = label.strip().lower()`
- `graph.py:44` — `upsert_node` … `ON CONFLICT (normalized_label, node_type)`.
- So `Pipeline failures` / `Pipeline failure` / `pipelinefailure` → **three** normalized labels →
  three nodes. Plurals, punctuation, snake_case vs concatenated, and paraphrases all slip through.

### 2. Offline clustering aliases the survivors instead of merging them
- `cluster.py::run_clustering` — KNN over embeddings; `MERGE_THRESHOLD = 0.90`
  (`config.py:59`), `ALIAS_THRESHOLD` below it.
- Merge requires `similarity ≥ 0.90` **and** same `node_type` (`cluster.py:221-224`). Anything in
  `[ALIAS_THRESHOLD, 0.90)` — or ≥0.90 but type-mismatched — becomes a **`related_to` alias**, not
  a merge (`cluster.py:230-236`). This was a deliberate dead-zone fix
  (see `docs/issue-clustering-dead-zone.md`) but it means **morphological variants that embed at
  ~0.85–0.92 stay as separate nodes**.
- Runs incrementally: `bridge.py:2268 self._graph.cluster(since=since)` seeds only nodes created
  after the last consolidation. Gated by `CLUSTER_ON_FULL_CYCLE=1` (`config.py:946`).
- **Open measurement:** what is the *actual* cosine for `Pipeline failures`/`Pipeline failure`
  under the embedding model (all-MiniLM-L6-v2, 384-d)? If it's <0.90 the fix is threshold/normalize;
  if ≥0.90 the fix is the incremental window or the type guard.

### 3. The analogy engine both *admits* and *rewards* these pairs — this is the amplifier
- `analogy.py:108-112` — disjointness is **ID-based**: `if a_nodes & b_nodes: continue`. Two
  near-dup nodes have different IDs, so a chain through `Pipeline failures` and a chain through
  `Pipeline failure` look like **two disjoint scenarios**. Aliased pairs are *not* excluded.
- `analogy.py:150-178` — `_score_semantic` returns the **mean cosine of aligned node pairs**, and
  higher is better. For a near-dup analogy the aligned pairs are ~0.97 → semantic ≈ 0.9.
  Structural is always 1.0 within a schema. Weight ≈ 1.0. ⇒ overall ≈ **0.96**.
- **This is backwards for the engine's stated purpose.** A *valuable* analogy (metformin→T2D ~
  insulin→T1D) is structurally identical but **semantically distant** at the node level. The
  current score rewards the opposite, so the **highest-scoring analogies are the least
  informative**. `ANALOGY_MIN_SCORE=0.6` (`config.py:672`) does nothing to stop dup pairs — they
  sail past it.

### 4. Schema induction over-produces
- `schema_induction.py:211` — schema name = `"-".join(edge_types)`.
- `SCHEMA_MIN_CONFIDENCE=0.3` (low), `SCHEMA_MIN_INSTANCES=5`, `SCHEMA_MAX_PATTERN_LENGTH=5`,
  `SCHEMA_MAX_PATTERNS_PER_CYCLE=20` (`config.py:664-667`). From a `causes`/`resolves`-dominated
  graph this yields many overlapping permutations (`causes-causes`, `causes-causes-causes`,
  `resolves-causes-resolves`…), each of which then seeds its own analogy search:
  O(S × I²) with S≈500 schemas, I capped at 50 instances (`analogy.py:110`).

---

## Improvement hypotheses (ranked by impact ÷ effort)

> Validate each with a **dry run first** — none of these should be shipped without measuring the
> collapse count on the live graph.

**A. Strengthen `normalize_label` at ingest (high impact / low effort).**
`graph.py:34`. Add: punctuation strip, whitespace collapse, snake_case↔spaces unification, and
light lemmatization/singularization. Kills dupes at the source so clustering/analogy never see
them. *Risk:* over-merging genuinely distinct concepts — keep `node_type` in the conflict key,
and run the new normalizer over a dump of existing labels to eyeball false-merges before enabling.
*Note:* only helps **new** nodes; pair with (D) to fix the existing 1,800.

**B. Add a semantic-distance guard to the analogy engine (high / low). ← most targeted fix.**
`analogy.py`, in `find_analogies_for_schema`. Reject a candidate pair when either:
- mean aligned-node cosine **> ~0.92** (it's a duplicate scenario, not an analogy), or
- any aligned source/target pair is connected by a `related_to`/alias edge.

This directly removes the 500-strong trivial flood without touching dedup. Cheap and reversible
(env-gate it, e.g. `NMEM_SYM_ANALOGY_MAX_ALIGNED_SIM`).

**C. Re-shape analogy semantic scoring (med / med).**
Value = structural match *despite* node-level domain distance. Replace "reward high aligned
similarity" with a **band** (penalize both >0.92 = dup and <~0.3 = coincidence), or add an explicit
cross-domain novelty term so genuine analogies outrank near-dupes. Supersedes (B) if done well.

**D. Merge, don't alias, morphological variants (med / low).**
Either lower `MERGE_THRESHOLD` for same-type non-temporal pairs, or add a fast-path: exact match
*after* the stronger normalizer from (A) → merge without the 0.90 cosine gate. Then one-off
backfill: convert existing `related_to` clusters whose labels are near-identical into merges
(`cluster.py::merge_nodes` already exists; run it over the alias population).

**E. Tame schema induction (med / med).**
Raise `SCHEMA_MIN_CONFIDENCE`, dedup rotational/subsumed patterns (a `causes-causes` schema is a
prefix of `causes-causes-causes`), and cap active schema count. Shrinks the O(S×I²) analogy search.

**F. Instrument the waste (low / low).**
Emit per-cycle metrics: analogies generated vs. analogies with aligned-sim >0.92 ("trivial"),
collapsible-node ratio, active schema count. Feed them to the self-model / viz so this stays
visible instead of needing a manual dig. (This is the "viz as compute-waste detector" loop the
whole exercise is about.)

---

## Suggested first experiment (zero risk)

```bash
# On gpu-server, against the live graph — DRY RUN, applies nothing:
cd /opt/nmem-viz  # or wherever nmem-sym is importable with the DSN
python -m nmem_sym.cluster --dry-run
python -m nmem_sym.cluster --dry-run --merge-threshold 0.85
```

Compare the two runs' "Merged: N" / "Aliases: N" lines. This quantifies:
- how many of the ~245 near-dup groups collapse at 0.90 vs 0.85, and
- how many current `related_to` aliases would become merges.

That single number tells you whether the lever is **threshold** (D) or **normalization** (A), and
gives an upper bound on how many of the 500 trivial analogies disappear for free once the dupes
merge.

---

## Open questions / things to measure

1. Actual embedding cosine for representative variant pairs (plural, snake_case, paraphrase).
2. Dreamstate wall-clock spent in analogy search vs. other stages (check `gain_budget` / timing
   logs; `DREAMSTATE_GAIN_BUDGET` is currently `0`).
3. Is `RETENTION_ANALOGY_TTL_DAYS=21` (`config.py:109`) letting stale trivial analogies pile up
   across three weeks of cycles?
4. Does the incremental `since` window in `cluster()` ever compare an *old* node against a newly
   arrived variant, or only new-vs-all? (Determines whether variants born in different cycles are
   ever paired.)

## References
- `docs/analogy-engine.md` — engine design + scoring formula.
- `docs/issue-clustering-dead-zone.md` — prior alias/merge dead-zone fix (context for §2).
- Key files: `graph.py` (upsert/normalize), `cluster.py` (merge/alias), `analogy.py`
  (disjointness + scoring), `schema_induction.py` (naming/promotion), `config.py` (all knobs).
