# Pass 006: schemas, analogies and structural learning

2026-09-22 · commit `c91fe4104b4c436584319d1f959f0ca21c0c2c2e` · documentation only · findings open.

Scope: schema extraction/promotion/gaps, analogy generation/storage/surfacing, and clustering's ingestion boundary (GRAPH-003). Findings below are source/SQL traces, not live graph measurements. P1 = false learning signal; P2 = incorrect exploration or redundant computation.

## STRUCT-001 — P1: schema support increases every cycle without new evidence

**Evidence:** `schema_induction.py:83–129` rereads recent speculative/grounded hypotheses and pending/confirmed predictions. `promote_patterns()` adds the entire candidate count to `instance_count` on every conflict (`:223`), while only the instance-ID array is deduplicated.

**Reproduction:** induce a schema from the same three source rows twice. SQL changes its instance count 3→6 although the distinct source set is still three. Repeat indefinitely without new observations. Multiple generated hypotheses over the same actual path also count separately.

**Impact:** displayed/schema-gating support reflects dream frequency and generated repetition, not independent corroboration. Once source hypotheses are refuted or pruned, no maintenance path removes their contribution or retires the schema. Stale schemas continue feeding analogy search and context.

**Fix/test:** count distinct independent supporting instances and revise support when sources change status. A no-change induction must be idempotent; refuting the only support must reduce or withdraw the schema. Note that `LIMIT 100` after `jsonb_agg()` limits result rows, not elements, so the stored instance union is not actually capped there.

## STRUCT-002 — P2: gap detection skips intermediate steps in longer schemas

**Evidence:** `schema_induction.py:305–331` takes only `edge_pattern[0]` and `edge_pattern[-1]`, searches one first-edge hop, then tests for a missing final edge from that hop's target. Supported schema lengths exceed two edges.

**Reproduction:** schema A—r1→B—r2→C—r3→D. The code reports “B lacks r3,” even when B—r2→C—r3→D is complete, or reports a gap with no B—r2→C prefix at all. It does not inspect r2.

**Impact:** false structural gaps raise uncertainty/novelty events and misdirect exploration. The returned `partial_nodes` contains only [A,B].

**Fix/test:** match all N−1 prefix edges and role types before testing the final edge, or explicitly restrict this algorithm to two-edge schemas. Test complete and incomplete three-/four-edge chains.

## STRUCT-003 — P2: every analogy pass stores the same pairs again

**Evidence:** `analogy.py:380–404` regenerates candidates from the same schema instances and always calls `store_analogy()` (`:261`). That function performs an unconditional insert; the table has no unique pair key. Every inserted copy emits `analogy.found`. Retrieval orders by score and limits to five (`:306–329`) without grouping duplicate pairs.

**Reproduction:** run the analogy hook twice on unchanged schema instances with one qualifying pair. Two rows and two novelty events result. After five cycles, copies of that pair can occupy every surface slot.

**Impact:** repeated compute produces artificial novelty and crowds out diverse useful analogies. TTL pruning bounds historical storage but does not prevent repeated rediscovery.

**Fix/test:** canonicalize schema/source/target pair identity, upsert or update scores, and emit novelty only for new material. Repeated unchanged runs should neither add rows nor duplicate surfaced context.

## Learning closure

Schemas/analogies do reach bridge context and drive events; they are not simply unread tables. However, `symbol_analogies.status` starts as `candidate`, and reviewed source contains no producer of confirmed/rejected analogy verdicts. Analogy usefulness therefore has no demonstrated corrective feedback beyond generic surfaced-context outcomes. Treat this as an unverified host boundary rather than assume external callers never grade analogies.

No dedicated schema/analogy execution tests were found in the current test tree; no passing test claim is made for these algorithms. Input cardinality, repeated-run SQL and consumer queries were traced directly. Clustering's broader merge correctness and analogy transfer quality remain deeper-review targets.
