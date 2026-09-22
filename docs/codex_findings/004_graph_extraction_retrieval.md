# Pass 004: graph formation and retrieval

2026-09-22 · commit `c91fe4104b4c436584319d1f959f0ca21c0c2c2e` · documentation only · findings open.

Scope: extraction/error handling, node/edge upserts, activation and immediate plasticity. Entity-merging effects are followed where they affect extraction. No live model/DB. P1 = lost or incorrect cognitive evidence; P2 = conditional degradation.

## GRAPH-001 — P1: temporary extraction failures permanently skip source memories

**Evidence:** `extract.py:678–718` returns `([], [])` for model request failures, malformed JSON and invalid top-level responses. `run_extraction()` treats that as a completed extraction and writes `symbol_extraction_log` (`:1128–1135`). Its normal source query excludes every logged ID regardless of `triples_found` (`:985–992`). Partial chunk failure has the same completion marker.

**Reproduce:** make `client.post()` raise once; the real parser returns empty lists (locally reproduced). Follow that result through `run_extraction()`: zero triples are logged and the recovered backend never receives the entry in a normal backlog sweep. Explicit `entry_ids` can retry, but there is no automatic failure distinction.

**Impact:** a transient outage becomes permanent missing knowledge and missing causal links.

**Fix/test:** distinguish successful empty extraction from retryable/partial failure; record completion only for successfully processed content/chunks. Test an outage followed by recovery and a single failed chunk in a larger memory.

## GRAPH-002 — P1: cached nodes never receive new source evidence

**Evidence:** `extract.py:999–1002` preloads all node IDs. `:1047–1063` calls `upsert_node()` only on a cache miss. The only ordinary node grounding/source update is inside that upsert (`graph.py:80–85`). A new memory relating existing entities therefore updates edges but not those entities' provenance or groundedness.

**Reproduce:** preload nodes X and Y, extract a new X→Y observation. A probe of real `run_extraction()` records zero `upsert_node()` calls and one edge upsert. The new memory ID never reaches either node.

**Impact:** groundedness-weighted seed selection (`activation.py:113–125`) and provenance-based self/agent assessments operate on incomplete node evidence. Common entities can remain supported only by their original source.

**Fix/test:** separate ID caching from evidence accumulation; update each distinct node/source pair once. Test new sources for existing nodes and duplicate mentions within one source.

## GRAPH-003 — P1: extraction reconnects new knowledge to archived nodes

**Evidence:** the same preload query lacks `WHERE NOT archived` and does not resolve merge aliases (`extract.py:1000`). `cluster.merge_nodes()` archives absorbed nodes (`cluster.py:164`); a subsequent occurrence of their normalized label retrieves the cached archived ID and skips the active-node upsert. Activation excludes archived seed and target nodes (`activation.py:115`, `:159`, `:178`).

**Concrete case:** merge label X into surviving label Y, then ingest another fact about X. Extraction attaches the fact to archived X rather than Y. An incoming fact targeting X is filtered from activation; outgoing knowledge on X has no ordinary seed route. If active and archived nodes share a cache key, the unordered preload also makes the chosen ID unstable.

**Fix/test:** exclude archived rows from the ID cache and resolve canonical merged identities before insertion. Test ingestion after a merge and an archived/active normalized-label collision. This is source-traced; the extraction probe confirms cached IDs are reused without state checks.

## GRAPH-004 — P2: extraction confidence overwrites outcome-learned edge weakness

**Evidence:** LTD decreases `weight` (`plasticity.py:122–131`); re-extraction sets it to `GREATEST(existing_weight, extraction_confidence)` (`graph.py:122`). The update does not distinguish a fresh independent source from replay of the same source; `groundedness` and `source_ids` also accumulate on every edge upsert.

**Concrete case:** extraction confidence .9; repeated negative outcomes lower weight to .3; replaying the original memory restores weight to .9. The negative experience remains in `ltd_score` but ordinary propagation reads `weight`, not `ltd_score` (`activation.py:300`). Somatic modulation, when present, does not restore the erased weight distinction.

**Impact:** reprocessing source assertions can undo behavioral learning and inflate corroboration without new evidence.

**Fix/test:** keep extraction confidence separate from learned utility, and make evidence counts idempotent by source. Verify re-extraction of the same memory does not erase negative feedback; define explicitly how genuinely new evidence revises an edge.

## Validation / remaining boundaries

Model-failure and existing-node-cache behavior were reproduced with actual functions and mocked I/O. SQL persistence effects above are source-traced. Extraction test files passed as part of the shared **85 passed / 2 skipped** run documented in pass 005.

Activation consumes learned weight/myelination/somatic markers, so graph plasticity has a behavioral reader. HYP-009 also affects prediction path credit; PRED-003 covers intervention behavior. Retention of edge validity, lost credit on activation timeout, and transactional merge/plasticity recovery remain deeper-review targets, not additional confirmed findings here.
