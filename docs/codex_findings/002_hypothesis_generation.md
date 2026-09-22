# Pass 002: hypothesis generation and selection

2026-09-22 · commit `c91fe4104b4c436584319d1f959f0ca21c0c2c2e` · documentation only · all findings open.

Scope: candidate paths, shape dispatch, competition wiring, posterior normalization, and experiment-selection consumer. Read generation code and its API/bridge callers; no live model or database. P1 denotes incorrect belief/credit assignment; P2 denotes a blocked or misleading selection path.

## HYP-009 — P1: path hypotheses include unrelated incoming edges

**Evidence:** `hypothesis.py:575–590`, `find_novel_paths()`, gathers *all* `edges_in` of every node on the path, without checking that each edge connects adjacent path nodes. `activation.py:334–344` legitimately records multiple incoming edges, while its selected `path` follows one parent.

**Reproduction:** activated path `[1,2,3,4]`, with node 3 also receiving edge 999 from node 99. A probe calling the actual path finder returns `path_edges=[20,30,999,40]`. Endpoint and hub checks do not remove edge 999.

**Impact:** the prompt's edge sequence no longer describes its node sequence, and later confirmation/refutation reinforces or weakens unrelated edges. This is distinct from HYP-001's bad evidence provenance.

**Fix/test:** construct the ordered edge path from adjacent node pairs, or explicitly represent the full supporting subgraph and assign credit accordingly. Verify a converging activation graph does not give an off-path edge path-specific credit.

## HYP-010 — P1: compatible claims are eliminated as competitors

**Evidence:** `hypothesis.py:3900–3972`, `detect_competitors()`, reads only hypothesis type and path-node sets. A Jaccard score above the threshold establishes competition; descriptions, predicted relations, conditions and time windows are never examined. `supersede_competitors()` then removes speculative competitors when one grounds; bridge reconciliation also consumes these links.

**Reproduction:** store two same-type hypotheses over identical nodes with compatible claims, e.g. “A improves B's speed” and “A improves B's reliability.” The detector returns the first as a competitor of the second solely from node overlap (confirmed by a mocked-pool probe).

**Impact:** evidence for one true claim suppresses another true claim, removes it from subsequent grounding/surfacing, and creates artificial competition probabilities. Topical similarity is insufficient evidence of exclusivity.

**Fix/test:** separate related-hypothesis links from mutually exclusive alternatives; only the latter may trigger supersession. Test compatible claims, opposing claims, and distinct temporal/conditional scopes on the same nodes.

## HYP-011 — P1: one posterior column cannot represent overlapping competitor sets

**Evidence:** `hypothesis.py:3770–3823` normalizes `{id} ∪ competes_with` and overwrites each member's single `posterior`. Competition is symmetric but non-transitive; the bridge explicitly permits A↔B↔C without A↔C. The selection consumer (`:3830–3897`) assumes stored probabilities form distributions over each neighborhood.

**Reproduction:** all scores zero; competitor lists A:[B], B:[A,C], C:[B]. Invoke real normalization on A, then C. Stored probabilities become A=.5, B=.5, C=.5: B's set totals **1.5**. Normalizing B next sets all to 1/3, making A's set total **2/3**. No concurrency is needed.

**Impact:** displayed probabilities and entropy-based experiment ordering depend on update order rather than just evidence.

**Fix/test:** use explicit exclusive competition groups with per-group probabilities, or calculate a normalized distribution per query. Do not silently turn connected components into exclusive groups. Test non-transitive overlap and invariance to processing order.

## HYP-012 — P2: the selected “experiment” generates more explanations but does not test the selected claim

**Evidence:** `bridge.py:5983–5997`, `_do_verification(target=None)`, selects a speculative hypothesis via `select_discriminating_experiment()`, invokes `_trigger_abductive_for_disputed()` and returns. It never calls `_verify_hypothesis_target()` or executes the selected predicate. The targeted branch does ground its selected claim (`:6033–6049`). This finding is source-traced, not a live executor observation.

**Trigger/impact:** whenever a diffuse verification finds a competition with posteriors, it spends compute generating alternative explanations while leaving the selected uncertainty unevaluated. Later scheduled grounding can still resolve it; the claimed information-gain experiment itself has no outcome channel. Rate limits bound generation but do not complete the experiment.

**Fix/test:** route the selection to a concrete test/observation request and ground that target, using abduction only when warranted by the outcome. Verify a diffuse selection with available evidence actually evaluates the chosen ID.

## Validation and learning assessment

Three local probes reproduced HYP-009/010/011 with real functions and mocked persistence. **76 existing tests passed**:

```bash
.venv/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_hypothesis_rework.py tests/test_0_6_0_f_competition.py \
  tests/test_hypothesis_posterior.py tests/test_0_6_0_e_question_driven.py
```

Generated candidates are stored and consumed by grounding, surfacing and competition; this is not wholesale write-only computation. However, the selection/credit defects above can remove valid alternatives or change the wrong edges. LLM hypothesis quality remains unmeasured. Additional API gap: `SymbolGraph.hypothesize()` advertises other shapes but dispatches only path-bridge/abductive; requests containing only other shapes return no candidates (`api.py:528–582`). Record as an interface limitation, not evidence that their autonomous generators never run.
