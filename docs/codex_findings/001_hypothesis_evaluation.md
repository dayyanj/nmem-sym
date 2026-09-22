# Pass 001: hypothesis evaluation

Reviewed 2026-09-22. Findings remain **open**; HYP-002/003 were **partially addressed by concurrent external changes**, as noted below. Documentation only.

Original evidence/line numbers below refer to `c91fe41`. Reconciliation checked code through `9dd1296`; the newer hypothesis functions have shifted line numbers. The original probes describe the original snapshot, not a claim that all eight reproduce unchanged on the later revision.

- `nmem-sym`: `c91fe4104b4c436584319d1f959f0ca21c0c2c2e`.
- Core `nmem` dependency: `6a42edabb1f5866e3cfef62b4a6c5ed69943a57d`; inspected only journal promotion to establish evidence provenance.
- Scope: stored hypothesis → evidence → verdict → immediate plasticity/competition effects. Generation quality, complete competition semantics, prediction internals, and end-to-end host behavior remain for later passes.
- Evidence: code tracing and local probes calling real functions with mocked database/model boundaries. No production database or live LLM was used; incidence and model-dependent verdicts are unmeasured. P1 = can corrupt belief/learning; P2 = incomplete evaluation or conditional retry defect.

## HYP-001 — P1: hypotheses can become their own grounding evidence

**Type:** bug / harmful learning loop. **Condition:** hypothesis journals reach LTM; journal dual-write defaults on.

**Evidence:** [`bridge.py:6987`](../../src/nmem_sym/bridge.py#L6987) writes speculative descriptions as inferred journal judgments. Core [`consolidation.py:847`](../../../nmem/src/nmem/consolidation.py#L847) promotes journal content into LTM with `source_journal_id`. Both structured LTM queries ([`hypothesis.py:1614`](../../src/nmem_sym/hypothesis.py#L1614), [`:1655`](../../src/nmem_sym/hypothesis.py#L1655)) and the legacy fallback (`:1761`) admit those rows without checking provenance. The LLM receives content but no provenance. `self_confirmation_stats()` measures contamination; it does not prevent it.

**Reproduce:** supply three distinct post-hypothesis LTM matches derived from hypothesis journals. Calling `_check_ltm_observation(..., llm_ctx=None)` returns three confirmations, sufficient for the default grounding threshold. The LLM path admits the same candidates, although its verdict is model-dependent. One journal alone is only one observation; repeated counting of the same ID is not required for this failure.

**Impact:** generated claims can supply the “evidence” that grounds hypotheses, strengthens their path edges, and supersedes alternatives. More internal repetition can look like learning without an external observation.

**Fix direction / acceptance:** exclude hypothesis-derived assertions from evidential credit using provenance across all watchers. Preserve provenance through consolidation. A journal/LTM copy of a claim must not count; independent evidence must still ground it.

## HYP-002 — P2: the explicit refuting observation is stored but never searched

**2026-09-22 reconciliation — partially addressed:** commit `5f3b43f` adds a separate refuting-observation search to the embedding fallback. An isolated probe confirms both observations are now embedded there. However, the successful LLM-judge branch still returns early (`hypothesis.py:1789–1798`), before the new search (`:1846`). A second probe with a successful, all-irrelevant LLM judgment embeds only the confirming query and never searches the explicit counterexample. Remaining condition: the LLM tier finds candidates and returns a valid judgment. The original broader statement below is historical.

**Type:** unclosed loop / missed learning. **Condition:** predicates provide `refute_when` or `refute_query_hint`.

**Evidence:** normalization persists both fields at [`hypothesis.py:342`](../../src/nmem_sym/hypothesis.py#L342), but `_check_ltm_observation()` embeds only `ltm_query_hint` / `watch_for` at [`:1606`](../../src/nmem_sym/hypothesis.py#L1606). Neither the evidence query nor the LLM prompt consumes the explicit refuting observation. Source searches found no runtime consumer elsewhere.

**Reproduce:** set `watch_for="X raises Y"` and `refute_query_hint="Y rises without X"`. With no confirming-query matches, the real watcher makes one embedding call, for `X raises Y`, and returns no evidence. It never searches the counterexample phrase.

**Impact:** a counterexample that is not retrieved by the confirming query cannot change the belief. LLM classification can still refute a retrieved candidate; the defect is missing counterexample retrieval, not total inability to refute.

**Fix direction / acceptance:** retrieve both observations, deduplicate their union, and adjudicate the evidence against the claim. Test a counterexample outside the confirming query's candidate set.

## HYP-003 — P2: deadlines and temporal validity have no evaluation consumer

**2026-09-22 reconciliation — partially addressed:** commit `5f3b43f` adds `expire_hypotheses_past_horizon()` and `lapse_hypotheses_no_longer_holding()`, scheduled after accumulation. The original claim of *no horizon consumer* is therefore superseded. The lapse pass only reads already-accumulated `evidence_refuting`; `auto_ground_hypotheses()` still selects only speculative rows (`hypothesis.py:1313–1324`). No new grounded-belief evidence collector was added, so persistent beliefs still lack a path to acquire fresh refutation after grounding. The lapse helper's `embedder` parameter is unused. Also, these sweeps inherit SCHED-001's exploration-target early exit. Verify fresh post-grounding evidence through the full loop before closing this finding.

**Type:** unclosed loop / stale beliefs. **Condition:** falsifiable temporal predicates.

**Evidence:** [`hypothesis.py:385`](../../src/nmem_sym/hypothesis.py#L385) computes a horizon and `store_hypotheses()` persists it (`:956`). Migration [035](../../src/nmem_sym/migrations/035_falsifiable_temporal_hypotheses.sql) adds validity and closure fields. The watcher selects neither those fields nor grounded hypotheses ([`:1166`](../../src/nmem_sym/hypothesis.py#L1166)); it only evaluates newly matched evidence. No runtime consumer enforces `horizon_at` or updates hypothesis temporal closure. Default periodic eligibility ends after seven days ([`config.py:193`](../../src/nmem_sym/config.py#L193)), before the default fourteen-day predicate horizon.

**Reproduce:** call targeted `auto_ground_hypotheses()` with an overdue, falsifiable, windowed hypothesis and no matching evidence. Result: checked=1, no verdict, still speculative. Targeting bypasses the seven-day cutoff but does not make the horizon effective.

**Impact:** expiration does not teach the system whether a time-bounded claim failed; grounded persistent beliefs are not rechecked when the world changes. Retention deletes old rows, and optional verify backoff can retire a row as `unfalsified`; neither implements temporal evaluation.

**Fix direction / acceptance:** add due-horizon and grounded-belief revalidation paths, with explicit policy for when silence is meaningful. Test windowed expiry, non-falsifiable/point exceptions, and regime change distinct from original error. Due rows must remain eligible beyond the ordinary freshness window.

## HYP-004 — P2: `prediction_outcome` is an accepted but inert watcher

**Type:** unclosed loop. **Condition:** a generated predicate selects this supported kind.

**Evidence:** prompts offer the kind, normalization accepts it, and [`hypothesis.py:1574`](../../src/nmem_sym/hypothesis.py#L1574) immediately returns `(0, 0, [])`. It reads no prediction. Scoped source searches found no alternative consumer connecting this predicate kind to prediction verdicts.

**Reproduce:** call `_check_via_predicate()` with `kind="prediction_outcome"`; it returns zero evidence without a database call, regardless of any prediction's outcome.

**Impact:** compute produces a test that automatic and targeted grounding cannot execute. Prediction learning elsewhere does not resolve this hypothesis; explicit host grading remains possible.

**Fix direction / acceptance:** either stop generating this kind or persist a concrete prediction reference and consume its confirmed/refuted outcome once. Test both outcomes and repeated verification.

## HYP-005 — P1: exact-type edge tests cannot reach the default evidence threshold

**Type:** bug / blocked learning. **Condition:** unique anchor nodes, a specified `expected_edge_type`, default thresholds of three.

**Evidence:** [`hypothesis.py:1729`](../../src/nmem_sym/hypothesis.py#L1729) restricts matching to one edge type and counts distinct edge IDs. [`schema.sql:105`](../../src/nmem_sym/schema.sql#L105) allows only one edge per `(source_id, target_id, edge_type)`. Repeated extraction updates that edge's `groundedness` and `source_ids`, preserving its ID and `created_at` ([`graph.py:120`](../../src/nmem_sym/graph.py#L120)); the watcher consumes neither accumulated source evidence nor those updates.

**Reproduce:** return the new matching edge ID 7 on two passes. First result: `(1, 0, [7])`; second, with `seen_ids={7}`: `(0, 0, [])`. Additional independent observations upsert the same edge. The confirming/refuting threshold remains three.

**Impact:** a correctly observed exact relationship stays speculative. An edge created before the hypothesis contributes nothing even if new supporting sources arrive later. Omitting the exact edge type can allow multiple types to count, but does not repair exact-type tests.

**Fix direction / acceptance:** count independently attributable edge observations, or define a separate one-event threshold for edge appearance. Verify repeated independent source observations without counting the same source twice.

## HYP-006 — P1: negative evidence for one hypothesis refutes other hypotheses

**Type:** bug / incorrect credit assignment. **Condition:** tagged negative evidence enters another hypothesis's similarity candidate set.

**Evidence:** [`api.py:983`](../../src/nmem_sym/api.py#L983) writes both `hypothesis_id` and `supports`. The embedding classifier ([`hypothesis.py:1686`](../../src/nmem_sym/hypothesis.py#L1686)) checks only `supports=false`. The LLM classifier also unconditionally overrides its verdict on that flag (`:1535`); neither verifies the target hypothesis ID.

**Reproduce:** evaluate hypothesis 1 against a candidate tagged `{"hypothesis_id":999,"supports":false}`. The actual embedding watcher returns one refutation of hypothesis 1, even when the candidate content supports hypothesis 1. For example, evidence against “X lowers Y” may support “X raises Y.”

**Impact:** the refutation label propagates across topically similar or competing claims, potentially disputing the correct alternative and weakening its path edges.

**Fix direction / acceptance:** apply explicit polarity only to its named hypothesis. Reassess the underlying observation for other claims, or exclude targeted annotations from their automatic evidence. Test opposite claims sharing the same observation in both classifier tiers.

## HYP-007 — P1: a single grounding pass can resurrect its superseded competitor

**Type:** bug / inconsistent beliefs. **Condition:** competing hypotheses occur in the same fetched batch and each has enough evidence.

**Evidence:** [`auto_ground_hypotheses()`](../../src/nmem_sym/hypothesis.py#L1181) fetches pending rows once. Grounding the first row supersedes competitors (`:1297`), but later iterations retain their original snapshots. Evidence updates (`:1241`) and [`update_hypothesis_status()`](../../src/nmem_sym/hypothesis.py#L1029) write by ID without checking that status remains speculative.

**Reproduce:** start with speculative A and B, each naming the other as a competitor; give each three confirmations. The real grounding loop, status updater and supersession helper produce `A→grounded`, `B→superseded`, then `B→grounded`. Both finish grounded; B retains `superseded_by=A`. The probe reports confirmed=2 and superseded=1. No concurrent worker is needed.

**Impact:** mutually competing beliefs both receive reinforcement and confirmation events; the final row and verdict history disagree with the competition decision. Concurrent grounding introduces the same stale-state risk.

**Fix direction / acceptance:** commit evidence/verdict decisions against guarded current state and apply side effects only when the transition succeeds. Test two competitors in one batch and overlapping verification calls; superseded rows must not receive a later verdict from stale work.

## HYP-008 — P2: retrying explicit grading repeats reinforcement without new evidence

**Type:** bug / distorted learning. **Condition:** a host retries a successful confirm/refute call.

**Evidence:** [`api.py:898`](../../src/nmem_sym/api.py#L898) and [`:924`](../../src/nmem_sym/api.py#L924) update status and apply LTP/LTD on every call. The shared updater does not report whether a transition occurred. [`plasticity.py:57`](../../src/nmem_sym/plasticity.py#L57) and `:109` accumulate edge scores and weights each time.

**Reproduce:** call `SymbolGraph.confirm_hypothesis(1, [11])` twice against the same row. A probe of the real API/updater observes two calls to `apply_ltp()` with no new evidence. Refutation has the same structure.

**Impact:** transport retries or repeated host feedback can strengthen/myelinate or weaken a path based on one verdict repeatedly. This is independent of the automatic watcher's evidence-ID deduplication.

**Fix direction / acceptance:** distinguish a new verdict/revision from a repeated delivery; make reinforcement idempotent per adjudication. Test duplicate confirmations/refutations and an intentional later correction separately.

## Does this subsystem change behavior?

There is a real code path: automatic verdict → LTP/LTD → changed edge weight → changed spreading-activation signal ([`activation.py:300`](../../src/nmem_sym/activation.py#L300)). Verdicts also emit drive events; evidence can update competitor posteriors; the bridge surfaces speculative/grounded hypotheses and excludes disputed/superseded ones ([`bridge.py:7727`](../../src/nmem_sym/bridge.py#L7727)). These outputs are consumed, not merely logged.

This establishes a route to changed later reasoning, not evidence of improved host behavior. The findings above show that some tests never reach a verdict and others can reinforce the wrong lesson. Attribution from changed reasoning to better actions requires a separate host/outcome review.

## Validation and limits

Existing focused tests: **75 passed**.

```bash
.venv/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_hypothesis_grounding.py tests/test_0_6_0_b_closed_loop.py \
  tests/test_hypothesis_posterior.py tests/test_tz_naive_grounding.py
```

Eight additional temporary probes called the functions named above and asserted each listed result. Database operations were mocked; HYP-005 additionally relies on the checked-in unique index and upsert, and HYP-007 modeled the actual SQL guards against a mutable row store. The probes establish local control-flow defects, not live SQL/LLM integration behavior. Reproduction steps are retained in each finding; temporary scripts are not repository artifacts.

Follow-up boundaries: fresh-schema/migration compatibility; partial failure between verdict and plasticity; manual versus automatic event/posterior parity; evidence retrieval starvation after top-k filtering; hypothesis generation and competition semantics. These are review targets, not additional confirmed findings.
