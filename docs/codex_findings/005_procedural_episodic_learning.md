# Pass 005: procedural and episodic learning

2026-09-22 · commit `c91fe4104b4c436584319d1f959f0ca21c0c2c2e` · documentation only · findings open.

Scope: real activation traces → procedure compilation → reward/retrieval → strategy context; outcome episodes → aggregate patterns. P1 = broken or inflated learning; P2 = missing consumer. No live DB/LLM.

## PROC-001 — P1: real activation traces cannot compile procedures

**Evidence:** `procedural.py:226–282`, `_extract_sequences()`, requires `node_type` on fired trace entries and returns empty sequences unless at least two exist. `HopSignalTrace` has no such field (`self_model_types.py:12–22`), and `TraceCollector.on_node_evaluated()` discards its `node_type` argument (`:127–139`). `api.py:338–360` persists `asdict(collector.trace)` without enrichment.

**Reproduce:** feed two fired typed nodes to the real collector, serialize with `asdict`, and call `_extract_sequences()`. Result: `([], [])`. `_scan_activation_traces()` drops these traces, so normal compilation finds no patterns even with sufficient instances and confirmed predictions.

**Impact:** the production producer/consumer contract prevents newly learned procedures; strategy induction above those procedures also lacks fresh material. Existing manually seeded procedures can still be retrieved/rewarded.

**Fix/test:** preserve the fields the compiler consumes, or resolve node/edge IDs during compilation. Add a collector→serialization→compiler test rather than hand-authoring enriched traces. Also clarify the representation: the extractor currently returns node types as both the edge-type and node-type sequences, conflating different causal patterns even after the missing field is repaired.

## PROC-002 — P1: repeated compilation counts old observations as new trials/successes

**Evidence:** `_scan_activation_traces()` rereads a rolling window (`procedural.py:180–191`). For an existing procedure, `_promote_to_procedure()` deduplicates stored trace IDs but still increments trials by **all** `group.trace_ids` and successes by **all** matching predictions (`:582–612`). Existing `source_prediction_ids` are not consulted or updated in that branch.

**Reproduce:** an existing procedure already references traces [1,2,3]; compile the same group with confirmed prediction [9] twice. Real-function probes observe `success += 1`, `trials += 3` on both calls, despite no new observations.

**Impact:** dream frequency inflates experience and displayed reliability. One confirmed prediction can match multiple groups, and success count is not constrained to the trial set. This defect applies to seeded/legacy procedures now and to normal compilation once PROC-001 is fixed.

**Fix/test:** credit only newly linked independent traces/predictions, with explicit trial-to-outcome attribution. Re-running compilation on unchanged inputs must leave counts unchanged.

## EPISODE-001 — P2: consolidated experience has readers but no decision caller

**Evidence:** dreamstate calls `consolidate_episodes()`; `consolidation.py:159–200` transactionally claims episodes and updates `symbol_consolidated_patterns`. `fetch_patterns()` and `lookup_pattern()` are defined at `:241` and `:280`. A source search across available `nmem*/src` trees finds no callers of either reader outside their definitions.

**Impact:** the default-enabled consolidation lane computes success/failure summaries without any checked-in proposer/dispatcher changing behavior from them. API availability is not a demonstrated closed learning loop. An external host consumer remains possible and was not observed.

**Fix/test:** connect patterns to a concrete action decision or host context. Demonstrate changed selection after repeated verified failures in the same situation. Do not treat the existence of read helpers as evidence of consumption.

## EPISODE-002 — P1 in shared deployments: consolidation ignores episode ownership

**Evidence:** `consolidation.py:78–85`, `_CLAIM_SQL`, consumes every unconsolidated episode without filtering or returning `owner_agent`. The subsequent upsert attributes the whole batch to the caller's `agent_id` (`:187`); ordinary dreamstate uses the empty default. `symbol_episodes` does store ownership.

**Concrete case:** agents A and B share a DB and produce opposite outcomes for the same action/situation. `consolidate_episodes(agent_id='A')` can claim B's rows into A's pattern and mark them globally consumed; B's later pass cannot recover them. With default callers, all experience is merged into the anonymous partition instead.

**Fix/test:** either aggregate intentionally shared world experience with explicit provenance or claim and write per actor. Test two owners with identical situation keys and opposite track records. Reader wiring for EPISODE-001 should not propagate misattributed summaries.

## Learning assessment and validation

Per-episode procedure rewards have a real consumer: `reward_procedures()` updates the reward EWMA, and `find_matching_procedures()` ranks by it (after myelination). Strategy descriptions are consumed by bridge context (`bridge.py:7391`). These working paths do not compensate for the missing compiler input contract or unused consolidated-pattern lane.

Two direct probes reproduced PROC-001/002. Shared extraction/learning check: **85 passed, 2 skipped**; one warning from an unawaited `AsyncMock` in an existing episode test (not established as a production defect):

```bash
.venv/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_extraction_substrate.py tests/test_extract_self_ref_filter.py \
  tests/test_pass2_enrichment.py tests/test_utility_plasticity.py \
  tests/test_consolidation.py tests/test_strategy.py tests/test_episodes.py
```

Episode delivery idempotency and reward attribution across whole goals versus individual actions need a deeper executor-boundary pass. No action outcome was fabricated in a live system.
