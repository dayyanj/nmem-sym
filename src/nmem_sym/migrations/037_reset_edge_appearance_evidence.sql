-- 037: reset stale edge_appearance grounding evidence  [T010]
--
-- Why this migration exists (evidence ID namespace switch):
--   Before T010, _check_edge_appearance counted symbol_edges ROW ids and stored
--   those edge ids in symbol_hypotheses.evidence_ids (with the running
--   evidence_confirming/refuting counts). T010 changes the evidence unit to the
--   INDEPENDENT source LTM observations attesting the edge (the distinct ids in
--   symbol_edges.source_ids), and the cross-cycle dedupe set (evidence_ids) is
--   now interpreted as source LTM ids, NOT edge ids.
--
--   For an existing speculative edge_appearance hypothesis mid-accumulation that
--   flips the namespace under it: the persisted edge-id evidence_ids no longer
--   match the new source ids (so the old observation isn't deduped and its
--   evidence is counted a SECOND time on top of the retained evidence_confirming
--   count — reaching the N=3 threshold with only 2 genuinely-independent
--   observations), and a stray numeric collision between an old edge id and a new
--   source id would wrongly suppress a real source. (Codex four-eyes, P2.)
--
--   Fix: clear the accumulated evidence for still-SPECULATIVE edge_appearance
--   hypotheses so they re-accumulate cleanly under the new source-based
--   semantics. Only speculative rows are ever re-processed by the grounding sweep
--   (it fetches status='speculative'), so resolved rows keep their historical
--   evidence_ids untouched. Idempotent: re-running resets already-zeroed rows to
--   the same zero state.
--
-- Note: in a reference deployment this touches zero rows (its hypotheses are all path_bridge /
-- abductive — no edge_appearance predicates), but the reset is required for
-- correctness on any deployment that has minted edge_appearance hypotheses.

UPDATE symbol_hypotheses
SET evidence_ids = '[]'::jsonb,
    evidence_confirming = 0,
    evidence_refuting = 0,
    evidence_score = 0
WHERE status = 'speculative'
  AND test_predicate IS NOT NULL
  AND test_predicate->>'kind' = 'edge_appearance'
  AND (
      evidence_ids IS DISTINCT FROM '[]'::jsonb
      OR COALESCE(evidence_confirming, 0) <> 0
      OR COALESCE(evidence_refuting, 0) <> 0
      OR COALESCE(evidence_score, 0) <> 0
  );
