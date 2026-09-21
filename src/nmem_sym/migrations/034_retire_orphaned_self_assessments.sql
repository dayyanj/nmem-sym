-- Retire self-assessment nodes orphaned by label-rewriting enrichment.
--
-- WHY THESE EXIST. `synthesize_causal_self_understanding` used to rewrite an
-- assessment's label to "<label> BECAUSE: <causal factors>". `normalized_label`
-- is half the upsert key `derive_assessments` writes through, so the rewrite
-- ORPHANED the node: the next cycle found no match, inserted a fresh
-- "I struggle with X predictions", and enrichment orphaned that one in turn.
--
-- Observed live on Michelle (agent_nmem, 2026-09-21): ONE canonical
-- self_limitation at groundedness 11 beside ELEVEN abandoned rows each stuck at
-- 1 — one orphan per enrichment cycle. The enrichment also appended to labels
-- that already carried a clause, so the text grew without bound; the worst live
-- label held TWENTY-FOUR "BECAUSE" clauses. Those labels seed hypothesis
-- generation and are surfaced into the agent's own prompt, so they were actively
-- degrading the introspective channel they were meant to enrich.
--
-- The code fix stops new orphans (evidence now lives in `metadata`). This clears
-- the ones already written.
--
-- DELIBERATELY CONSERVATIVE:
--   * ARCHIVES, never deletes — self-assessments are the agent's memory of past
--     selves and old ones are supposed to fade, not vanish. Everything stays
--     queryable.
--   * Only touches a row whose label contains ' BECAUSE:' — the rewrite's
--     signature. An assessment that was never enriched is untouched.
--   * Only when a NON-enriched twin still exists for the same assessment, so the
--     surviving canonical row (with the real groundedness history) carries the
--     assessment forward. An orphan with no twin is LEFT ALONE rather than
--     silently removing the only copy of a self-assessment.
--
-- Idempotent: archived rows no longer match `NOT archived`.

UPDATE symbol_nodes o
SET archived = TRUE,
    updated_at = NOW()
WHERE o.node_type IN ('self_limitation', 'self_capability')
  AND NOT o.archived
  AND o.label LIKE '% BECAUSE:%'
  AND EXISTS (
      SELECT 1 FROM symbol_nodes canon
      WHERE canon.node_type = o.node_type
        AND NOT canon.archived
        AND canon.id <> o.id
        AND canon.label NOT LIKE '% BECAUSE:%'
        -- same assessment: the canonical label is the orphan's label up to the
        -- first clause the enrichment appended.
        AND canon.label = split_part(o.label, ' BECAUSE:', 1)
  );
