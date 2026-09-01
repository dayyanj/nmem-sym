-- 012: Index symbol_hypotheses.path_nodes for hypothesis surfacing.
--
-- Why this migration exists (performance fix):
--   _surface_hypotheses (search-augmentation C1) runs on every activation and,
--   for each speculative/grounded hypothesis, expanded path_nodes via
--   jsonb_array_elements to test overlap with the activated subgraph. With no
--   index on path_nodes that meant a full scan of every such hypothesis
--   (250k+ rows on the shared spwig_refinery DB) per turn — ~750ms-1s, the
--   dominant per-turn nmem-sym cost, multiplied by services that activate
--   several times per turn (DJ-AI).
--
--   The query now prefilters with `path_nodes ?| $activated_ids` before scoring;
--   the ?| (jsonb key-exists-any) operator is satisfiable from a GIN index, so
--   only genuinely-overlapping hypotheses are scanned. This migration ships
--   that index (partial on the two surfaced statuses to stay small), plus a
--   plain status btree used by status filters and future retention/pruning.
--
--   IF NOT EXISTS: on large existing installs the indexes should be built out
--   of band with CREATE INDEX CONCURRENTLY (a plain CREATE INDEX here would
--   lock writes for the build). This migration is then a no-op there and only
--   materializes the indexes on fresh / small databases.

CREATE INDEX IF NOT EXISTS idx_symbol_hypotheses_path_nodes
    ON symbol_hypotheses USING gin (path_nodes)
    WHERE status IN ('speculative', 'grounded');

CREATE INDEX IF NOT EXISTS idx_symbol_hypotheses_status
    ON symbol_hypotheses (status);
