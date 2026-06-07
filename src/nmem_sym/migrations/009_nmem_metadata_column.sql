-- 0.5.5.1: add metadata JSONB column to nmem_long_term_memory.
--
-- Background: the 0.5.4 hypothesis grounding contract relies on a
-- `metadata.hypothesis_id` / `metadata.supports` JSONB tag on LTM
-- rows to (a) let observe_hypothesis_evidence record which hypothesis
-- a piece of evidence is for, and (b) let auto_ground_hypotheses
-- exclude rows tagged `supports=false` from confirmation (codex P2
-- fix). The 0.4.2 observe_outcome contract for predictions also
-- writes prediction_id metadata via the same column.
--
-- nmem 0.7.0 does not ship a metadata column on nmem_long_term_memory.
-- Until nmem 0.8.0 ships it natively, nmem-sym adds it here so the
-- features that depend on it work on real deployments. The column is
-- nullable and the migration is idempotent — when nmem 0.8.0 ships
-- the column natively, this ALTER becomes a no-op.
--
-- Reported by the emergent-gravity deployment after upgrading to
-- 0.5.4 and finding the auto-grounder failed on
-- `column "metadata" does not exist`.
--
-- Note: this is the first nmem-sym migration that touches an nmem-
-- owned table. The choice is between adding it here or refactoring
-- to a separate nmem-sym-owned join table — the former ships faster
-- and degrades cleanly when nmem catches up.
--
-- Codex P2 (0.5.5.1): SymbolGraph.connect() runs migrations BEFORE
-- the healthcheck has a chance to flag a missing LTM table. On a
-- standalone nmem-sym deployment (no nmem schema installed at all)
-- an unconditional ALTER would raise UndefinedTable and block the
-- entire startup, even for features that don't need LTM. Wrap the
-- whole thing in a DO block that checks for the table first via
-- to_regclass — when the table doesn't exist the migration is a no-op,
-- the healthcheck still reports its absence at runtime, and any
-- subsequent observe_outcome / observe_hypothesis_evidence call
-- fails with a clear "missing nmem schema" symptom rather than at
-- migration time.

DO $migration$
BEGIN
    IF to_regclass('public.nmem_long_term_memory') IS NULL THEN
        RAISE NOTICE 'nmem-sym migration 009: nmem_long_term_memory '
            'table not present — skipping metadata column addition. '
            'Install the nmem schema first, then re-run migrations.';
        RETURN;
    END IF;

    ALTER TABLE nmem_long_term_memory
        ADD COLUMN IF NOT EXISTS metadata JSONB;

    -- Indexed lookups by hypothesis_id / prediction_id metadata tag.
    -- Partial index so we don't pay storage for the (large) untagged
    -- majority of LTM rows.
    CREATE INDEX IF NOT EXISTS idx_ltm_metadata_hypothesis
        ON nmem_long_term_memory ((metadata ->> 'hypothesis_id'))
        WHERE metadata ? 'hypothesis_id';

    CREATE INDEX IF NOT EXISTS idx_ltm_metadata_prediction
        ON nmem_long_term_memory ((metadata ->> 'prediction_id'))
        WHERE metadata ? 'prediction_id';
END;
$migration$;
