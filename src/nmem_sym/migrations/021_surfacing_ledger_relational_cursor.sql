-- Relational self, Step 1b — a processing marker so the ecological engagement
-- producer consumes EVERY credited surfacing-ledger row exactly once, oldest first.
--
-- codex step-1b review #1 (BLOCKING): reading "ORDER BY credited_at DESC LIMIT N"
-- leaves rows older than the window permanently unprocessed on busy agents and
-- crowds owners on a shared table. Fix: a per-row completion marker independent of
-- credited_at. The producer selects credited-but-unmarked rows oldest-first, writes
-- their engagement events (idempotent), and stamps this column only after the
-- writes succeed — so a crash mid-batch simply reprocesses (writes are ON CONFLICT
-- idempotent), and a failed insert leaves the row unmarked for retry.
--
-- Additive + idempotent. Kept in sync with schema.sql.

ALTER TABLE symbol_surfacing_ledger
    ADD COLUMN IF NOT EXISTS relational_processed_at TIMESTAMPTZ;

-- The producer's scan: credited rows not yet turned into engagement evidence,
-- oldest first. Partial index keeps it cheap as processed rows drop out.
CREATE INDEX IF NOT EXISTS ix_surf_ledger_rel_unprocessed
    ON symbol_surfacing_ledger (credited_at)
    WHERE relational_processed_at IS NULL AND credited_at IS NOT NULL;
