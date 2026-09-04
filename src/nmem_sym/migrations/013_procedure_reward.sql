-- A2 — utility-weighted plasticity: procedure `reward` EWMA.
--
-- Adds symbol_procedures.reward, a smoothed (EWMA) achieved-utility signal
-- updated when a goal is achieved (procedural.reward_procedures), mirroring the
-- somatic_marker EWMA on symbol_edges. find_matching_procedures factors it into
-- ranking when NMEM_SYM_UTILITY_PLASTICITY=1.
--
-- Idempotent: matches the `reward` column added to PROCEDURES_TABLE_SQL for
-- fresh installs, so ADD COLUMN IF NOT EXISTS is a no-op where it already exists.

ALTER TABLE symbol_procedures
    ADD COLUMN IF NOT EXISTS reward FLOAT NOT NULL DEFAULT 0.0;
