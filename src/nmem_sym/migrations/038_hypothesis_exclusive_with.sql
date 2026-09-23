-- 038: hypothesis exclusivity columns (superseded by 039)  [T015]
--
-- HISTORICAL: this migration shipped an earlier PAIRWISE-exclusivity design
-- (symmetric `exclusive_with` edges). It was applied to at least one live DB
-- before the design was replaced by the DISJOINT-GROUP partition model (migration
-- 039, which adds `exclusive_group` + `exclusivity_attempted_at`). Because a
-- recorded migration must never be re-edited (an already-migrated DB will never
-- re-run it), 038 is frozen here as the exact statements that applied, and the
-- switch to the partition model lives in 039.
--
-- `exclusive_with` is now VESTIGIAL — no code reads or writes it; the partition
-- model uses `exclusive_group`. It is left in place (harmless) rather than
-- dropped, so this migration stays byte-identical to what already ran.
--
-- Idempotent: ADD COLUMN IF NOT EXISTS.

ALTER TABLE symbol_hypotheses
    ADD COLUMN IF NOT EXISTS exclusive_with JSONB;

ALTER TABLE symbol_hypotheses
    ADD COLUMN IF NOT EXISTS exclusivity_judged BOOLEAN NOT NULL DEFAULT FALSE;

-- Invalidate legacy posteriors (computed over competes_with) so a stale
-- order-dependent probability isn't surfaced by the hypothesis MCP tools until
-- recomputed under the new model.
UPDATE symbol_hypotheses SET posterior = NULL WHERE posterior IS NOT NULL;
