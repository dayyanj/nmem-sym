-- 061: Consolidation (Integrated Agency, Phase 2.5a) — mark a hunch that has GRADUATED into a procedure.
--
-- When a hunch+strategy proves itself BOTH accurate (well-established, confidence >= 0.7) AND efficacious
-- (corrective_efficacy rate over enough trials — Michelle's C1), it consolidates into a durable
-- symbol_procedure (trigger->action). `consolidated_procedure_id` links the hunch to that procedure (a
-- PROVENANCE mark that it has graduated); `consolidated_at` is when. Michelle's C2 single-voice RETIREMENT
-- (the rungs skipping a consolidated hunch) rides 2.5b — a procedure surfaces via augment_search, not the
-- chat deliberation path where propositions inject, so 2.5b wires it into that channel THEN retires the
-- proposition. De-consolidation (2.5b) clears these back to NULL when a procedure is superseded.
--
-- Additive + nullable; also added idempotently by reflection._ensure_table at runtime. No behaviour change
-- until reflection_consolidate_enabled AND reflection_learning_enabled (the mint is shadow-gated).

ALTER TABLE IF EXISTS symbol_self_observations
    ADD COLUMN IF NOT EXISTS consolidated_procedure_id bigint;
ALTER TABLE IF EXISTS symbol_self_observations
    ADD COLUMN IF NOT EXISTS consolidated_at double precision;
