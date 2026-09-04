-- A4 — joint hypothesis posterior.
--
-- Adds symbol_hypotheses.posterior: the normalised probability over a hypothesis's
-- competing set (softmax of evidence_score), maintained during auto-grounding when
-- NMEM_SYM_HYPOTHESIS_POSTERIOR=1. NULL = not in a scored competing set.
--
-- Idempotent: matches the column added to schema.sql for fresh manual installs, so
-- ADD COLUMN IF NOT EXISTS is a no-op where it already exists.

ALTER TABLE symbol_hypotheses
    ADD COLUMN IF NOT EXISTS posterior FLOAT;
