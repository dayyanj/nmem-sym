-- 084: Structured claim form on self-observations (metacognition — makes self-model claims checkable).
--
-- Phase-1 showed only ~5% of drafted self-observations are in a deterministically CHECKABLE form (free
-- text rarely encodes an unambiguous direction/population/scope). This optional column stores a STRUCTURED
-- claim {direction, population, scope} emitted at DRAFTING time (when selfmodel_structured_claims is on),
-- so the Observed-corroboration checker (self_corroboration.parse_claim_form) can adjudicate a hunch
-- without parsing prose. Optional + additive: NULL when the drafter didn't emit one (byte-identical
-- behaviour with the flag off). Also added lazily at runtime by reflection._ensure_table (self-heal ALTER).
ALTER TABLE symbol_self_observations ADD COLUMN IF NOT EXISTS claim_form jsonb;
