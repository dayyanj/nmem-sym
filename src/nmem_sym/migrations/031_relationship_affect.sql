-- Companion attunement (§2.5 / design §13) — per-person affect read from voice prosody.
--
-- The 030 symbol_relationships table deliberately OMITTED emotional_tone: "attunement is deferred past
-- v1 — no dead column; it lands with the emotion subsystem." The emotion seam has now landed (the
-- nmem-companion prosody front-end + the persistent per-person channel), so this adds the affect slot.
--
-- `affect` holds the prosody-derived reading, merged per utterance by relationships.record_affect:
--   phase 1 (brake):     {arousal, valence, confidence, ts}   — the latest instantaneous reading
--   phase 2 (learned):   + {ewma_arousal, ewma_valence, ...}  — the per-person learned map (later slice)
-- Read by the whether-now brake in bridge._maybe_mint_relate (TTL-checked via companion_prosody_ttl_seconds).
--
-- Idempotent (ADD COLUMN IF NOT EXISTS). Kept in sync with schema.sql and the runtime constant
-- relationships.RELATIONSHIPS_TABLE_SQL (triple-redundant, per the package convention, so the feature
-- works whether or not the migration runner ran).

ALTER TABLE symbol_relationships ADD COLUMN IF NOT EXISTS affect JSONB NOT NULL DEFAULT '{}'::jsonb;
