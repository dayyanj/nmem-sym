-- 051: Self-observations carry their REASONING (the account), vectorized (Integrated Agency, step 3a).
--
-- A self-observation was a conclusion + evidence pointers; it did not record WHY the conclusion follows
-- from the record. `reasoning` stores that account (what evidence, what inference) so a wake hunch is
-- actually falsifiable — you can see what would confirm or refute it. `reasoning_embedding` vectorizes the
-- account (same 384-dim all-MiniLM-L6-v2 space as the rest of nmem-sym) so self-observations can be
-- compared semantically: step-3b corroboration by ACCOUNT rather than exact (kind, subject) string, later
-- contradiction detection, and (gated) Phase-2 decision-time retrieval. Both columns are also added
-- idempotently at runtime by reflection._ensure_table (this migration is schema-tracking); ADD IF NOT
-- EXISTS covers a symbol_self_observations that migration 048 already created without them.
ALTER TABLE IF EXISTS symbol_self_observations
    ADD COLUMN IF NOT EXISTS reasoning           text,
    ADD COLUMN IF NOT EXISTS reasoning_embedding vector(384);

-- ANN index for the reasoning-account similarity search (cosine), mirroring symbol_failures'
-- signature_embedding. Rows with a NULL embedding (a reinforcement that carried no reasoning) are simply
-- not indexed.
CREATE INDEX IF NOT EXISTS idx_self_obs_reasoning_vec
    ON symbol_self_observations USING hnsw (reasoning_embedding vector_cosine_ops);
