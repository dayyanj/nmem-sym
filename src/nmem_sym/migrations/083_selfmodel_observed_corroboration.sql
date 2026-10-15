-- 083: Self-model Observed-evidence corroboration audit (metacognition slice, PHASE-1 SHADOW).
--
-- The self-observation confirm/refute verdict (`symbol_self_observation_influences.cause`) is assigned
-- by an LLM judge reading recorded evidence as PROSE — same model drafts and judges the hunch, so it is
-- structurally confirm-biased, yet it MOVES the persistent self-model belief (reflection_learning on).
-- This table records, per hunch-judgment, an INDEPENDENT deterministic verdict computed from recorded
-- (Observed) evidence, alongside the LLM verdict — to MEASURE how often the LLM confirm is actually
-- corroborated vs un-corroborated (the "hall of mirrors" size) and the corroborable-positive-update rate
-- per kind (the phase-2 anti-starvation gate input).
--
-- PHASE-1 is OBSERVATIONAL ONLY (flag NMEM_SYM_SELFMODEL_OBSERVED_CHECK default off): it changes NO
-- belief, NO cause, NO score — it only appends rows here. Written on the reflection cadence (off the hot
-- chat path), on a failure-isolated side path. Also created lazily at runtime by
-- self_corroboration.ensure_corroboration_audit (this migration is schema-tracking). `created_at` is an
-- epoch float (double precision), matching the surrounding reflection-module convention (time.time()).
CREATE TABLE IF NOT EXISTS metacog_corroboration_audit (
    id                    BIGSERIAL PRIMARY KEY,
    owner_agent           TEXT NOT NULL DEFAULT '',
    obs_kind              TEXT NOT NULL DEFAULT '',
    obs_subject           TEXT NOT NULL DEFAULT '',
    scoring_influence_id  BIGINT,                       -- the idx==0 influence that the LLM verdict scored
    sibling_influence_ids BIGINT[] NOT NULL DEFAULT '{}',-- the provenance-only siblings resolved by the same judgment
    llm_cause             TEXT NOT NULL,                -- the LLM verdict snapshot: confirmed | refuted | abstain
    observed_verdict      TEXT NOT NULL                 -- the independent deterministic verdict
        CHECK (observed_verdict IN ('corroborated','contradicted','no_signal','check_error')),
    no_signal_reason      TEXT NOT NULL DEFAULT '',     -- WHY no_signal (unparseable | no_direction | scope_unspecified
                                                        --   | unsupported_kind | insufficient_samples | within_tolerance
                                                        --   | no_opportunity | no_recurrence_observed | ...)
    agree                 BOOLEAN,                      -- NULL unless BOTH sides assessable (no_signal/abstain => NULL)
    observed_signal       TEXT NOT NULL DEFAULT '',     -- the oracle used + version (e.g. hypothesis_calibration.v1)
    observed_basis_refs   JSONB NOT NULL DEFAULT '{}'::jsonb,  -- {stats, evidence_row_ids, scope, caveats}
    claim_snapshot        TEXT NOT NULL DEFAULT '',     -- the exact assessed observation text (truncated)
    check_version         INTEGER NOT NULL DEFAULT 1,
    created_at            DOUBLE PRECISION NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_metacog_corrob_owner_created
    ON metacog_corroboration_audit (owner_agent, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_metacog_corrob_kind_verdict
    ON metacog_corroboration_audit (owner_agent, obs_kind, observed_verdict);
