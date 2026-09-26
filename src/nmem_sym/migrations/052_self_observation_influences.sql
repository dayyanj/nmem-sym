-- 052: The learning-spine influence ledger (Integrated Agency, Phase 2.0).
--
-- Closes the reflect→act→learn loop: one row per (self-observation, action) influence event — which hunch
-- influenced which action, at what rung and confidence, and (on resolution) whether acting CONFIRMED or
-- REFUTED the hunch's claim, or was an unrelated execution failure (→ abstain: the claim was never tested,
-- so the hunch is neither credited nor punished — Michelle's survivor-bias guard). The strength change is
-- applied to symbol_self_observations only when reflection_learning_enabled; otherwise the ledger records
-- what WOULD have scored (shadow mode), so the loop is verifiable before any self-belief moves. Also
-- created lazily at runtime by reflection._ensure_table (this migration is schema-tracking).
CREATE TABLE IF NOT EXISTS symbol_self_observation_influences (
    id                    bigserial PRIMARY KEY,
    owner_agent           text NOT NULL,
    obs_kind              text NOT NULL,
    obs_subject           text NOT NULL,
    action_ref            text,
    rung                  text NOT NULL,               -- surface | probe | modulate | disclose | guard
    confidence_at_decision double precision,
    cause                 text,                        -- NULL until resolved → confirmed | refuted | abstain
    applied               boolean NOT NULL DEFAULT false,
    delta                 double precision,
    created_at            double precision NOT NULL DEFAULT 0,
    resolved_at           double precision
);

-- Score-history for a given hunch (how has acting on it panned out?).
CREATE INDEX IF NOT EXISTS idx_self_obs_infl_hunch
    ON symbol_self_observation_influences (owner_agent, obs_kind, obs_subject);

-- Attribute an action's outcome back to the still-pending influences it created (partial: only unresolved).
CREATE INDEX IF NOT EXISTS idx_self_obs_infl_action
    ON symbol_self_observation_influences (owner_agent, action_ref)
    WHERE cause IS NULL;

-- One influence row per (hunch, action): a duplicate record_influence upserts instead of spawning a second
-- row that would double-count the same action's outcome. action_ref NULL rows are exempt (distinct NULLs).
CREATE UNIQUE INDEX IF NOT EXISTS idx_self_obs_infl_unique
    ON symbol_self_observation_influences (owner_agent, obs_kind, obs_subject, action_ref);
