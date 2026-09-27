-- 062_action_priors.sql — T13x Phase-2 specialized per-action-type predictors.
--
-- A Beta(alpha, beta) frequency prior per (action_type, action_key, dim), independent of the
-- causal graph's edge reliability. The graph-reuse online producer is dormant on a low-ltp_score
-- graph (predicted-outcome confidence = activation × path_reliability collapses below the store
-- floor); these priors predict from observed frequencies instead, so confidence is the posterior
-- mean. observe-always folds every resolved outcome in; predict-when-confident emits only once a
-- prior has enough observations and is off the fence. Mirrors action_models.ACTION_PRIORS_SCHEMA.

CREATE TABLE IF NOT EXISTS symbol_action_priors (
    id          BIGSERIAL PRIMARY KEY,
    action_type TEXT NOT NULL,
    action_key  TEXT NOT NULL,
    dim         TEXT NOT NULL,
    alpha       DOUBLE PRECISION NOT NULL DEFAULT 1.0,   -- Beta hits + uniform prior
    beta        DOUBLE PRECISION NOT NULL DEFAULT 1.0,   -- Beta misses + uniform prior
    n           INTEGER NOT NULL DEFAULT 0,
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (action_type, action_key, dim)
);
