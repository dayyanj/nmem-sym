-- 065_action_prior_latency.sql — T13x: continuous (latency) action-outcome dims.
--
-- The Beta(alpha, beta) columns model a BINARY dim (success / reply). A latency dim ("how long
-- until the reply") is continuous, so it needs running sufficient stats instead: sum_x + sum_x2
-- (with n) give an online mean and std (Welford-equivalent). Same table, dim-aware: a binary dim
-- uses alpha/beta and leaves these 0; a 'latency' dim uses sum_x/sum_x2 and leaves alpha/beta at
-- their unused default. Predict the mean's latency bucket; resolve by whether the actual latency
-- lands in the predicted bucket.

ALTER TABLE IF EXISTS symbol_action_priors
    ADD COLUMN IF NOT EXISTS sum_x   DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    ADD COLUMN IF NOT EXISTS sum_x2  DOUBLE PRECISION NOT NULL DEFAULT 0.0;
