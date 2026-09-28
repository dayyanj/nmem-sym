-- 066_action_prior_buckets.sql — T13x: categorical (multinomial) action-outcome dims.
--
-- A third model kind, alongside Beta (binary: success/reply) and running-stats (continuous:
-- latency): CATEGORICAL dims that track a distribution over labelled buckets and predict the
-- modal one. Used for a message's valence (negative/neutral/positive), engagement level
-- (ignored/acknowledged/answered/acted_on), and tone (warm/curt/formal/…). `buckets` is a
-- JSONB {bucket_label: count}; n is the total. Predict argmax; abstain until one bucket beats
-- uniform chance by the confidence margin.

ALTER TABLE IF EXISTS symbol_action_priors
    ADD COLUMN IF NOT EXISTS buckets JSONB NOT NULL DEFAULT '{}'::jsonb;
