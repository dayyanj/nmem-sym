-- 058: Modulate efficacy (Integrated Agency, Phase 2.3c) — the corrective strategy's operational-utility signal.
--
-- The D2 requirement: capture BOTH accuracy AND efficacy. Accuracy ('did the pattern hold?') moves the hunch's
-- strength through the existing atomic resolver. Efficacy ('did applying the corrective step actually help?')
-- is a SEPARATE signal that NEVER touches strength — it tells us whether Modulate is modulating or just
-- adding noise, and it is the graduation gate for 2.5 Consolidation (a hunch consolidates only when it is
-- BOTH accurate AND efficacious; an accurate-but-expensive strategy must not become a durable default).
--
-- Two shapes:
--   * per-trial verdict on the influence ledger row (modulate only): helped | neutral | hurt | untested.
--   * a durable rollup on the observation (survives the 30-day ledger prune): trials counted (helped+neutral+
--     hurt) and a summed score (+1 helped / 0 neutral / -1 hurt) → rate = score / trials ∈ [-1, 1].
-- All additive + nullable/defaulted; also added idempotently by reflection._ensure_table at runtime. No
-- behaviour change until reflection_modulate_enabled produces modulate influences for the resolver to judge.

ALTER TABLE IF EXISTS symbol_self_observation_influences
    ADD COLUMN IF NOT EXISTS efficacy text;
ALTER TABLE IF EXISTS symbol_self_observation_influences
    ADD COLUMN IF NOT EXISTS efficacy_reason text;
ALTER TABLE IF EXISTS symbol_self_observation_influences
    ADD COLUMN IF NOT EXISTS efficacy_at double precision;

ALTER TABLE IF EXISTS symbol_self_observations
    ADD COLUMN IF NOT EXISTS corrective_efficacy_trials integer NOT NULL DEFAULT 0;
ALTER TABLE IF EXISTS symbol_self_observations
    ADD COLUMN IF NOT EXISTS corrective_efficacy_score double precision NOT NULL DEFAULT 0;
