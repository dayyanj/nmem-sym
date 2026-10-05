-- 057: Modulate (Integrated Agency, Phase 2.3) — the pre-derived corrective strategy.
--
-- Modulate injects, at decision time, a CONCRETE corrective step for a validated approach-bearing hunch
-- (not a hollow "think harder"). Per the D1 requirement: the strategy is derived OFF the hot path — in the calm
-- reflection tick — and STORED on the observation, so the hot path injects something bespoke-to-the-pattern
-- without a per-turn LLM call. `corrective_strategy` holds the one-line step (optionally prefixed with its
-- primitive: verify | decompose | try-alternative | ask | constrain); `corrective_strategy_at` is when it
-- was derived (observability). Also added idempotently by reflection._ensure_table at runtime.
-- Additive + nullable; no behaviour change until reflection_modulate_enabled (producer) and the decision-time
-- injection land.
ALTER TABLE IF EXISTS symbol_self_observations
    ADD COLUMN IF NOT EXISTS corrective_strategy text;
ALTER TABLE IF EXISTS symbol_self_observations
    ADD COLUMN IF NOT EXISTS corrective_strategy_at double precision;
