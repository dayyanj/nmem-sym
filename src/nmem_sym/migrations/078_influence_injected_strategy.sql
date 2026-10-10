-- 078 (renumbered from a DUPLICATE 059 — collided with 059_demote_unreciprocated_moltbook_bonds on fresh bootstrap; ADD COLUMN IF NOT EXISTS is idempotent + order-independent, so moved to the free tail slot): Guard (Integrated Agency, Phase 2.4a) — record the corrective step ACTUALLY injected per influence.
--
-- The efficacy signal (2.3c) asks "did the corrective step help?" — so it must score the step that was
-- actually SHOWN at the decision, not whatever strategy the observation happens to carry at resolution time.
-- Modulate always injects a strategy; Guard may fire WITHOUT one (the gate itself is the value — a strategy
-- is a bonus). Keying efficacy off the observation's current corrective_strategy let two bugs in: a stepless
-- Guard could be credited a phantom step, and a strategy derived AFTER a stepless injection (by the reflection
-- tick's derive_corrective_strategies) could retroactively corrupt the durable efficacy rollup for a pending
-- influence. Recording the injected step on the influence row closes both: NULL injected_strategy => no step
-- was shown => never scored for efficacy.
--
-- Additive + nullable; also added idempotently by reflection._ensure_table at runtime. No behaviour change
-- until reflection_modulate_enabled / reflection_guard_enabled inject and the resolver scores.

ALTER TABLE IF EXISTS symbol_self_observation_influences
    ADD COLUMN IF NOT EXISTS injected_strategy text;
