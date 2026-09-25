-- 048: Active Reflection (Integrated Agency, Phase 1) — the self-observation store + the reflection clock.
--
-- symbol_self_observations holds grounded self-observations the agent forms by reflecting on its own
-- reasoning history. DAMPED by construction (Michelle's "feedback explosion" risk): one row per (owner,
-- kind, subject) whose `strength` accumulates with corroboration (EWMA) and decays with time, so a
-- one-off can't rewrite the self; only a durable, repeatedly-evidenced pattern integrates (status
-- 'integrated' past the threshold) and reaches the boot-state. Also created lazily by
-- SELF_OBSERVATIONS_TABLE_SQL on the record/read paths (migration is schema-tracking).
--
-- last_reflection_at on symbol_temporal_state is the reflection clock (time-since-last-reflection →
-- reflection pressure), mirroring last_consolidation_at. ALTER IF EXISTS covers a table an earlier
-- version already created; chronos._ensure_temporal_state runs the same idempotent ALTER at runtime.
CREATE TABLE IF NOT EXISTS symbol_self_observations (
    owner_agent     text NOT NULL,
    kind            text NOT NULL,
    subject         text NOT NULL,
    observation     text NOT NULL,
    strength        double precision NOT NULL DEFAULT 0,
    evidence_count  integer NOT NULL DEFAULT 0,
    evidence_refs   jsonb NOT NULL DEFAULT '[]'::jsonb,
    status          text NOT NULL DEFAULT 'forming',
    first_seen      double precision,
    last_reinforced double precision,
    created_at      double precision NOT NULL DEFAULT 0,
    PRIMARY KEY (owner_agent, kind, subject)
);

-- Hot-path read (bridge.continuity_inputs, per wake): WHERE owner_agent=$1 AND status='integrated'
-- ORDER BY <live decayed strength>. Partial index on the integrated subset keyed by owner + recency
-- (recency correlates with live strength) keeps that off a seq-scan as the table grows.
CREATE INDEX IF NOT EXISTS idx_self_obs_integrated
    ON symbol_self_observations (owner_agent, last_reinforced DESC)
    WHERE status = 'integrated';

ALTER TABLE IF EXISTS symbol_temporal_state
    ADD COLUMN IF NOT EXISTS last_reflection_at DOUBLE PRECISION;
