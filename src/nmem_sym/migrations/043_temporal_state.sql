-- 043: the endogenous temporal state of an agent (Chronos, Phase 1 — the clocks).
--
-- A persistent, LLM-independent temporal organism: one row per agent holding the durable clock
-- anchors so elapsed time keeps advancing the agent's state across a vLLM restart / model swap /
-- context eviction. `identity_began_at` is the AGE anchor (write-once, never reset — a mature agent's
-- age keeps growing); `activation_at` is the AWAKE anchor (re-stamped each process boot);
-- `last_consolidation_at` is time-since-dream. `oscillator_phases` (Phase 2) and `circadian_offset`
-- (Phase 3 entrainment) are declared now but unused in Phase 1. `saved_at` stamps the last flush so a
-- reload advances the organism by only the true downtime (the pressure_saved_at idiom, migration 042).
--
-- CREATE IF NOT EXISTS (mirrors symbol_drive_maturity / symbol_concerns): the table is also created
-- LAZILY by TEMPORAL_STATE_TABLE_SQL on the chronos-load path, so this migration is belt-and-braces
-- for schema tracking and is a no-op where the lazy CREATE already ran.
CREATE TABLE IF NOT EXISTS symbol_temporal_state (
    owner_agent           text PRIMARY KEY,
    identity_began_at     double precision,
    activation_at         double precision,
    last_consolidation_at double precision,
    oscillator_phases     jsonb NOT NULL DEFAULT '{}'::jsonb,
    circadian_offset      double precision NOT NULL DEFAULT 0,
    saved_at              double precision NOT NULL DEFAULT 0
);
