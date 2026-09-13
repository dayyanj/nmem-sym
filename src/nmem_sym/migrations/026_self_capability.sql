-- Self-capability statistics — coarse (per-action) and scoped (per venture+domain).
--
-- Both tables were previously created lazily by capability.py's _ensure_table /
-- _ensure_scoped_table (CREATE TABLE IF NOT EXISTS at first write). That works but leaves them
-- invisible to the migration runner's drift/checksum tracking and materialised only after the
-- first eligible outcome. This migration brings them under tracking and guarantees they exist at
-- deploy time. Idempotent (IF NOT EXISTS) → a no-op where the lazy path already created them.
--
--   self_capability_stats  — coarse metacognitive self-model: per (agent, capability=action_type)
--                            success/failure accrual + distilled best_strategy/failure_modes.
--   self_capability_scoped — venture+domain-scoped competence (§12.9): per
--                            (agent, venture, domain, capability); capability='' = domain-level
--                            aggregate the metacog reader looks up. Fed by the Piece 2 scope source.
--
-- Kept in sync with the definitions in capability.py (SELF_CAPABILITY_TABLE_SQL /
-- SELF_CAPABILITY_SCOPED_TABLE_SQL) and schema.sql for fresh manual installs.

CREATE TABLE IF NOT EXISTS self_capability_stats (
    id                BIGSERIAL PRIMARY KEY,
    agent_id          TEXT NOT NULL DEFAULT '',
    capability        TEXT NOT NULL,               -- coarse self-assessment unit: the action_type
    success_count     INT NOT NULL DEFAULT 0,
    failure_count     INT NOT NULL DEFAULT 0,
    sample_size       INT NOT NULL DEFAULT 0,
    mean_task_success FLOAT NOT NULL DEFAULT 0.0,
    best_strategy     TEXT NOT NULL DEFAULT '',    -- distilled later (may be empty)
    failure_modes     TEXT NOT NULL DEFAULT '',    -- distilled later (may be empty)
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (agent_id, capability)
);

CREATE TABLE IF NOT EXISTS self_capability_scoped (
    id                BIGSERIAL PRIMARY KEY,
    agent_id          TEXT NOT NULL DEFAULT '',
    venture           TEXT NOT NULL DEFAULT '',    -- tenant partition: tenant-A | tenant-B | client-X
    domain            TEXT NOT NULL DEFAULT '',    -- area within the venture: architecture | outreach | ...
    capability        TEXT NOT NULL DEFAULT '',    -- action_type; '' = domain-level aggregate
    success_count     INT NOT NULL DEFAULT 0,
    failure_count     INT NOT NULL DEFAULT 0,
    sample_size       INT NOT NULL DEFAULT 0,
    mean_task_success FLOAT NOT NULL DEFAULT 0.0,
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (agent_id, venture, domain, capability)
);
