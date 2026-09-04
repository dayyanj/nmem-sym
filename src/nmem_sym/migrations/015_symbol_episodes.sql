-- Slice C — first-class action -> outcome -> attribution records.
--
-- symbol_episodes stores what an executor did and what happened: the proposal it
-- ran, the outcome status, the achieved utility (jsonb vector), and the procedures
-- involved. record_action_outcome (episodes.py) writes these and feeds utility into
-- procedure plasticity (A2), turning retrospective memory into experiential learning.
--
-- Idempotent; matches the definition kept in schema.sql for fresh manual installs.

CREATE TABLE IF NOT EXISTS symbol_episodes (
    id                BIGSERIAL PRIMARY KEY,
    proposal_id       TEXT NOT NULL,
    source            TEXT NOT NULL DEFAULT '',
    action_type       TEXT NOT NULL DEFAULT '',
    status            TEXT NOT NULL,
    goal_id           BIGINT,
    predicted_outcome TEXT NOT NULL DEFAULT '',
    actual_outcome    TEXT NOT NULL DEFAULT '',
    utility           JSONB NOT NULL DEFAULT '{}'::jsonb,
    confidence_before FLOAT NOT NULL DEFAULT 0.0,
    confidence_after  FLOAT NOT NULL DEFAULT 0.0,
    procedure_ids     JSONB NOT NULL DEFAULT '[]'::jsonb,
    lessons           TEXT NOT NULL DEFAULT '',
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_episodes_created ON symbol_episodes (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_episodes_source ON symbol_episodes (source);
