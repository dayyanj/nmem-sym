-- 070_outcome_evidence.sql — Bucket 2 shadow-emission: a durable store of factual OutcomeEvidence
-- envelopes (call + run), persisted with ZERO consumer effect so we can prove the factual axis
-- classifies correctly on real paths BEFORE any consumer (competence/lease/give-up) reads it.
--
-- The full wire envelope lives in `envelope` (JSONB); the indexed columns mirror its key fields for
-- class-preservation / coverage metrics and for the lease source. Idempotent by event_id (a
-- producer-assigned per-attempt id). Mirrors nmem_sym.outcome_store.OUTCOME_EVIDENCE_SCHEMA.

CREATE TABLE IF NOT EXISTS outcome_evidence (
    event_id       TEXT        PRIMARY KEY,
    owner_scope    TEXT        NOT NULL,
    subject_kind   TEXT        NOT NULL,     -- call | run | verification
    outcome_class  TEXT        NOT NULL,
    tool_name      TEXT,
    action_key     TEXT,
    goal_id        BIGINT,
    created_at     TIMESTAMPTZ NOT NULL,
    envelope       JSONB       NOT NULL,
    recorded_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_outcome_evidence_owner_class
    ON outcome_evidence (owner_scope, outcome_class, created_at);
CREATE INDEX IF NOT EXISTS idx_outcome_evidence_goal
    ON outcome_evidence (goal_id) WHERE goal_id IS NOT NULL;
