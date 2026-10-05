-- Bucket 5 — Phase 1: shadow resolution-evaluation log.
-- Append-only observation of every CONFIRMED goal resolution (at the resolve_goal chokepoint — both
-- direct closes and child-status rollups) and whether admissible RUN evidence (Bucket 2
-- outcome_evidence) backs it: a leaf judged on its own run evidence, a parent on its children's.
-- ZERO effect on any goal — a measurement table only, written behind NMEM_SYM_GOAL_COMPLETION_SHADOW.
-- Mirrored in nmem_sym/goal_completion_shadow.py (GOAL_COMPLETION_SHADOW_SCHEMA) and schema.sql.
CREATE TABLE IF NOT EXISTS goal_completion_shadow (
    id               BIGSERIAL PRIMARY KEY,
    goal_id          BIGINT      NOT NULL,
    owner_scope      TEXT,
    resolved_status  TEXT        NOT NULL,   -- achieved | failed | abandoned
    closure_path     TEXT        NOT NULL,   -- direct | rollup
    evidence_basis   TEXT        NOT NULL,   -- own (leaf) | child_set (parent)
    evidence_verdict TEXT        NOT NULL,   -- supports_achieved | insufficient_for_achieved | ...
    agree            BOOLEAN     NOT NULL,   -- resolved_status == evidence-supported
    reason           TEXT        NOT NULL,
    n_units          INT         NOT NULL,   -- children judged, or 1 for a leaf (own)
    n_deliverable    INT         NOT NULL,
    n_nondeliverable INT         NOT NULL,
    n_unknown        INT         NOT NULL,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_goal_completion_shadow_disagree
    ON goal_completion_shadow (created_at) WHERE agree = false;
CREATE INDEX IF NOT EXISTS idx_goal_completion_shadow_goal
    ON goal_completion_shadow (goal_id);
