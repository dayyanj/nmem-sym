-- Bucket 5 — Phase 2 (first slice): shadow completion-CONTRACT observations.
-- Immutable, append-only record of a close-time INFERRED completion contract per confirmed goal
-- resolution (classified from the objective) and its typed assessment against RUN outcome_evidence —
-- the lookup(acquisition) vs negative_search(scoped-absence) inversion, leaf-only this slice. Two
-- independent axes (contract_status × assessment) + the paired Phase-1b-equivalent coarse verdict over
-- the same evidence read. ZERO effect on any goal; written behind NMEM_SYM_GOAL_CONTRACTS_SHADOW.
-- Mirrored in nmem_sym/goal_contract_shadow.py (GOAL_CONTRACT_SHADOW_SCHEMA) and schema.sql.
CREATE TABLE IF NOT EXISTS goal_contract_shadow (
    id                 BIGSERIAL PRIMARY KEY,
    goal_id            BIGINT      NOT NULL,
    owner_scope        TEXT,
    resolved_status    TEXT        NOT NULL,   -- achieved | failed | abandoned
    closure_path       TEXT        NOT NULL,   -- direct | rollup
    is_leaf            BOOLEAN     NOT NULL,
    objective_snapshot TEXT,                   -- close-time inferred, NOT the original commitment
    source_type        TEXT,
    classifier_version INT         NOT NULL,
    task_type          TEXT        NOT NULL,   -- lookup | negative_search | inquiry | artifact | unknown
    contract_status    TEXT        NOT NULL,   -- contracted | uncontracted | needs_spec
    contract_reason    TEXT,
    matched_rule       TEXT,
    candidate_types    TEXT,                   -- comma-joined candidate task_types (ambiguity signal)
    assessment         TEXT        NOT NULL,   -- satisfied | unsatisfied | unknown | deferred
    assessment_reason  TEXT,
    coarse_verdict     TEXT        NOT NULL,   -- paired Phase-1b-equivalent, same evidence read
    run_class_counts   JSONB       NOT NULL,   -- evidence snapshot {outcome_class: n}
    n_runs             INT         NOT NULL,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_goal_contract_shadow_xtab
    ON goal_contract_shadow (task_type, resolved_status, assessment);
CREATE INDEX IF NOT EXISTS idx_goal_contract_shadow_goal
    ON goal_contract_shadow (goal_id);
