-- 074_goal_close_gate_shadow.sql — Bucket 5 Phase 3 STAGE A: evidence-gated closure, SHADOW-ENFORCE
-- (measure-only). Computes the exact pre-close gate decision at the resolve_goal chokepoint and records
-- what it WOULD do (would_block) — the close still proceeds. This is the OBSERVATIONAL would-block
-- population to audit (Stage B) BEFORE any redirect is armed (Stage C). ZERO effect on any goal and
-- NEVER affects admission/scheduling (observational ≠ operational).
--
-- The gate redirects ONLY a contracted LOOKUP LEAF achieved-close whose LATEST terminal RUN
-- (outcome_evidence subject_kind='run', owner-matched, as-of resolution) shows an absent deliverable;
-- everything else is allow (unknown). Mirrors nmem_sym.goal_close_gate.GOAL_CLOSE_GATE_SHADOW_SCHEMA.

CREATE TABLE IF NOT EXISTS goal_close_gate_shadow (
    id                 BIGSERIAL   PRIMARY KEY,
    goal_id            BIGINT      NOT NULL,
    owner_scope        TEXT,
    resolved_status    TEXT        NOT NULL,
    closure_path       TEXT        NOT NULL,         -- direct | rollup
    task_type          TEXT        NOT NULL,
    contract_status    TEXT        NOT NULL,
    is_leaf            BOOLEAN     NOT NULL,
    latest_run_class   TEXT,                          -- authoritative latest terminal run class (or NULL)
    latest_run_at      TIMESTAMPTZ,                   -- when that run landed (staleness audit — Stage B)
    n_run_rows         INT         NOT NULL,          -- run rows visible as-of resolution (coverage)
    decision           TEXT        NOT NULL,          -- allow | redirect
    would_block        BOOLEAN     NOT NULL,
    reason             TEXT        NOT NULL,
    evidence_cause     TEXT        NOT NULL,          -- not_achieved|non_leaf|not_contracted|type_not_gated|missing|satisfied|absent|other_run
    classifier_version INT         NOT NULL,
    objective_snapshot TEXT,
    source_type        TEXT,
    evidence_asof      TIMESTAMPTZ NOT NULL,          -- the created_at<= bound (≈ resolve time)
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_goal_close_gate_shadow_block
    ON goal_close_gate_shadow (owner_scope, would_block, created_at);
CREATE INDEX IF NOT EXISTS idx_goal_close_gate_shadow_goal
    ON goal_close_gate_shadow (goal_id);
