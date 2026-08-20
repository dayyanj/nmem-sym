-- 011: Ensure the activation_traces table exists.
--
-- Why this migration exists (bug fix):
--   activation_traces was retrofitted into 001_initial_schema.sql when the
--   migration runner was introduced. But migrate_bootstrap.bootstrap_existing()
--   marks 001 as "applied" for any pre-migration-runner database using a single
--   sentinel check (`symbol_nodes` exists) — it never checks activation_traces.
--   So every database that predates the runner (e.g. the shared spwig_refinery
--   DB used by DJ-AI + the refinery) has 001 marked applied but is MISSING
--   activation_traces, and the nightly dreamstate procedure-compile
--   (_scan_activation_traces) fails with UndefinedTableError on every cycle.
--
--   New tables must ship as a NEW forward migration so they converge on every
--   database regardless of bootstrap state. This migration does that. It is a
--   no-op (CREATE IF NOT EXISTS) on fresh installs where 001 already created it.
--
-- Keep this DDL in sync with schema.sql / 001_initial_schema.sql.

CREATE TABLE IF NOT EXISTS activation_traces (
    id              BIGSERIAL PRIMARY KEY,
    query_text      TEXT,
    trace_data      JSONB NOT NULL,
    path_diversity  FLOAT NOT NULL DEFAULT 0.0,
    dead_end_count  INTEGER NOT NULL DEFAULT 0,
    hops_reached    INTEGER NOT NULL DEFAULT 0,
    total_nodes     INTEGER NOT NULL DEFAULT 0,
    created_at      TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_activation_traces_created
    ON activation_traces (created_at DESC);
