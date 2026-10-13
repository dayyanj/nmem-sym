-- 082: Source-monitoring S2a — a SEPARATE shadow evaluator table. OBSERVATIONAL ONLY; authorises nothing.
--
-- S0 (migration 080) records candidate overlap. S2a is the MEASUREMENT scaffold: per (claim,
-- evaluated_mode, hydrated record) it records the structural-eligibility floor result AND an adversarial
-- entailment/polarity judge panel, so we can quantify how far structure alone gets, where it over-admits,
-- and whether a model could ever be trusted as a veto. It authorises NOTHING — no recall/citation path
-- reads it; there is no reachable positive. The CHECKs deliberately EXCLUDE 'supported' AND 'attested_text'
-- (the one deterministic positive, deferred to S2b). The S0 table is untouched. See
-- nuanced-recall-S2a-build-spec.md. Content is HASHED, never stored verbatim. Also created lazily at
-- runtime by source_monitor_eval.ensure_eval_schema (this migration is schema-tracking).
--
-- The DDL between the sentinel markers below is byte-identical to the schema.sql mirror and to
-- source_monitor_eval.SOURCE_MONITOR_EVAL_SCHEMA; a parity test compares the whole delimited block.
-- >>> S2A_EVAL_DDL
CREATE TABLE IF NOT EXISTS symbol_source_monitor_eval (
    id                BIGSERIAL PRIMARY KEY,
    run_id            TEXT NOT NULL DEFAULT '',
    case_id           TEXT NOT NULL DEFAULT '',
    event_family      TEXT NOT NULL DEFAULT '',
    snapshot_ref      TEXT NOT NULL DEFAULT '',
    owner_agent       TEXT NOT NULL DEFAULT '',
    claim_hash        TEXT NOT NULL DEFAULT '',
    predicted_mode    TEXT NOT NULL DEFAULT 'unknown',
    evaluated_mode    TEXT NOT NULL DEFAULT 'unknown',
    record_table      TEXT NOT NULL DEFAULT '',
    record_row_id     BIGINT NOT NULL DEFAULT 0,
    record_hash       TEXT NOT NULL DEFAULT '',
    source_complete   BOOLEAN NOT NULL DEFAULT TRUE,
    eligible          BOOLEAN NOT NULL DEFAULT FALSE,
    rejection_reasons JSONB NOT NULL DEFAULT '[]'::jsonb,
    panel_outcome     TEXT NOT NULL DEFAULT 'not_run'
        CHECK (panel_outcome IN ('not_run','unanimous_support','refuted','abstained')),
    judge_votes       JSONB NOT NULL DEFAULT '[]'::jsonb,
    decided_label     TEXT NOT NULL
        CHECK (decided_label IN ('unavailable','ineligible','eligible','judge_refuted','judge_abstained')),
    error_class       TEXT NOT NULL DEFAULT '',
    policy_version    TEXT NOT NULL DEFAULT '',
    model_version     TEXT NOT NULL DEFAULT '',
    prompt_tokens     INTEGER,
    completion_tokens INTEGER,
    latency_ms        INTEGER NOT NULL DEFAULT 0,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_source_monitor_eval_run
    ON symbol_source_monitor_eval (run_id, owner_agent, created_at DESC);
-- Idempotent constraint install/validate: CREATE TABLE IF NOT EXISTS will NOT add the CHECKs to a
-- pre-existing compatible-but-constraint-less table, so this installs them if missing. Postgres names a
-- single column CHECK `<table>_<column>_check`, so these names match the inline CHECKs above (no dup on a
-- fresh create). A column-shape mismatch surfaces as a clear ALTER error rather than silent acceptance.
DO $$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_constraint
                 WHERE conname = 'symbol_source_monitor_eval_decided_label_check'
                   AND conrelid = 'symbol_source_monitor_eval'::regclass) THEN
    ALTER TABLE symbol_source_monitor_eval
      ADD CONSTRAINT symbol_source_monitor_eval_decided_label_check
      CHECK (decided_label IN ('unavailable','ineligible','eligible','judge_refuted','judge_abstained'));
  END IF;
  IF NOT EXISTS (SELECT 1 FROM pg_constraint
                 WHERE conname = 'symbol_source_monitor_eval_panel_outcome_check'
                   AND conrelid = 'symbol_source_monitor_eval'::regclass) THEN
    ALTER TABLE symbol_source_monitor_eval
      ADD CONSTRAINT symbol_source_monitor_eval_panel_outcome_check
      CHECK (panel_outcome IN ('not_run','unanimous_support','refuted','abstained'));
  END IF;
END $$;
-- <<< S2A_EVAL_DDL
