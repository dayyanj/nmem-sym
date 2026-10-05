-- Append-only ledger of terminal hypothesis verdicts.
--
-- Why this exists (Phase 0 of the hypothesis content-grounding remediation):
-- every belief-revision metric the stack reports is computed over the LIVE
-- symbol_hypotheses table, but run_retention prunes that table with
-- STATUS-ASYMMETRIC TTLs:
--
--     speculative          21d   (retention_speculative_ttl_days)
--     superseded/disputed  14d   (retention_superseded_ttl_days)
--     grounded             90d   (retention_grounded_ttl_days)
--
-- A disputed hypothesis is therefore erased 6.4x faster than a grounded one.
-- Any rate of the form grounded/(grounded+disputed) computed over the live
-- table is biased toward 1.0 by retention alone, and gets MORE biased the
-- longer the deployment runs. Observed live in a reference deployment: hit_rate_v06 = 1.000
-- ("perfect belief revision") against an honest hit_rate of 0.014.
--
-- This ledger records the verdict at the moment of transition and is never
-- pruned by run_retention, so rates computed over it are retention-neutral.
-- It is WRITE-ONLY observability: no decision anywhere reads it to choose
-- behaviour. Dropping the table degrades metrics, never cognition.
--
-- Agent-agnostic: no assumption about domain, edge vocabulary, or whether the
-- deployment has a self-model at all. Every classification column is nullable
-- and 'unknown' is a valid value.
--
-- Idempotent. Kept in sync with schema.sql.

CREATE TABLE IF NOT EXISTS symbol_hypothesis_verdicts (
    id                  BIGSERIAL PRIMARY KEY,
    hypothesis_id       BIGINT NOT NULL,
    hypothesis_type     TEXT   NOT NULL DEFAULT 'path_bridge',
    -- 'grounded' | 'disputed' | 'superseded' | 'unfalsified'
    verdict             TEXT   NOT NULL,
    surprise_level      TEXT,
    -- RESERVED, not yet written. Self-confirmation is currently reported by
    -- hypothesis.self_confirmation_stats() over the LIVE table.
    --
    -- A write-time implementation was built and deliberately REVERTED: it made
    -- this INSERT hard-depend on nmem_long_term_memory, and nmem-sym supports
    -- deployments where nmem is not co-located (see migration 009 and
    -- _healthcheck_schema_warnings). There, every ledger write would have
    -- raised, been swallowed as observability, and left the ledger silently
    -- empty forever — trading a slow, documented bias for total blindness.
    -- BOOL_OR over an all-NULL source_journal_id also yields NULL rather than
    -- FALSE, which inflated the rate by dropping externally-confirmed verdicts
    -- from the denominator.
    --
    -- The live-table rate decays as retention prunes the hypothesis rows whose
    -- journal entries identify evidence as self-derived. That is real but
    -- SLOW, and Phase 1 measures against a baseline captured at a point in
    -- time, so it does not affect the acceptance test. If it ever needs
    -- fixing, do it with a sym-local provenance marker written at dual-write
    -- time (decision D2) — never a cross-database join on the write path.
    self_confirmed      BOOLEAN,
    self_confirmed_own  BOOLEAN,
    evidence_confirming INTEGER NOT NULL DEFAULT 0,
    evidence_refuting   INTEGER NOT NULL DEFAULT 0,
    -- 'self_model' when either claim endpoint is a self_* node; 'domain' only
    -- when BOTH endpoints resolve and neither is; NULL when path_nodes is
    -- absent/malformed or an endpoint no longer resolves. Deliberately NOT a
    -- label heuristic. The rule lives in ONE place — the CASE expression in
    -- hypothesis.record_verdicts_bulk() — on purpose: a readable Python twin
    -- is the duplicate-logic trap this work removed from collect_stats.
    endpoint_class      TEXT,
    decided_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- One ledger row per hypothesis per verdict: a re-transition to the same
-- verdict must not double-count the denominator.
CREATE UNIQUE INDEX IF NOT EXISTS idx_hyp_verdicts_unique
    ON symbol_hypothesis_verdicts (hypothesis_id, verdict);

-- Supports the windowed rate queries (metrics are computed over a trailing
-- window so a long-running deployment's ancient history doesn't dominate).
CREATE INDEX IF NOT EXISTS idx_hyp_verdicts_decided
    ON symbol_hypothesis_verdicts (decided_at DESC);
