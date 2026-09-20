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
-- longer the deployment runs. Observed live on Michelle: hit_rate_v06 = 1.000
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
    -- Was the verdict reached on the agent's OWN prior output? Resolved via
    -- nmem_long_term_memory.source_journal_id -> symbol_hypotheses.journal_entry_id,
    -- NOT a content-prefix match (that is host-format-specific). NULL = could
    -- not be determined on this deployment.
    self_confirmed      BOOLEAN,
    -- TRUE only when the evidence traces to THIS hypothesis's own journal entry.
    self_confirmed_own  BOOLEAN,
    evidence_confirming INTEGER NOT NULL DEFAULT 0,
    evidence_refuting   INTEGER NOT NULL DEFAULT 0,
    -- 'self_model' when either claim endpoint is a self_* node; 'domain' when
    -- neither is; NULL when endpoints are unresolvable. Deliberately NOT a
    -- label heuristic — see hypothesis.classify_endpoints().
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
