-- Representational self-improvement, Phase 1 — the per-turn participation ledger.
--
-- The missing link that closes the credit-assignment loop: a record of WHICH
-- surfaced edges/hypotheses were returned on a turn, so a later grounded outcome
-- can be credited back to them (LTP/LTD + somatic marker) offline in dreamstate.
--
-- Written by the bridge surfacing path (augment_search) when a host-minted
-- turn_id is supplied; outcome/outcome_source/produced_answer are stamped later
-- by record_surfacing_outcome; credited_at is set by the dreamstate credit step.
-- All behaviour is flag-gated (NMEM_SYM_SURFACING_*), so this table simply sits
-- empty until the ledger flag is enabled.
--
-- Idempotent; matches the definition kept in schema.sql for fresh manual installs.

CREATE TABLE IF NOT EXISTS symbol_surfacing_ledger (
    id              BIGSERIAL PRIMARY KEY,
    turn_id         TEXT NOT NULL,                          -- host-minted per-turn correlation id
    agent_id        TEXT NOT NULL DEFAULT '',
    surfaced_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    surface_kind    TEXT NOT NULL,                          -- 'hypothesis' | 'schema' | 'analogy' | ...
    hypothesis_ids  JSONB NOT NULL DEFAULT '[]'::jsonb,     -- surfaced symbol_hypotheses ids
    edge_ids        JSONB NOT NULL DEFAULT '[]'::jsonb,     -- concrete edges implicated (path_edges)
    node_ids        JSONB NOT NULL DEFAULT '[]'::jsonb,
    rank_scores     JSONB NOT NULL DEFAULT '{}'::jsonb,     -- id -> confidence*overlap, for rank-weighted credit
    used_ids        JSONB NOT NULL DEFAULT '[]'::jsonb,     -- subset actually used (echo-back); empty until attributed
    produced_answer TEXT NOT NULL DEFAULT '',               -- for offline post-hoc attribution
    outcome         FLOAT,                                  -- NULL until credited; +1 good / -1 bad / graded
    outcome_source  TEXT,                                   -- 'goal' | 'affect' | 'confirm' | 'prediction'
    credited_at     TIMESTAMPTZ,
    metadata        JSONB NOT NULL DEFAULT '{}'::jsonb
);
CREATE INDEX IF NOT EXISTS ix_surf_ledger_turn ON symbol_surfacing_ledger (turn_id);
-- Fast scan for the dreamstate credit step: rows with a resolved outcome not yet credited.
CREATE INDEX IF NOT EXISTS ix_surf_ledger_uncred ON symbol_surfacing_ledger (credited_at) WHERE credited_at IS NULL;
-- 24h fallback join key (agent + recency) for outcomes without a matched turn_id.
CREATE INDEX IF NOT EXISTS ix_surf_ledger_agent_time ON symbol_surfacing_ledger (agent_id, surfaced_at DESC);
