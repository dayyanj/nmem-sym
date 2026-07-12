-- Open-vocabulary edge type capture + manual promotion.
--
-- Before this migration: any edge label the LLM proposes outside the configured
-- canonical set is logged to stderr at extract.py:199 and the triple is dropped.
-- The data needed to evolve the taxonomy is thrown away.
--
-- Two tables:
--   symbol_edge_type_proposals — rejected triples kept verbatim, replay-able.
--   symbol_canonical_edge_types — promoted labels, scoped per domain, persistent.
--
-- See .dev-notes/triple-extractor-findings.md for the full motivation.

-- ============================================================
-- PROPOSALS: rejected triples held for review/promotion
-- ============================================================
CREATE TABLE IF NOT EXISTS symbol_edge_type_proposals (
    id              BIGSERIAL PRIMARY KEY,

    proposed_label  TEXT NOT NULL,                  -- the edge_type the LLM tried to use
    domain          TEXT NOT NULL DEFAULT '',       -- '' = caller passed no domain (UNIQUE treats NULL != NULL, so we use '' for dedup)
    source_ltm_id   BIGINT,                         -- nmem entry that produced it

    -- Full triple kept so promotion can replay without a fresh LLM call.
    -- Shape: {subject:{label,type}, object:{label,type}, confidence, conditions, mechanism, causal_strength}
    triple_data     JSONB NOT NULL,

    promoted_to     TEXT,                           -- canonical label this was promoted as (NULL = pending)
    promoted_at     TIMESTAMPTZ,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    -- Re-extracting the same LTM entry shouldn't double-record the same proposal.
    CONSTRAINT uniq_proposal UNIQUE (domain, proposed_label, source_ltm_id)
);

CREATE INDEX IF NOT EXISTS idx_proposals_label_domain
    ON symbol_edge_type_proposals (proposed_label, domain);
CREATE INDEX IF NOT EXISTS idx_proposals_created
    ON symbol_edge_type_proposals (created_at);
CREATE INDEX IF NOT EXISTS idx_proposals_promoted
    ON symbol_edge_type_proposals (promoted_to)
    WHERE promoted_to IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_proposals_pending
    ON symbol_edge_type_proposals (domain, proposed_label)
    WHERE promoted_to IS NULL;


-- ============================================================
-- CANONICAL EDGE TYPES: persistent per-domain promotion target
-- ============================================================
CREATE TABLE IF NOT EXISTS symbol_canonical_edge_types (
    domain          TEXT NOT NULL,                  -- '' means promotion applies when caller passes no domain
    label           TEXT NOT NULL,
    promoted_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    promoted_from   TEXT,                           -- original proposed label if --as renamed it
    PRIMARY KEY (domain, label)
);

CREATE INDEX IF NOT EXISTS idx_canonical_domain
    ON symbol_canonical_edge_types (domain);
