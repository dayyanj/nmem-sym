-- 080: Source-monitoring shadow (nuanced recall, Stage S0 — EVIDENCE-COLLECTION ONLY).
--
-- Source-monitoring distinguishes "there is a record that I said/did this on a specific occasion"
-- from "this merely resembles things in a store I can read". S0 ships evidence COLLECTION only: it
-- records, per observed claim, which owned occasion rows lexically overlap it and the honest verdict
-- (candidate_only | no_match | unavailable). It NEVER asserts an occasion — a reachable `supported`
-- (which would license a citation) is deferred to the S2 predicate+polarity contract, because the
-- occasion stores carry no polarity/proposition fields (see nuanced-recall-S0-build-spec.md).
--
-- This table is OBSERVATIONAL and offline/harness-driven in S0 (no live host hook, flag
-- NMEM_SYM_SOURCE_MONITORING default off). Content is HASHED, never stored verbatim. Also created
-- lazily at runtime by source_monitor.ensure_schema (this migration is schema-tracking).
CREATE TABLE IF NOT EXISTS symbol_source_monitor_shadow (
    id              BIGSERIAL PRIMARY KEY,
    owner_agent     TEXT NOT NULL DEFAULT '',
    claim_hash      TEXT NOT NULL DEFAULT '',     -- sha256(claim)[:32]; never the raw claim text
    evidence_status TEXT NOT NULL                 -- candidate_only | no_match | unavailable (NEVER supported in S0)
        CHECK (evidence_status IN ('candidate_only','no_match','unavailable')),
    candidates      JSONB NOT NULL DEFAULT '[]'::jsonb,   -- [{table,row_id,occurred_at,rejection}]
    coverage        JSONB NOT NULL DEFAULT '{}'::jsonb,   -- {sources_queried,sources_unavailable,truncated}
    reason          TEXT NOT NULL DEFAULT '',
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_source_monitor_owner_created
    ON symbol_source_monitor_shadow (owner_agent, created_at DESC);
