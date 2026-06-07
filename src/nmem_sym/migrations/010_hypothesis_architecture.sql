-- 0.6.0 Stage A: extend symbol_hypotheses for the new hypothesis architecture.
--
-- Adds the storage shape for everything the 0.6.0 release needs:
--
--   - hypothesis_type             which generator produced it
--                                 ('path_bridge' | 'abductive' | 'mechanistic'
--                                  | 'counterfactual' | 'exception'
--                                  | 'analogical_completion')
--   - test_predicate              structured JSONB form of the LLM-emitted
--                                 test the watcher will use to confirm/refute
--                                 ({"kind": "...", "anchors": [...],
--                                   "watch_for": "...", "polarity": "...",
--                                   "ltm_query_hint": "..."})
--   - evidence_score              accumulated belief strength
--                                 (= confirming - 0.5 × refuting)
--   - evidence_confirming         count of LTM/edge rows supporting the
--                                 hypothesis
--   - evidence_refuting           count of rows refuting (used with the
--                                 0.5.4 metadata.supports=false filter)
--   - competes_with               JSONB array of hypothesis IDs covering
--                                 the same path_nodes (Jaccard > 0.7) with
--                                 the same hypothesis_type
--   - superseded_by               winner-takes-all linkback after one of
--                                 the competing hypotheses is grounded
--   - journal_entry_id            id of the corresponding nmem journal
--                                 entry written via the dual-write helper
--                                 (NULL when no memory bridge is wired)
--   - journal_consolidation_tier  refreshed from nmem each cycle via
--                                 Memory.get_entry_tier() — drives
--                                 importance-aware TTL (Q4 user lock)
--   - surprise_source             JSONB recording what surprise event
--                                 spawned this hypothesis (for the
--                                 abductive lineage chain)
--
-- All additive. NULL-able with sensible defaults so the migration is fast
-- on existing tables. The `'speculative' | 'grounded' | 'disputed' |
-- 'archived'` status set picks up a new value `'superseded'` from item F;
-- no CHECK constraint to update (the column is just TEXT).
--
-- Idempotent — every ADD COLUMN uses IF NOT EXISTS, every index uses
-- IF NOT EXISTS. Safe to re-apply on a deployment that already ran a
-- partial 0.6.0 (which we don't expect, but the discipline is cheap).

ALTER TABLE symbol_hypotheses
    ADD COLUMN IF NOT EXISTS hypothesis_type            TEXT  NOT NULL DEFAULT 'path_bridge',
    ADD COLUMN IF NOT EXISTS test_predicate             JSONB,
    ADD COLUMN IF NOT EXISTS evidence_score             FLOAT NOT NULL DEFAULT 0.0,
    ADD COLUMN IF NOT EXISTS evidence_confirming        INT   NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS evidence_refuting          INT   NOT NULL DEFAULT 0,
    -- evidence_ids: set of LTM/edge IDs already counted as evidence for
    -- this hypothesis. Used by the watcher to deduplicate across cycles
    -- so the same matching row can't be re-counted toward the threshold
    -- on every dreamstate pass. Codex P1 (Stage B): without this, the
    -- multi-evidence threshold was satisfiable by counting one
    -- observation N times across N cycles, defeating the entire point
    -- of the user-locked N=3 default.
    ADD COLUMN IF NOT EXISTS evidence_ids               JSONB NOT NULL DEFAULT '[]'::jsonb,
    ADD COLUMN IF NOT EXISTS competes_with              JSONB,
    ADD COLUMN IF NOT EXISTS superseded_by              BIGINT,
    ADD COLUMN IF NOT EXISTS journal_entry_id           BIGINT,
    ADD COLUMN IF NOT EXISTS journal_consolidation_tier TEXT,
    ADD COLUMN IF NOT EXISTS surprise_source            JSONB;

-- FK to self for the supersession linkback. Added as a constraint rather
-- than inline on the column so the ADD COLUMN IF NOT EXISTS stays
-- idempotent. Uses DO block so re-applying the migration is a no-op.
DO $fk$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM information_schema.table_constraints
        WHERE table_name = 'symbol_hypotheses'
          AND constraint_name = 'symbol_hypotheses_superseded_by_fkey'
    ) THEN
        ALTER TABLE symbol_hypotheses
            ADD CONSTRAINT symbol_hypotheses_superseded_by_fkey
            FOREIGN KEY (superseded_by) REFERENCES symbol_hypotheses(id)
            ON DELETE SET NULL;
    END IF;
END;
$fk$;

-- Indexes the cognitive layer will actually use:
--
--   idx_hypotheses_type_status      — Stage F's by-type stat queries and
--                                     the abductive generator's "do I
--                                     already have an abductive for this
--                                     surprise?" dedupe lookup
--   idx_hypotheses_journal_entry    — bridge tier-refresh joins
--                                     symbol_hypotheses to nmem journal
--                                     entries via journal_entry_id;
--                                     partial because most rows pre-0.6.0
--                                     don't have a journal entry
--   idx_hypotheses_superseded_by    — supersession reverse-lookup
--                                     ("what did this hypothesis beat?")
--                                     partial because most rows won't be
--                                     supersessions

CREATE INDEX IF NOT EXISTS idx_hypotheses_type_status
    ON symbol_hypotheses (hypothesis_type, status);

CREATE INDEX IF NOT EXISTS idx_hypotheses_journal_entry
    ON symbol_hypotheses (journal_entry_id)
    WHERE journal_entry_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_hypotheses_superseded_by
    ON symbol_hypotheses (superseded_by)
    WHERE superseded_by IS NOT NULL;
