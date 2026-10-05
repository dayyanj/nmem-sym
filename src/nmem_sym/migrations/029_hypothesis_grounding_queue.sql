-- Fair-rotation grounding queue for symbol_hypotheses.
--
-- Bug (observed live in a reference deployment, 2026-09-14): auto_ground_hypotheses fetched
-- pending work with `ORDER BY created_at ASC LIMIT 100`, always taking the
-- OLDEST 100 speculative rows in the 24–168h window. When those oldest rows
-- have no matching evidence they never transition (they stay 'speculative')
-- and don't leave the window until the 168h TTL passes — so every cycle
-- re-checked the SAME dead batch, logged "100 checked, 100 no-evidence", and
-- NEVER advanced to newer hypotheses. In a reference deployment this wedged the grounder on
-- a 27-minute batch from 09-11: the newest hypothesis it had ever examined was
-- id 264 while 974 in-window rows (up to id 1036) had never been looked at.
--
-- Fix: `last_grounding_check_at` records when the watcher last examined a row.
-- The periodic sweep now orders by this column (NULLS FIRST, then created_at)
-- so never-checked rows drain first and no single batch can re-wedge the head.
-- The watcher stamps every row it pulls each pass, evidence or not.
--
-- NULL = never examined (all pre-migration rows read as "check me first",
-- which is correct — the backlog has never been fairly swept).
--
-- Idempotent. Kept in sync with schema.sql.

ALTER TABLE symbol_hypotheses
    ADD COLUMN IF NOT EXISTS last_grounding_check_at TIMESTAMPTZ;

-- Supports the sweep's `WHERE status='speculative' ... ORDER BY
-- last_grounding_check_at ASC NULLS FIRST, created_at ASC`. Partial on the
-- only status the sweep reads so the index stays small.
CREATE INDEX IF NOT EXISTS idx_hypotheses_grounding_queue
    ON symbol_hypotheses (last_grounding_check_at ASC NULLS FIRST, created_at ASC)
    WHERE status = 'speculative';
