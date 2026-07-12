-- Guarantee symbol_edges.somatic_marker exists on every deployment.
--
-- Background: the column was added to symbol_edges during the somatic-
-- marker feature work, but as an `ALTER TABLE ... ADD COLUMN IF NOT
-- EXISTS` inside the existing 001_initial_schema.sql (line ~315) rather
-- than as a separate numbered migration. The migration runner's
-- bootstrap step marks 001 as applied if existing tables match, so
-- databases bootstrapped before that ALTER was added to 001 never
-- received the column. Activation queries that SELECT e.somatic_marker
-- (activation.py:135, 153) then fail with UndefinedColumn.
--
-- Same shape as the 0.4.1 activation_traces fix. Caught by codex peer
-- review against 0.5.0 (P1: "Add a migration before selecting
-- somatic_marker"). See .dev-notes/0.5.0-implementation-plan.md.
--
-- Idempotent: ADD COLUMN IF NOT EXISTS is a no-op on databases that
-- already received the column via 001's in-place ALTER. Safe on any
-- state.

ALTER TABLE symbol_edges
    ADD COLUMN IF NOT EXISTS somatic_marker FLOAT NOT NULL DEFAULT 0.0;
