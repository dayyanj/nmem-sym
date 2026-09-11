-- 018: Ensure symbol_concerns.owner_agent exists (retrofit for the lazy-create race).
--
-- Why this migration exists (bug fix, same class as 011):
--   017 added `owner_agent` to the agency tables with `ALTER TABLE IF EXISTS …`. But
--   `symbol_concerns` is created LAZILY (concerns.py CONCERNS_TABLE_SQL, run by the
--   bridge the first time concerns are enabled), which happens AFTER migrations run at
--   SymbolGraph.connect(). So on a database where concerns had never been enabled when
--   017 ran, the table did not yet exist → 017's `ALTER … IF EXISTS` no-op'd → 017 is
--   recorded applied → and when concerns were later enabled the table was created by the
--   OLD lazy DDL, WITHOUT owner_agent. Result: an owner-scoped read of symbol_concerns
--   (metacog._read_concern_signals) fails on every call and silently returns neutral.
--
--   The lazy DDL now declares owner_agent (fixes FRESH creates), but that CREATE TABLE
--   IF NOT EXISTS cannot repair a table that already exists without the column. This
--   forward migration does — it runs on every DB that hasn't recorded 018, idempotently.
--
-- ADDITIVE + idempotent + a no-op where 017 already added the column (an existing deployment) or the
-- table is still absent (fresh DB — the lazy DDL will create it with the column later).

ALTER TABLE IF EXISTS symbol_concerns ADD COLUMN IF NOT EXISTS owner_agent TEXT;
