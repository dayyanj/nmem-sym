-- 036: symbol_concerns identity → composite (owner_agent, key)  [T055]
--
-- Why this migration exists (owner-scope write≠read/prune split):
--   symbol_concerns was born `PRIMARY KEY (key)` alone while `concern_key()` carries no owner
--   component. On a shared/hive graph two agents that form the same concern (same drive +
--   target) produce the SAME key, so:
--     * the persistence flush's `ON CONFLICT (key) DO UPDATE … owner_agent = EXCLUDED…`
--       reassigned the existing row to whichever agent wrote last (last-writer-wins), and
--     * the concern load/prune ran globally (`SELECT/DELETE … WHERE key = ANY(...)`), so one
--       agent's flush or boot could wipe or adopt every other agent's concerns.
--   Moving the identity to (owner_agent, key) lets each owner keep its own concern under the
--   same logical key. The bridge's load/flush/prune are owner-scoped in the same change, and
--   the flush's ON CONFLICT target becomes (owner_agent, key).
--
-- This mirrors the idempotent block embedded in concerns.py CONCERNS_TABLE_SQL (which runs on
-- the lazy concern-load path), so the swap applies whether or not the migration runner reaches
-- this file first — both are guarded and converge.
--
-- Idempotent + self-contained: backfill the legacy nullable owner to '' (a PK column can't be
-- NULL — the isolated boot-time fold separately migrates ''→effective_owner), then swap the PK
-- only while it is still the single-column form. A no-op on a fresh/absent table (nothing to
-- alter) and on an already-migrated table (PK is already 2-column).

-- Resolve the relation via to_regclass so the existence check AND the constraint introspection
-- are scoped to the connection's search_path — never a same-named symbol_concerns in another
-- schema (which would otherwise make the unqualified UPDATE hit a nonexistent local table and
-- abort startup, or inspect a different table's primary key).
DO $$
DECLARE rel regclass := to_regclass('symbol_concerns'); pk_name text; pk_cols int;
BEGIN
    IF rel IS NULL THEN
        RETURN;  -- absent in search_path; lazy DDL will create it composite later
    END IF;

    EXECUTE format('UPDATE %s SET owner_agent = '''' WHERE owner_agent IS NULL', rel);

    SELECT c.conname, array_length(c.conkey, 1) INTO pk_name, pk_cols
    FROM pg_constraint c WHERE c.conrelid = rel AND c.contype = 'p';

    IF pk_name IS NULL THEN
        EXECUTE format('ALTER TABLE %s ADD PRIMARY KEY (owner_agent, key)', rel);
    ELSIF pk_cols = 1 THEN
        EXECUTE format('ALTER TABLE %s DROP CONSTRAINT %I', rel, pk_name);
        EXECUTE format('ALTER TABLE %s ADD PRIMARY KEY (owner_agent, key)', rel);
    END IF;
END $$;
