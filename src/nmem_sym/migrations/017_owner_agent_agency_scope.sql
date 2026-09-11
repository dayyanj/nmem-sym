-- Path B / B-i — agency scoping: `owner_agent` on the nmem-sym AGENCY tables.
--
-- The symbol GRAPH (nodes / edges / hypotheses / procedures) is a shared world-model;
-- AGENCY (goals / concerns / pending_utterances / obligations / requestors / episodes) is
-- PER-AGENT. `owner_agent` = the agent that owns this agency row.
--
-- **ADDITIVE + default-off.** `owner_agent` is nullable; NULL = shared/legacy = today's
-- unscoped behavior. Nothing reads or writes it until the `SymbolBridge(agent_id=…)` seam
-- (nmem-sym) and the `SymbolGoalStore(owner_agent=…)` filter (agent_core) start passing it.
-- So this migration is byte-identical for any existing deployment (host application, frozen agents, and live agents) until
-- a process opts into a shared-world HiveConfig.
--
-- Design: nmem/docs/path-b-hive-scoping-design.md §3. Pairs 1:1 with the agent_core
-- SymbolGoalStore owner filter + owner-scoped recover_orphaned (§10.1/§10.2 — lands together).
--
-- DEFENSIVE: agency tables are feature-gated, so a given DB may not have all of them.
-- `ALTER TABLE IF EXISTS … ADD COLUMN IF NOT EXISTS` makes this idempotent and a no-op on
-- any absent table (e.g. some deployments today have no symbol_pending_utterances).

ALTER TABLE IF EXISTS symbol_goals              ADD COLUMN IF NOT EXISTS owner_agent TEXT;
ALTER TABLE IF EXISTS symbol_concerns           ADD COLUMN IF NOT EXISTS owner_agent TEXT;
ALTER TABLE IF EXISTS symbol_pending_utterances ADD COLUMN IF NOT EXISTS owner_agent TEXT;
ALTER TABLE IF EXISTS symbol_obligations        ADD COLUMN IF NOT EXISTS owner_agent TEXT;
ALTER TABLE IF EXISTS symbol_requestors         ADD COLUMN IF NOT EXISTS owner_agent TEXT;
ALTER TABLE IF EXISTS symbol_episodes           ADD COLUMN IF NOT EXISTS owner_agent TEXT;

-- Hot path: `get_actionable_goals` scopes by (owner_agent, status). Partial index mirrors
-- the actionable-status set (matches idx_goals_status). symbol_goals is a core table (001),
-- present in every nmem-sym DB, so this CREATE INDEX needs no existence guard.
CREATE INDEX IF NOT EXISTS idx_goals_owner_status
    ON symbol_goals (owner_agent, status)
    WHERE status IN ('pending', 'active', 'decomposed', 'pursuing');
