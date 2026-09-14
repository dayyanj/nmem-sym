-- Scoped competence: organic graph-anchored scope (replaces the venture/domain registry).
--
-- Migration 026 created self_capability_scoped keyed (agent_id, venture, domain, capability) where
-- venture came from a hand-maintained NMEM_SYM_METACOG_SCOPE_VENTURES config list. That is a concept
-- leak (business term in an agent-agnostic lib), pins domain='general', and is anti-philosophical: the
-- graph LEARNS its world everywhere else. This migration re-keys scoped competence to the LEARNED node
-- a goal is about — symbol_nodes.id (the stable identity across consolidation; label drifts) — so
-- competence follows the agent's own emergent world structure and CONSOLIDATES when the graph merges
-- two nodes it decides are the same thing (cluster.merge_nodes → capability.merge_scoped_capability).
--
-- Changes vs 026:
--   * key (agent_id, venture, domain, capability) → (agent_id, scope_node_id, capability)
--   * store ADDITIVE sum_task_success (mean derived on read) instead of a running mean_task_success,
--     so two rows merge exactly / order-insensitively on a node merge.
--
-- The old venture/domain rows cannot map to node ids (venture strings ≠ node identities) and are early
-- + noisy, so this RESETS the table. The DROP is GUARDED to the OLD schema (a `venture` column) so a
-- replay never wipes already-migrated node-scoped data — safe to re-run. Kept in sync with
-- capability.py SELF_CAPABILITY_SCOPED_TABLE_SQL and schema.sql. Coarse self_capability_stats is
-- unchanged (its capability=action_type keys never merge, so a running mean is fine there).

DO $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = current_schema()
          AND table_name = 'self_capability_scoped'
          AND column_name = 'venture'
    ) THEN
        DROP TABLE self_capability_scoped;   -- old venture/domain schema present → reset it
    END IF;
END $$;

CREATE TABLE IF NOT EXISTS self_capability_scoped (
    id                BIGSERIAL PRIMARY KEY,
    agent_id          TEXT NOT NULL DEFAULT '',
    scope_node_id     BIGINT NOT NULL,             -- the learned symbol_nodes.id the goal is about
    scope_label       TEXT NOT NULL DEFAULT '',    -- node normalized_label at write time (debug; may drift)
    capability        TEXT NOT NULL DEFAULT '',    -- action_type; '' = node-level aggregate
    success_count     INT NOT NULL DEFAULT 0,
    failure_count     INT NOT NULL DEFAULT 0,
    sample_size       INT NOT NULL DEFAULT 0,
    sum_task_success  FLOAT NOT NULL DEFAULT 0.0,  -- ADDITIVE sufficient stat; mean = sum/sample_size
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (agent_id, scope_node_id, capability)
);
CREATE INDEX IF NOT EXISTS idx_self_capability_scoped_node ON self_capability_scoped (scope_node_id);
