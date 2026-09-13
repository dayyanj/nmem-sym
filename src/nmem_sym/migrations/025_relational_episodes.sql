-- Relational self — distinct-instance episode ledger (design §13.5).
--
-- Episode grounding (relational_ground_episodes) requires that a belief has been
-- evidenced on ≥N distinct OCCASIONS, not merely by ≥N events. Until now episode_count
-- was accumulated additively per consolidation batch. That is correct for producers that
-- emit one event per instance (surfacing, approval, social, delegation) — but WRONG for a
-- producer whose single instance emits several lifecycle events across DIFFERENT batches
-- (an obligation: imposed → missed → fulfilled). Each batch re-counted the same instance,
-- inflating episode_count and falsely grounding the belief on one obligation.
--
-- This table durably records one row per DISTINCT (belief, instance-turn). The consolidator
-- inserts each batch's turn_ids idempotently (ON CONFLICT DO NOTHING) and derives
-- episode_count as the cross-batch distinct count — so a multi-event instance counts once,
-- regardless of how its events are split across batches. Single-event producers are
-- unaffected (one instance = one turn_id = one episode, as before).
--
-- Idempotent. Kept in sync with schema.sql and relational_consolidator.RELATIONAL_EPISODES_TABLE_SQL.

CREATE TABLE IF NOT EXISTS symbol_relational_episodes (
    owner_agent     TEXT NOT NULL,
    counterpart_ref TEXT NOT NULL,
    relation        TEXT NOT NULL,
    domain          TEXT NOT NULL DEFAULT '',
    turn_id         TEXT NOT NULL,
    first_seen      TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    PRIMARY KEY (owner_agent, counterpart_ref, relation, domain, turn_id)
);
