-- Make the node dedup unique index PARTIAL: (normalized_label, node_type)
-- WHERE NOT archived.
--
-- Two reasons (docs/investigation-dedup-analogy-waste.md, Fix A):
--
--  1. Latent bug: the old global unique index included archived rows, so a
--     re-mention of a label that was previously merged-away matched the
--     ARCHIVED row via upsert_node's ON CONFLICT and did DO UPDATE on it
--     (bumping groundedness) without unarchiving — the mention never reached
--     the active graph. Excluding archived rows makes such a re-mention create
--     a fresh active node instead.
--
--  2. normalize_label v2 backfill: recomputing a surviving node's
--     normalized_label to its v2 key can collide with a stale archived key
--     (measured: 65 such collisions). A partial index lets archived rows keep
--     their old keys without blocking active survivors.
--
-- MUST deploy together with the code change that adds `WHERE NOT archived` to
-- the ON CONFLICT clauses in graph.upsert_node and self_model — a partial
-- unique index only serves as an ON CONFLICT arbiter when the statement
-- repeats its predicate. Idempotent; matches schema.sql for fresh installs.

CREATE UNIQUE INDEX IF NOT EXISTS idx_symbol_nodes_unique_active
    ON symbol_nodes (normalized_label, node_type) WHERE NOT archived;

DROP INDEX IF EXISTS idx_symbol_nodes_unique;
