-- Relational self, Step 0 — the interaction-event contract.
--
-- The durable, append-only source of *relationship* evidence. codex review of
-- _design/relational-self-design.md (§4-bis) established that NONE of the existing
-- traces (symbol_episodes, symbol_surfacing_ledger, recipients, dossiers) carry the
-- (owner, counterpart, role, domain, outcome) tuple the RelationalConsolidator needs.
-- This table is that tuple.
--
-- "Interaction" is deliberately GENERAL: the counterpart is any entity in the world,
-- not just a person/agent. counterpart_type mirrors (and extends) symbol_nodes.node_type
-- so a relationship can accrue toward an object, a tool/system, a business object, an
-- artifact, a task-domain, a place, or a concept — the ecological self, not just the
-- social self.
--
-- Design guarantees baked into the schema:
--   * IDEMPOTENCY — event_id is unique; re-emitting the same distinct outcome is a no-op
--     (ON CONFLICT DO NOTHING). Execution frequency never inflates belief strength.
--   * EXACTLY-ONCE CONSUMPTION — consumed_at is set by the (future) consolidator; the
--     unconsumed partial index is its scan. A relational checkpoint independent of the
--     surfacing-credit marker.
--   * IDENTITY LINK — counterpart_ref is the stable external identity; counterpart_node_id
--     is the explicit link to the graph node once resolved (closes the dossier<->graph gap).
--   * OWNER SCOPE — owner_agent says whose relational self this feeds (hive-safe).
--
-- Flag-gated (NMEM_SYM_RELATIONAL_SELF_ENABLED); the table simply sits empty until a
-- producer writes. Idempotent; matches the definition kept in schema.sql.

CREATE TABLE IF NOT EXISTS symbol_interaction_events (
    id                  BIGSERIAL PRIMARY KEY,
    event_id            TEXT NOT NULL,                          -- unique per DISTINCT outcome (idempotency key)
    owner_agent         TEXT NOT NULL DEFAULT '',               -- whose relational self this feeds
    counterpart_ref     TEXT NOT NULL,                          -- stable external identity of the OTHER
                                                                --   (agent id, entity key, tool name, domain, artifact path…)
    counterpart_type    TEXT NOT NULL DEFAULT 'entity',         -- agent | person | object | tool | system
                                                                --   | domain | artifact | place | concept | entity
    counterpart_node_id BIGINT,                                 -- explicit link to symbol_nodes.id when resolved (soft link; NULL until linked)
    role                TEXT NOT NULL DEFAULT '',               -- self's role in the episode:
                                                                --   actor | beneficiary | approver_of_self | requestor | peer | steward | operator …
    outcome             TEXT NOT NULL DEFAULT '',               -- fulfilled | approved | corrected | rejected
                                                                --   | relied_on | succeeded | failed | advanced | resolved …
    domain              TEXT NOT NULL DEFAULT '',               -- scopes the relationship (outreach | engineering | content …)
    valence             FLOAT NOT NULL DEFAULT 0.0,             -- signed [-1,1]; feeds the somatic marker downstream
    weight              FLOAT NOT NULL DEFAULT 1.0,             -- salience/importance of this event
    occurred_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    source_kind         TEXT NOT NULL DEFAULT '',               -- producer: 'episode' | 'ledger' | 'requestor' | 'host:approval' …
    source_ref          JSONB NOT NULL DEFAULT '{}'::jsonb,     -- provenance back to the producing row/signal
    consumed_at         TIMESTAMPTZ,                            -- set exactly-once when the consolidator folds it in
    metadata            JSONB NOT NULL DEFAULT '{}'::jsonb
);

-- Idempotency: one row per distinct outcome. Re-emitting the same event_id is a no-op.
CREATE UNIQUE INDEX IF NOT EXISTS ux_interaction_events_event_id
    ON symbol_interaction_events (event_id);
-- Consolidator scan: unconsumed events for an owner, oldest first.
CREATE INDEX IF NOT EXISTS ix_interaction_events_unconsumed
    ON symbol_interaction_events (owner_agent, occurred_at) WHERE consumed_at IS NULL;
-- Relationship lookups: all events between owner and a counterpart, per domain.
CREATE INDEX IF NOT EXISTS ix_interaction_events_pair
    ON symbol_interaction_events (owner_agent, counterpart_ref, domain);
