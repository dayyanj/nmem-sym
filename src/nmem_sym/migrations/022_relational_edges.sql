-- Relational self, Step 2 — the belief store (design §13).
--
-- The RelationalConsolidator turns granular interaction-events (evidence) into
-- durable relationship beliefs. This is a DEDICATED table, NOT symbol_edges: it is
-- quarantined by construction (no activation/formatting/Hebbian path touches it,
-- so the relational self is not surfaced until a deliberate later step), and it
-- carries the (owner, counterpart, relation, domain) identity that symbol_edges'
-- (source_id,target_id,edge_type) key cannot. Written ONLY by the consolidator.
--
-- Strength/valence are DERIVED on read from additive sufficient statistics
-- (evidence_mass = Σ event weight; sum_weighted_valence = Σ weight·valence), so the
-- belief is independent of how events were batched (codex design review #2, #3).
-- Current-state materialization; full history stays in symbol_interaction_events.
--
-- Idempotent. Kept in sync with schema.sql.

CREATE TABLE IF NOT EXISTS symbol_relational_edges (
    id                   BIGSERIAL PRIMARY KEY,
    -- identity key — all NOT NULL so UNIQUE cannot be bypassed by a NULL:
    owner_agent          TEXT NOT NULL,              -- the SELF (subject)
    counterpart_ref      TEXT NOT NULL,              -- 'symbol_node:{id}' | agent | tool | domain …
    relation             TEXT NOT NULL,              -- self_engages | self_accountable_to | …
    domain               TEXT NOT NULL DEFAULT '',   -- '' until the shared domain taxonomy
    -- attributes (resolved with explicit conflict rules; NOT part of the key):
    counterpart_node_id  BIGINT,                     -- graph link (= symbol_nodes.id) when applicable
    counterpart_type     TEXT NOT NULL DEFAULT 'entity',
    -- additive sufficient statistics (order/batch-insensitive):
    event_count          INTEGER NOT NULL DEFAULT 0, -- total events folded
    episode_count        INTEGER NOT NULL DEFAULT 0, -- DISTINCT turns (repetition)
    evidence_mass        DOUBLE PRECISION NOT NULL DEFAULT 0, -- Σ event weight
    sum_weighted_valence DOUBLE PRECISION NOT NULL DEFAULT 0, -- Σ (weight × valence)
    status               TEXT NOT NULL DEFAULT 'speculative', -- 'grounded' once episodes≥E AND mass≥M
    first_seen           TIMESTAMPTZ,                -- MIN(event occurred_at)
    last_reinforced      TIMESTAMPTZ,                -- MAX(event occurred_at)
    valid_until          TIMESTAMPTZ,                -- decay/expiry (NULL = current); sweep is a later step
    derivation_version   INTEGER NOT NULL DEFAULT 1,
    source_kinds         JSONB NOT NULL DEFAULT '[]'::jsonb,
    metadata             JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE UNIQUE INDEX IF NOT EXISTS ux_relational_edges_identity
    ON symbol_relational_edges (owner_agent, counterpart_ref, relation, domain);
-- Owner's current relational self, grounded first, strongest first.
CREATE INDEX IF NOT EXISTS ix_relational_edges_owner
    ON symbol_relational_edges (owner_agent, status, evidence_mass DESC);
-- Reverse lookup: everything related to a given graph node.
CREATE INDEX IF NOT EXISTS ix_relational_edges_node
    ON symbol_relational_edges (counterpart_node_id) WHERE counterpart_node_id IS NOT NULL;
