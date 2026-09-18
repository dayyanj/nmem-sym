-- Companion social drive — durable per-person relational state (Companion C1).
--
-- See _design/design/companion-social-drive.md §5. A Relationship is the companion analog of
-- recipients.Recipient (in-memory interests / can_answer / can_do): where a recipient is a
-- transient routing target, a Relationship is DURABLE relational state keyed per person — losing
-- it across a restart would mean forgetting who you know, a real regression. Unlike the business
-- comms task_id->origin in-memory map, this is persisted.
--
-- Gated on NMEM_SYM_COMPANION_MODE (the opt-in companion lane); the table sits empty until the
-- companion lane writes. C1 lands the model + persistence + the temperament snapshot; the fields
-- whose behaviours arrive later carry defaults now (contact_cadence / reciprocation_ewma / cost →
-- C3; open_threads → C2; intimacy_level → C4). emotional_tone is deliberately ABSENT (attunement
-- is deferred past v1 — no dead column; it lands with the emotion subsystem).
--
-- Idempotent (CREATE TABLE/INDEX IF NOT EXISTS). Kept in sync with schema.sql and the runtime
-- constant relationships.RELATIONSHIPS_TABLE_SQL (triple-redundant, per the package convention so
-- the feature works whether or not the migration runner ran).

CREATE TABLE IF NOT EXISTS symbol_relationships (
    id                   BIGSERIAL PRIMARY KEY,
    owner_agent          TEXT NOT NULL DEFAULT '',
    person_ref           TEXT NOT NULL,
    last_contact_at      TIMESTAMP WITH TIME ZONE,
    last_reciprocated_at TIMESTAMP WITH TIME ZONE,
    contact_cadence      FLOAT NOT NULL DEFAULT 0.0,
    reciprocation_ewma   FLOAT NOT NULL DEFAULT 0.0,
    open_threads         JSONB NOT NULL DEFAULT '[]'::jsonb,
    intimacy_level       FLOAT NOT NULL DEFAULT 0.0,
    contact_cost         FLOAT NOT NULL DEFAULT 0.0,
    contact_cost_at      TIMESTAMP WITH TIME ZONE,
    temperament          JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at           TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    updated_at           TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    metadata             JSONB NOT NULL DEFAULT '{}'::jsonb
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_relationships_identity
    ON symbol_relationships (owner_agent, person_ref);
