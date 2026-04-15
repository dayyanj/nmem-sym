-- Symbolic Cognition: Symbol Graph Schema
-- PostgreSQL + pgvector
--
-- Design: Two tables (nodes + edges) with boolean archive flag.
-- Separate archive table rejected — simpler to filter with partial index.

-- Enable pgvector if not already enabled
CREATE EXTENSION IF NOT EXISTS vector;

-- ============================================================
-- NODES: Symbols extracted from nmem memory entries
-- ============================================================
CREATE TABLE IF NOT EXISTS symbol_nodes (
    id              BIGSERIAL PRIMARY KEY,

    -- Identity
    label           TEXT NOT NULL,                  -- canonical form: "metformin", "Patient Tom", "Type 2 Diabetes"
    node_type       TEXT NOT NULL DEFAULT 'entity', -- entity | concept | event | property | agent | temporal
    normalized_label TEXT NOT NULL,                 -- lowercase, stripped — for dedup/merge

    -- Embedding for vector similarity search
    embedding       vector(384),                    -- same model as nmem (all-MiniLM-L6-v2)

    -- Provenance: which nmem entries support this node
    groundedness    INTEGER NOT NULL DEFAULT 0,     -- count of source memory entries
    source_ids      JSONB NOT NULL DEFAULT '[]',    -- [{tier, id}] references to nmem entries

    -- Activation dynamics
    salience        FLOAT NOT NULL DEFAULT 1.0,     -- decays over time, boosted on access
    activation_count INTEGER NOT NULL DEFAULT 0,    -- total times activated in queries
    last_activated  TIMESTAMPTZ,                    -- for recency weighting
    firing_threshold FLOAT NOT NULL DEFAULT 0.3,    -- auto-scaled by degree (hub nodes get higher)

    -- Lifecycle
    archived        BOOLEAN NOT NULL DEFAULT FALSE, -- faded but reachable via deep traversal
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    -- Metadata (extensible)
    metadata        JSONB NOT NULL DEFAULT '{}'     -- domain-specific attributes, aliases, SNOMED codes, etc.
);

-- Indexes
CREATE INDEX IF NOT EXISTS idx_symbol_nodes_label ON symbol_nodes (normalized_label);
CREATE INDEX IF NOT EXISTS idx_symbol_nodes_type ON symbol_nodes (node_type);
CREATE INDEX IF NOT EXISTS idx_symbol_nodes_salience ON symbol_nodes (salience DESC) WHERE NOT archived;
CREATE INDEX IF NOT EXISTS idx_symbol_nodes_embedding ON symbol_nodes USING ivfflat (embedding vector_cosine_ops) WITH (lists = 50);

-- Partial index: active nodes only (most queries)
CREATE INDEX IF NOT EXISTS idx_symbol_nodes_active ON symbol_nodes (id) WHERE NOT archived;

-- Unique constraint for dedup: same label + type = same node
CREATE UNIQUE INDEX IF NOT EXISTS idx_symbol_nodes_unique ON symbol_nodes (normalized_label, node_type);


-- ============================================================
-- EDGES: Typed relationships between symbols
-- ============================================================
CREATE TABLE IF NOT EXISTS symbol_edges (
    id              BIGSERIAL PRIMARY KEY,

    -- Relationship
    source_id       BIGINT NOT NULL REFERENCES symbol_nodes(id) ON DELETE CASCADE,
    target_id       BIGINT NOT NULL REFERENCES symbol_nodes(id) ON DELETE CASCADE,
    edge_type       TEXT NOT NULL,                  -- see taxonomy below

    -- Activation dynamics
    weight          FLOAT NOT NULL DEFAULT 0.5,     -- base activation weight (0.0–1.0)
    ltp_score       FLOAT NOT NULL DEFAULT 0.0,     -- long-term potentiation: strengthens with use
    ltd_score       FLOAT NOT NULL DEFAULT 0.0,     -- long-term depression: weakens with disuse
    myelinated      BOOLEAN NOT NULL DEFAULT FALSE,  -- fast path flag (high LTP)

    -- Provenance
    confidence      FLOAT NOT NULL DEFAULT 0.5,     -- extraction confidence from LLM
    source_ids      JSONB NOT NULL DEFAULT '[]',    -- [{tier, id}] nmem entries that support this edge
    groundedness    INTEGER NOT NULL DEFAULT 0,      -- count of supporting entries

    -- Temporal context (when was this relationship true?)
    valid_from      TIMESTAMPTZ,                    -- NULL = always true
    valid_until     TIMESTAMPTZ,                    -- NULL = still true

    -- Lifecycle
    last_traversed  TIMESTAMPTZ,
    traversal_count INTEGER NOT NULL DEFAULT 0,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    -- Metadata
    metadata        JSONB NOT NULL DEFAULT '{}'
);

-- Indexes for traversal (the hot path)
CREATE INDEX IF NOT EXISTS idx_symbol_edges_source ON symbol_edges (source_id, edge_type);
CREATE INDEX IF NOT EXISTS idx_symbol_edges_target ON symbol_edges (target_id, edge_type);
CREATE INDEX IF NOT EXISTS idx_symbol_edges_weight ON symbol_edges (weight DESC);

-- Myelinated edges first (fast path priority)
CREATE INDEX IF NOT EXISTS idx_symbol_edges_myelinated ON symbol_edges (source_id) WHERE myelinated;

-- Prevent duplicate edges
CREATE UNIQUE INDEX IF NOT EXISTS idx_symbol_edges_unique ON symbol_edges (source_id, target_id, edge_type);


-- ============================================================
-- EDGE TYPE TAXONOMY
-- ============================================================
-- Edge types are caller-configurable. The library ships generic defaults
-- (see config.DEFAULT_EDGE_TYPES) covering temporal, structural, causal,
-- and agent/observation relationships. Domain-specific types (e.g.,
-- "treats", "prescribed_for" for healthcare) are added by the caller
-- via SymbolGraph(edge_types={...}).


-- ============================================================
-- HYPOTHESIS LOG: Track generated hypotheses for evaluation
-- ============================================================
CREATE TABLE IF NOT EXISTS symbol_hypotheses (
    id              BIGSERIAL PRIMARY KEY,

    -- The hypothesis
    description     TEXT NOT NULL,                  -- human-readable hypothesis
    path_nodes      JSONB NOT NULL DEFAULT '[]',    -- [node_id, ...] the traversal path
    path_edges      JSONB NOT NULL DEFAULT '[]',    -- [edge_id, ...] edges traversed

    -- Scoring
    novelty_score   FLOAT NOT NULL DEFAULT 0.0,     -- how surprising (0=obvious, 1=novel)
    plausibility    FLOAT NOT NULL DEFAULT 0.0,     -- LLM-scored plausibility
    confidence      FLOAT NOT NULL DEFAULT 0.0,     -- combined score

    -- Lifecycle
    status          TEXT NOT NULL DEFAULT 'speculative', -- speculative | grounded | disputed | archived
    grounded_by     JSONB,                          -- nmem entry IDs that confirmed/disputed

    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    evaluated_at    TIMESTAMPTZ
);


-- ============================================================
-- CO-ACTIVATIONS: Track node pairs that fire together (Hebbian)
-- ============================================================
CREATE TABLE IF NOT EXISTS symbol_coactivations (
    node_a      BIGINT NOT NULL REFERENCES symbol_nodes(id) ON DELETE CASCADE,
    node_b      BIGINT NOT NULL REFERENCES symbol_nodes(id) ON DELETE CASCADE,
    count       INTEGER NOT NULL DEFAULT 1,
    last_seen   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (node_a, node_b)
);
