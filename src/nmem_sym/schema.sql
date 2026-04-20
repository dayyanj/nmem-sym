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


-- ============================================================
-- PREDICTIONS: Causal-forward action outcome projections
-- ============================================================
-- Optional table, created by PredictionPlugin.setup().
-- Separate from symbol_hypotheses: hypotheses find hidden connections,
-- predictions project future outcomes of actions.
CREATE TABLE IF NOT EXISTS symbol_predictions (
    id                  BIGSERIAL PRIMARY KEY,

    -- What action was projected
    action_description  TEXT NOT NULL,
    action_embedding    vector(384),        -- for finding similar past predictions

    -- What outcome was predicted
    outcome_node_id     BIGINT REFERENCES symbol_nodes(id),
    outcome_label       TEXT NOT NULL,
    outcome_type        TEXT NOT NULL,       -- 'benefit', 'risk', 'effect', 'protective', 'sequela'

    -- The causal path from action to outcome
    causal_path_nodes   JSONB NOT NULL DEFAULT '[]',   -- [node_id, ...]
    causal_path_edges   JSONB NOT NULL DEFAULT '[]',   -- [edge_id, ...]
    causal_chain        JSONB NOT NULL DEFAULT '[]',   -- [edge_type, ...] human-readable

    -- Confidence
    activation_strength FLOAT NOT NULL,     -- raw activation at outcome node
    path_reliability    FLOAT NOT NULL,     -- mean LTP score along causal path
    confidence          FLOAT NOT NULL,     -- activation_strength × path_reliability

    -- Lifecycle
    status              TEXT NOT NULL DEFAULT 'pending',  -- pending | confirmed | refuted | expired
    confirmed_by        JSONB,              -- nmem LTM entry IDs that confirmed/refuted
    source              TEXT NOT NULL DEFAULT 'deliberative',
    deliberation_id     UUID,

    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    resolved_at         TIMESTAMPTZ
);

-- Indexes
CREATE INDEX IF NOT EXISTS idx_predictions_status ON symbol_predictions (status);
CREATE INDEX IF NOT EXISTS idx_predictions_outcome ON symbol_predictions (outcome_node_id);
CREATE INDEX IF NOT EXISTS idx_predictions_created ON symbol_predictions (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_predictions_deliberation
    ON symbol_predictions (deliberation_id) WHERE deliberation_id IS NOT NULL;


-- ============================================================
-- HNSW index for symbol_nodes embedding (faster ANN search)
-- ============================================================
CREATE INDEX IF NOT EXISTS ix_symbol_nodes_embedding_hnsw
ON symbol_nodes USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);


-- ============================================================
-- EXTRACTION LOG: Track which LTM entries have been processed
-- ============================================================
CREATE TABLE IF NOT EXISTS symbol_extraction_log (
    ltm_id BIGINT PRIMARY KEY,
    attempted_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    triples_found INTEGER NOT NULL DEFAULT 0
);


-- ============================================================
-- SCHEMAS: Abstract edge patterns promoted from recurring instances.
-- A schema like ["treats", "causes"] with roles ["entity", "condition", "symptom"]
-- represents the abstract pattern: entity→treats→condition→causes→symptom.
-- ============================================================
CREATE TABLE IF NOT EXISTS symbol_schemas (
    id              BIGSERIAL PRIMARY KEY,
    name            TEXT NOT NULL,
    edge_pattern    JSONB NOT NULL,
    role_types      JSONB NOT NULL DEFAULT '[]',
    pattern_length  INTEGER NOT NULL,
    instance_count  INTEGER NOT NULL DEFAULT 0,
    confidence      FLOAT NOT NULL DEFAULT 0.0,
    last_matched    TIMESTAMP WITH TIME ZONE,
    instance_ids    JSONB NOT NULL DEFAULT '[]',
    status          TEXT NOT NULL DEFAULT 'active',
    created_at      TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    metadata        JSONB NOT NULL DEFAULT '{}'
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_schemas_pattern
    ON symbol_schemas (edge_pattern, role_types) WHERE status = 'active';
CREATE INDEX IF NOT EXISTS idx_schemas_confidence
    ON symbol_schemas (confidence DESC) WHERE status = 'active';


-- ============================================================
-- ANALOGIES: Structural matches across disjoint graph regions.
-- Each analogy links two subgraphs that share the same schema
-- (edge pattern) but involve different nodes.
-- ============================================================
CREATE TABLE IF NOT EXISTS symbol_analogies (
    id               BIGSERIAL PRIMARY KEY,
    schema_id        BIGINT REFERENCES symbol_schemas(id),
    source_nodes     JSONB NOT NULL DEFAULT '[]',
    source_edges     JSONB NOT NULL DEFAULT '[]',
    target_nodes     JSONB NOT NULL DEFAULT '[]',
    target_edges     JSONB NOT NULL DEFAULT '[]',
    alignment        JSONB NOT NULL DEFAULT '{}',
    structural_score FLOAT NOT NULL DEFAULT 0.0,
    semantic_score   FLOAT NOT NULL DEFAULT 0.0,
    weight_score     FLOAT NOT NULL DEFAULT 0.0,
    overall_score    FLOAT NOT NULL DEFAULT 0.0,
    status           TEXT NOT NULL DEFAULT 'candidate',
    created_at       TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    confirmed_at     TIMESTAMP WITH TIME ZONE,
    metadata         JSONB NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_analogies_schema
    ON symbol_analogies (schema_id) WHERE status != 'rejected';
CREATE INDEX IF NOT EXISTS idx_analogies_score
    ON symbol_analogies (overall_score DESC) WHERE status != 'rejected';
