-- Procedural memory: symbol_procedures table
-- Source: procedural.py PROCEDURES_TABLE_SQL

CREATE TABLE IF NOT EXISTS symbol_procedures (
    id                    BIGSERIAL PRIMARY KEY,
    name                  TEXT NOT NULL,
    description           TEXT NOT NULL DEFAULT '',
    trigger_embedding     vector(384),
    trigger_description   TEXT NOT NULL DEFAULT '',
    edge_type_sequence    JSONB NOT NULL DEFAULT '[]',
    node_type_sequence    JSONB NOT NULL DEFAULT '[]',
    preconditions         JSONB NOT NULL DEFAULT '{}',
    expected_outcome      TEXT NOT NULL DEFAULT '',
    success_count         INTEGER NOT NULL DEFAULT 0,
    trial_count           INTEGER NOT NULL DEFAULT 0,
    avg_confidence        FLOAT NOT NULL DEFAULT 0.0,
    ltp_score             FLOAT NOT NULL DEFAULT 0.0,
    ltd_score             FLOAT NOT NULL DEFAULT 0.0,
    myelinated            BOOLEAN NOT NULL DEFAULT FALSE,
    source_trace_ids      JSONB NOT NULL DEFAULT '[]',
    source_prediction_ids JSONB NOT NULL DEFAULT '[]',
    source_schema_id      BIGINT,
    status                TEXT NOT NULL DEFAULT 'active',
    created_at            TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    updated_at            TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    metadata              JSONB NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_procedures_status
    ON symbol_procedures (status) WHERE status = 'active';
CREATE INDEX IF NOT EXISTS idx_procedures_ltp
    ON symbol_procedures (ltp_score DESC) WHERE status = 'active';
CREATE INDEX IF NOT EXISTS idx_procedures_trigger_emb
    ON symbol_procedures USING hnsw (trigger_embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
