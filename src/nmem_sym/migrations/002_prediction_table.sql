-- Prediction plugin: symbol_predictions table
-- Source: prediction.py PREDICTIONS_SCHEMA

CREATE TABLE IF NOT EXISTS symbol_predictions (
    id                  BIGSERIAL PRIMARY KEY,

    -- What action was projected
    action_description  TEXT NOT NULL,
    action_embedding    vector(384),

    -- What outcome was predicted
    outcome_node_id     BIGINT REFERENCES symbol_nodes(id),
    outcome_label       TEXT NOT NULL,
    outcome_type        TEXT NOT NULL,

    -- The causal path from action to outcome
    causal_path_nodes   JSONB NOT NULL DEFAULT '[]',
    causal_path_edges   JSONB NOT NULL DEFAULT '[]',
    causal_chain        JSONB NOT NULL DEFAULT '[]',

    -- Confidence
    activation_strength FLOAT NOT NULL,
    path_reliability    FLOAT NOT NULL,
    confidence          FLOAT NOT NULL,

    -- Lifecycle
    status              TEXT NOT NULL DEFAULT 'pending',
    confirmed_by        JSONB,
    source              TEXT NOT NULL DEFAULT 'deliberative',
    deliberation_id     UUID,

    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    resolved_at         TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_predictions_status
    ON symbol_predictions (status);
CREATE INDEX IF NOT EXISTS idx_predictions_outcome
    ON symbol_predictions (outcome_node_id);
CREATE INDEX IF NOT EXISTS idx_predictions_created
    ON symbol_predictions (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_predictions_deliberation
    ON symbol_predictions (deliberation_id) WHERE deliberation_id IS NOT NULL;
