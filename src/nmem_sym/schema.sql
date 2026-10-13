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

-- Unique constraint for dedup: same label + type = same ACTIVE node. Partial
-- (WHERE NOT archived) so archived/merged-away rows don't occupy a dedup key
-- and block a re-mention or a v2 relabel. upsert_node / self_model repeat this
-- predicate in ON CONFLICT so the index serves as the conflict arbiter.
CREATE UNIQUE INDEX IF NOT EXISTS idx_symbol_nodes_unique_active
    ON symbol_nodes (normalized_label, node_type) WHERE NOT archived;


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
    last_reeval_at  TIMESTAMPTZ,                    -- circuit breaker: fair-rotation marker for the held-edge re-evaluation sweep (migration 049)
    last_ltd_cause  TEXT,                           -- T120: why last depressed — 'disuse'|'contradiction'|'capability'; recovery re-opens ONLY 'contradiction' (migration 050)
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
-- T015: globally-unique keys for exclusive_group (see the column comment).
CREATE SEQUENCE IF NOT EXISTS symbol_hypothesis_exclusive_group_seq;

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
    -- Temporal validity. Truth here is time-bounded: a relationship that holds
    -- today may not next month. `status` alone cannot tell "I was mistaken"
    -- (disputed) from "it held and the world moved on" (grounded with
    -- valid_until set) — different lessons, and conflating them teaches the
    -- agent either to distrust correct beliefs or never to correct wrong ones.
    -- Current belief = status='grounded' AND valid_until IS NULL, the same
    -- convention symbol_edges uses. See migration 035.
    valid_from      TIMESTAMPTZ,                    -- NULL = since we knew of it
    valid_until     TIMESTAMPTZ,                    -- NULL = still holding
    -- Deadline for the test. Past this with no confirming evidence, silence
    -- refutes a FALSIFIABLE hypothesis. Without it a hypothesis never fails, it
    -- is just never revisited — 95.2% of one live brain's 482 sat that way.
    horizon_at      TIMESTAMPTZ,
    closure_reason  TEXT,                           -- refuted_by_evidence | refuted_by_silence | lapsed_regime_change
    grounded_by     JSONB,                          -- nmem entry IDs that confirmed/disputed

    -- 0.5.1 context fields (also in migrations/008_hypothesis_context.sql).
    -- Kept in this canonical schema so fresh manual installs without the
    -- migration runner don't break on the post-0.5.1 INSERT in
    -- hypothesis.store_hypotheses. All nullable.
    seed_query       TEXT,
    seed_node_ids    JSONB,
    domain_context   TEXT,
    mechanism        TEXT,
    test_description TEXT,
    surprise_level   TEXT,

    -- 0.6.0 fields (also in migrations/010_hypothesis_architecture.sql).
    -- Kept in sync with the migration so fresh manual installs from
    -- schema.sql get the same columns the migration runner would add.
    -- Codex P2 (Stage B): the 0.6.0 INSERT references these by name;
    -- a fresh install without the migration runner would fail with
    -- UndefinedColumn on first hypothesis store.
    hypothesis_type            TEXT  NOT NULL DEFAULT 'path_bridge',
    test_predicate             JSONB,
    evidence_score             FLOAT NOT NULL DEFAULT 0.0,
    evidence_confirming        INT   NOT NULL DEFAULT 0,
    evidence_refuting          INT   NOT NULL DEFAULT 0,
    evidence_ids               JSONB NOT NULL DEFAULT '[]'::jsonb,
    competes_with              JSONB,
    exclusive_group            BIGINT,  -- T015: globally-unique key (symbol_hypothesis_exclusive_group_seq) of the DISJOINT mutually-exclusive group this claim belongs to
    exclusivity_judged         BOOLEAN NOT NULL DEFAULT FALSE,  -- T015: has this claim's competition component been partitioned
    exclusivity_attempted_at   TIMESTAMPTZ,  -- T015: when its component was last partition-ATTEMPTED (rotation/backoff)
    posterior                  FLOAT,   -- A4/T015: normalised P within its exclusive_group (NULL = no exclusive competition / unjudged)
    superseded_by              BIGINT,
    journal_entry_id           BIGINT,
    journal_consolidation_tier TEXT,
    surprise_source            JSONB,

    -- Fair-rotation grounding queue (also in migrations/029). NULL = never
    -- examined by the auto-grounder; the periodic sweep orders by this column
    -- (NULLS FIRST) so no un-groundable oldest batch can wedge the head of the
    -- queue and starve newer hypotheses (observed live in a reference deployment 2026-09-14).
    last_grounding_check_at TIMESTAMPTZ,

    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    evaluated_at    TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_hypotheses_grounding_queue
    ON symbol_hypotheses (last_grounding_check_at ASC NULLS FIRST, created_at ASC)
    WHERE status = 'speculative';

CREATE INDEX IF NOT EXISTS idx_hypotheses_surprise
    ON symbol_hypotheses (surprise_level)
    WHERE surprise_level IN ('moderate', 'high');

-- 0.6.0 indexes (also in migrations/010_hypothesis_architecture.sql)
CREATE INDEX IF NOT EXISTS idx_hypotheses_type_status
    ON symbol_hypotheses (hypothesis_type, status);
-- Gives the planner a cheaper option for the unwindowed
-- `SELECT DISTINCT edge_type FROM symbol_edges` behind Phase 0's
-- unfalsifiable_predicate_rate. Insurance for large graphs, NOT a hot-query
-- fix: measured at 8.4k edges the planner still (correctly) seq-scans.
-- See migrations/033_edge_type_index.sql.
CREATE INDEX IF NOT EXISTS idx_symbol_edges_edge_type
    ON symbol_edges (edge_type);

-- NB self-assessment orphans: see migrations/034_retire_orphaned_self_assessments.sql.
-- Enrichment used to rewrite an assessment's label, which is half the upsert key,
-- orphaning one node per cycle. The code no longer does this (evidence lives in
-- metadata); 034 archives the rows already written.

-- Append-only terminal-verdict ledger. Exists because run_retention prunes
-- disputed rows 6.4x faster than grounded ones, which biases every
-- grounded/(grounded+disputed) rate toward 1.0. Write-only observability:
-- no cognition reads it. See migrations/032_hypothesis_verdict_ledger.sql.
CREATE TABLE IF NOT EXISTS symbol_hypothesis_verdicts (
    id                  BIGSERIAL PRIMARY KEY,
    hypothesis_id       BIGINT NOT NULL,
    hypothesis_type     TEXT   NOT NULL DEFAULT 'path_bridge',
    -- 'grounded' | 'disputed' | 'superseded' | 'unfalsified'
    verdict             TEXT   NOT NULL,
    surprise_level      TEXT,
    -- RESERVED, not written. See migrations/032_hypothesis_verdict_ledger.sql:
    -- a write-time implementation was reverted because it made the ledger
    -- write hard-depend on a co-located nmem_long_term_memory.
    self_confirmed      BOOLEAN,
    self_confirmed_own  BOOLEAN,
    evidence_confirming INTEGER NOT NULL DEFAULT 0,
    evidence_refuting   INTEGER NOT NULL DEFAULT 0,
    -- 'self_model' when either claim endpoint is a self_* node; 'domain' only
    -- when BOTH endpoints resolve and neither is; NULL when path_nodes is
    -- absent/malformed or an endpoint no longer resolves. Deliberately NOT a
    -- label heuristic. The rule lives in ONE place — the CASE expression in
    -- hypothesis.record_verdicts_bulk() — on purpose: a readable Python twin
    -- is the duplicate-logic trap this work removed from collect_stats.
    endpoint_class      TEXT,
    decided_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- One ledger row per hypothesis per verdict: a re-transition to the same
-- verdict must not double-count the denominator.
CREATE UNIQUE INDEX IF NOT EXISTS idx_hyp_verdicts_unique
    ON symbol_hypothesis_verdicts (hypothesis_id, verdict);

-- Supports the windowed rate queries (metrics are computed over a trailing
-- window so a long-running deployment's ancient history doesn't dominate).
CREATE INDEX IF NOT EXISTS idx_hyp_verdicts_decided
    ON symbol_hypothesis_verdicts (decided_at DESC);

CREATE INDEX IF NOT EXISTS idx_hypotheses_journal_entry
    ON symbol_hypotheses (journal_entry_id)
    WHERE journal_entry_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_hypotheses_superseded_by
    ON symbol_hypotheses (superseded_by)
    WHERE superseded_by IS NOT NULL;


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


-- ============================================================
-- SELF-MODEL SNAPSHOTS: Time-series of self-observation data.
-- One snapshot per dreamstate cycle captures system metrics for
-- trend detection and capability derivation.
-- ============================================================
CREATE TABLE IF NOT EXISTS self_model_snapshots (
    id              BIGSERIAL PRIMARY KEY,
    snapshot_data   JSONB NOT NULL,
    capabilities    JSONB NOT NULL DEFAULT '[]',
    limitations     JSONB NOT NULL DEFAULT '[]',
    observations    JSONB NOT NULL DEFAULT '[]',
    created_at      TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW()
);
-- owner_agent: which agent this snapshot belongs to, so the agent-facing
-- memory_self_model_evolution read can owner-scope exactly (never disclose a peer's
-- self-model on a shared graph). Mirrors self_model.SNAPSHOTS_TABLE_SQL.
ALTER TABLE self_model_snapshots ADD COLUMN IF NOT EXISTS owner_agent TEXT;

CREATE INDEX IF NOT EXISTS idx_self_snapshots_created
    ON self_model_snapshots (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_self_snapshots_owner_created
    ON self_model_snapshots (owner_agent, created_at DESC);


-- ============================================================
-- ACTIVATION TRACES: Per-activation reasoning path data.
-- Captured by the ActivationObserver when path observation is enabled.
-- ============================================================
CREATE TABLE IF NOT EXISTS activation_traces (
    id              BIGSERIAL PRIMARY KEY,
    query_text      TEXT,
    trace_data      JSONB NOT NULL,
    path_diversity  FLOAT NOT NULL DEFAULT 0.0,
    dead_end_count  INTEGER NOT NULL DEFAULT 0,
    hops_reached    INTEGER NOT NULL DEFAULT 0,
    total_nodes     INTEGER NOT NULL DEFAULT 0,
    created_at      TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_activation_traces_created
    ON activation_traces (created_at DESC);


-- ============================================================
-- SOMATIC MARKERS: Edge-level outcome tags from past predictions.
-- Positive markers (past successes) amplify signal during activation.
-- Negative markers (past failures) dampen signal.
-- EWMA updated during prediction grounding.
-- ============================================================
-- Idempotent column addition (IF NOT EXISTS is native since PostgreSQL 9.6):
ALTER TABLE symbol_edges ADD COLUMN IF NOT EXISTS somatic_marker FLOAT NOT NULL DEFAULT 0.0;


-- ============================================================
-- DRIVE HISTORY: Time-series of drive pressures for attention
-- pattern analysis. Logged every 10th tick (~20s intervals).
-- ============================================================
CREATE TABLE IF NOT EXISTS drive_history (
    id          BIGSERIAL PRIMARY KEY,
    drive_name  TEXT NOT NULL,
    pressure    FLOAT NOT NULL,
    fired       BOOLEAN NOT NULL DEFAULT FALSE,
    competing   JSONB NOT NULL DEFAULT '{}',
    created_at  TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_drive_history_created
    ON drive_history (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_drive_history_drive
    ON drive_history (drive_name, created_at DESC);


-- ============================================================
-- COUNTERFACTUAL SUPPORT: Store activation params used for each
-- prediction so counterfactual replay can modify them.
-- ============================================================
ALTER TABLE symbol_predictions ADD COLUMN IF NOT EXISTS activation_params JSONB;


-- ============================================================
-- PROCEDURAL MEMORY: Compiled reasoning patterns from
-- successful activation traces. Reusable "how to" knowledge.
-- ============================================================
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
    reward                FLOAT NOT NULL DEFAULT 0.0,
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


-- ============================================================
-- GOAL-DIRECTED REASONING: Objective decomposition, progress
-- tracking, and impasse detection/resolution.
-- ============================================================
CREATE TABLE IF NOT EXISTS symbol_goals (
    id                    BIGSERIAL PRIMARY KEY,
    objective             TEXT NOT NULL,
    objective_embedding   vector(384),
    priority              FLOAT NOT NULL DEFAULT 0.5,
    deadline              TIMESTAMP WITH TIME ZONE,
    parent_id             BIGINT REFERENCES symbol_goals(id) ON DELETE SET NULL,
    depth                 INTEGER NOT NULL DEFAULT 0,
    status                TEXT NOT NULL DEFAULT 'pending',
    progress              FLOAT NOT NULL DEFAULT 0.0,
    impasse_cycles        INTEGER NOT NULL DEFAULT 0,
    impasse_type          TEXT,
    procedure_ids         JSONB NOT NULL DEFAULT '[]',
    source_type           TEXT NOT NULL DEFAULT 'external',
    source_ref            JSONB NOT NULL DEFAULT '{}',
    created_at            TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    updated_at            TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    resolved_at           TIMESTAMP WITH TIME ZONE,
    metadata              JSONB NOT NULL DEFAULT '{}',
    owner_agent           TEXT
);

-- Backfill for a pre-B-i table (CREATE TABLE IF NOT EXISTS is a no-op if it already exists,
-- so the owner index below would fail on the missing column). Idempotent; mirrors migration 017.
ALTER TABLE symbol_goals ADD COLUMN IF NOT EXISTS owner_agent TEXT;

CREATE INDEX IF NOT EXISTS idx_goals_status
    ON symbol_goals (status)
    WHERE status IN ('pending', 'active', 'decomposed', 'pursuing');
CREATE INDEX IF NOT EXISTS idx_goals_owner_status
    ON symbol_goals (owner_agent, status)
    WHERE status IN ('pending', 'active', 'decomposed', 'pursuing');
CREATE INDEX IF NOT EXISTS idx_goals_parent
    ON symbol_goals (parent_id) WHERE parent_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_goals_priority
    ON symbol_goals (priority DESC)
    WHERE status IN ('pending', 'active', 'decomposed', 'pursuing');
CREATE INDEX IF NOT EXISTS idx_goals_objective_emb
    ON symbol_goals USING hnsw (objective_embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);


-- ============================================================
-- EMOTIONAL STATES: Continuous affective state snapshots.
-- Stored every drive tick (~2s) when emotion system is enabled.
-- ============================================================
CREATE TABLE IF NOT EXISTS emotional_states (
    id              BIGSERIAL PRIMARY KEY,
    arousal         FLOAT NOT NULL,
    valence         FLOAT NOT NULL,
    dominance       FLOAT NOT NULL,
    energy          FLOAT NOT NULL,
    stability       FLOAT NOT NULL,
    category        TEXT NOT NULL,
    intensity       FLOAT NOT NULL,
    action_tendency TEXT NOT NULL,
    appraisal       JSONB NOT NULL DEFAULT '{}',
    source_signals  JSONB NOT NULL DEFAULT '{}',
    created_at      TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_emotional_states_created
    ON emotional_states (created_at DESC);


-- ============================================================
-- REGULATION HISTORY: Strategy effectiveness tracking.
-- LTP/LTD scores determine which strategies strengthen over time.
-- ============================================================
CREATE TABLE IF NOT EXISTS regulation_history (
    id                  BIGSERIAL PRIMARY KEY,
    strategy            TEXT NOT NULL,
    emotion_category    TEXT NOT NULL,
    state_before        JSONB NOT NULL,
    state_after         JSONB,
    effectiveness       FLOAT,
    ltp_score           FLOAT NOT NULL DEFAULT 0.0,
    ltd_score           FLOAT NOT NULL DEFAULT 0.0,
    params_modified     JSONB NOT NULL DEFAULT '{}',
    created_at          TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_regulation_history_created
    ON regulation_history (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_regulation_history_strategy
    ON regulation_history (strategy, emotion_category);


-- ============================================================
-- EPISODES: first-class action -> outcome -> attribution records
-- (Slice C). record_action_outcome (episodes.py) writes these and
-- feeds achieved utility into procedure plasticity (A2).
-- Kept in sync with migrations/015_symbol_episodes.sql.
-- ============================================================
CREATE TABLE IF NOT EXISTS symbol_episodes (
    id                BIGSERIAL PRIMARY KEY,
    proposal_id       TEXT NOT NULL,
    source            TEXT NOT NULL DEFAULT '',   -- e.g. 'drive:coherence' / 'goal:42'
    action_type       TEXT NOT NULL DEFAULT '',
    status            TEXT NOT NULL,              -- success | failure | blocked | error
    goal_id           BIGINT,
    predicted_outcome TEXT NOT NULL DEFAULT '',
    actual_outcome    TEXT NOT NULL DEFAULT '',
    utility           JSONB NOT NULL DEFAULT '{}'::jsonb,
    confidence_before FLOAT NOT NULL DEFAULT 0.0,
    confidence_after  FLOAT NOT NULL DEFAULT 0.0,
    procedure_ids     JSONB NOT NULL DEFAULT '[]'::jsonb,
    lessons           TEXT NOT NULL DEFAULT '',
    created_at        TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_episodes_created ON symbol_episodes (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_episodes_source ON symbol_episodes (source);

-- ============================================================
-- Representational self-improvement, Phase 1 — the per-turn
-- participation ledger. Records which surfaced edges/hypotheses
-- were returned on a turn so a later grounded outcome can be
-- credited back to them (LTP/LTD + somatic marker) offline in
-- dreamstate. Written by augment_search when a host-minted
-- turn_id is supplied; outcome stamped by record_surfacing_outcome;
-- credited by the dreamstate credit step. Flag-gated (NMEM_SYM_SURFACING_*).
-- Kept in sync with migrations/019_symbol_surfacing_ledger.sql.
-- ============================================================
CREATE TABLE IF NOT EXISTS symbol_surfacing_ledger (
    id              BIGSERIAL PRIMARY KEY,
    turn_id         TEXT NOT NULL,                          -- host-minted per-turn correlation id
    agent_id        TEXT NOT NULL DEFAULT '',
    surfaced_at     TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    surface_kind    TEXT NOT NULL,                          -- 'hypothesis' | 'schema' | 'analogy' | ...
    hypothesis_ids  JSONB NOT NULL DEFAULT '[]'::jsonb,     -- surfaced symbol_hypotheses ids
    edge_ids        JSONB NOT NULL DEFAULT '[]'::jsonb,     -- concrete edges implicated (path_edges)
    node_ids        JSONB NOT NULL DEFAULT '[]'::jsonb,
    rank_scores     JSONB NOT NULL DEFAULT '{}'::jsonb,     -- id -> confidence*overlap, for rank-weighted credit
    used_ids        JSONB NOT NULL DEFAULT '[]'::jsonb,     -- subset actually used (echo-back); empty until attributed
    analogy_ids     JSONB NOT NULL DEFAULT '[]'::jsonb,     -- T068: surfaced analogy ids on a surface_kind='analogy' row; echo-confirmed on a positive turn (migration 045)
    attributed_at   TIMESTAMP WITH TIME ZONE,               -- T048: echo-back ran (distinguishes attributed-nothing-used from not-yet-attributed; migration 040)
    produced_answer TEXT NOT NULL DEFAULT '',               -- for offline post-hoc attribution
    outcome         FLOAT,                                  -- NULL until credited; +1 good / -1 bad / graded
    outcome_source  TEXT,                                   -- 'goal' | 'affect' | 'confirm' | 'prediction'
    credited_at     TIMESTAMP WITH TIME ZONE,
    relational_processed_at TIMESTAMP WITH TIME ZONE,        -- Step 1b: ecological engagement producer marker (migration 021)
    metadata        JSONB NOT NULL DEFAULT '{}'::jsonb
);
CREATE INDEX IF NOT EXISTS ix_surf_ledger_turn ON symbol_surfacing_ledger (turn_id);
CREATE INDEX IF NOT EXISTS ix_surf_ledger_rel_unprocessed ON symbol_surfacing_ledger (credited_at) WHERE relational_processed_at IS NULL AND credited_at IS NOT NULL;
CREATE INDEX IF NOT EXISTS ix_surf_ledger_uncred ON symbol_surfacing_ledger (credited_at) WHERE credited_at IS NULL;
CREATE INDEX IF NOT EXISTS ix_surf_ledger_agent_time ON symbol_surfacing_ledger (agent_id, surfaced_at DESC);

-- ============================================================
-- Relational self, Step 0 — the interaction-event contract.
-- The durable, append-only source of *relationship* evidence: the self engaging
-- ANY world-entity (agent | person | object | tool | domain | artifact | place |
-- concept — the ecological self, not just the social self) with an outcome.
-- event_id is unique (idempotent); consumed_at is the consolidator's exactly-once
-- checkpoint; counterpart_node_id links to the graph node once resolved.
-- Flag-gated (NMEM_SYM_RELATIONAL_SELF_ENABLED); sits empty until a producer writes.
-- Kept in sync with migrations/020_interaction_events.sql.
-- ============================================================
CREATE TABLE IF NOT EXISTS symbol_interaction_events (
    id                  BIGSERIAL PRIMARY KEY,
    event_id            TEXT NOT NULL,                          -- unique per DISTINCT outcome (idempotency key)
    owner_agent         TEXT NOT NULL DEFAULT '',               -- whose relational self this feeds
    counterpart_ref     TEXT NOT NULL,                          -- stable external identity of the OTHER
    counterpart_type    TEXT NOT NULL DEFAULT 'entity',         -- agent|person|object|tool|system|domain|artifact|place|concept|entity
    counterpart_node_id BIGINT,                                 -- soft link to symbol_nodes.id when resolved (NULL until linked)
    role                TEXT NOT NULL DEFAULT '',               -- self's role: actor|beneficiary|approver_of_self|requestor|peer|steward|operator …
    outcome             TEXT NOT NULL DEFAULT '',               -- fulfilled|approved|corrected|rejected|relied_on|succeeded|failed|advanced|resolved …
    domain              TEXT NOT NULL DEFAULT '',               -- scopes the relationship (outreach|engineering|content …)
    valence             FLOAT NOT NULL DEFAULT 0.0,             -- signed [-1,1]; feeds the somatic marker downstream
    weight              FLOAT NOT NULL DEFAULT 1.0,             -- salience/importance of this event
    occurred_at         TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    source_kind         TEXT NOT NULL DEFAULT '',               -- producer: 'episode'|'ledger'|'requestor'|'host:approval' …
    source_ref          JSONB NOT NULL DEFAULT '{}'::jsonb,     -- provenance back to the producing row/signal
    consumed_at         TIMESTAMP WITH TIME ZONE,               -- set exactly-once when the consolidator folds it in
    metadata            JSONB NOT NULL DEFAULT '{}'::jsonb
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_interaction_events_event_id ON symbol_interaction_events (event_id);
CREATE INDEX IF NOT EXISTS ix_interaction_events_unconsumed ON symbol_interaction_events (owner_agent, occurred_at) WHERE consumed_at IS NULL;
CREATE INDEX IF NOT EXISTS ix_interaction_events_pair ON symbol_interaction_events (owner_agent, counterpart_ref, domain);

-- ============================================================
-- Relational self, Step 2 — the belief store (design §13). The RelationalConsolidator
-- folds granular interaction-events into durable relationship beliefs. DEDICATED table
-- (not symbol_edges): quarantined by construction + carries the (owner,counterpart,
-- relation,domain) identity symbol_edges can't. Strength/valence DERIVED on read from
-- additive sufficient statistics (evidence_mass, sum_weighted_valence) → batch/order
-- insensitive. Current-state materialization; history stays in interaction_events.
-- Written ONLY by the consolidator. Kept in sync with migration 022.
-- ============================================================
CREATE TABLE IF NOT EXISTS symbol_relational_edges (
    id                   BIGSERIAL PRIMARY KEY,
    owner_agent          TEXT NOT NULL,
    counterpart_ref      TEXT NOT NULL,
    relation             TEXT NOT NULL,
    domain               TEXT NOT NULL DEFAULT '',
    counterpart_node_id  BIGINT,
    counterpart_type     TEXT NOT NULL DEFAULT 'entity',
    event_count          INTEGER NOT NULL DEFAULT 0,
    episode_count        INTEGER NOT NULL DEFAULT 0,
    evidence_mass        DOUBLE PRECISION NOT NULL DEFAULT 0,
    sum_weighted_valence DOUBLE PRECISION NOT NULL DEFAULT 0,
    outbound_events      INTEGER NOT NULL DEFAULT 0,       -- self-initiated episodes (reciprocity gate, migration 056)
    status               TEXT NOT NULL DEFAULT 'speculative',
    first_seen           TIMESTAMP WITH TIME ZONE,
    last_reinforced      TIMESTAMP WITH TIME ZONE,
    last_decayed         TIMESTAMP WITH TIME ZONE,   -- decay clock (migration 024); NULL = never decayed
    valid_until          TIMESTAMP WITH TIME ZONE,
    derivation_version   INTEGER NOT NULL DEFAULT 1,
    source_kinds         JSONB NOT NULL DEFAULT '[]'::jsonb,
    metadata             JSONB NOT NULL DEFAULT '{}'::jsonb
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_relational_edges_identity ON symbol_relational_edges (owner_agent, counterpart_ref, relation, domain);
CREATE INDEX IF NOT EXISTS ix_relational_edges_owner ON symbol_relational_edges (owner_agent, status, evidence_mass DESC);
CREATE INDEX IF NOT EXISTS ix_relational_edges_node ON symbol_relational_edges (counterpart_node_id) WHERE counterpart_node_id IS NOT NULL;

-- Distinct-instance episode ledger (migration 025; design §13.5). One row per (belief, instance-turn);
-- episode_count is derived as the cross-batch distinct count so a multi-event instance counts once.
CREATE TABLE IF NOT EXISTS symbol_relational_episodes (
    owner_agent     TEXT NOT NULL,
    counterpart_ref TEXT NOT NULL,
    relation        TEXT NOT NULL,
    domain          TEXT NOT NULL DEFAULT '',
    turn_id         TEXT NOT NULL,
    first_seen      TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    PRIMARY KEY (owner_agent, counterpart_ref, relation, domain, turn_id)
);

-- Relational active-actuator A/B eval arm log (migration 028; design §14.4 outcome proof).
-- One row per augment_search firing under eval: arm ∈ {active, off}, joined to
-- symbol_surfacing_ledger.outcome by (owner_agent, turn_id) to compare per-arm outcomes.
CREATE TABLE IF NOT EXISTS relational_ab_arm (
    owner_agent  TEXT NOT NULL,
    turn_id      TEXT NOT NULL,
    arm          TEXT NOT NULL,
    created_at   TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    PRIMARY KEY (owner_agent, turn_id)
);
CREATE INDEX IF NOT EXISTS ix_relational_ab_arm_owner ON relational_ab_arm (owner_agent, arm);

-- Companion social drive — durable per-person relational state (migration 030; companion-social-
-- drive design §5). The companion analog of recipients (in-memory interests/can_answer): where a
-- recipient is a routing target, a Relationship is DURABLE (forgetting who you know across a restart
-- is a real regression). Gated on NMEM_SYM_COMPANION_MODE; empty until the companion lane writes.
-- Kept in sync with relationships.RELATIONSHIPS_TABLE_SQL. emotional_tone is deliberately absent
-- (attunement is deferred past v1 — no dead column; it lands with the emotion subsystem).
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
    metadata             JSONB NOT NULL DEFAULT '{}'::jsonb,
    affect               JSONB NOT NULL DEFAULT '{}'::jsonb   -- attunement (§2.5/§13): prosody-derived per-person affect
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_relationships_identity ON symbol_relationships (owner_agent, person_ref);
ALTER TABLE symbol_relationships ADD COLUMN IF NOT EXISTS affect JSONB NOT NULL DEFAULT '{}'::jsonb;

-- Drive backoff ledger (migration 023; design §8.4/§10.2-R4). Recall-drive negative-result ledger:
-- a no_match recall suspends re-seeding/eligibility for that query fingerprint (exponential),
-- reopening on a corpus_revision bump or a surfaced retrieval. Gated by NMEM_SYM_DRIVES_CONTRACT_RECALL.
CREATE TABLE IF NOT EXISTS drive_backoff (
    id                 BIGSERIAL   PRIMARY KEY,
    owner              TEXT        NOT NULL,
    drive              TEXT        NOT NULL,
    action             TEXT        NOT NULL,
    target_kind        TEXT        NOT NULL,
    target_fingerprint TEXT        NOT NULL,
    corpus_revision    BIGINT      NOT NULL DEFAULT 0,
    no_result_count    INTEGER     NOT NULL DEFAULT 0,
    first_seen         TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_outcome       TEXT,
    next_retry_at      TIMESTAMPTZ,
    updated_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (owner, drive, action, target_kind, target_fingerprint)
);
CREATE INDEX IF NOT EXISTS idx_drive_backoff_retry ON drive_backoff (owner, drive, next_retry_at) WHERE next_retry_at IS NOT NULL;

-- T123 lever B (a): topics GIVEN UP because they repeatedly hit an exhausted capability boundary.
-- Partner of drive_backoff (which holds the boundary-futility COUNTER, target_kind=
-- 'capability_boundary'); this holds the embedding-backed producer suppression a counter can't.
-- No UNIQUE(agent_id, boundary_key): several distinct topics may feed one coarse boundary; each
-- gets its own row (deduped in code by embedding similarity, capped per boundary) so one
-- fixation's anchor never evicts another's.
CREATE TABLE IF NOT EXISTS symbol_giveup_topics (
    id                       BIGSERIAL   PRIMARY KEY,
    agent_id                 TEXT        NOT NULL DEFAULT '',
    boundary_key             TEXT        NOT NULL,
    topic_emb                vector(384) NOT NULL,
    representative_objective  TEXT        NOT NULL DEFAULT '',
    seen_count               INTEGER     NOT NULL DEFAULT 1,
    created_at               TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at               TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at               TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS idx_giveup_topics_agent ON symbol_giveup_topics (agent_id, expires_at);
CREATE INDEX IF NOT EXISTS idx_giveup_topics_boundary ON symbol_giveup_topics (agent_id, boundary_key);

-- ============================================================
-- Self-capability statistics (migration 026). Coarse per-action self-model
-- (self_capability_stats) + venture+domain-scoped competence (self_capability_scoped, §12.9).
-- Previously lazy-created by capability.py; now migration-tracked. Kept in sync with
-- capability.py (SELF_CAPABILITY_TABLE_SQL / SELF_CAPABILITY_SCOPED_TABLE_SQL) and migration 026.
-- ============================================================
CREATE TABLE IF NOT EXISTS self_capability_stats (
    id                BIGSERIAL PRIMARY KEY,
    agent_id          TEXT NOT NULL DEFAULT '',
    capability        TEXT NOT NULL,               -- coarse self-assessment unit: the action_type
    success_count     INT NOT NULL DEFAULT 0,
    failure_count     INT NOT NULL DEFAULT 0,
    sample_size       INT NOT NULL DEFAULT 0,
    mean_task_success FLOAT NOT NULL DEFAULT 0.0,
    best_strategy     TEXT NOT NULL DEFAULT '',    -- distilled later (may be empty)
    failure_modes     TEXT NOT NULL DEFAULT '',    -- distilled later (may be empty)
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (agent_id, capability)
);

-- Scoped competence is keyed by the LEARNED node a goal is about (symbol_nodes.id), not a manual
-- venture/domain (migration 027). sum_task_success is ADDITIVE so rows merge exactly when the graph
-- merges nodes (cluster.merge_nodes → capability.merge_scoped_capability); mean = sum/sample_size.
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

-- ── remediation spine (migration 068) — durable at-most-once machinery ─────────
-- Crash-safe idempotency ledger + transactional outbox shared by the root-cause buckets.
-- Mirrors nmem_sym.spine_pg.{SPINE_RECEIPTS_SCHEMA, SPINE_OUTBOX_SCHEMA}.
CREATE TABLE IF NOT EXISTS spine_receipts (
    event_id       TEXT        NOT NULL,
    consumer       TEXT        NOT NULL,
    policy_version INTEGER     NOT NULL,
    binding        TEXT        NOT NULL DEFAULT '',
    disposition    TEXT        NOT NULL,
    applications   JSONB       NOT NULL DEFAULT '[]'::jsonb,
    result         JSONB,
    detail         TEXT,
    created_at     TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (event_id, consumer, policy_version, binding)
);
CREATE TABLE IF NOT EXISTS spine_outbox (
    id             BIGSERIAL PRIMARY KEY,
    event_id       TEXT        NOT NULL,
    topic          TEXT        NOT NULL,
    owner_scope    TEXT        NOT NULL,
    payload_digest TEXT,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    delivered_at   TIMESTAMPTZ,
    -- delivery bookkeeping for the outbox worker (migration 071; mirrors spine_pg.SPINE_OUTBOX_SCHEMA):
    attempts        INT         NOT NULL DEFAULT 0,
    next_attempt_at TIMESTAMPTZ,
    dead            BOOLEAN     NOT NULL DEFAULT false,
    last_error      TEXT
);
CREATE INDEX IF NOT EXISTS spine_outbox_undelivered ON spine_outbox (id) WHERE delivered_at IS NULL;
CREATE INDEX IF NOT EXISTS spine_outbox_due ON spine_outbox (id) WHERE delivered_at IS NULL AND dead = false;

-- ── constraint leases (migration 069) — Bucket 2 reversible walls ──────────────
-- Reversible/expiring/scoped replacement for the auth:<tool> durable suppression (T132).
-- Mirrors nmem_sym.constraint_lease.CONSTRAINT_LEASES_SCHEMA.
CREATE TABLE IF NOT EXISTS constraint_leases (
    constraint_id   TEXT        PRIMARY KEY,
    owner_agent     TEXT        NOT NULL,
    kind            TEXT        NOT NULL,
    issuer          TEXT        NOT NULL,
    operation       TEXT        NOT NULL,
    resource_scope  TEXT        NOT NULL,
    reason_code     TEXT,
    source_event_id TEXT        NOT NULL,
    observed_at     TIMESTAMPTZ NOT NULL,
    expires_at      TIMESTAMPTZ NOT NULL,
    recheck_after   TIMESTAMPTZ,
    state           TEXT        NOT NULL DEFAULT 'active',
    cleared_at      TIMESTAMPTZ,
    cleared_reason  TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_constraint_leases_active ON constraint_leases (owner_agent, expires_at) WHERE state = 'active';
CREATE INDEX IF NOT EXISTS idx_constraint_leases_scope
    ON constraint_leases (owner_agent, operation, resource_scope) WHERE state = 'active';

-- ── outcome evidence (migration 070) — Bucket 2 shadow outcome axis ────────────
-- Durable, idempotent (by event_id) store of call+run OutcomeEvidence envelopes. ZERO consumer
-- effect; the shadow axis + lease replay source. Mirrors nmem_sym.outcome_store.OUTCOME_EVIDENCE_SCHEMA.
CREATE TABLE IF NOT EXISTS outcome_evidence (
    event_id       TEXT        PRIMARY KEY,
    owner_scope    TEXT        NOT NULL,
    subject_kind   TEXT        NOT NULL,
    outcome_class  TEXT        NOT NULL,
    tool_name      TEXT,
    action_key     TEXT,
    goal_id        BIGINT,
    created_at     TIMESTAMPTZ NOT NULL,
    envelope       JSONB       NOT NULL,
    recorded_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_outcome_evidence_owner_class
    ON outcome_evidence (owner_scope, outcome_class, created_at);
CREATE INDEX IF NOT EXISTS idx_outcome_evidence_goal
    ON outcome_evidence (goal_id) WHERE goal_id IS NOT NULL;

-- ── goal completion shadow (migration 072) — Bucket 5 Phase 1 ──────────────────
-- Append-only observation of every CONFIRMED goal resolution (at the resolve_goal chokepoint — direct
-- closes and child-status rollups) and whether admissible RUN evidence backs it (a leaf judged on its
-- own run evidence, a parent on its children's). ZERO effect on any goal.
-- Mirrors nmem_sym.goal_completion_shadow.GOAL_COMPLETION_SHADOW_SCHEMA.
CREATE TABLE IF NOT EXISTS goal_completion_shadow (
    id               BIGSERIAL PRIMARY KEY,
    goal_id          BIGINT      NOT NULL,
    owner_scope      TEXT,
    resolved_status  TEXT        NOT NULL,
    closure_path     TEXT        NOT NULL,
    evidence_basis   TEXT        NOT NULL,
    evidence_verdict TEXT        NOT NULL,
    agree            BOOLEAN     NOT NULL,
    reason           TEXT        NOT NULL,
    n_units          INT         NOT NULL,
    n_deliverable    INT         NOT NULL,
    n_nondeliverable INT         NOT NULL,
    n_unknown        INT         NOT NULL,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_goal_completion_shadow_disagree
    ON goal_completion_shadow (created_at) WHERE agree = false;
CREATE INDEX IF NOT EXISTS idx_goal_completion_shadow_goal
    ON goal_completion_shadow (goal_id);

-- ── goal contract shadow (migration 073) — Bucket 5 Phase 2 first slice ─────────
-- Immutable close-time INFERRED completion contracts + typed assessment (lookup vs negative_search
-- inversion, leaf-only) vs RUN evidence. ZERO effect on any goal.
-- Mirrors nmem_sym.goal_contract_shadow.GOAL_CONTRACT_SHADOW_SCHEMA.
CREATE TABLE IF NOT EXISTS goal_contract_shadow (
    id                 BIGSERIAL PRIMARY KEY,
    goal_id            BIGINT      NOT NULL,
    owner_scope        TEXT,
    resolved_status    TEXT        NOT NULL,
    closure_path       TEXT        NOT NULL,
    is_leaf            BOOLEAN     NOT NULL,
    objective_snapshot TEXT,
    source_type        TEXT,
    classifier_version INT         NOT NULL,
    task_type          TEXT        NOT NULL,
    contract_status    TEXT        NOT NULL,
    contract_reason    TEXT,
    matched_rule       TEXT,
    candidate_types    TEXT,
    assessment         TEXT        NOT NULL,
    assessment_reason  TEXT,
    coarse_verdict     TEXT        NOT NULL,
    run_class_counts   JSONB       NOT NULL,
    n_runs             INT         NOT NULL,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_goal_contract_shadow_xtab
    ON goal_contract_shadow (task_type, resolved_status, assessment);
CREATE INDEX IF NOT EXISTS idx_goal_contract_shadow_goal
    ON goal_contract_shadow (goal_id);

-- ── goal close-gate shadow (migration 074) — Bucket 5 Phase 3 Stage A ───────────
-- Evidence-gated closure, SHADOW-ENFORCE (measure-only): the exact pre-close gate decision recorded as
-- what it WOULD do (would_block), the close still proceeds. The would-block population to audit before
-- any redirect is armed. ZERO effect on any goal; observational ≠ operational.
-- Mirrors nmem_sym.goal_close_gate.GOAL_CLOSE_GATE_SHADOW_SCHEMA.
CREATE TABLE IF NOT EXISTS goal_close_gate_shadow (
    id                 BIGSERIAL   PRIMARY KEY,
    goal_id            BIGINT      NOT NULL,
    owner_scope        TEXT,
    resolved_status    TEXT        NOT NULL,
    closure_path       TEXT        NOT NULL,
    task_type          TEXT        NOT NULL,
    contract_status    TEXT        NOT NULL,
    is_leaf            BOOLEAN     NOT NULL,
    latest_run_class   TEXT,
    latest_run_at      TIMESTAMPTZ,
    n_run_rows         INT         NOT NULL,
    decision           TEXT        NOT NULL,
    would_block        BOOLEAN     NOT NULL,
    reason             TEXT        NOT NULL,
    evidence_cause     TEXT        NOT NULL,
    classifier_version INT         NOT NULL,
    objective_snapshot TEXT,
    source_type        TEXT,
    evidence_asof      TIMESTAMPTZ NOT NULL,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_goal_close_gate_shadow_block
    ON goal_close_gate_shadow (owner_scope, would_block, created_at);
CREATE INDEX IF NOT EXISTS idx_goal_close_gate_shadow_goal
    ON goal_close_gate_shadow (goal_id);

-- Source-monitoring shadow (nuanced recall, Stage S0 — EVIDENCE-COLLECTION ONLY). Records, per
-- observed claim, which owned occasion rows lexically overlap it and the honest verdict
-- (candidate_only | no_match | unavailable). NEVER asserts an occasion: `supported` is unreachable in
-- S0 (deferred to the S2 predicate+polarity contract). Observational; offline/harness-driven; content
-- hashed. Mirrors nmem_sym.source_monitor.SOURCE_MONITOR_SHADOW_SCHEMA (migration 080).
CREATE TABLE IF NOT EXISTS symbol_source_monitor_shadow (
    id              BIGSERIAL PRIMARY KEY,
    owner_agent     TEXT NOT NULL DEFAULT '',
    claim_hash      TEXT NOT NULL DEFAULT '',
    evidence_status TEXT NOT NULL
        CHECK (evidence_status IN ('candidate_only','no_match','unavailable')),
    candidates      JSONB NOT NULL DEFAULT '[]'::jsonb,
    coverage        JSONB NOT NULL DEFAULT '{}'::jsonb,
    reason          TEXT NOT NULL DEFAULT '',
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_source_monitor_owner_created
    ON symbol_source_monitor_shadow (owner_agent, created_at DESC);

-- Source-monitoring S2-pre — FTS GIN indexes for the action + engagement evidence legs (relevance-ranked
-- retrieval). tsvector expressions are byte-identical to source_monitor._SQL_ACTION / _SQL_ENGAGEMENT and
-- to the inline indexes in episodes / interaction_events table SQL. Mirrors migration 081.
CREATE INDEX IF NOT EXISTS idx_episodes_fts ON symbol_episodes
    USING GIN (to_tsvector('english',
        coalesce(action_type,'') || ' ' || coalesce(actual_outcome,'') || ' ' || coalesce(lessons,'')));
CREATE INDEX IF NOT EXISTS ix_interaction_events_fts ON symbol_interaction_events
    USING GIN (to_tsvector('english',
        coalesce(outcome,'') || ' ' || coalesce(counterpart_ref,'') || ' ' || coalesce(domain,'')));

-- Source-monitoring S2a — SEPARATE shadow evaluator. OBSERVATIONAL ONLY; authorises nothing. Per (claim,
-- evaluated_mode, hydrated record) records the structural-eligibility floor + an adversarial judge panel
-- for MEASUREMENT. No recall path reads it; the CHECKs EXCLUDE 'supported' AND 'attested_text'. The S0
-- table is untouched. Mirrors nmem_sym.source_monitor_eval.SOURCE_MONITOR_EVAL_SCHEMA (migration 082).
-- The delimited block is byte-identical to migration 082; a parity test compares the whole block.
-- >>> S2A_EVAL_DDL
CREATE TABLE IF NOT EXISTS symbol_source_monitor_eval (
    id                BIGSERIAL PRIMARY KEY,
    run_id            TEXT NOT NULL DEFAULT '',
    case_id           TEXT NOT NULL DEFAULT '',
    event_family      TEXT NOT NULL DEFAULT '',
    snapshot_ref      TEXT NOT NULL DEFAULT '',
    owner_agent       TEXT NOT NULL DEFAULT '',
    claim_hash        TEXT NOT NULL DEFAULT '',
    predicted_mode    TEXT NOT NULL DEFAULT 'unknown',
    evaluated_mode    TEXT NOT NULL DEFAULT 'unknown',
    record_table      TEXT NOT NULL DEFAULT '',
    record_row_id     BIGINT NOT NULL DEFAULT 0,
    record_hash       TEXT NOT NULL DEFAULT '',
    source_complete   BOOLEAN NOT NULL DEFAULT TRUE,
    eligible          BOOLEAN NOT NULL DEFAULT FALSE,
    rejection_reasons JSONB NOT NULL DEFAULT '[]'::jsonb,
    panel_outcome     TEXT NOT NULL DEFAULT 'not_run'
        CHECK (panel_outcome IN ('not_run','unanimous_support','refuted','abstained')),
    judge_votes       JSONB NOT NULL DEFAULT '[]'::jsonb,
    decided_label     TEXT NOT NULL
        CHECK (decided_label IN ('unavailable','ineligible','eligible','judge_refuted','judge_abstained')),
    error_class       TEXT NOT NULL DEFAULT '',
    policy_version    TEXT NOT NULL DEFAULT '',
    model_version     TEXT NOT NULL DEFAULT '',
    prompt_tokens     INTEGER,
    completion_tokens INTEGER,
    latency_ms        INTEGER NOT NULL DEFAULT 0,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_source_monitor_eval_run
    ON symbol_source_monitor_eval (run_id, owner_agent, created_at DESC);
-- Idempotent constraint install/validate: CREATE TABLE IF NOT EXISTS will NOT add the CHECKs to a
-- pre-existing compatible-but-constraint-less table, so this installs them if missing. Postgres names a
-- single column CHECK `<table>_<column>_check`, so these names match the inline CHECKs above (no dup on a
-- fresh create). A column-shape mismatch surfaces as a clear ALTER error rather than silent acceptance.
DO $$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_constraint
                 WHERE conname = 'symbol_source_monitor_eval_decided_label_check'
                   AND conrelid = 'symbol_source_monitor_eval'::regclass) THEN
    ALTER TABLE symbol_source_monitor_eval
      ADD CONSTRAINT symbol_source_monitor_eval_decided_label_check
      CHECK (decided_label IN ('unavailable','ineligible','eligible','judge_refuted','judge_abstained'));
  END IF;
  IF NOT EXISTS (SELECT 1 FROM pg_constraint
                 WHERE conname = 'symbol_source_monitor_eval_panel_outcome_check'
                   AND conrelid = 'symbol_source_monitor_eval'::regclass) THEN
    ALTER TABLE symbol_source_monitor_eval
      ADD CONSTRAINT symbol_source_monitor_eval_panel_outcome_check
      CHECK (panel_outcome IN ('not_run','unanimous_support','refuted','abstained'));
  END IF;
END $$;
-- <<< S2A_EVAL_DDL
