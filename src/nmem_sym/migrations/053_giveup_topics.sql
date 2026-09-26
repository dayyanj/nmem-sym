-- T123 lever B (a) — capability-gap STOP. The producer-suppression store: topics the agent has
-- GIVEN UP because they repeatedly hit an exhausted capability boundary (giveup.record_giveup_topic).
-- The drive-intent producer (bridge._maybe_create_goal_from_intent) matches a new goal's stable
-- topic anchor (source_ref.target_emb) against these and suppresses the mint. The boundary-futility
-- COUNTER itself rides the existing drive_backoff ledger (target_kind='capability_boundary'); this
-- table only holds the embedding-backed topic suppression that a counter can't express.
-- Idempotent (giveup._ensure_table creates it lazily too); additive; no behaviour change while
-- capability_giveup_enabled is off (default).
-- NO UNIQUE(agent_id, boundary_key): a coarse boundary can be fed by several genuinely-distinct
-- topics; each gets its own suppression row (deduped in code by embedding similarity) so one
-- fixation's anchor never EVICTS another's. Bounded per-boundary in code (oldest-evicted).
CREATE TABLE IF NOT EXISTS symbol_giveup_topics (
    id                       BIGSERIAL PRIMARY KEY,
    agent_id                 TEXT NOT NULL DEFAULT '',
    boundary_key             TEXT NOT NULL,
    topic_emb                vector(384) NOT NULL,
    representative_objective  TEXT NOT NULL DEFAULT '',
    seen_count               INT NOT NULL DEFAULT 1,
    created_at               TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at               TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    expires_at               TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS idx_giveup_topics_agent ON symbol_giveup_topics (agent_id, expires_at);
CREATE INDEX IF NOT EXISTS idx_giveup_topics_boundary ON symbol_giveup_topics (agent_id, boundary_key);
