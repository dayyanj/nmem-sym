-- Quest kernel K1.1a — premise-rejection ADMISSION gate (SHADOW → enforce) observation table.
-- Additive, SHADOW; nothing writes this unless NMEM_SYM_QUEST_PREMISE_GATE_SHADOW is on (enforce adds
-- NMEM_SYM_QUEST_PREMISE_GATE_ENFORCE). CONSUMES K0c's grounded quest_premise verdicts: at create_goal
-- (BEFORE dedup) the gate records a would-suppress row when a new goal's objective falls within a premise
-- cluster grounded PREMISE_FALSE (nearest cluster by cosine >= quest_premise_gate_similarity, owner-scoped).
-- SHADOW = record only; ENFORCE (enforced=true) = the mint was actually suppressed. Read-only on
-- quest_premise; writes ONLY this table. Mirrors the ensure_schema() DDL in quest_premise_gate.py.

CREATE TABLE IF NOT EXISTS quest_premise_gate_observation (
    id             BIGSERIAL   PRIMARY KEY,
    proposal_id    TEXT,                       -- correlates to the K0a/K0b/K0c proposal_id (no FK)
    premise_id     BIGINT,                     -- the grounded quest_premise cluster that matched
    owner_scope    TEXT,
    objective      TEXT,                       -- the (truncated) objective the gate matched
    source_type    TEXT,                       -- producer (drive_intent / decomposition / …)
    verdict        TEXT,                       -- always 'PREMISE_FALSE' for a recorded row
    similarity     REAL,                       -- cosine of the objective to the matched cluster centroid
    would_suppress BOOLEAN     NOT NULL DEFAULT false,
    enforced       BOOLEAN     NOT NULL DEFAULT false,  -- true ⇒ the mint was actually suppressed
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_qpg_obs_created ON quest_premise_gate_observation (created_at);
CREATE INDEX IF NOT EXISTS idx_qpg_obs_premise ON quest_premise_gate_observation (premise_id);
