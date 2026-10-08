-- Quest kernel K0c (Slice 2a substrate) — premise-grounding critic tables.
-- Additive, SHADOW; nothing reads/writes these unless NMEM_SYM_QUEST_PREMISE_CRITIC_SHADOW is on.
--
-- quest_premise = the cluster REGISTRY: one row per distinct premise (embedding-clustered over the K0a
-- candidate's target description, reusing the goal_reinforce_similarity cosine), carrying the evolving
-- grounding verdict + the fair-rotation / backoff bookkeeping. quest_premise_observation = the immutable
-- proposal→premise MAP (one row per captured proposal that was clustered), so the K0c contingency is a
-- join proposal_id → premise → verdict (verdict lives on the cluster, not fanned out per proposal).

CREATE TABLE IF NOT EXISTS quest_premise (
    id                    BIGSERIAL   PRIMARY KEY,
    owner_scope           TEXT        NOT NULL DEFAULT '',
    centroid_emb          vector(384) NOT NULL,            -- the seeding member's embedding (the cluster anchor)
    representative_text   TEXT        NOT NULL DEFAULT '', -- the description that seeded the cluster
    boundary_classes      JSONB       NOT NULL DEFAULT '[]'::jsonb,  -- observed boundary classes (DIAGNOSTIC — never in the key)
    n_proposals           INT         NOT NULL DEFAULT 0,  -- proposals mapped to this premise
    first_seen            TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_premise_check_at TIMESTAMPTZ,                     -- fair-rotation cursor (NULL = never probed)
    consecutive_unknown   INT         NOT NULL DEFAULT 0,  -- UNKNOWN-verdict streak (exponential backoff)
    verdict               TEXT,                            -- 2a: EXTERNALLY_CORROBORATED|SELF_GENERATED_ONLY|UNKNOWN ; 2b adds PREMISE_FALSE|TRUE_WALLED|TRUE_OPEN
    verdict_confidence    REAL,
    verdict_evidence      JSONB,                           -- cited evidence / the deliberation trail
    verdict_at            TIMESTAMPTZ,
    updated_at            TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
-- fair-rotation scan: ungrounded/stale premises, oldest-checked first.
CREATE INDEX IF NOT EXISTS idx_quest_premise_rotation
    ON quest_premise (owner_scope, last_premise_check_at ASC NULLS FIRST);

CREATE TABLE IF NOT EXISTS quest_premise_observation (
    id            BIGSERIAL   PRIMARY KEY,
    proposal_id   TEXT        NOT NULL,                    -- correlates to quest_candidate_observation (K0a)
    premise_id    BIGINT      NOT NULL,                    -- → quest_premise.id
    owner_scope   TEXT,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (proposal_id)                                   -- one premise mapping per proposal (idempotent)
);
CREATE INDEX IF NOT EXISTS idx_quest_premise_obs_premise ON quest_premise_observation (premise_id);
