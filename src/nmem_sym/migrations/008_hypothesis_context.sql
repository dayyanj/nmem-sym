-- 0.5.1: add the context fields the rewritten hypothesis generator needs.
--
-- Background (.dev-notes/0.5.1-implementation-plan.md): the original
-- symbol_hypotheses schema stored only path_nodes + path_edges + scores.
-- Reviewers loading a hypothesis couldn't judge "surprising relative to
-- what?" because the seed query that triggered the activation wasn't
-- persisted alongside the path. Same for the domain hint — a healthcare
-- graph and a physics graph stored hypotheses indistinguishable in shape.
--
-- The 0.5.1 prompt rewrite asks the LLM for mechanism + test_description
-- + surprise_level alongside plausibility (see hypothesis.py). These
-- fields persist so the downstream reviewer experience (and the
-- surprise_level dreamstate filter from Item G) has something to read.
--
-- Idempotent ADD COLUMN IF NOT EXISTS — safe on any DB state. No
-- backfill: existing speculative hypotheses keep their NULLs.

ALTER TABLE symbol_hypotheses
    ADD COLUMN IF NOT EXISTS seed_query     TEXT,
    ADD COLUMN IF NOT EXISTS seed_node_ids  JSONB,
    ADD COLUMN IF NOT EXISTS domain_context TEXT,
    ADD COLUMN IF NOT EXISTS mechanism      TEXT,
    ADD COLUMN IF NOT EXISTS test_description TEXT,
    ADD COLUMN IF NOT EXISTS surprise_level TEXT;

-- Index for the surprise_level filter in dreamstate (Item G). Partial
-- index on the non-low values so the planner can quickly find the
-- speculative-but-surprising rows when ranking for curiosity emission.
CREATE INDEX IF NOT EXISTS idx_hypotheses_surprise
    ON symbol_hypotheses (surprise_level)
    WHERE surprise_level IN ('moderate', 'high');
