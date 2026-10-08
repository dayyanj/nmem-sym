-- Bucket 5 Phase 3 Stage C: mark which goal_close_gate_shadow rows were WRITTEN BY the enforce path
-- (NMEM_SYM_GOAL_CLOSE_GATE_ENFORCE) versus the Stage-A shadow observer. NOTE: enforced=true does NOT
-- mean the close was changed — the enforce path records its ALLOW decisions here too (continuous
-- measurement). An ACTUAL redirect (achieved → abandoned) is `enforced AND would_block`. Additive +
-- idempotent; default false keeps every pre-existing row a shadow-observer row. Mirrored by the lazy
-- ADD COLUMN in goal_close_gate.py's GOAL_CLOSE_GATE_SHADOW_SCHEMA for environments without the runner.
ALTER TABLE goal_close_gate_shadow ADD COLUMN IF NOT EXISTS enforced BOOLEAN NOT NULL DEFAULT false;
