-- 039: hypothesis exclusive GROUPS for posterior normalisation  [T015]
--
-- Supersedes the pairwise-exclusivity design of migration 038. Exclusivity is
-- now decided by an LLM that PARTITIONS a competition set into DISJOINT groups of
-- mutually-exclusive alternatives; `exclusive_group` is the stable key (the min
-- member id) of the group a hypothesis belongs to, and the posterior is one
-- softmax(evidence_score) per group. Because the groups are disjoint, a single
-- posterior column represents them exactly, and pairwise NON-TRANSITIVITY ("x>0"
-- vs "x<=0" vs "x>10") can't force compatible claims to compete — the flaw of the
-- connected-component grouping the pairwise model would have needed.
--
--   exclusive_group          — the group's key (min member id); NULL = ungrouped
--                              (not yet partitioned, or no exclusive competition)
--                              → posterior NULL.
--   exclusivity_attempted_at — when the row's component was last partition-
--                              ATTEMPTED; recompute orders components by this
--                              (NULLS FIRST) so a component that keeps failing to
--                              partition rotates to the back and can't starve the
--                              per-pass call budget, while a transient failure is
--                              still retried once it is least-recent again.
--
-- (`exclusivity_judged`, added by 038, is reused: TRUE = this component has been
-- successfully partitioned, so a stable component is not re-partitioned unless a
-- newcomer joins it.)
--
-- `exclusive_group` holds a GLOBALLY-UNIQUE key from this sequence (not the min
-- member id): a unique key lets the posterior be grouped DB-wide by exclusive_
-- group, so an exclusive group survives a COMPATIBLE bridge resolving (which
-- splits the topical competes_with component) AND a stale key from a resolved-
-- away partition can never collide with a freshly-assigned one (codex).
CREATE SEQUENCE IF NOT EXISTS symbol_hypothesis_exclusive_group_seq;

-- Idempotent: ADD COLUMN IF NOT EXISTS.

ALTER TABLE symbol_hypotheses
    ADD COLUMN IF NOT EXISTS exclusive_group BIGINT;

ALTER TABLE symbol_hypotheses
    ADD COLUMN IF NOT EXISTS exclusivity_attempted_at TIMESTAMPTZ;

-- Reset any cached exclusivity judgments from the 038 pairwise model. Such rows
-- carry exclusivity_judged = TRUE while the freshly-added exclusive_group is
-- NULL; recompute treats a fully-judged component as CACHED and would never
-- partition it under the new model — leaving its posterior NULL indefinitely.
-- Resetting forces every existing competition to be re-partitioned. (Codex.)
UPDATE symbol_hypotheses SET exclusivity_judged = FALSE WHERE exclusivity_judged;

-- Clear posteriors (a DB that applied 038 may have repopulated some under an
-- interim model) so they are NULL until recomputed by the partition model.
UPDATE symbol_hypotheses SET posterior = NULL WHERE posterior IS NOT NULL;
