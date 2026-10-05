-- Curated plasticity (docs/integrated-agency-plasticity-design.md): the FOUNDATIONAL / heuristic
-- guardrail. The agent asked for deliberate control over its own cognitive weight, gated so that
-- identity / self-model memory is IMMUTABLE (exempt from weakening) while heuristic memory stays
-- decayable. Two node flags:
--   is_identity_anchor — an EXPLICIT, sticky pin (an agent/operator sets it via mark_foundational).
--                        Never auto-cleared; an INPUT to the derivation below.
--   is_foundational    — the DERIVED effective flag the decay/re-weight guards read:
--                        is_identity_anchor OR node_type ∈ SELF_NODE_TYPES, recomputed by
--                        foundational.recompute_foundational. The guards (apply_ltd / decay_salience /
--                        merge_nodes) exempt a foundational node from WEAKENING only — LTP /
--                        strengthening is unaffected.
--
-- Both default FALSE, and NO backfill runs here on purpose: the marking is done by the flag-gated
-- recompute_foundational, so the guards stay byte-identical (inert) until the operator arms
-- NMEM_SYM_FOUNDATIONAL_GUARD_ENABLED. Adding the columns is safe/idempotent regardless.
ALTER TABLE symbol_nodes ADD COLUMN IF NOT EXISTS is_identity_anchor BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE symbol_nodes ADD COLUMN IF NOT EXISTS is_foundational BOOLEAN NOT NULL DEFAULT FALSE;

-- Partial index: the guard subqueries only ever ask "is THIS node foundational?" for a small marked
-- set (self-model + pins), so index just the TRUE rows — cheap, and keeps apply_ltd's per-cycle
-- EXISTS() subquery fast.
CREATE INDEX IF NOT EXISTS idx_symbol_nodes_foundational ON symbol_nodes (id) WHERE is_foundational;
