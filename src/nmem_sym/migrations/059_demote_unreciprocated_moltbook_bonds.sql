-- Relational self — make the moltbook reciprocity gate RETROACTIVE (T124 Sybil hardening; codex).
--
-- Migration 056 added outbound_events and the consolidator now refuses to GROUND a moltbook bond
-- on inbound-only evidence. But that gate only fires when a bond is next CONSOLIDATED. A database
-- that grounded a moltbook bond BEFORE the gate existed (an early tester who had
-- moltbook_relational_enabled on) would keep that bond 'grounded' — and the trusted read paths
-- (relational_surface, relational_edges_for_owner grounded_only) would keep surfacing it — even
-- though it never satisfied reciprocity. That is exactly the inbound-only farmed bond the gate is
-- meant to reject. So demote any already-grounded, reciprocation-gated (moltbook) bond that has no
-- self-initiated evidence back to 'speculative'. If it later earns an outbound episode, the
-- consolidator re-grounds it (the status CASE); if it only ever gets more inbound, it stays
-- speculative — the intended posture.
--
-- Scoped to moltbook (the only reciprocation-gated source, mirrors
-- relational_consolidator.RECIPROCATION_GATED_SOURCE_KINDS). Idempotent: a second run matches
-- nothing (already speculative, or now has outbound_events). In practice a no-op — the feature is
-- default-off and unshipped — but it makes the hardening correct-by-construction on any DB.

UPDATE symbol_relational_edges
SET status = 'speculative'
WHERE status = 'grounded'
  AND outbound_events = 0
  AND source_kinds ? 'moltbook';
