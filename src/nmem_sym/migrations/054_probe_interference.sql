-- 054: Probe interference classification (Integrated Agency, Phase 2.2 — Michelle's Probe-to-State gate).
--
-- Each designed probe is classified `interference`: 'low' = the test only OBSERVES and cannot change the
-- state of the thing it's testing; 'high' = the action could MUTATE that state (write/create/delete/send,
-- or a "read" that bumps a last-accessed/lock/counter on the subject). A high-interference probe risks the
-- OBSERVER EFFECT — forcing its own hunch to look true by changing the environment it measures — so the
-- flag surfaces in the propose-only review and becomes a hard gate for execution (2.2a'). Unclassified →
-- 'high' (conservative). Also added idempotently by reflection._ensure_table at runtime.
ALTER TABLE IF EXISTS symbol_probe_proposals
    ADD COLUMN IF NOT EXISTS interference text;
