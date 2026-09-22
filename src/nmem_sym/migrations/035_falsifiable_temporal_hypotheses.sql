-- 035: make a hypothesis falsifiable, and make its truth time-bounded.
--
-- MEASURED PROBLEM (restored 19 Sep copy of a live brain, 482 hypotheses):
--
--   polarity 'confirms'                    402  99.3%
--   polarity 'refutes'                       3   0.7%
--   edge_appearance naming an edge type
--     that is not in the graph vocabulary  182  59.1%
--   no test_predicate at all                77  16.0%
--   status = 'disputed'                      0  EVER
--   status = 'speculative'                 459  95.2%
--
-- The hypotheses are constructed to be unfalsifiable. The predicate carries ONE
-- `watch_for` observation plus a polarity LABEL, and the generator prompt says
-- "usually confirms" — so the model complies and the test can only ever succeed.
-- A system that cannot be wrong cannot learn, and until this changes no
-- behavioural improvement can be attributed to the hypothesis channel even in
-- principle.
--
-- TEMPORAL REASONING. Truth here is time-bounded: a relationship that holds today
-- may not hold next month, and one that fails today may start holding later. Two
-- consequences the old model could not express:
--
--   1. `status` was a TERMINAL transition, so "I was mistaken" and "the world
--      moved on" both had to be recorded as `disputed`. Those are different
--      lessons. Treating a regime change as an error teaches the agent to
--      distrust a belief that was correct when formed; treating an error as a
--      regime change teaches it never to correct anything.
--
--   2. A hypothesis with no deadline can never be refuted by SILENCE, which is
--      why 95.2% sit in `speculative` forever. They do not fail, they are simply
--      never revisited. A horizon converts absence of evidence into evidence.
--
-- `symbol_edges` already carries valid_from/valid_until ("NULL = always true",
-- "NULL = still true") and the relational lane uses them; the symbolic lane never
-- has — all 2,308 of her edges have both NULL. This migration brings hypotheses
-- onto the same footing so the watcher can ask "did this hold AT THE TIME".

BEGIN;

ALTER TABLE symbol_hypotheses
    -- When the claim is asserted to start/stop holding. NULL from = as long as
    -- we have known about it; NULL until = still holding. Mirrors symbol_edges.
    ADD COLUMN IF NOT EXISTS valid_from   TIMESTAMPTZ,
    ADD COLUMN IF NOT EXISTS valid_until  TIMESTAMPTZ,
    -- By when the test should have produced an observation. Past this with no
    -- confirming evidence, silence counts as refutation for a falsifiable test.
    ADD COLUMN IF NOT EXISTS horizon_at   TIMESTAMPTZ,
    -- Why the hypothesis left 'grounded'. Distinguishes the two lessons above
    -- without overloading `status`.
    ADD COLUMN IF NOT EXISTS closure_reason TEXT;

COMMENT ON COLUMN symbol_hypotheses.valid_until IS
    'NULL = still holding. Set when a grounded hypothesis stops holding (lapsed), '
    'which is NOT the same as it having been wrong (disputed).';
COMMENT ON COLUMN symbol_hypotheses.horizon_at IS
    'Deadline for the test. Absence of evidence past this refutes a falsifiable '
    'hypothesis — without it a hypothesis simply never fails (95.2% observed).';
COMMENT ON COLUMN symbol_hypotheses.closure_reason IS
    'refuted_by_evidence | refuted_by_silence | lapsed_regime_change | superseded';

-- Finding the work: what is due for a verdict, and what is currently believed.
CREATE INDEX IF NOT EXISTS idx_hypotheses_horizon_due
    ON symbol_hypotheses (horizon_at)
    WHERE status = 'speculative' AND horizon_at IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_hypotheses_currently_holding
    ON symbol_hypotheses (status)
    WHERE status = 'grounded' AND valid_until IS NULL;

-- Existing grounded rows are asserted to hold from when they were made. Left
-- deliberately conservative: no horizon is back-filled, because inventing a
-- deadline retrospectively would refute a batch of old hypotheses by silence on
-- the first sweep, and that is a claim about the past we have no evidence for.
UPDATE symbol_hypotheses
SET valid_from = created_at
WHERE status = 'grounded' AND valid_from IS NULL;

COMMIT;
