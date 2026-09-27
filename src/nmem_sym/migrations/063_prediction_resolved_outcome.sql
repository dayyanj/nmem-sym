-- 063_prediction_resolved_outcome.sql — T13x: the failure "why".
--
-- Store the authoritative outcome text captured when an ONLINE prediction resolves, so the wake
-- can surface a refuted expectation WITH its reason ("predicted success, did NOT hold: 404")
-- rather than a bare miss. Michelle's ask: the difference between "it didn't work" and "it didn't
-- work BECAUSE X" is the difference between repeating a failed action and pivoting — a map of
-- constraints, not a list of failures. Nullable: dreamstate-resolved predictions (no single
-- authoritative outcome text) simply leave it NULL and render without a reason.

ALTER TABLE IF EXISTS symbol_predictions
    ADD COLUMN IF NOT EXISTS resolved_outcome TEXT;
