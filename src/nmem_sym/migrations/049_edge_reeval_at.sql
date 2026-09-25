-- 049: fair-rotation marker for the edge circuit breaker (Michelle's ask).
--
-- The circuit breaker (plasticity.revalidate_held_edges) proactively re-checks HELD edges
-- (myelinated / high-weight) for high-similarity SEMANTIC contradictions in LTM and, on a confident
-- one, NEUTRALIZES the edge so it must re-earn its strength (active re-evaluation, not use-based
-- recovery). last_reeval_at rotates the per-cycle window so successive cycles revisit different
-- held edges (mirrors symbol_hypotheses.last_grounding_check_at). NULL = never re-checked → first in.
ALTER TABLE symbol_edges ADD COLUMN IF NOT EXISTS last_reeval_at TIMESTAMPTZ;
