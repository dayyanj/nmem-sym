-- Relational self — decay/expiry (design §9.2, §13.6 was deferred).
--
-- Relationship beliefs accrue via additive sufficient statistics (evidence_mass,
-- sum_weighted_valence) and, until now, only ever grew. A relationship that STOPS
-- being reinforced should cool — lose strength, drop out of the grounded stance, and
-- eventually expire — so the relational self reflects the agent's CURRENT world, not
-- an ever-accumulating past.
--
-- The decay sweep (relational_consolidator.decay_relational_edges) multiplies the
-- additive stats by an age-based factor (half-life), which composes correctly with the
-- additive fold (exp(-t1)·exp(-t2) = exp(-(t1+t2))). To apply that INCREMENTALLY each
-- cycle without double-counting, it needs to know when decay was last applied — that is
-- this column. NULL means "never decayed"; the sweep coalesces to last_reinforced /
-- first_seen for the first decay. Reinforcement (the consolidator upsert) does NOT touch
-- last_decayed: it adds mass; the sweep cools it; the two are independent clocks.
--
-- Idempotent. Kept in sync with schema.sql.

ALTER TABLE symbol_relational_edges ADD COLUMN IF NOT EXISTS last_decayed TIMESTAMP WITH TIME ZONE;
