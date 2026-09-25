-- 045: persistent once-a-day rate-limit for the opt-in absence check-in (Chronos Phase 3/4b).
--
-- When a person who usually appears by now hasn't (anticipation.unusual_absence), the agent may send
-- ONE gentle "haven't heard from you" note via the proactive-push path. `last_absence_notice_at` stamps
-- when that last fired so a restart can't re-fire it the same day (the founder is sensitive to repeated
-- outreach). NULL = never sent. Also declared in TEMPORAL_EXPECTATIONS_TABLE_SQL's lazy CREATE; this
-- ALTER covers rows created before the column existed. Kept in lockstep with that table SQL.
ALTER TABLE IF EXISTS symbol_temporal_expectations
    ADD COLUMN IF NOT EXISTS last_absence_notice_at DOUBLE PRECISION;
