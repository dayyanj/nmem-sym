-- 044: temporal expectations (Chronos Phase 3) — learned per-(agent, person) arrival rhythm.
--
-- Per person, a distribution over the local hour-of-day: how many distinct days that person has
-- interacted in each hour. p(hour) = bucket.days / days_active gives "how likely they appear in this
-- hour," from which the agent anticipates ("they'll appear soon") and notices deviations ("unusual").
-- The arrival signal is a real human turn, recorded by the chat path (symbol_interaction_events is
-- graph-entity engagement, not human arrivals). Also created lazily by TEMPORAL_EXPECTATIONS_TABLE_SQL
-- on the record/anticipation paths, so this migration is belt-and-braces for schema tracking.
CREATE TABLE IF NOT EXISTS symbol_temporal_expectations (
    owner_agent      text NOT NULL,
    counterpart_ref  text NOT NULL,
    buckets          jsonb NOT NULL DEFAULT '{}'::jsonb,
    days_active      integer NOT NULL DEFAULT 0,
    last_active_day  text,
    last_seen        double precision,
    updated_at       double precision NOT NULL DEFAULT 0,
    PRIMARY KEY (owner_agent, counterpart_ref)
);
