-- 081: Source-monitoring S2-pre — FTS GIN indexes for the action + engagement evidence legs.
--
-- S1 measured the source_monitor interaction leg retrieving an agent's own verbatim record only 76% of
-- the time (chat/episode 100%): the action/engagement legs ordered by recency, so on a large repetitive
-- store the target fell outside LIMIT. S2-pre ranks those legs by ts_rank_cd (relevance) instead — and
-- that ranked `@@` filter needs a GIN index on the EXACT tsvector expression the collector uses, or it is
-- a sequential scan over the whole table (141k+ interaction rows on a live agent).
--
-- The tsvector expressions below are byte-identical to source_monitor._SQL_ACTION / _SQL_ENGAGEMENT and to
-- the inline indexes in episodes.EPISODES_TABLE_SQL / interaction_events.INTERACTION_EVENTS_TABLE_SQL. The
-- tables are created by migrations 015 / 020, so they exist by the time this runs. IF NOT EXISTS → a no-op
-- where the runtime table SQL already created the index.
CREATE INDEX IF NOT EXISTS idx_episodes_fts ON symbol_episodes
    USING GIN (to_tsvector('english',
        coalesce(action_type,'') || ' ' || coalesce(actual_outcome,'') || ' ' || coalesce(lessons,'')));

CREATE INDEX IF NOT EXISTS ix_interaction_events_fts ON symbol_interaction_events
    USING GIN (to_tsvector('english',
        coalesce(outcome,'') || ' ' || coalesce(counterpart_ref,'') || ' ' || coalesce(domain,'')));
