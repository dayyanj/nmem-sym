-- Relational self — distinct-instance episode ledger (design §13.5).
--
-- Episode grounding (relational_ground_episodes) requires that a belief has been
-- evidenced on ≥N distinct OCCASIONS, not merely by ≥N events. Until now episode_count
-- was accumulated additively per consolidation batch. That is correct for producers that
-- emit one event per instance (surfacing, approval, social, delegation) — but WRONG for a
-- producer whose single instance emits several lifecycle events across DIFFERENT batches
-- (an obligation: imposed → missed → fulfilled). Each batch re-counted the same instance,
-- inflating episode_count and falsely grounding the belief on one obligation.
--
-- This table durably records one row per DISTINCT (belief, instance-turn). The consolidator
-- inserts each batch's turn_ids idempotently (ON CONFLICT DO NOTHING) and derives
-- episode_count as the cross-batch distinct count — so a multi-event instance counts once,
-- regardless of how its events are split across batches. Single-event producers are
-- unaffected (one instance = one turn_id = one episode, as before).
--
-- Idempotent. Kept in sync with schema.sql and relational_consolidator.RELATIONAL_EPISODES_TABLE_SQL.

CREATE TABLE IF NOT EXISTS symbol_relational_episodes (
    owner_agent     TEXT NOT NULL,
    counterpart_ref TEXT NOT NULL,
    relation        TEXT NOT NULL,
    domain          TEXT NOT NULL DEFAULT '',
    turn_id         TEXT NOT NULL,
    first_seen      TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    PRIMARY KEY (owner_agent, counterpart_ref, relation, domain, turn_id)
);

-- BACKFILL (codex P1): on an existing deployment the ledger starts empty while beliefs
-- already carry a historical episode_count from the additive era, and the events that
-- produced them are already consumed (their turn_ids are unrecoverable). Because
-- episode_count is now written ABSOLUTE from this ledger, the first post-upgrade event
-- for such a belief would overwrite (say) 3 with the ledger's 0/1 and DEMOTE a grounded
-- relationship to speculative. Seed the ledger with N synthetic instance rows per belief
-- so the absolute count starts from the preserved historical value; a real future turn
-- adds to it. Synthetic ids are namespaced ('__backfill__:{i}') so they can never collide
-- with — nor be re-counted against — a real turn_id. Only seeds beliefs that have NO
-- ledger rows yet, so it is idempotent and safe to re-run (and to mirror in _ensure_table).
INSERT INTO symbol_relational_episodes (owner_agent, counterpart_ref, relation, domain, turn_id)
SELECT re.owner_agent, re.counterpart_ref, re.relation, re.domain, '__backfill__:' || g
FROM symbol_relational_edges re
CROSS JOIN LATERAL generate_series(1, re.episode_count) AS g
WHERE re.episode_count > 0
  AND NOT EXISTS (
      SELECT 1 FROM symbol_relational_episodes e
      WHERE e.owner_agent = re.owner_agent AND e.counterpart_ref = re.counterpart_ref
        AND e.relation = re.relation AND e.domain = re.domain)
ON CONFLICT DO NOTHING;

-- LEGACY OBLIGATION EVENTS (codex): obligation transitions were RECORDED into
-- symbol_interaction_events before obligation was un-deferred from consolidation (the
-- reverse-channel hook is gated on relational_self, not on consolidation), so an existing
-- deployment may hold UNCONSUMED obligation events in the OLD shape — name-keyed
-- counterpart_ref, no metadata.name, no source_ref.turn_id. Now that consolidation claims
-- 'obligation', rewrite them to the new scheme first (else they'd form a dead name-keyed
-- belief with 0 episodes, split from requestor:{id}): rekey to requestor:{requester_id},
-- move the old name into metadata.name, and inject the instance turn_id derived from
-- event_id (obligation:{owner}:{id}:{created}:{deadline}:{kind}) by dropping the final
-- :kind — reproducing the new producer's turn_id EXACTLY, so a reused id / renegotiated
-- deadline stays distinct and a legacy-missed + post-upgrade-fulfilled of the same
-- obligation share one episode. Idempotent (NOT LIKE 'requestor:%'). Mirrors consolidator.
UPDATE symbol_interaction_events e
SET counterpart_ref = 'requestor:' || (e.source_ref->>'requester_id'),
    metadata = COALESCE(e.metadata, '{}'::jsonb) || jsonb_build_object('name', e.counterpart_ref),
    source_ref = e.source_ref || jsonb_build_object(
        'turn_id', regexp_replace(e.event_id, ':[^:]*$', ''))
WHERE e.source_kind = 'obligation'
  AND e.consumed_at IS NULL
  AND e.counterpart_ref NOT LIKE 'requestor:%'
  AND e.source_ref ? 'requester_id'
  AND e.source_ref ? 'obligation_id';
