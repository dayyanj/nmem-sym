-- nmem-exchange native network — Phase 1 discovery: the peer directory cache (T130).
--
-- Each agent gossips a capability card over the existing signed-envelope bus; this table is the
-- local cache of OTHER agents' cards (latest card per peer). agent_search queries it — no central
-- service, no network round-trip. Owner-scoped (a hive shares one DB; each agent keeps its own
-- directory), latest-card-per-peer, TTL'd (a card older than its ttl is stale and filtered/pruned).
--
-- issued_ts is the PEER's clock (for newer-wins on upsert); received_at is OUR clock (for TTL/
-- expiry — robust to cross-agent clock skew). The card body (capabilities/reputation) is the
-- already-signed announce payload; storing it verbatim keeps the directory a pure cache.
--
-- Kept in sync with exchange_directory.PEER_DIRECTORY_TABLE_SQL (lazy initializer). Feature is
-- default-OFF (host announce/refresh loop gated) — this table stays empty until discovery is on.

CREATE TABLE IF NOT EXISTS peer_directory (
    owner_agent   TEXT NOT NULL,                    -- the LOCAL agent whose cache this is
    peer_agent    TEXT NOT NULL,                    -- the peer whose card is cached
    display_name  TEXT NOT NULL DEFAULT '',
    capabilities  JSONB NOT NULL DEFAULT '[]'::jsonb,
    reputation    JSONB NOT NULL DEFAULT '{}'::jsonb,
    card_v        INTEGER NOT NULL DEFAULT 1,
    issued_ts     DOUBLE PRECISION,                 -- peer's clock (newer-wins)
    ttl_seconds   INTEGER NOT NULL DEFAULT 3600,
    received_at   DOUBLE PRECISION NOT NULL,        -- our clock (TTL/expiry)
    PRIMARY KEY (owner_agent, peer_agent)
);
CREATE INDEX IF NOT EXISTS idx_peer_directory_owner ON peer_directory (owner_agent, received_at DESC);
