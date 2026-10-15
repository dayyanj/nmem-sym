-- 085: Metacognition Track-1 Slice A0 (OBSERVE, shadow) — the standing-wall registry.
--
-- The first "regulate"-wire substrate: a versioned registry of operation-level "walls" an agent keeps
-- hitting. Slice A0 only OBSERVES — it seeds ACTIVE walls from host facts (a secret-free credential
-- snapshot) and NOMINATES candidate walls from the failure-memory snapshot; it performs NO admission test,
-- goal mutation, concern suspension, principal messaging, or retry authorization (those are A1/A2).
--
-- Two row kinds share the table, deliberately kept distinct (codex pass #2, A0-fix #3):
--   • source_kind='host_fact'       — a deterministic, host-confirmed precondition (e.g. the GitHub token
--     is absent so repo_list_repos/repo_search_code cannot run). operation_key is SET (the registered tool
--     name). state ∈ active (condition holds) | resolved (cleared) | unknown (observer couldn't read it).
--   • source_kind='failure_cluster' — a normalized-reason NOMINATION from symbol_failures. operation_key is
--     NULL (we do NOT invent an operation dependency), state='candidate' (never active from volume alone),
--     and the raw observed text + distilled flag + provenance are preserved for audit (never relabelled).
--
-- Additive + idempotent (CREATE/ADD IF NOT EXISTS). Inert until NMEM_SYM_* metacog_wall_observe is armed.
CREATE TABLE IF NOT EXISTS metacog_wall_registry (
    wall_id              BIGSERIAL PRIMARY KEY,
    owner_agent          TEXT NOT NULL DEFAULT '',
    source_kind          TEXT NOT NULL CHECK (source_kind IN ('host_fact','failure_cluster')),
    wall_key             TEXT NOT NULL,            -- host_fact: the registered tool op; failure_cluster: a stable hash of the normalized reason
    operation_key        TEXT,                     -- SET only for host_fact rows; NULL for nominations (never invented)
    provider             TEXT NOT NULL DEFAULT '',
    resource_scope       TEXT NOT NULL DEFAULT '',
    condition_dependency TEXT NOT NULL DEFAULT '', -- what would clear it (e.g. "env:NMEM_REPO_TOKEN present")
    state                TEXT NOT NULL CHECK (state IN ('active','candidate','unknown','resolved')),
    evidence             JSONB NOT NULL DEFAULT '{}'::jsonb,
    observed_text        TEXT NOT NULL DEFAULT '', -- nomination: the raw sample reason (preserved verbatim, never relabelled)
    distilled            BOOLEAN,                  -- nomination: whether the source reason was distilled (vs a raw tool error)
    provenance           JSONB NOT NULL DEFAULT '{}'::jsonb, -- source row/episode ids, cluster size, snapshot issuer
    confirmed_as_of      DOUBLE PRECISION,         -- epoch secs of the host observation (host_fact) or cluster read
    condition_generation BIGINT NOT NULL DEFAULT 0,
    principal_policy     TEXT NOT NULL DEFAULT '',
    override             JSONB,                    -- authenticated override (A2; always NULL in A0)
    first_seen           DOUBLE PRECISION NOT NULL DEFAULT extract(epoch from now()),
    last_confirmed       DOUBLE PRECISION,
    key_version          INTEGER NOT NULL DEFAULT 1,
    policy_version       INTEGER NOT NULL DEFAULT 1,
    created_at           DOUBLE PRECISION NOT NULL DEFAULT extract(epoch from now()),
    updated_at           DOUBLE PRECISION NOT NULL DEFAULT extract(epoch from now()),
    UNIQUE (owner_agent, source_kind, wall_key, key_version)
);
CREATE INDEX IF NOT EXISTS idx_metacog_wall_owner_state
    ON metacog_wall_registry (owner_agent, state);
