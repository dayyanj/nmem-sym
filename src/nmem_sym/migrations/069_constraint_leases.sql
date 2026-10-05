-- 069_constraint_leases.sql — Bucket 2: the principled, reversible replacement for the
-- `auth:<tool>` durable suppression that caused T132 (phantom credential walls hardened into the
-- graph in reference deployments).
--
-- A lease is minted ONLY from a trusted, scoped denial (OutcomeClass.CONSTRAINT_BLOCKED carrying
-- DenialEvidence) — never inferred from result text. It is EXPIRING (reads honor expires_at > now)
-- and REVERSIBLE (state='cleared' + expires_at=now on a newer authoritative permission / a matching
-- authorized success), mirroring the reversible-by-design pattern (symbol_giveup_topics.expires_at /
-- symbol_edges.valid_until) the T132 remediation used to lapse the confabulated walls. A lease is
-- resource-SCOPED: it blocks exactly (operation, resource_scope), not a whole tool.
-- Mirrors nmem_sym.constraint_lease.CONSTRAINT_LEASES_SCHEMA.

CREATE TABLE IF NOT EXISTS constraint_leases (
    constraint_id   TEXT        PRIMARY KEY,   -- deterministic: hash(owner|kind|operation|resource_scope)
    owner_agent     TEXT        NOT NULL,
    kind            TEXT        NOT NULL,       -- ConstraintKind value (authorization/allowlist/…)
    issuer          TEXT        NOT NULL,       -- the trusted component that reported the denial
    operation       TEXT        NOT NULL,
    resource_scope  TEXT        NOT NULL,
    reason_code     TEXT,
    source_event_id TEXT        NOT NULL,       -- the OutcomeEvidence event that (re)minted it
    observed_at     TIMESTAMPTZ NOT NULL,
    expires_at      TIMESTAMPTZ NOT NULL,       -- reads filter expires_at > now (expiry = recheck, not permission)
    recheck_after   TIMESTAMPTZ,
    state           TEXT        NOT NULL DEFAULT 'active',  -- active | cleared
    cleared_at      TIMESTAMPTZ,
    cleared_reason  TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_constraint_leases_active
    ON constraint_leases (owner_agent, expires_at) WHERE state = 'active';
CREATE INDEX IF NOT EXISTS idx_constraint_leases_scope
    ON constraint_leases (owner_agent, operation, resource_scope) WHERE state = 'active';
