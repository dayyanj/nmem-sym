-- 068_spine_receipts.sql — the remediation spine's durable at-most-once machinery.
--
-- Shared by every root-cause bucket: a crash-safe idempotency ledger (spine_receipts) keyed by
-- (event_id, consumer, policy_version, binding), and a transactional outbox (spine_outbox) STAGED
-- in the SAME transaction as an effect (so a rolled-back effect never stages, and a committed one
-- always does). NOTE: delivery FROM the outbox (a retrying reader with downstream dedup) is a
-- separate follow-up increment — until it lands the guarantee is "staged atomically", not
-- "delivered". Mirrors nmem_sym.spine_pg.{SPINE_RECEIPTS_SCHEMA, SPINE_OUTBOX_SCHEMA}.
-- Implements the contracts in nmem.spine (ReceiptLedger / AtomicApply).

CREATE TABLE IF NOT EXISTS spine_receipts (
    event_id       TEXT        NOT NULL,
    consumer       TEXT        NOT NULL,
    policy_version INTEGER     NOT NULL,
    binding        TEXT        NOT NULL DEFAULT '',
    disposition    TEXT        NOT NULL,
    applications   JSONB       NOT NULL DEFAULT '[]'::jsonb,
    result         JSONB,
    detail         TEXT,
    created_at     TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (event_id, consumer, policy_version, binding)
);

CREATE TABLE IF NOT EXISTS spine_outbox (
    id             BIGSERIAL PRIMARY KEY,
    event_id       TEXT        NOT NULL,
    topic          TEXT        NOT NULL,
    owner_scope    TEXT        NOT NULL,
    payload_digest TEXT,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    delivered_at   TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS spine_outbox_undelivered
    ON spine_outbox (id) WHERE delivered_at IS NULL;
