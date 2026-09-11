-- Drive backoff ledger (design §8.4 / §10.2-R4) — the recall-drive contract's
-- negative-result ledger.
--
-- A `no_match` recall (searched the store, found nothing relevant) records futility
-- here so the producer (the `seed_recall` pump) and firing eligibility SUSPEND
-- re-attempting that query until `next_retry_at` (exponential), instead of re-seeding
-- the same dead query on every pursuit (the observed recall OVERPRODUCTION / ~65%
-- drive_intent abandonment). A query reopens only when `corpus_revision` advances
-- (new memory ingested that could now match) or the row is cleared by a `surfaced`
-- retrieval. Owner-scoped + durable — survives restart/eviction, unlike the in-memory
-- concern metadata the old path relied on.
--
-- I5 INVARIANT (never assert "impossible" from a non-attempt): ONLY a real `no_match`
-- increments `no_result_count`. `unavailable` / `infra_fail` / `cancelled` /
-- `abandoned` are NON-attempts — they may set a short admission delay but NEVER
-- accrue futility.
--
-- Gated behind NMEM_SYM_DRIVES_CONTRACT_RECALL; inert until the bridge consults it.
-- Idempotent. Kept in sync with schema.sql.

CREATE TABLE IF NOT EXISTS drive_backoff (
    id                 BIGSERIAL   PRIMARY KEY,
    owner              TEXT        NOT NULL,              -- normalized owner; NEVER NULL (a NULL owner reads as "unrestricted" in agency SQL — design §9.1)
    drive              TEXT        NOT NULL,              -- 'recall' (the only contract drive for now)
    action             TEXT        NOT NULL,              -- 'recall'
    target_kind        TEXT        NOT NULL,              -- 'query'
    target_fingerprint TEXT        NOT NULL,              -- normalized full query + scope (NOT the 200-char truncation at seed time)
    corpus_revision    BIGINT      NOT NULL DEFAULT 0,    -- source version when futility was recorded; reopen when the live revision exceeds it
    no_result_count    INTEGER     NOT NULL DEFAULT 0,    -- real no_match count (drives the exponential); non-attempts never touch this
    first_seen         TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_outcome       TEXT,                              -- last typed outcome written (observability)
    next_retry_at      TIMESTAMPTZ,                       -- suspended until this instant; NULL = not suspended
    updated_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (owner, drive, action, target_kind, target_fingerprint)
);

-- Eligibility projection load: "which targets are suspended right now for this owner/drive".
CREATE INDEX IF NOT EXISTS idx_drive_backoff_retry
    ON drive_backoff (owner, drive, next_retry_at)
    WHERE next_retry_at IS NOT NULL;
