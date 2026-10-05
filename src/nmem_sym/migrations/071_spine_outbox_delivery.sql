-- 071_spine_outbox_delivery.sql — delivery bookkeeping for the spine outbox worker.
--
-- spine_outbox (mig 068) stages notifications atomically with an effect; this adds the columns a
-- retrying DELIVERY worker needs: an attempt counter + exponential-backoff next-attempt time + a
-- dead-letter flag (a poison message stops retrying and is kept for inspection, never silently
-- dropped) + the last error. Idempotent ADD COLUMN IF NOT EXISTS so it is safe on an existing
-- spine_outbox. Mirrors nmem_sym.spine_pg.SPINE_OUTBOX_SCHEMA + nmem_sym.spine_outbox_worker.

ALTER TABLE spine_outbox ADD COLUMN IF NOT EXISTS attempts        INT         NOT NULL DEFAULT 0;
ALTER TABLE spine_outbox ADD COLUMN IF NOT EXISTS next_attempt_at TIMESTAMPTZ;
ALTER TABLE spine_outbox ADD COLUMN IF NOT EXISTS dead            BOOLEAN     NOT NULL DEFAULT false;
ALTER TABLE spine_outbox ADD COLUMN IF NOT EXISTS last_error      TEXT;

-- The claim query's partial index: oldest DUE, undelivered, not-dead.
CREATE INDEX IF NOT EXISTS spine_outbox_due
    ON spine_outbox (id) WHERE delivered_at IS NULL AND dead = false;
