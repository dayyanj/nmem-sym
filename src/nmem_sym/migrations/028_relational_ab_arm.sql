-- Relational active-actuator LIVE A/B eval — per-firing arm log (design §14.4 outcome proof).
--
-- The situated novelty-quota actuator was graduated to default-ACTIVE on an OFFLINE gate
-- (relational_eval.novelty_budget_report: it doesn't erode the novelty budget). That proves
-- it's SAFE, not that it IMPROVES outcomes. To measure the causal effect live, each
-- augment_search firing is assigned an arm — 'active' (actuator focuses C1–C4 enrichment) or
-- 'off' (true activation, the pre-actuator baseline) — by a stable hash of turn_id, and the
-- assignment is recorded here. Analysis joins this arm to symbol_surfacing_ledger.outcome by
-- (owner_agent, turn_id) to compare per-arm goal-credited outcomes.
--
-- One row per firing under eval. Idempotent (PK). Only written when relational_ab_eval_enabled.
-- Kept in sync with schema.sql and bridge.RELATIONAL_AB_ARM_TABLE_SQL.

CREATE TABLE IF NOT EXISTS relational_ab_arm (
    owner_agent  TEXT NOT NULL,
    turn_id      TEXT NOT NULL,
    arm          TEXT NOT NULL,               -- 'active' | 'off'
    created_at   TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    PRIMARY KEY (owner_agent, turn_id)
);
CREATE INDEX IF NOT EXISTS ix_relational_ab_arm_owner ON relational_ab_arm (owner_agent, arm);
