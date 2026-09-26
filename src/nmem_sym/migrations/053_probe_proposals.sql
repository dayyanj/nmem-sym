-- 053: Probe proposals (Integrated Agency, Phase 2.2 — the Probe rung).
--
-- The autonomous probe cycle picks UNSTABLE-MIDDLE self-observations (moderate confidence AND semantically
-- near a failure cluster — the edges where the agent is most likely to be "fluently wrong") and designs a
-- falsification probe for each. In PROPOSE-ONLY rollout (reflection_probe_execute off) it logs the claim +
-- the probe plan + the selection scores here without running anything, so the target selection and probe
-- design can be reviewed on live data first. In execution mode the same row carries outcome + cause.
-- Also created lazily at runtime by reflection._ensure_table (this migration is schema-tracking).
CREATE TABLE IF NOT EXISTS symbol_probe_proposals (
    id                bigserial PRIMARY KEY,
    owner_agent       text NOT NULL,
    obs_kind          text NOT NULL,
    obs_subject       text NOT NULL,
    claim             text,
    probe_plan        text,
    candidate_score   double precision,
    confidence        double precision,
    failure_proximity double precision,
    executed          boolean NOT NULL DEFAULT false,
    outcome           text,
    cause             text,
    created_at        double precision NOT NULL DEFAULT 0
);

-- One OPEN (un-executed) proposal per hunch: a re-proposal on the next cycle refreshes it (ON CONFLICT)
-- rather than spamming a new row. Once executed, the row is retained as history and a fresh one may open.
CREATE UNIQUE INDEX IF NOT EXISTS idx_probe_open_unique
    ON symbol_probe_proposals (owner_agent, obs_kind, obs_subject)
    WHERE NOT executed;
