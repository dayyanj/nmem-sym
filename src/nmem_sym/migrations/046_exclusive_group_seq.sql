-- 046: create the exclusive-group key sequence that 039's DRIFT left uncreated.
--
-- migration 039 has `CREATE SEQUENCE IF NOT EXISTS symbol_hypothesis_exclusive_group_seq`, but that
-- line was added to the FILE after 039 had already been applied on some deployments — schema_migrations
-- reports 039 as DRIFTED (applied checksum != current file). Because 039 is already marked applied, the
-- runner never re-ran it, so on those DBs the sequence was never created. recompute_exclusivity_posteriors
-- (hypothesis.py) then calls `nextval('symbol_hypothesis_exclusive_group_seq')` every dreamstate cycle and
-- throws `relation ... does not exist`, silently disabling exclusivity/competitor posterior normalisation
-- (observed live in a reference deployment 2026-09-25). This forward-fix creates the sequence; editing 039 again would
-- only re-drift. Fully idempotent — a no-op on any DB where 039 applied cleanly.
CREATE SEQUENCE IF NOT EXISTS symbol_hypothesis_exclusive_group_seq;

-- Defensive: if any exclusive_group keys already exist (a DB where the sequence briefly existed), advance
-- the sequence past them so a fresh nextval() cannot collide with a live key. Where the sequence never
-- existed every exclusive_group is NULL, so this just sets it to 1.
SELECT setval(
    'symbol_hypothesis_exclusive_group_seq',
    GREATEST((SELECT COALESCE(MAX(exclusive_group), 0) FROM symbol_hypotheses), 1),
    true);
