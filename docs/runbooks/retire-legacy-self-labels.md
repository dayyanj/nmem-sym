# Retiring pre-refactor self-model rows

**One-off, operator-reviewed, after the structural-identity refactor has run.**

## What is left to do, and why it is now small

Self nodes key on a structural identity — `self:<kind>:<subject>` — and the
back-fill (`self_model.backfill_structural_identity`, run at startup after
migrations) re-keys every row whose identity it can recover, merging the ones that
were only ever a single assessment.

It cannot recover everything. A `self_observation` written before the
stable-label fix persisted only `[{"tier": "self_model", "trigger": ...}]`: the
trigger gives its KIND, but no domain was ever stored, so its SUBJECT is
unrecoverable. Those rows keep their prose key.

**That is the whole remaining set, and identifying it is now exact.** A
pre-refactor row is one whose `normalized_label` does not start with `self:`. No
pattern matching, no guessing which trailing parenthetical is a metric — the
question three review rounds could not answer from prose is answered by the key.

Earlier versions of this runbook listed regex patterns for labels like
`I'm fixated on the X drive — it fired N times consecutively` and
`Agent 'a' is strong in … (30 total symbols)`. Those were wrong: those producers
build `SelfObservation` objects that are **never persisted** (they drive pressure
and counts), so no such row can exist. Only `record_observations`,
`derive_assessments` and `detect_trends` ever wrote self nodes.

## Procedure

1. **List what is left.** Read-only, exact.

   ```sql
   SELECT id, node_type, label, groundedness, updated_at
   FROM symbol_nodes
   WHERE node_type IN ('self_capability', 'self_limitation', 'self_coverage',
                       'self_trend', 'self_observation')
     AND NOT archived
     AND normalized_label NOT LIKE 'self:%'
   ORDER BY node_type, label;
   ```

   `stats['introspection']['legacy_chained']` reports this same count, so it can
   be watched without a query.

2. **Check a structural replacement exists** for each one, before retiring it.
   The subject cannot be read off the row, so this is a judgement call — that is
   why a person does it:

   ```sql
   SELECT id, label, normalized_label, groundedness
   FROM symbol_nodes
   WHERE node_type = $1 AND NOT archived AND normalized_label LIKE 'self:%'
   ORDER BY label;
   ```

   Match by reading: the legacy row `I have very few nodes about event` is
   replaced by the row keyed `self:node_count:event`. No replacement, or a
   less-grounded one, means **leave the row** — it will be replaceable after more
   cycles.

3. **Archive by explicit id.** Never by pattern.

   ```sql
   UPDATE symbol_nodes SET archived = TRUE, updated_at = NOW()
   WHERE id = ANY($1::bigint[]);
   ```

   ARCHIVE — never DELETE. These rows are the agent's observation history and are
   meant to fade while staying queryable. The unique index is partial
   (`WHERE NOT archived`), so archiving releases the key.

4. **Confirm.** `duplication` should sit at 1.0 and `legacy_chained` should fall
   to 0. Both are exact measures now, not heuristics.

## Why this is not automated

Steps 1 and 3 could be. Step 2 cannot: matching a prose label to its structural
replacement requires reading both, and getting it wrong archives a real
observation. The set is small, bounded, and shrinks to nothing. Automating it
would mean re-deriving a subject from prose, which is exactly what the refactor
exists to stop doing.

The general fix is PROVENANCE — marking, at ingest, that a node came from the
agent's own journal via LTM. That is root cause #2 in the remediation plan and
would also settle the goal-bookkeeping question that `_GOAL_BOOKKEEPING_SQL`
currently approximates.
