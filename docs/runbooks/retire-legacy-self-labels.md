# Retiring legacy metric-bearing self-model labels

**One-off, operator-reviewed. Not automated, and deliberately so.**

## Why this is a runbook and not a retention sweep

Before the stable-identity fix, self-model labels inlined a moving metric — an
accuracy, a node count, `(+23% over last 4 cycles)`. That changed
`normalized_label`, which is half the upsert key, so every snapshot minted a new
row instead of deepening one. The write path is fixed. The rows written before it
remain, and on Michelle there are roughly 28 of them (27 `self_observation`, 1
`self_trend` — the trend matters most, because trends are surfaced into the
agent's own prompt).

An automated sweep was written twice and removed twice, after three review rounds.
The guard has to answer one question — *are these two rows the same observation?*
— and there are only two ways to answer it:

1. **From the label.** Unsound, because the domain is an unconstrained
   interpolation. Prefix matching archived a different domain (`…about event` is a
   prefix of `…about event_sequence (3 total)`). A chain of end-anchored strips
   cascaded, so the count rule fired and then a later rule ate the domain's own
   parenthetical. Full-template matching fixed both of those and *still* cannot
   separate a legacy `…about thing` carrying "(3 total)" from a current row whose
   domain is literally `thing (3 total)` — node-type strings are arbitrary.
2. **From structured identity.** Impossible for these rows. The pre-fix writer
   persisted only `[{"tier": "self_model", "trigger": ...}]`: no domain, no data.
   The information needed to identify them was never written.

A wrong archive destroys an observation silently. ~28 rows, once, on one
deployment does not justify that risk — so a person confirms them instead.

## Procedure

1. **List the candidates.** Read-only.

   ```sql
   SELECT id, node_type, label, groundedness, updated_at
   FROM symbol_nodes
   WHERE node_type IN ('self_observation', 'self_trend')
     AND NOT archived
     AND label ~ '\([0-9]+( total| symbols|% over last [0-9]+ cycles)?\)$|^My (integration bridge has|hypothesis hit rate dropped)| — it (fired|accounts for)| times but it never fired$'
   ORDER BY node_type, label;
   ```

2. **For each row, confirm by eye** that the trailing value is a METRIC and not
   part of the subject. `I have very few nodes about event (3 total)` is a legacy
   metric. `I have very few nodes about Unicode block (128 symbols)` is a domain
   that happens to end in a parenthetical — leave it.

3. **Check a replacement exists** before retiring anything, so the observation
   history is not lost:

   ```sql
   SELECT label, groundedness FROM symbol_nodes
   WHERE node_type = $1 AND NOT archived AND label = $2;  -- the stripped label
   ```

   No replacement, or a less-grounded one, means **leave the row**. It will be
   retired on a later pass once the current writer has run enough cycles.

4. **Archive by explicit id.** Never by pattern.

   ```sql
   UPDATE symbol_nodes SET archived = TRUE, updated_at = NOW()
   WHERE id = ANY($1::bigint[]);
   ```

   ARCHIVE — never DELETE. These rows are the agent's observation history and are
   meant to fade while staying queryable.

5. **Confirm the effect** on the metric:

   ```sql
   -- stats['introspection'] surfaces this; duplication should fall toward 1.0
   -- and legacy_chained toward 0.
   ```

## Related

- `self_model.legacy_to_canonical_sql` — the same mapping, kept for the
  duplication METRIC only, where a wrong collapse over-reports a number instead
  of destroying an observation.
- `migrations/034_retire_orphaned_self_assessments.sql` — the enrichment orphans
  (` BECAUSE: ` chains) are a separate, narrower case with a delimiter the writer
  introduced; that one is twin-guarded and dry-run verified.
- Root cause #2 in the remediation plan (provenance marking) is what would make
  this automatable.
