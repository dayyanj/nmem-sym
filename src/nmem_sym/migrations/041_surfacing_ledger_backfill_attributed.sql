-- 041: backfill attributed_at for rows already attributed before the column existed (migration 040).
--
-- A non-empty used_ids is proof the echo-back pass ran and found used hypotheses. Without this they
-- read as "not yet attributed" — credit_surfacing would hold recent ones out (then full-set them
-- past grace, losing the attribution) and the echo pass would re-judge them, OVERWRITING the
-- existing result. Only EMPTY legacy used_ids stays NULL (genuinely ambiguous: unattributed vs
-- attributed-nothing-used). Separate from 040 because 040 was already applied (ALTER only) on the
-- editable-mount deploy before this backfill was written — an already-applied migration is
-- immutable, so the backfill lands in a fresh version instead (runs everywhere on next migrate).
UPDATE symbol_surfacing_ledger
   SET attributed_at = COALESCE(credited_at, surfaced_at)
 WHERE attributed_at IS NULL AND used_ids <> '[]'::jsonb;
