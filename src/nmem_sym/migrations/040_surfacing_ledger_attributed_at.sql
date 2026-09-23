-- 040: distinguish "echo-back attributed, nothing used" from "not yet attributed".
--
-- T048: `used_ids` defaults to '[]'::jsonb ("empty until attributed") and the echo-back pass ALSO
-- writes '[]' when the LLM judges that the answer used none of the surfaced hypotheses — so the two
-- states are byte-identical, and credit_surfacing's empty-`used_ids` branch gave a fully-unused
-- surface FULL LTP on every surfaced edge. `attributed_at` records that the echo-back pass ran, so
-- credit_surfacing can treat attributed-nothing-used (light refresh only) differently from
-- not-yet-attributed (wait for attribution / legacy fallback). NULL = not attributed (all existing
-- rows self-heal: the echo-back pass re-attributes uncredited '[]' rows and stamps this).
ALTER TABLE symbol_surfacing_ledger ADD COLUMN IF NOT EXISTS attributed_at TIMESTAMP WITH TIME ZONE;

-- Backfill rows that were ALREADY attributed before this column existed: a non-empty used_ids is
-- proof the echo-back pass ran and found used hypotheses. Without this they'd read as "not yet
-- attributed" — the credit filter would hold them out (then full-set them past grace, losing the
-- attribution) and the echo pass would re-judge them, overwriting the existing result. Only EMPTY
-- legacy used_ids stays NULL (genuinely ambiguous: unattributed vs attributed-nothing-used).
UPDATE symbol_surfacing_ledger
   SET attributed_at = COALESCE(credited_at, surfaced_at)
 WHERE attributed_at IS NULL AND used_ids <> '[]'::jsonb;
