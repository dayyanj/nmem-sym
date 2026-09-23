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
