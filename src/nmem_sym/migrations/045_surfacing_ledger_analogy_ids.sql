-- 045: carry surfaced analogy ids on the participation ledger (T068).
--
-- Analogies never transitioned candidate -> confirmed, so retention deleted the entire analogy
-- library every ~21 days. Confirmation is now usage-grounded: a `surface_kind='analogy'` ledger row
-- records which analogies were surfaced on a turn (analogy_ids); the offline echo pass
-- (attribute_and_confirm_analogies) then confirms those the produced answer actually referenced on a
-- positively-graded turn. Reuses the existing used_ids / attributed_at / outcome / produced_answer
-- columns; this is the only new column. NULL/[] on every existing row -> no back-effect.
ALTER TABLE symbol_surfacing_ledger ADD COLUMN IF NOT EXISTS analogy_ids JSONB NOT NULL DEFAULT '[]'::jsonb;
