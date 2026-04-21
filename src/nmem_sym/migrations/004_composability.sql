-- Procedural composability: prerequisite chains and depth tracking
-- Source: procedural.py COMPOSABILITY_MIGRATION_SQL

ALTER TABLE symbol_procedures ADD COLUMN IF NOT EXISTS
    prerequisite_ids JSONB NOT NULL DEFAULT '[]';
ALTER TABLE symbol_procedures ADD COLUMN IF NOT EXISTS
    depth INTEGER NOT NULL DEFAULT 0;
