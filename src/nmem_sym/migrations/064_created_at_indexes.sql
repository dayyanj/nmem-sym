-- 064_created_at_indexes.sql — T13x D3: index created_at for the wake subgraph-diff.
--
-- The wake subgraph-diff counts "what changed in the last N hours" over symbol_edges.created_at
-- and symbol_nodes.created_at. Neither column was indexed, so on a large graph those counts (and
-- the example-edges scan) were seq scans. These indexes make the recent-window range fast; the
-- read is also per-query-timeout-bounded in continuity_inputs so it can never stall re-entry.

CREATE INDEX IF NOT EXISTS idx_symbol_edges_created ON symbol_edges (created_at);
CREATE INDEX IF NOT EXISTS idx_symbol_nodes_created ON symbol_nodes (created_at) WHERE NOT archived;
