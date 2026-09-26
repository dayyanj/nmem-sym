-- T120 (recovery redesign): record WHY an edge was depressed, so recovery can re-open only edges
-- suppressed by a CONTRADICTION (falsified belief, recovery-eligible after a regime change) and never
-- edges quieted by DISUSE (a traversed-unused reflex — those recover via re-use, not confirming memory)
-- or by a CAPABILITY drop (recovers when accuracy improves). This is the disuse-vs-falsity distinction
-- that stops recovery re-fuelling a true-but-unproductive failure reflex ("consensus of the exhausted").
--
-- NULL = suppressed before cause-tracking existed (unknown cause) → EXCLUDED from recovery by design:
-- recovery only ever acts on go-forward contradictions, immunising it against the existing suppressed
-- backlog (e.g. the DJ-AI-config disuse cluster whose saturation misfired the first recovery build).
ALTER TABLE symbol_edges ADD COLUMN IF NOT EXISTS last_ltd_cause TEXT;
