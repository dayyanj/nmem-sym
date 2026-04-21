-- Add expected_by deadline to predictions for temporal awareness.
-- Estimated from causal chain length during prediction creation.
-- Short chains resolve faster → earlier expected_by.

ALTER TABLE symbol_predictions ADD COLUMN IF NOT EXISTS
    expected_by TIMESTAMPTZ;

CREATE INDEX IF NOT EXISTS idx_predictions_expected_by
    ON symbol_predictions (expected_by ASC)
    WHERE status = 'pending' AND expected_by IS NOT NULL;
