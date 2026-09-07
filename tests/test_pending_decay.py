"""Pending-utterance decay (R4) — folded into the retention sweep.

Proves the two blocks added to dreamstate.run_retention: stale undelivered utterances flip
to 'dropped' (auditable), and old delivered/dropped rows are hard-pruned — inheriting
RETENTION_ENABLED, batching, and the once-per-dreamstate-cycle scheduling.
"""
import pytest

from nmem_sym import config as sym_config
from nmem_sym.dreamstate import run_retention


class RetentionFakePool:
    """Records execute() calls; returns 'UPDATE n' for the pending flip and 'DELETE 0' for
    every batched delete (so each _delete_batched stops after one empty batch)."""

    def __init__(self):
        self.calls = []

    async def execute(self, sql, *args):
        self.calls.append((" ".join(sql.split()), args))
        if " ".join(sql.split()).startswith("UPDATE symbol_pending_utterances"):
            return "UPDATE 2"
        return "DELETE 0"


@pytest.mark.asyncio
async def test_pending_utterance_decay_sweeps(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "retention_enabled", True)
    monkeypatch.setattr(sym_config.settings, "pending_utterances_enabled", True)
    monkeypatch.setattr(sym_config.settings, "retention_pending_utterance_ttl_days", 14)
    monkeypatch.setattr(sym_config.settings, "retention_pending_utterance_delivered_ttl_days", 30)
    pool = RetentionFakePool()

    counts = await run_retention(pool)

    # stale pending → dropped UPDATE fired with the (shorter) TTL param
    upd = [(s, a) for s, a in pool.calls if s.startswith("UPDATE symbol_pending_utterances")]
    assert upd, "no pending-utterance UPDATE issued"
    assert "status = 'dropped'" in upd[0][0]
    assert "status = 'pending'" in upd[0][0]
    assert upd[0][1] == (14,)
    assert counts["utterance_pending_dropped"] == 2

    # delivered/dropped history hard-pruned via _delete_batched
    dele = [s for s, _ in pool.calls if "DELETE FROM symbol_pending_utterances" in s]
    assert dele, "no pending-utterance DELETE issued"
    assert "status IN ('delivered', 'dropped')" in dele[0]
    assert "utterance_pruned" in counts


@pytest.mark.asyncio
async def test_retention_disabled_is_a_noop(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "retention_enabled", False)
    pool = RetentionFakePool()
    counts = await run_retention(pool)
    assert counts == {"total": 0}
    assert pool.calls == []


@pytest.mark.asyncio
async def test_sweep_skipped_when_feature_disabled(monkeypatch):
    # Retention on, but the utterance feature off → don't run the (doomed) sweep at all.
    monkeypatch.setattr(sym_config.settings, "retention_enabled", True)
    monkeypatch.setattr(sym_config.settings, "pending_utterances_enabled", False)
    pool = RetentionFakePool()
    counts = await run_retention(pool)
    assert "utterance_pending_dropped" not in counts
    assert not any("symbol_pending_utterances" in s for s, _ in pool.calls)


@pytest.mark.asyncio
async def test_missing_table_is_contained(monkeypatch):
    """Feature enabled but the table not yet created (no utterance stored) → the sweep's
    exception is contained, not fatal — the rest of retention still runs."""
    monkeypatch.setattr(sym_config.settings, "retention_enabled", True)
    monkeypatch.setattr(sym_config.settings, "pending_utterances_enabled", True)

    class BadOnUtterance(RetentionFakePool):
        async def execute(self, sql, *args):
            if "symbol_pending_utterances" in sql:
                raise RuntimeError('relation "symbol_pending_utterances" does not exist')
            return await super().execute(sql, *args)

    pool = BadOnUtterance()
    counts = await run_retention(pool)          # must not raise
    assert "total" in counts
    assert "utterance_pending_dropped" not in counts   # sweep skipped cleanly
