"""T040 — restart must apply only DOWNTIME decay to a rehydrated concern, not the whole span since
last_reinforced.

The persisted `pressure` already reflects every in-session decay up to the flush moment, so the load
must decay only `now − pressure_saved_at` (the flush→boot gap). Decaying from `last_reinforced`
double-counts the pre-flush span and over-erases still-actionable concerns on a frequently-restarting
agent. Legacy rows (no snapshot) fall back to last_reinforced for one boot.

DB-free: a mock pool feeds the load path a single row; a real ConcernStore holds the result.
"""
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from nmem_sym import config as sym_config
from nmem_sym.bridge import SymbolBridge
from nmem_sym.concerns import ConcernStore, concern_key
from nmem_sym.drives import DriveAccumulator
from tests.test_bridge import make_mock_graph


def _row(**over):
    now = time.time()
    base = {
        "key": concern_key("novelty", "region", {"r": "x"}),
        "drive": "novelty", "target_kind": "region", "target_ref": {"r": "x"},
        "description": "", "pressure": 0.5, "times_reinforced": 1, "times_acted": 0,
        "created_at": now - 1000.0, "last_reinforced": now - 1000.0,
        "activation_hint": "", "owner_agent": "",
        "pressure_saved_at": now - 10.0,          # flushed 10s ago (short downtime)
    }
    base.update(over)
    return base


def _bridge_with_rows(rows, monkeypatch):
    monkeypatch.setattr(sym_config.settings, "concern_persistence_enabled", True)
    b = SymbolBridge(make_mock_graph())
    store = ConcernStore(floor=0.05, max_per_drive=50, decay_rate=0.001)
    b._drives = SimpleNamespace(concerns=store)
    b._graph.pool.fetch = AsyncMock(return_value=rows)
    return b, store


@pytest.mark.asyncio
async def test_load_decays_only_downtime_not_since_last_reinforced(monkeypatch):
    # last_reinforced is 1000s ago; the OLD code decayed 0.5 − 0.001*1000 < 0 → dropped. With the
    # snapshot (10s ago) only ~0.01 decays, so the concern survives.
    b, store = _bridge_with_rows([_row()], monkeypatch)
    await b._maybe_load_concerns()
    c = store.get(concern_key("novelty", "region", {"r": "x"}))
    assert c is not None                                     # survived (downtime-only decay)
    assert c.pressure == pytest.approx(0.5 - 0.001 * 10, abs=0.02)


@pytest.mark.asyncio
async def test_load_restores_suspended_until(monkeypatch):
    """T078: a persisted suspension deadline is restored on load, so a backed-off concern stays
    suspended across a restart instead of re-firing its (LLM-costed) action once per boot."""
    now = time.time()
    future = now + 3600.0
    b, store = _bridge_with_rows([_row(suspended_until=future)], monkeypatch)
    await b._maybe_load_concerns()
    c = store.get(concern_key("novelty", "region", {"r": "x"}))
    assert c is not None
    assert c.suspended_until == pytest.approx(future)        # restored, not reset to 0.0
    assert c.is_suspended(now)                                # still suspended after "restart"


@pytest.mark.asyncio
async def test_load_legacy_null_suspended_until_defaults_zero(monkeypatch):
    """A row predating the column (suspended_until NULL) loads as 0.0 = not suspended (byte-identical
    to pre-T078 for any concern that was never suspended)."""
    b, store = _bridge_with_rows([_row(suspended_until=None)], monkeypatch)
    await b._maybe_load_concerns()
    c = store.get(concern_key("novelty", "region", {"r": "x"}))
    assert c is not None and c.suspended_until == 0.0


@pytest.mark.asyncio
async def test_flush_persists_suspended_until(monkeypatch):
    """T078: the flush INSERT carries suspended_until so the deadline reaches the DB."""
    monkeypatch.setattr(sym_config.settings, "concern_persistence_enabled", True)
    store = ConcernStore(floor=0.05, max_per_drive=50, decay_rate=0.001)
    c = store.reinforce("novelty", "region", {"r": "x"}, 0.5, "", 3.0)
    c.suspended_until = time.time() + 1200.0
    b = SymbolBridge(make_mock_graph())
    b._drives = SimpleNamespace(concerns=store, seconds_since_concern_decay=lambda: 0.0)
    captured = {}
    async def fake_execute(sql, *args):
        if "insert into symbol_concerns" in sql.lower():
            captured["suspended_until"] = args[13]           # $14
    b._graph.pool.execute = fake_execute
    b._graph.pool.fetch = AsyncMock(return_value=[])
    b._last_concern_flush = 0.0
    await b._maybe_flush_concerns()
    assert captured["suspended_until"] == pytest.approx(c.suspended_until)


@pytest.mark.asyncio
async def test_load_legacy_null_snapshot_falls_back_to_last_reinforced(monkeypatch):
    # A row written before the column exists (pressure_saved_at NULL) keeps pre-T040 behaviour:
    # decay from last_reinforced (100s here).
    now = time.time()
    b, store = _bridge_with_rows(
        [_row(pressure_saved_at=None, last_reinforced=now - 100.0)], monkeypatch)
    await b._maybe_load_concerns()
    c = store.get(concern_key("novelty", "region", {"r": "x"}))
    assert c is not None
    assert c.pressure == pytest.approx(0.5 - 0.001 * 100, abs=0.02)


# ── the snapshot marks the DECAY moment, not the (later) flush moment (codex) ──

def test_seconds_since_concern_decay_tracks_owed_gap():
    """After concerns are decayed at t, the accessor reports the wall-seconds since — the decay that
    has NOT yet been folded in (a long inline handler, or just the tick gap)."""
    acc = DriveAccumulator()
    clock = [1000.0]
    acc._clock = lambda: clock[0]
    assert acc.seconds_since_concern_decay() == 0.0        # never decayed yet
    acc.settle_all(1000.0)                                  # pressure current as of t=1000
    clock[0] = 1100.0                                       # 100s pass (e.g. an inline handler)
    assert acc.seconds_since_concern_decay() == pytest.approx(100.0)


async def _flush_capture_saved_at(store, monkeypatch, owed=100.0):
    monkeypatch.setattr(sym_config.settings, "concern_persistence_enabled", True)
    b = SymbolBridge(make_mock_graph())
    b._drives = SimpleNamespace(concerns=store, seconds_since_concern_decay=lambda: owed)
    captured = {}
    async def fake_execute(sql, *args):
        if "insert into symbol_concerns" in sql.lower():
            captured["saved_at"] = args[12]
    b._graph.pool.execute = fake_execute
    b._graph.pool.fetch = AsyncMock(return_value=[])        # no stale rows to prune
    b._last_concern_flush = 0.0                             # bypass the debounce
    await b._maybe_flush_concerns()
    return captured.get("saved_at")


@pytest.mark.asyncio
async def test_flush_backdates_old_concern_to_decay_moment(monkeypatch):
    """A concern last reinforced long ago is stamped at the last DECAY moment (now − owed), so a
    restart reload decays the full elapsed span (handler gap + downtime), not just post-flush."""
    store = ConcernStore(floor=0.05, max_per_drive=50, decay_rate=0.001)
    c = store.reinforce("novelty", "region", {"r": "x"}, 0.5, "", 3.0)
    c.last_reinforced = time.time() - 10_000                # ancient — decay_wall is the later baseline
    before = time.time()
    saved_at = await _flush_capture_saved_at(store, monkeypatch, owed=100.0)
    assert saved_at == pytest.approx(before - 100.0, abs=2.0)     # the decay moment


@pytest.mark.asyncio
async def test_flush_does_not_backdate_concern_reinforced_after_decay(monkeypatch):
    """A concern created/reinforced DURING the handler (after the last decay) keeps its OWN recent
    baseline — it must NOT be backdated to the earlier global decay, or an immediate reload would
    over-decay and delete a brand-new concern (codex R4)."""
    store = ConcernStore(floor=0.05, max_per_drive=50, decay_rate=0.001)
    store.reinforce("novelty", "region", {"r": "x"}, 0.1, "", 3.0)   # fresh: last_reinforced ≈ now
    before = time.time()
    saved_at = await _flush_capture_saved_at(store, monkeypatch, owed=100.0)
    assert saved_at == pytest.approx(before, abs=2.0)            # ~now, NOT now − 100
