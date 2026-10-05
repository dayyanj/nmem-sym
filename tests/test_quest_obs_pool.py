"""Dedicated observer pool for the quest observatories (quest_obs_pool.py).

Pins the P1 fix: observation writes go to a SEPARATE, lazily-created pool (resolved from the producer
pool's DSN), never the producer's pool — and if no DSN is resolvable the observation is DROPPED (counted),
never written via the producer pool.
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from nmem_sym import config as sym_config
from nmem_sym import quest_obs_pool as op
from nmem_sym import quest_observatory as obs
from nmem_sym import quest_would_decide as qwd


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    # fully reset the process-global pool cache before/after each test (it's a singleton by design)
    op._pool = None
    op._failed = False
    yield
    op._pool = None
    op._failed = False


# ── _extract_dsn (pure) ──────────────────────────────────────────────────────────────────────────────
def test_extract_dsn_from_positional_connect_args():
    pool = SimpleNamespace(_connect_args=("postgresql://nmem:x@host:5432/agent_nmem",), _connect_kwargs={})
    assert op._extract_dsn(pool) == "postgresql://nmem:x@host:5432/agent_nmem"


def test_extract_dsn_from_dsn_kwarg():
    pool = SimpleNamespace(_connect_args=(), _connect_kwargs={"dsn": "postgresql://a/b"})
    assert op._extract_dsn(pool) == "postgresql://a/b"


def test_extract_dsn_falls_back_to_config(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "db_dsn", "postgresql://cfg/db")
    pool = SimpleNamespace(_connect_args=(), _connect_kwargs={})
    assert op._extract_dsn(pool) == "postgresql://cfg/db"


def test_extract_dsn_none_when_nothing(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "db_dsn", None)
    assert op._extract_dsn(SimpleNamespace()) is None            # no attrs at all → None, no raise
    assert op._extract_dsn(SimpleNamespace(_connect_args=(), _connect_kwargs={})) is None


# ── get_observer_pool (lazy, cached, drop-on-no-DSN) ────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_get_observer_pool_creates_from_extracted_dsn(monkeypatch):
    import asyncpg
    sentinel = object()
    maker = AsyncMock(return_value=sentinel)
    monkeypatch.setattr(asyncpg, "create_pool", maker)
    producer = SimpleNamespace(_connect_args=("postgresql://nmem:x@host/agent_nmem",), _connect_kwargs={})
    got = await op.get_observer_pool(producer)
    assert got is sentinel
    # created from the producer's DSN, with the bounded sizing, NOT the producer pool reused
    assert maker.call_args.args[0] == "postgresql://nmem:x@host/agent_nmem"
    assert maker.call_args.kwargs == {"min_size": op._OBS_POOL_MIN, "max_size": op._OBS_POOL_MAX,
                                      "max_inactive_connection_lifetime": op._OBS_POOL_IDLE_S}
    assert (await op.get_observer_pool(producer)) is sentinel    # cached — second call returns same
    assert maker.call_count == 1                                 # not re-created


@pytest.mark.asyncio
async def test_get_observer_pool_none_and_sticky_when_no_dsn(monkeypatch):
    import asyncpg
    monkeypatch.setattr(sym_config.settings, "db_dsn", None)
    maker = AsyncMock()
    monkeypatch.setattr(asyncpg, "create_pool", maker)
    dsnless = SimpleNamespace(_connect_args=(), _connect_kwargs={})
    assert (await op.get_observer_pool(dsnless)) is None
    assert (await op.get_observer_pool(dsnless)) is None          # sticky failure — no retry storm
    maker.assert_not_called()                                    # never attempted creation without a DSN


@pytest.mark.asyncio
async def test_dsnless_caller_does_not_dark_out_a_later_valid_caller(monkeypatch):
    # P2 FIX: a first DSN-less caller must NOT latch _failed and permanently disable a later caller that
    # DOES supply a DSN (order-independent).
    import asyncpg
    monkeypatch.setattr(sym_config.settings, "db_dsn", None)
    sentinel = object()
    maker = AsyncMock(return_value=sentinel)
    monkeypatch.setattr(asyncpg, "create_pool", maker)
    dsnless = SimpleNamespace(_connect_args=(), _connect_kwargs={})
    assert (await op.get_observer_pool(dsnless)) is None          # dropped, but NOT sticky
    assert op._failed is False                                    # not latched
    maker.assert_not_called()
    good = SimpleNamespace(_connect_args=("postgresql://nmem:x@host/agent_nmem",), _connect_kwargs={})
    assert (await op.get_observer_pool(good)) is sentinel          # later valid caller still works
    maker.assert_called_once()


@pytest.mark.asyncio
async def test_apply_routes_only_to_dedicated_pool(monkeypatch):
    # Positive routing: the write lands on the DEDICATED pool and the producer pool is never acquired.
    class _Observer:
        def __init__(self):
            self.writes = []

        def acquire(self, timeout=None):
            obs_self = self

            class _Ctx:
                async def __aenter__(self_):
                    return obs_self

                async def __aexit__(self_, *a):
                    return False
            return _Ctx()

        async def execute(self, sql, *args):
            self.writes.append(sql)

    dedicated = _Observer()
    monkeypatch.setattr(op, "_pool", dedicated)                   # pretend the dedicated pool is up
    obs._reset_counters_for_test(); obs._schema_ready.clear()
    qwd._reset_counters_for_test(); qwd._schema_ready.clear()
    producer = _ProducerPool()
    await obs._apply(producer, obs._CANDIDATE_INSERT, ("p", "drive_intent", None, "upstream",
                                                       "{}", None, "unresolved", None, None),
                     counter="candidates_recorded")
    await qwd._apply(producer, ("p", "PURSUE", "default", "R4", None))
    assert producer.used is False                                 # producer pool NEVER acquired
    assert obs._CANDIDATE_INSERT in dedicated.writes and qwd._INSERT in dedicated.writes
    assert obs.QUEST_OBSERVATORY_SCHEMA in dedicated.writes       # schema ensured on the dedicated pool too
    assert obs.counters()["candidates_recorded"] == 1 and qwd.counters()["recorded"] == 1


@pytest.mark.asyncio
async def test_get_observer_pool_create_failure_is_contained(monkeypatch):
    import asyncpg
    monkeypatch.setattr(asyncpg, "create_pool", AsyncMock(side_effect=RuntimeError("down")))
    producer = SimpleNamespace(_connect_args=("postgresql://x/y",), _connect_kwargs={})
    assert (await op.get_observer_pool(producer)) is None         # contained → None, no raise
    assert op._failed is True


# ── the observatories DROP (never write to producer pool) when no observer pool ──────────────────────
class _ProducerPool:
    """A producer pool WITHOUT a resolvable DSN and that MUST NOT be written to by the observer."""
    def __init__(self):
        self.used = False

    def acquire(self, timeout=None):
        self.used = True
        raise AssertionError("observer must NOT acquire the producer pool")


@pytest.mark.asyncio
async def test_k0a_apply_drops_when_no_observer_pool(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "db_dsn", None)
    obs._reset_counters_for_test()
    pool = _ProducerPool()
    await obs._apply(pool, obs._CANDIDATE_INSERT, ("pid", "drive_intent", None, "upstream",
                                                   "{}", None, "unresolved", None, None),
                     counter="candidates_recorded")
    assert obs.counters()["no_pool"] == 1
    assert obs.counters()["candidates_recorded"] == 0
    assert pool.used is False                                    # producer pool never touched


@pytest.mark.asyncio
async def test_k0b_apply_drops_when_no_observer_pool(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "db_dsn", None)
    qwd._reset_counters_for_test()
    pool = _ProducerPool()
    await qwd._apply(pool, ("pid", "PURSUE", "default", "R4", None))
    assert qwd.counters()["no_pool"] == 1
    assert qwd.counters()["recorded"] == 0
    assert pool.used is False
