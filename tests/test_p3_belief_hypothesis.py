"""T129 P3 — SymbolBridge.propose_belief_hypothesis unit tests.

No DB: a fake pool/connection (acquire → transaction → advisory-lock → dedup fetchval)
plus a monkeypatched store_hypotheses capture the candidate, so we test the seam's logic —
keeper gate, atomic dedup, candidate/predicate shape, and fail-open — without the throwaway
Postgres.
"""
from unittest.mock import MagicMock

import pytest

import nmem_sym.hypothesis as H
from nmem_sym.bridge import SymbolBridge


class _Txn:
    async def __aenter__(self):
        return None

    async def __aexit__(self, *a):
        return False


class FakeConn:
    def __init__(self, existing=None, raise_on=None):
        self.existing = existing          # dedup fetchval return
        self.raise_on = raise_on
        self.fetchval_calls = 0
        self.execute_calls = []

    def transaction(self):
        return _Txn()

    async def execute(self, sql, *args):
        self.execute_calls.append((sql, args))

    async def fetchval(self, sql, *args):
        self.fetchval_calls += 1
        if self.raise_on == "fetchval":
            raise RuntimeError("pool boom")
        return self.existing


class _Acquire:
    def __init__(self, conn):
        self.conn = conn

    async def __aenter__(self):
        return self.conn

    async def __aexit__(self, *a):
        return False


class FakePool:
    def __init__(self, existing=None, raise_on=None):
        self.conn = FakeConn(existing, raise_on)
        self.acquired = False

    def acquire(self):
        self.acquired = True
        return _Acquire(self.conn)


def _bridge(pool, *, keeper=True, domain="general"):
    graph = MagicMock()
    graph.pool = pool
    graph.domain = domain
    b = SymbolBridge(graph)
    b._keeper_permits_global = lambda: keeper       # override the shared-world gate
    return b


@pytest.mark.asyncio
async def test_proposes_new_speculative(monkeypatch):
    captured = {}

    async def fake_store(pool_or_conn, cands):
        captured["cands"] = cands
        return [77]

    monkeypatch.setattr(H, "store_hypotheses", fake_store)
    pool = FakePool(existing=None)
    b = _bridge(pool)
    hid = await b.propose_belief_hypothesis("the cache is write-through", source="chat")
    assert hid == 77
    c = captured["cands"][0]
    assert c.description == "the cache is write-through"
    assert c.hypothesis_type == "chat_belief"
    assert c.path_node_ids == [] and c.hop_count == 0        # path-less (no graph anchor)
    assert c.test_predicate["kind"] == "ltm_observation"
    assert c.test_predicate["falsifiable"] is True           # windowed + refute_when → expires
    assert c.test_predicate["temporal_scope"] == "windowed"
    # advisory lock acquired on the normalised claim before the dedup read (atomicity)
    assert any("pg_advisory_xact_lock" in sql for sql, _ in pool.conn.execute_calls)


@pytest.mark.asyncio
async def test_dedup_returns_existing_without_storing(monkeypatch):
    called = {"store": False}

    async def fake_store(pool_or_conn, cands):
        called["store"] = True
        return [1]

    monkeypatch.setattr(H, "store_hypotheses", fake_store)
    b = _bridge(FakePool(existing=42))
    hid = await b.propose_belief_hypothesis("a claim already open")
    assert hid == 42 and called["store"] is False            # dedup hit → no new row


@pytest.mark.asyncio
async def test_keeper_denied_is_noop(monkeypatch):
    called = {"store": False}

    async def fake_store(pool_or_conn, cands):
        called["store"] = True
        return [1]

    monkeypatch.setattr(H, "store_hypotheses", fake_store)
    pool = FakePool(existing=None)
    b = _bridge(pool, keeper=False)
    hid = await b.propose_belief_hypothesis("a claim")
    assert hid is None and called["store"] is False
    assert pool.acquired is False                            # gated before touching the DB


@pytest.mark.asyncio
async def test_empty_statement_is_noop():
    pool = FakePool(existing=None)
    b = _bridge(pool)
    assert await b.propose_belief_hypothesis("   ") is None
    assert pool.acquired is False


@pytest.mark.asyncio
async def test_failopen_on_pool_error(monkeypatch):
    b = _bridge(FakePool(raise_on="fetchval"))
    assert await b.propose_belief_hypothesis("some claim") is None   # swallowed, no raise
