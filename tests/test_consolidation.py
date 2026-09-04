"""Episode consolidation (Slice D) — distil episodes into strategy + failure patterns.

Pure mining tests + mock-pool tests (house style). Opt-in; default off is a no-op.
"""
import pytest

from nmem_sym import config as sym_config
from nmem_sym import consolidation
from nmem_sym.consolidation import _mine_patterns, consolidate_episodes


def _ep(id, action_type, status, goal_id=None, task=1.0):
    return {"id": id, "action_type": action_type, "status": status,
            "goal_id": goal_id, "utility": {"task_success": task}}


# ── _mine_patterns (pure) ────────────────────────────────────────

def test_mine_groups_by_action_and_goal():
    eps = [_ep(1, "search", "success", goal_id=7), _ep(2, "search", "success", goal_id=7),
           _ep(3, "search", "success", goal_id=9)]
    pats = {p.situation_key: p for p in _mine_patterns(eps)}
    assert "search|7" in pats and "search|9" in pats
    assert pats["search|7"].episodes_seen == 2
    assert pats["search|9"].episodes_seen == 1


def test_mine_classifies_strategy_failure_mixed():
    strat = _mine_patterns([_ep(1, "a", "success"), _ep(2, "a", "success"), _ep(3, "a", "failure")])
    assert strat[0].kind == "strategy"
    assert strat[0].success_count == 2 and strat[0].failure_count == 1
    fail = _mine_patterns([_ep(1, "b", "failure"), _ep(2, "b", "error"), _ep(3, "b", "success")])
    assert fail[0].kind == "failure" and fail[0].failure_count == 2   # error counts as failure
    mixed = _mine_patterns([_ep(1, "c", "success"), _ep(2, "c", "failure")])
    assert mixed[0].kind == "mixed"


def test_mine_blocked_counts_as_seen_not_outcome():
    p = _mine_patterns([_ep(1, "a", "blocked"), _ep(2, "a", "blocked")])[0]
    assert p.episodes_seen == 2 and p.success_count == 0 and p.failure_count == 0
    assert p.kind == "mixed"                          # neither dominates


def test_mine_mean_task_success():
    p = _mine_patterns([_ep(1, "a", "success", task=1.0), _ep(2, "a", "success", task=0.5)])[0]
    assert p.mean_task_success == pytest.approx(0.75)


# ── consolidate_episodes (mock pool) ─────────────────────────────

class _Txn:
    async def __aenter__(self):
        return None

    async def __aexit__(self, *exc):
        return False


class _Conn:
    def __init__(self, calls, rows):
        self._calls = calls
        self._rows = rows

    def transaction(self):
        return _Txn()

    async def fetch(self, sql, *args):        # the atomic claim (UPDATE … RETURNING)
        self._calls.append(("FETCH", sql, args))
        return self._rows

    async def execute(self, sql, *args):
        self._calls.append((sql, args))


class _Acquire:
    def __init__(self, calls, rows):
        self._calls, self._rows = calls, rows

    async def __aenter__(self):
        return _Conn(self._calls, self._rows)

    async def __aexit__(self, *exc):
        return False


class _Pool:
    def __init__(self, rows):
        self._rows = rows
        self.calls = []                       # ensure-DDL (pool) + claim/upserts (conn) land here

    async def execute(self, sql, *args):       # _ensure_table uses the pool directly
        self.calls.append((sql, args))

    def acquire(self):
        return _Acquire(self.calls, self._rows)


def _sqls(pool):
    """SQL text of every recorded call (FETCH entries carry it at index 1)."""
    return [c[1] if c[0] == "FETCH" else c[0] for c in pool.calls]


@pytest.fixture(autouse=True)
def _reset_table(monkeypatch):
    monkeypatch.setattr(consolidation, "_table_ready", False)


@pytest.mark.asyncio
async def test_consolidate_disabled_is_noop(monkeypatch):
    monkeypatch.setattr(sym_config, "CONSOLIDATION_ENABLED", False)
    out = await consolidate_episodes(_Pool([_ep(1, "a", "success")]))
    assert out["enabled"] is False and out["patterns"] == 0


@pytest.mark.asyncio
async def test_consolidate_claims_atomically_and_upserts(monkeypatch):
    monkeypatch.setattr(sym_config, "CONSOLIDATION_ENABLED", True)
    rows = [_ep(1, "search", "success", goal_id=7), _ep(2, "search", "failure", goal_id=7),
            _ep(3, "search", "failure", goal_id=7), _ep(4, "post", "success")]
    pool = _Pool(rows)
    out = await consolidate_episodes(pool, agent_id="djai")
    assert out["episodes"] == 4
    assert out["patterns"] == 2                        # search|7 (failure) + post| (strategy)
    assert out["failures"] == 1 and out["strategies"] == 1
    # the claim marks + returns in one atomic, concurrency-safe statement
    claim = next(c for c in pool.calls if c[0] == "FETCH")
    assert "SET consolidated = TRUE" in claim[1] and "SKIP LOCKED" in claim[1]
    assert sum("INSERT INTO symbol_consolidated_patterns" in s for s in _sqls(pool)) == 2


@pytest.mark.asyncio
async def test_consolidate_empty_makes_no_writes(monkeypatch):
    monkeypatch.setattr(sym_config, "CONSOLIDATION_ENABLED", True)
    pool = _Pool([])
    out = await consolidate_episodes(pool)
    assert out["episodes"] == 0 and out["patterns"] == 0
    assert not any("INSERT INTO symbol_consolidated_patterns" in s for s in _sqls(pool))
