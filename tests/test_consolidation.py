"""Episode consolidation (Slice D) — distil episodes into strategy + failure patterns.

Pure mining tests + mock-pool tests (house style). Opt-in; default off is a no-op.
Also covers the consumption side (fetch_patterns / lookup_pattern) that reads the
ledger back for a proposer.
"""
import pytest

from nmem_sym import config as sym_config
from nmem_sym import consolidation
from nmem_sym.consolidation import (
    _mine_patterns,
    consolidate_episodes,
    fetch_patterns,
    lookup_pattern,
)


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
    monkeypatch.setattr(sym_config.settings, "consolidation_enabled", False)
    out = await consolidate_episodes(_Pool([_ep(1, "a", "success")]))
    assert out["enabled"] is False and out["patterns"] == 0


@pytest.mark.asyncio
async def test_consolidate_claims_atomically_and_upserts(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "consolidation_enabled", True)
    rows = [_ep(1, "search", "success", goal_id=7), _ep(2, "search", "failure", goal_id=7),
            _ep(3, "search", "failure", goal_id=7), _ep(4, "post", "success")]
    pool = _Pool(rows)
    out = await consolidate_episodes(pool, agent_id="agent_b")
    assert out["episodes"] == 4
    assert out["patterns"] == 2                        # search|7 (failure) + post| (strategy)
    assert out["failures"] == 1 and out["strategies"] == 1
    # the claim marks + returns in one atomic, concurrency-safe statement
    claim = next(c for c in pool.calls if c[0] == "FETCH")
    assert "SET consolidated = TRUE" in claim[1] and "SKIP LOCKED" in claim[1]
    assert sum("INSERT INTO symbol_consolidated_patterns" in s for s in _sqls(pool)) == 2


@pytest.mark.asyncio
async def test_consolidate_empty_makes_no_writes(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "consolidation_enabled", True)
    pool = _Pool([])
    out = await consolidate_episodes(pool)
    assert out["episodes"] == 0 and out["patterns"] == 0
    assert not any("INSERT INTO symbol_consolidated_patterns" in s for s in _sqls(pool))


@pytest.mark.asyncio
async def test_consolidate_claim_is_owner_scoped(monkeypatch):
    """T028: a truthy owner claims strictly that owner ($2); a falsy owner claims only the
    legacy/unowned partition — never every agent's episodes."""
    monkeypatch.setattr(sym_config.settings, "consolidation_enabled", True)
    scoped = _Pool([_ep(1, "a", "success")])
    await consolidate_episodes(scoped, agent_id="agent-x")
    claim = next(c for c in scoped.calls if c[0] == "FETCH")[1]
    assert "owner_agent = $2" in claim

    monkeypatch.setattr(consolidation, "_table_ready", False)
    unowned = _Pool([_ep(1, "a", "success")])
    await consolidate_episodes(unowned)
    claim0 = next(c for c in unowned.calls if c[0] == "FETCH")[1]
    assert "owner_agent IS NULL OR owner_agent = ''" in claim0
    assert "= $2" not in claim0                         # no owner bound in the unowned sweep


# ── consolidate_all_owners: per-owner attribution ─────────────────────────────

class _OConn:
    def __init__(self, pool):
        self._pool = pool

    def transaction(self):
        return _Txn()

    async def fetch(self, sql, *args):        # the atomic per-owner claim
        owner = args[1] if len(args) > 1 else ""     # (batch_limit, agent_id) when owner-scoped
        eps = self._pool.eps_by_owner.get(owner, [])
        self._pool.eps_by_owner[owner] = []          # consumed (one-shot)
        return eps

    async def execute(self, sql, *args):
        if "INSERT INTO symbol_consolidated_patterns" in sql:
            self._pool.upserts.append(args)           # args[0] = agent_id attribution


class _OAcquire:
    def __init__(self, pool):
        self._pool = pool

    async def __aenter__(self):
        return _OConn(self._pool)

    async def __aexit__(self, *exc):
        return False


class _OwnerAwarePool:
    """Serves a DISTINCT-owner enumeration + per-owner claims keyed on the bound agent_id."""
    def __init__(self, eps_by_owner):
        self.eps_by_owner = eps_by_owner
        self.upserts = []

    async def execute(self, sql, *args):       # _ensure_table
        pass

    async def fetch(self, sql, *args):         # owner enumeration
        assert "DISTINCT" in sql and "owner_agent" in sql
        return [{"owner": o} for o in self.eps_by_owner]

    def acquire(self):
        return _OAcquire(self)


@pytest.mark.asyncio
async def test_consolidate_all_owners_attributes_each_under_own_key(monkeypatch):
    """T028: each owner's episodes consolidate under THAT owner — the keeper's global pass never
    attributes one agent's experience to another (or collapses everyone onto '')."""
    monkeypatch.setattr(sym_config.settings, "consolidation_enabled", True)
    pool = _OwnerAwarePool({
        "default": [_ep(1, "search", "success", goal_id=7)],
        "agent_b": [_ep(2, "search", "failure", goal_id=7)],
    })
    out = await consolidation.consolidate_all_owners(pool)
    assert out["owners"] == 2
    assert out["episodes"] == 2
    # every pattern upsert is attributed under the owner that owned the episode (args[0]).
    owners_written = {u[0] for u in pool.upserts}
    assert owners_written == {"default", "agent_b"}


# ── consumption side: fetch_patterns / lookup_pattern (mock pool) ──────────────

def _pat_row(situation_key="search|7", action_type="search", goal_id=7, kind="strategy",
             success=3, failure=1, mean=0.8, seen=4, desc="search for goal 7"):
    return {"situation_key": situation_key, "action_type": action_type, "goal_id": goal_id,
            "kind": kind, "success_count": success, "failure_count": failure,
            "mean_task_success": mean, "episodes_seen": seen, "description": desc}


class _ReadPool:
    """Records the sql/args of the last fetch/fetchrow and replays canned rows.
    ``raises`` forces the fail-open path."""
    def __init__(self, rows=None, row=None, raises=False):
        self._rows = rows or []
        self._row = row
        self._raises = raises
        self.fetch_sql = self.fetch_args = None
        self.row_sql = self.row_args = None

    async def fetch(self, sql, *args):
        if self._raises:
            raise RuntimeError("relation does not exist")
        self.fetch_sql, self.fetch_args = sql, args
        return self._rows

    async def fetchrow(self, sql, *args):
        if self._raises:
            raise RuntimeError("relation does not exist")
        self.row_sql, self.row_args = sql, args
        return self._row


@pytest.mark.asyncio
async def test_fetch_patterns_disabled_returns_empty_without_querying(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "consolidation_enabled", False)
    pool = _ReadPool(rows=[_pat_row()])
    assert await fetch_patterns(pool) == []
    assert pool.fetch_sql is None                       # gated BEFORE touching the DB


@pytest.mark.asyncio
async def test_fetch_patterns_maps_rows_and_passes_args(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "consolidation_enabled", True)
    pool = _ReadPool(rows=[_pat_row(), _pat_row(situation_key="post|", action_type="post",
                                                goal_id=None, kind="failure")])
    out = await fetch_patterns(pool, agent_id="", kinds=("strategy", "failure"),
                               min_episodes=2, limit=5)
    assert [p.situation_key for p in out] == ["search|7", "post|"]
    assert out[0].kind == "strategy" and out[1].goal_id is None
    # agent_id, min_episodes, kinds-as-list, limit — in order
    assert pool.fetch_args == ("", 2, ["strategy", "failure"], 5)
    assert "episodes_seen >= $2" in pool.fetch_sql and "kind = ANY($3::text[])" in pool.fetch_sql


@pytest.mark.asyncio
async def test_fetch_patterns_kinds_none_vs_empty(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "consolidation_enabled", True)
    pool = _ReadPool(rows=[])
    await fetch_patterns(pool, kinds=None)
    assert pool.fetch_args[2] is None                   # None ⇒ NULL ⇒ "all kinds"
    await fetch_patterns(pool, kinds=())
    assert pool.fetch_args[2] == []                     # empty tuple ⇒ [] ⇒ matches nothing


@pytest.mark.asyncio
async def test_fetch_patterns_order_is_whitelisted(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "consolidation_enabled", True)
    pool = _ReadPool(rows=[])
    await fetch_patterns(pool, order="failure")
    assert "failure_count DESC" in pool.fetch_sql
    # an unknown/injection order silently falls back to the safe default
    await fetch_patterns(pool, order="; DROP TABLE symbol_episodes; --")
    assert "DROP TABLE" not in pool.fetch_sql
    assert consolidation._ORDERINGS["experience"] in pool.fetch_sql


@pytest.mark.asyncio
async def test_fetch_patterns_fail_open_on_error(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "consolidation_enabled", True)
    assert await fetch_patterns(_ReadPool(raises=True)) == []   # missing table ⇒ [], no raise


@pytest.mark.asyncio
async def test_lookup_pattern_hit_and_situation_key(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "consolidation_enabled", True)
    pool = _ReadPool(row=_pat_row())
    p = await lookup_pattern(pool, "search", 7)
    assert p is not None and p.kind == "strategy"
    assert pool.row_args == ("", "search|7")            # builds situation_key from (type, goal)


@pytest.mark.asyncio
async def test_lookup_pattern_miss_and_disabled_and_fail_open(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "consolidation_enabled", True)
    assert await lookup_pattern(_ReadPool(row=None), "search", 7) is None   # miss → None
    assert await lookup_pattern(_ReadPool(raises=True), "search", 7) is None  # error → None
    monkeypatch.setattr(sym_config.settings, "consolidation_enabled", False)
    pool = _ReadPool(row=_pat_row())
    assert await lookup_pattern(pool, "search", 7) is None                  # gated
    assert pool.row_sql is None
