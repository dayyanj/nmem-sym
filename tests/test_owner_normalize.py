"""Owner-scope normalization (isolated agents) — fold ''/NULL → effective_owner.

No persistent marker: normalize_owner_scope runs its UPDATEs every call (idempotent by
effect; the once-per-boot guard lives in the bridge). Best-effort per table.
"""
import pytest

from nmem_sym.owner_normalize import normalize_owner_scope, _rowcount, _TABLES


class _FakePool:
    def __init__(self, counts=None, missing=()):
        self.counts = counts or {}
        self.missing = set(missing)
        self.updated: dict = {}

    async def execute(self, sql, *a):
        s = sql.strip()
        if s.startswith("UPDATE"):
            table = s.split()[1]
            if table in self.missing:
                raise RuntimeError(f"relation {table} does not exist")
            n = self.counts.get(table, 0)
            if n:
                self.updated[table] = a[0]     # owner written
            return f"UPDATE {n}"
        return "OK"


def test_rowcount_parses_status():
    assert _rowcount("UPDATE 7") == 7
    assert _rowcount("UPDATE 0") == 0
    assert _rowcount(None) == 0
    assert _rowcount("weird") == 0


def test_ledger_is_normalized():
    # The surfacing ledger MUST be included, else its legacy '' rows re-split the
    # relational self via the producer (codex owner-review #5).
    assert ("symbol_surfacing_ledger", "agent_id") in _TABLES


@pytest.mark.asyncio
async def test_normalize_moves_rows_onto_owner():
    pool = _FakePool(counts={"symbol_goals": 3, "self_capability_stats": 2,
                             "symbol_surfacing_ledger": 4, "symbol_relational_edges": 5})
    stats = await normalize_owner_scope(pool, "michelle")
    assert stats == {"symbol_goals": 3, "self_capability_stats": 2,
                     "symbol_surfacing_ledger": 4, "symbol_relational_edges": 5}
    assert pool.updated["symbol_goals"] == "michelle"       # folded onto effective owner


@pytest.mark.asyncio
async def test_normalize_empty_owner_is_noop():
    pool = _FakePool(counts={"symbol_goals": 3})
    assert await normalize_owner_scope(pool, "") == {}
    assert pool.updated == {}


@pytest.mark.asyncio
async def test_normalize_runs_every_call_idempotent():
    # No marker: it runs each call. Second call is a no-op only because the data is clean
    # (fake keeps returning the same counts, i.e. work would still be attempted).
    pool = _FakePool(counts={"symbol_goals": 3})
    first = await normalize_owner_scope(pool, "michelle")
    second = await normalize_owner_scope(pool, "michelle")
    assert first == {"symbol_goals": 3} and second == {"symbol_goals": 3}   # not marker-skipped


@pytest.mark.asyncio
async def test_missing_or_colliding_table_is_skipped_not_fatal():
    pool = _FakePool(counts={"symbol_goals": 3, "symbol_concerns": 1},
                     missing={"self_capability_scoped"})
    stats = await normalize_owner_scope(pool, "michelle")
    assert stats == {"symbol_goals": 3, "symbol_concerns": 1}   # others still processed, no raise
