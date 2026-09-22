"""Owner-scope normalization (isolated agents) — fold ''/NULL → effective_owner.

No persistent marker: normalize_owner_scope runs its UPDATEs every call (idempotent by
effect; the once-per-boot guard lives in the bridge). Best-effort per table.
"""
import pytest

from nmem_sym.owner_normalize import normalize_owner_scope, _rowcount, _TABLES


class _FakePool:
    def __init__(self, counts=None, missing=(), episodes_moved=0, failures_moved=0,
                 transitions_moved=0):
        self.counts = counts or {}
        self.missing = set(missing)
        self.updated: dict = {}
        self.episodes_moved = episodes_moved     # legacy '' episode rows to be moved/deleted
        self.episodes_inserted = False
        self.failures_moved = failures_moved     # legacy '' failure rows to be moved/deleted (T035)
        self.failures_inserted = False
        self.transitions_moved = transitions_moved   # legacy '' transition rows moved (T019)
        self.transitions_inserted = False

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
        # Episode ledger move-with-dedup (INSERT ... SELECT, then DELETE the originals).
        if s.startswith("INSERT INTO symbol_relational_episodes"):
            if "symbol_relational_episodes" in self.missing:
                raise RuntimeError("relation symbol_relational_episodes does not exist")
            self.episodes_inserted = True
            return f"INSERT 0 {self.episodes_moved}"
        if s.startswith("DELETE FROM symbol_relational_episodes"):
            return f"DELETE {self.episodes_moved}"
        # Failure memory move-with-dedup (T035): owner partition already holds distilled rows,
        # so it's a copy-ignoring-conflicts + delete-originals, not a plain owner UPDATE.
        if s.startswith("INSERT INTO symbol_failures"):
            if "symbol_failures" in self.missing:
                raise RuntimeError("relation symbol_failures does not exist")
            self.failures_inserted = True
            return f"INSERT 0 {self.failures_moved}"
        if s.startswith("DELETE FROM symbol_failures"):
            return f"DELETE {self.failures_moved}"
        # World-model transitions count-merge (T019).
        if s.startswith("INSERT INTO symbol_transitions"):
            if "symbol_transitions" in self.missing:
                raise RuntimeError("relation symbol_transitions does not exist")
            self.transitions_inserted = True
            return f"INSERT 0 {self.transitions_moved}"
        if s.startswith("DELETE FROM symbol_transitions"):
            return f"DELETE {self.transitions_moved}"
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
async def test_world_model_transitions_merge_with_count_sum():
    # T019: transitions are NOT a plain _TABLES UPDATE — a scoped writer can create an owner-owned
    # transition before the fold runs, so the fold must SUM counts on collision (never abort and
    # strand legacy history), then delete the originals.
    assert not any(t == "symbol_transitions" for t, _ in _TABLES)   # not a plain UPDATE fold
    pool = _FakePool(transitions_moved=4)
    stats = await normalize_owner_scope(pool, "michelle")
    assert pool.transitions_inserted is True
    assert stats["symbol_transitions"] == 4


@pytest.mark.asyncio
async def test_transitions_missing_table_is_skipped_not_fatal():
    pool = _FakePool(counts={"symbol_goals": 2}, missing={"symbol_transitions"},
                     transitions_moved=3)
    stats = await normalize_owner_scope(pool, "michelle")
    assert stats.get("symbol_goals") == 2
    assert "symbol_transitions" not in stats


@pytest.mark.asyncio
async def test_failures_move_with_dedup_onto_owner():
    # T035: symbol_failures is NOT in the simple _TABLES UPDATE list — its owner partition
    # already holds distilled (postmortem) rows, so it folds via INSERT-ON-CONFLICT-DO-NOTHING
    # + DELETE (keep the distilled owner row, retire the raw '' duplicate).
    assert not any(t == "symbol_failures" for t, _ in _TABLES)   # not a plain UPDATE fold
    pool = _FakePool(failures_moved=6)
    stats = await normalize_owner_scope(pool, "michelle")
    assert pool.failures_inserted is True
    assert stats["symbol_failures"] == 6


@pytest.mark.asyncio
async def test_failures_missing_table_is_skipped_not_fatal():
    # A DB without symbol_failures (feature never enabled) must not abort the whole fold.
    pool = _FakePool(counts={"symbol_goals": 2}, missing={"symbol_failures"}, failures_moved=3)
    stats = await normalize_owner_scope(pool, "michelle")
    assert stats.get("symbol_goals") == 2
    assert "symbol_failures" not in stats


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


@pytest.mark.asyncio
async def test_episode_ledger_is_moved_with_dedup():
    # The episode ledger (turn_id in the PK) must follow its belief via INSERT-on-conflict
    # + DELETE, not a plain UPDATE — else post-normalization consolidation overwrites the
    # moved belief's absolute episode_count without its history (codex P1).
    pool = _FakePool(counts={"symbol_relational_edges": 2}, episodes_moved=5)
    stats = await normalize_owner_scope(pool, "michelle")
    assert pool.episodes_inserted is True
    assert stats["symbol_relational_episodes"] == 5


@pytest.mark.asyncio
async def test_missing_episode_ledger_is_skipped_not_fatal():
    pool = _FakePool(counts={"symbol_goals": 3}, missing={"symbol_relational_episodes"})
    stats = await normalize_owner_scope(pool, "michelle")
    assert stats == {"symbol_goals": 3}          # episode move skipped, no raise


@pytest.mark.asyncio
async def test_episode_move_skipped_when_edge_move_fails():
    # If the relational-edges move collides (aborts, leaving beliefs under ''), the episode
    # ledger must NOT be moved either — else episodes detach from their beliefs (codex).
    pool = _FakePool(counts={"symbol_goals": 3}, missing={"symbol_relational_edges"},
                     episodes_moved=5)
    stats = await normalize_owner_scope(pool, "michelle")
    assert pool.episodes_inserted is False           # coupled: no edge move → no episode move
    assert "symbol_relational_episodes" not in stats
