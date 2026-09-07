"""Strategy memory above procedures (Slice D+) — portable meta-patterns.

Procedures are unique per edge-type shape (deduped on compile), so a shape's recurrence shows
up as SOURCE-TRACE BREADTH, not duplicate rows. A strategy is a procedure whose shape
generalized across enough distinct source traces. Pure mining tests + mock-pool induce/format.
Opt-in; default off is a no-op.
"""
import pytest

from nmem_sym import config as scfg
from nmem_sym import strategy
from nmem_sym.strategy import (
    _mine_strategies,
    format_strategy_context,
    induce_strategies,
)


def _proc(id, seq, traces=2, success=1, trials=1, reward=0.5):
    """A procedure row; `traces` = how many distinct source traces its shape compiled from
    (the breadth / transfer-evidence signal)."""
    return {"id": id, "edge_type_sequence": seq,
            "source_trace_ids": list(range(traces)),
            "success_count": success, "trial_count": trials, "reward": reward}


# ── _mine_strategies (pure) ──────────────────────────────────────

def test_mine_promotes_shapes_with_enough_breadth():
    procs = [_proc(1, ["causes", "enables"], traces=3),    # breadth 3 ≥ 2 → promoted
             _proc(2, ["requires", "blocks"], traces=1)]   # breadth 1 < 2 → not
    strats = _mine_strategies(procs, min_instances=2, min_length=2)
    assert len(strats) == 1
    s = strats[0]
    assert s.meta_signature == "causes→enables"
    assert s.instance_count == 3 and s.procedure_ids == [1]


def test_mine_skips_short_shapes():
    procs = [_proc(1, ["a"], traces=5)]                    # broad but shape too short (<2)
    assert _mine_strategies(procs, min_instances=2, min_length=2) == []


def test_mine_carries_procedure_track_record():
    procs = [_proc(1, ["x", "y"], traces=4, success=8, trials=10, reward=0.8)]
    s = _mine_strategies(procs, min_instances=2)[0]
    assert s.total_success == 8 and s.total_trials == 10
    assert s.mean_reward == pytest.approx(0.8) and s.instance_count == 4


def test_mine_parses_json_string_fields():
    p = _proc(1, '["causes","enables"]', traces=2)
    p["source_trace_ids"] = "[1,2,3]"                     # asyncpg may hand back JSONB as str
    s = _mine_strategies([p], min_instances=2)[0]
    assert s.meta_signature == "causes→enables" and s.instance_count == 3


# ── induce_strategies / format_strategy_context (mock pool) ──────

class _Pool:
    def __init__(self, rows=None, raise_on=None):
        self._rows = rows or []
        self._raise_on = raise_on
        self.execs = []

    async def execute(self, sql, *args):
        if self._raise_on == "execute":
            raise RuntimeError("execute boom")
        self.execs.append((sql, args))

    async def fetch(self, sql, *args):
        if self._raise_on == "fetch":
            raise RuntimeError("fetch boom")
        return self._rows


@pytest.fixture(autouse=True)
def _reset_table(monkeypatch):
    monkeypatch.setattr(strategy, "_table_ready", False)


@pytest.mark.asyncio
async def test_induce_disabled_is_noop(monkeypatch):
    monkeypatch.setattr(scfg.settings, "strategy_memory_enabled", False)
    pool = _Pool(rows=[_proc(1, ["a", "b"], traces=3)])
    out = await induce_strategies(pool)
    assert out["enabled"] is False and pool.execs == []


@pytest.mark.asyncio
async def test_induce_upserts_broad_shapes(monkeypatch):
    monkeypatch.setattr(scfg.settings, "strategy_memory_enabled", True)
    pool = _Pool(rows=[_proc(1, ["a", "b"], traces=3),     # breadth 3 → promoted
                       _proc(2, ["c", "d"], traces=1)])    # breadth 1 → not
    out = await induce_strategies(pool)
    assert out["strategies"] == 1
    ups = [c for c in pool.execs if "INSERT INTO symbol_strategies" in c[0]]
    assert len(ups) == 1 and ups[0][1][1] == "a→b"        # meta_signature arg


@pytest.mark.asyncio
async def test_induce_prunes_stale_strategies(monkeypatch):
    """Codex P2: signatures no longer qualifying must be DELETEd, not left to surface."""
    monkeypatch.setattr(scfg.settings, "strategy_memory_enabled", True)
    pool = _Pool(rows=[_proc(1, ["a", "b"], traces=3)])
    await induce_strategies(pool)
    deletes = [c for c in pool.execs if "DELETE FROM symbol_strategies" in c[0]]
    assert len(deletes) == 1 and deletes[0][1] == ("", ["a→b"])   # keep only fresh sigs


@pytest.mark.asyncio
async def test_induce_no_qualifying_deletes_all(monkeypatch):
    monkeypatch.setattr(scfg.settings, "strategy_memory_enabled", True)
    pool = _Pool(rows=[_proc(1, ["a", "b"], traces=1)])    # too little breadth
    out = await induce_strategies(pool)
    assert out["strategies"] == 0
    deletes = [c for c in pool.execs if "DELETE FROM symbol_strategies" in c[0]]
    assert deletes[0][1] == ("", [])                       # empty fresh set → clear all


@pytest.mark.asyncio
async def test_induce_fail_open(monkeypatch):
    monkeypatch.setattr(scfg.settings, "strategy_memory_enabled", True)
    out = await induce_strategies(_Pool(raise_on="execute"))
    assert out["strategies"] == 0 and "error" in out


@pytest.mark.asyncio
async def test_format_context(monkeypatch):
    monkeypatch.setattr(scfg.settings, "strategy_memory_enabled", True)
    rows = [{"description": "[x→y] generalized across 4 contexts: 8/10 succeeded (reward 0.80)"}]
    out = await format_strategy_context(_Pool(rows=rows))
    assert "Portable strategies" in out and "x→y" in out


@pytest.mark.asyncio
async def test_format_context_disabled(monkeypatch):
    monkeypatch.setattr(scfg.settings, "strategy_memory_enabled", False)
    assert await format_strategy_context(_Pool(rows=[{"description": "x"}])) == ""
