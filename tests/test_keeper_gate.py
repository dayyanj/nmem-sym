"""B-ii Decision 1 — the in-hook graph-keeper gate (`SymbolBridge._should_run_global`).

The graph-global maintenance hooks (clustering + the whole dreamstate cycle) are registered
UNCONDITIONALLY and gated in-body on this, so a keeper election/failover starts/stops them with no
reconnect. Pure logic → no DB / no bridge __init__ side effects (constructed via __new__)."""
from __future__ import annotations

from nmem_sym.bridge import SymbolBridge


def _bridge(is_keeper):
    b = SymbolBridge.__new__(SymbolBridge)   # skip __init__ (config overrides, etc.)
    b._is_keeper = is_keeper
    return b


def test_none_falls_back_to_static_flag():
    """is_keeper=None (isolated/legacy) → the static cluster/dreamstate flag = today's behavior."""
    b = _bridge(None)
    assert b._should_run_global(True) is True
    assert b._should_run_global(False) is False


def test_keeper_true_runs_regardless_of_static_flag():
    """The live keeper runs global maintenance; the static flag no longer decides in a hive."""
    b = _bridge(lambda: True)
    assert b._should_run_global(False) is True
    assert b._should_run_global(True) is True


def test_contributor_never_runs():
    """A contributor (is_keeper()==False) does NO graph-global work even with the flag on."""
    b = _bridge(lambda: False)
    assert b._should_run_global(True) is False
    assert b._should_run_global(False) is False


def test_broken_keeper_check_fails_closed():
    """A flaky keeper signal must never let a contributor run global loops → fail closed."""
    def boom():
        raise RuntimeError("advisory-lock check failed")
    b = _bridge(boom)
    assert b._should_run_global(True) is False
    assert b._should_run_global(False) is False


# ── work-function gate: covers EVERY trigger incl. drive-pressure (_do_dreamstate/_do_cluster) ──

def test_work_gate_legacy_proceeds():
    """is_keeper=None → work fns proceed (isolated/legacy; caller decided via flag/drive)."""
    assert _bridge(None)._keeper_permits_global() is True


def test_work_gate_keeper_runs_contributor_blocked():
    """The keeper does global work; a contributor is blocked through the work fns — this is what
    stops a drive-triggered dreamstate (which bypasses the hook gates) on a contributor."""
    assert _bridge(lambda: True)._keeper_permits_global() is True
    assert _bridge(lambda: False)._keeper_permits_global() is False


def test_work_gate_fails_closed():
    def boom():
        raise RuntimeError("lock check failed")
    assert _bridge(boom)._keeper_permits_global() is False


# ── D2 co-land: goal_lifecycle_external skips the dreamstate-embedded lifecycle ──

def test_dreamstate_goals_skips_when_external(monkeypatch):
    """B-ii D2: with goal_lifecycle_external=True the dreamstate-embedded lifecycle early-returns
    (the external per-agent loop owns it) → the monotonic impasse-tick has exactly ONE driver.
    Default False keeps today's behavior (the pool WOULD be touched)."""
    import asyncio
    from unittest.mock import AsyncMock, MagicMock
    import nmem_sym.config as symconfig
    from nmem_sym.goals import GoalPlugin

    plugin = GoalPlugin.__new__(GoalPlugin)      # skip __init__
    graph = MagicMock()
    graph.pool = AsyncMock()
    plugin._graph = graph

    monkeypatch.setattr(symconfig.settings, "goal_lifecycle_external", True)
    asyncio.run(plugin._dreamstate_goals())
    graph.pool.execute.assert_not_called()       # impasse-tick UPDATE never issued
    graph.pool.fetch.assert_not_called()
