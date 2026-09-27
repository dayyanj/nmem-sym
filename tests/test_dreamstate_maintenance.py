"""T041 — the dreamstate maintenance tail runs even when there's no exploration to do.

Exploration-INDEPENDENT passes (surfacing outcome-credit, salience decay, hypothesis grounding, TTL
retention, orphaned-goal reap) were gated BEHIND the exploration early-returns: a cycle with no
exploration budget (empty graph) or no exploration targets (a young/low-groundedness graph, the
common case) returned before them, so completed-work feedback never landed and learning stalled.
Those passes now live in _finish_cycle, called from ALL exit paths of _run_cycle.
"""
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from nmem_sym import dreamstate, config


def _scheduler():
    s = dreamstate.DreamstateScheduler.__new__(dreamstate.DreamstateScheduler)
    s._pool = AsyncMock()
    s._embedder = MagicMock()
    s._vllm_backends = []
    s._vllm_model = None
    s._budget_multiplier = 1.0
    return s


def _quiet_head(monkeypatch):
    # Silence the pre-Step-1 passes so the test drives straight to the budget/targets decision
    # without a real DB. consolidate_all_owners/induce_strategies are imported inside _run_cycle,
    # so patch them at their source module; the two default-on passes are flag-gated off.
    import nmem_sym.consolidation as _cons
    import nmem_sym.strategy as _strat
    monkeypatch.setattr(_cons, "consolidate_all_owners", AsyncMock(return_value={}))
    monkeypatch.setattr(_strat, "induce_strategies", AsyncMock(return_value={}))
    monkeypatch.setattr(config.settings, "relational_self_enabled", False)
    monkeypatch.setattr(config.settings, "extract_autopromote_edge_types_enabled", False)


@pytest.mark.asyncio
async def test_no_targets_still_runs_maintenance_tail(monkeypatch):
    _quiet_head(monkeypatch)
    sched = _scheduler()
    fin = AsyncMock(return_value=dreamstate.DreamstateStats(cycle_number=1))
    monkeypatch.setattr(dreamstate, "compute_budget", AsyncMock(return_value=5))          # budget > 0
    monkeypatch.setattr(dreamstate, "select_exploration_targets", AsyncMock(return_value=[]))  # none
    monkeypatch.setattr(sched, "_finish_cycle", fin)
    await sched._run_cycle(1)
    fin.assert_awaited_once()      # T041: no targets → the maintenance tail STILL runs


@pytest.mark.asyncio
async def test_budget_multiplier_applied_once(monkeypatch):
    """T104: the diminishing-return multiplier is applied ONCE. _run_cycle pre-multiplies budget into
    effective_budget and passes THAT to select_exploration_targets with the DEFAULT 1.0 multiplier —
    not the multiplier again (which double-applied: 16 × 0.5 → 8 → ×0.5 → 4 targets instead of 8)."""
    _quiet_head(monkeypatch)
    sched = _scheduler()
    sched._budget_multiplier = 0.5
    monkeypatch.setattr(dreamstate, "compute_budget", AsyncMock(return_value=16))
    captured = {}

    async def _capture(pool, budget, *rest):
        captured["budget"] = budget
        captured["rest"] = rest
        return []

    monkeypatch.setattr(dreamstate, "select_exploration_targets", _capture)
    monkeypatch.setattr(sched, "_finish_cycle",
                        AsyncMock(return_value=dreamstate.DreamstateStats(cycle_number=1)))
    await sched._run_cycle(1)
    assert captured["budget"] == 8       # 16 × 0.5, applied ONCE
    assert captured["rest"] == ()        # no second multiplier passed (defaults to 1.0)


@pytest.mark.asyncio
async def test_empty_graph_still_runs_maintenance_tail(monkeypatch):
    _quiet_head(monkeypatch)
    sched = _scheduler()
    fin = AsyncMock(return_value=dreamstate.DreamstateStats(cycle_number=1))
    monkeypatch.setattr(dreamstate, "compute_budget", AsyncMock(return_value=0))          # empty graph
    monkeypatch.setattr(sched, "_finish_cycle", fin)
    await sched._run_cycle(1)
    fin.assert_awaited_once()      # budget==0 no longer skips the tail


def _tail_patches(monkeypatch, credit, emit):
    monkeypatch.setattr(config.settings, "surfacing_credit_enabled", True)
    monkeypatch.setattr(config.settings, "surfacing_echo_enabled", False)
    monkeypatch.setattr(config.settings, "hypothesis_auto_ground", False)
    monkeypatch.setattr(config.settings, "goal_lifecycle_external", True)   # skip the reap branch
    import nmem_sym.plasticity as plasticity
    monkeypatch.setattr(dreamstate, "decay_salience", AsyncMock(return_value=0))
    monkeypatch.setattr(plasticity, "credit_surfacing", credit)
    monkeypatch.setattr(dreamstate, "run_retention", AsyncMock(return_value={"total": 0}))
    monkeypatch.setattr(dreamstate, "drive_emit", emit)


def _emitted_events(emit_mock):
    return [c.args[0] for c in emit_mock.await_args_list]


@pytest.mark.asyncio
async def test_finish_cycle_runs_surfacing_credit(monkeypatch):
    """The extracted tail actually performs the surfacing outcome-credit (the pass T041 names)."""
    sched = _scheduler()
    monkeypatch.setattr(sched, "_update_diminishing_returns", MagicMock())
    credit = AsyncMock(return_value={"rows": 3, "edges_ltp": 2, "edges_ltd": 1, "diversity": 0.9})
    _tail_patches(monkeypatch, credit, AsyncMock())
    result = await sched._finish_cycle(dreamstate.DreamstateStats(cycle_number=1), 1, 0.0, explored=False)
    credit.assert_awaited_once()
    assert result.surfacing_credited == 3
    assert result.surfacing_edges_ltp == 2 and result.surfacing_edges_ltd == 1


@pytest.mark.asyncio
async def test_maintenance_only_cycle_grants_no_exploration_relief(monkeypatch):
    """codex: a maintenance-only cycle (explored=False) must NOT emit dreamstate.complete — that
    event grants exploration drive relief and would suppress the pressure to actually go explore."""
    sched = _scheduler()
    monkeypatch.setattr(sched, "_update_diminishing_returns", MagicMock())
    emit = AsyncMock()
    _tail_patches(monkeypatch, AsyncMock(return_value={"rows": 0}), emit)
    await sched._finish_cycle(dreamstate.DreamstateStats(cycle_number=1), 1, 0.0, explored=False)
    assert "dreamstate.complete" not in _emitted_events(emit)


@pytest.mark.asyncio
async def test_explored_cycle_grants_completion_relief(monkeypatch):
    """A real exploration cycle (explored=True) DOES emit dreamstate.complete (unchanged behavior)."""
    sched = _scheduler()
    monkeypatch.setattr(sched, "_update_diminishing_returns", MagicMock())
    emit = AsyncMock()
    _tail_patches(monkeypatch, AsyncMock(return_value={"rows": 0}), emit)
    await sched._finish_cycle(dreamstate.DreamstateStats(cycle_number=1), 1, 0.0, explored=True)
    assert "dreamstate.complete" in _emitted_events(emit)
