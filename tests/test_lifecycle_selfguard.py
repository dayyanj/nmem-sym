"""T100 — goal-lifecycle driver self-guard.

B-ii D2 gated the goal-lifecycle behind TWO switches that must flip together (agent_core
`goal_lifecycle.loop_enabled` starts the external `_lifecycle_loop`; nmem-sym `goal_lifecycle_external`
stands the dreamstate-embedded copy down). A hand-maintained deploy can set one without the other →
both drivers tick → the monotonic `impasse_cycles` counter double-increments.

The self-guard makes the coupling self-healing: `run_goal_lifecycle` marks the process the first time
the EXTERNAL driver ticks, and the dreamstate-embedded lifecycle (`_dreamstate_goals` + the dreamstate
orphaned-goal reap) then defers REGARDLESS of the env flag. These tests pin that behaviour without a DB.
"""
import asyncio

import pytest

from nmem_sym import goals


@pytest.fixture(autouse=True)
def _reset_selfguard():
    """The self-guard is a PROCESS global — save/restore it so tests don't leak into each other
    (and aren't polluted by any other test that ran run_goal_lifecycle)."""
    saved = goals._external_lifecycle_active
    goals._external_lifecycle_active = False
    yield
    goals._external_lifecycle_active = saved


def test_flag_roundtrip():
    assert goals.external_lifecycle_active() is False
    goals.mark_external_lifecycle_active()
    assert goals.external_lifecycle_active() is True


class _Boom:
    """A graph whose pool access must never happen — the dreamstate guard returns before it."""
    @property
    def pool(self):  # pragma: no cover - only hit on a regression
        raise AssertionError("_dreamstate_goals reached the pool despite the self-guard")


def _plugin_with_boom_graph():
    p = goals.GoalPlugin.__new__(goals.GoalPlugin)   # bypass __init__; the guard doesn't need it
    p._graph = _Boom()
    return p


def test_dreamstate_defers_when_external_has_ticked(monkeypatch):
    """env flag OFF, but an external tick marked the process → dreamstate copy stands down."""
    monkeypatch.setattr(goals.config.settings, "goal_lifecycle_external", False, raising=False)
    goals.mark_external_lifecycle_active()
    asyncio.run(_plugin_with_boom_graph()._dreamstate_goals())   # no AssertionError = it deferred


def test_dreamstate_defers_when_env_flag_set(monkeypatch):
    """env flag ON (config_writer path) with no external tick yet → still defers (byte-identical to before)."""
    monkeypatch.setattr(goals.config.settings, "goal_lifecycle_external", True, raising=False)
    asyncio.run(_plugin_with_boom_graph()._dreamstate_goals())


def test_dreamstate_runs_when_neither_gate_set(monkeypatch):
    """Neither the env flag NOR an external tick → the dreamstate copy is the sole driver and DOES run
    (it reaches the pool). Proven by the guard NOT short-circuiting: the _Boom pool raises when touched."""
    monkeypatch.setattr(goals.config.settings, "goal_lifecycle_external", False, raising=False)
    with pytest.raises(AssertionError, match="reached the pool"):
        asyncio.run(_plugin_with_boom_graph()._dreamstate_goals())


def test_run_goal_lifecycle_marks_before_any_work():
    """The external entrypoint marks the process on its FIRST line — so even a tick that errors out
    still suppresses the dreamstate copy from that point on (no double-tick window after the first tick)."""
    class _DeadPool:
        async def execute(self, *a, **k):
            raise RuntimeError("db down")
        async def fetch(self, *a, **k):
            raise RuntimeError("db down")
        async def fetchrow(self, *a, **k):
            raise RuntimeError("db down")
        async def fetchval(self, *a, **k):
            raise RuntimeError("db down")

    assert goals.external_lifecycle_active() is False
    try:
        asyncio.run(goals.run_goal_lifecycle(_DeadPool(), object()))
    except Exception:
        pass   # the body may raise once the dead pool is touched — irrelevant; the mark is line 1
    assert goals.external_lifecycle_active() is True
