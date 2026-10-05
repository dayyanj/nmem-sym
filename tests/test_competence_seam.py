"""Bridge-seam logic for record_competence_evidence (nmem_sym/bridge.py), WITHOUT a DB.

The consumer (apply_competence_evidence) is DB-tested in test_competence_axis.py; here we prove the
thin bridge wiring: the owner guard is threaded (scoped agent → expected_owner=owner; anonymous →
None), BOTH explicit and goal-derived scopes are merge-FOLLOWED to the survivor, the schema is
ensured exactly once, counters accrue, and the whole seam is FAIL-OPEN. The consumer requires nmem
core (spine); we inject a recording fake into sys.modules so this runs in the sym venv."""
from __future__ import annotations

import sys
import types
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from nmem_sym import config
from nmem_sym.bridge import SymbolBridge

pytestmark = pytest.mark.asyncio


@pytest.fixture
def fake_axis(monkeypatch):
    """A stand-in nmem_sym.competence_axis: records apply() kwargs, counts ensure() calls."""
    mod = types.ModuleType("nmem_sym.competence_axis")
    mod.calls = []
    mod.ensures = 0
    mod.raise_on_apply = False

    async def ensure_competence_schema(pool):
        mod.ensures += 1

    async def apply_competence_evidence(pool, run_wire, **kw):
        mod.calls.append(kw)
        if mod.raise_on_apply:
            raise RuntimeError("db down")
        return SimpleNamespace(sample=1.0, reason="clean_success", coverage_gap=False,
                               coarse="applied", scoped="applied" if kw.get("scope_node_id") else None)

    mod.ensure_competence_schema = ensure_competence_schema
    mod.apply_competence_evidence = apply_competence_evidence
    monkeypatch.setitem(sys.modules, "nmem_sym.competence_axis", mod)
    monkeypatch.setattr(config.settings, "competence_axis", True)   # seam self-gates on the flag
    return mod


def _graph():
    g = AsyncMock()
    g.pool = AsyncMock()
    return g


def _wire(**extra):
    w = {"schema_version": 1, "subject_kind": "run", "event_id": "ev1", "owner_scope": "agent_m",
         "outcome_class": "success_no_deliverable", "attribution": "unknown",
         "child_class_counts": {"success_no_deliverable": 1}, "created_at": "2026-10-01T12:00:00+00:00"}
    w.update(extra)
    return w


async def test_scoped_owner_is_threaded_and_explicit_scope_is_merge_followed(fake_axis):
    g = _graph()
    g.pool.fetchval = AsyncMock(return_value=True)                  # survivor 99 is LIVE
    bridge = SymbolBridge(g)
    bridge._agent_id = "agent_m"                                   # a scoped (hive) agent
    bridge._follow_merged_node = AsyncMock(return_value=99)         # node 10 has merged → survivor 99
    out = await bridge.record_competence_evidence(_wire(), capability="pursue", scope_node_id=10)
    assert len(fake_axis.calls) == 1
    kw = fake_axis.calls[0]
    assert kw["agent_id"] == "agent_m" and kw["expected_owner"] == "agent_m"   # owner guard threaded
    assert kw["scope_node_id"] == 99                               # explicit scope followed to survivor
    assert kw["capability"] == "pursue"
    assert out["coarse"] == "applied" and out["sample"] == 1.0
    assert bridge._competence_counters["reason:clean_success"] == 1
    assert bridge._competence_counters["coarse:applied"] == 1


async def test_anonymous_isolated_agent_is_not_owner_guarded(fake_axis, monkeypatch):
    monkeypatch.setattr(config.settings, "recall_agent_id", "")     # truly anonymous (no fallback id)
    bridge = SymbolBridge(_graph())
    bridge._agent_id = ""
    await bridge.record_competence_evidence(_wire(), capability="pursue")
    assert fake_axis.calls[0]["expected_owner"] is None            # single-tenant → no guard (not inert)
    assert fake_axis.calls[0]["agent_id"] == ""


async def test_goal_derived_scope_used_when_no_explicit(fake_axis, monkeypatch):
    monkeypatch.setattr(config.settings, "metacog_scope_source_enabled", True)
    g = _graph()
    g.pool.fetchval = AsyncMock(return_value=True)                 # node 77 is LIVE
    bridge = SymbolBridge(g)
    bridge._resolve_goal_scope = AsyncMock(return_value=77)        # already merge-followed by this helper
    await bridge.record_competence_evidence(_wire(), capability="pursue", goal_id=5)
    bridge._resolve_goal_scope.assert_awaited_once_with(5)
    assert fake_axis.calls[0]["scope_node_id"] == 77


async def test_archived_or_unresolvable_scope_falls_back_to_coarse_only(fake_axis):
    # _follow_merged_node fail-opened to an ARCHIVED node (lookup timeout / hop-limit) → skip scoped,
    # don't consume a scoped receipt; coarse still applies and a replay can fix scoped later.
    for live_val in (False, None):                                # archived, or node missing
        fake_axis.calls.clear()
        g = _graph()
        g.pool.fetchval = AsyncMock(return_value=live_val)
        bridge = SymbolBridge(g)
        bridge._follow_merged_node = AsyncMock(return_value=10)    # could not resolve to a live survivor
        await bridge.record_competence_evidence(_wire(), capability="pursue", scope_node_id=10)
        assert fake_axis.calls[0]["scope_node_id"] is None         # coarse-only; no scoped write/receipt
        assert fake_axis.calls[0]["capability"] == "pursue"


async def test_schema_ensured_exactly_once_across_calls(fake_axis):
    bridge = SymbolBridge(_graph())
    await bridge.record_competence_evidence(_wire(event_id="a"), capability="c")
    await bridge.record_competence_evidence(_wire(event_id="b"), capability="c")
    assert fake_axis.ensures == 1                                  # cached after the first


async def test_seam_is_fail_open(fake_axis):
    fake_axis.raise_on_apply = True
    bridge = SymbolBridge(_graph())
    out = await bridge.record_competence_evidence(_wire(), capability="c")   # must NOT raise
    assert out is None
    assert bridge._competence_counters["error"] == 1


async def test_non_dict_wire_is_a_noop(fake_axis):
    bridge = SymbolBridge(_graph())
    assert await bridge.record_competence_evidence("not-a-dict", capability="c") is None
    assert fake_axis.calls == []


async def test_flag_off_is_inert(fake_axis, monkeypatch):
    # the host may call unconditionally; with the flag OFF the seam must do NOTHING (byte-identical)
    monkeypatch.setattr(config.settings, "competence_axis", False)
    bridge = SymbolBridge(_graph())
    out = await bridge.record_competence_evidence(_wire(), capability="c")
    assert out is None and fake_axis.calls == [] and fake_axis.ensures == 0
