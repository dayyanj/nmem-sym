"""S2b — the `memory_source_check` MCP adapter: gating + fail-closed + well-formed output (no real DB)."""
import json

import pytest

from nmem_sym import config as sym_config
from nmem_sym.mcp_tools import _memory_source_check

pytestmark = pytest.mark.asyncio


class _Boom:
    """A sentinel that FAILS if any attribute is touched — proves the OFF/early paths don't reach it."""
    def __getattr__(self, name):
        raise AssertionError(f"touched sentinel.{name} on a path that must not reach it")


class _Pool:
    def __init__(self, rows):
        self._rows = rows
        self.calls = 0

    async def fetch(self, sql, *args):
        self.calls += 1
        return self._rows


class _Graph:
    def __init__(self, pool):
        self.pool = pool


class _Bridge:
    def __init__(self, owner):
        self._owner = owner

    def effective_owner(self):
        return self._owner


class _State:
    def __init__(self, *, enabled=True, graph=None, bridge=None):
        self.enabled = enabled
        self.graph = graph
        self.bridge = bridge


def _row(content, role="assistant", agent="agent-a", mid=1):
    return {"id": mid, "agent_id": agent, "role": role, "created_at": None,
            "content": content, "full_len": len(content)}


async def test_disabled_flag_is_inert_and_touches_nothing(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "source_attest", "off", raising=False)
    # graph + bridge are sentinels that explode if touched — disabled must return before reaching them
    state = _State(enabled=True, graph=_Boom(), bridge=_Boom())
    out = json.loads(await _memory_source_check(state, "anything"))
    assert out["status"] == "unavailable" and out["reason"] == "disabled"
    assert out["attestation_kind"] == "recorded_text_span" and out["occurrence"] == "not_assessed"


async def test_not_wired(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "source_attest", "on", raising=False)
    out = json.loads(await _memory_source_check(_State(enabled=False), "x"))
    assert out["status"] == "unavailable" and out["reason"] == "not_wired"


# ── confidentiality gate v3: the EXTERNAL MCP surface carries no authenticated interlocutor, so it fails
# closed to no_match (never owner-binds, never touches the pool), even for a verbatim-matching store. The
# agent's own cognition reaches the oracle via nmem's source_check_tools (with a live principal). ─────────
async def test_external_mcp_fails_closed_no_pool_hit_even_with_exact_match(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "source_attest", "on", raising=False)
    pool = _Pool([_row("I shipped the payment feature", agent="agent-a")])
    state = _State(enabled=True, graph=_Graph(pool), bridge=_Bridge("agent-a"))
    out = json.loads(await _memory_source_check(state, "I shipped the payment feature"))
    # no principal → no_match, indistinguishable from a genuine miss; never attests
    assert out["status"] == "no_match" and out["reason"] == "no_match_among_candidates"
    assert "recorded_message" not in out
    assert pool.calls == 0                                   # fail-closed: no DB hit, no owner bind


async def test_external_mcp_no_match_is_well_formed(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "source_attest", "on", raising=False)
    pool = _Pool([])
    state = _State(enabled=True, graph=_Graph(pool), bridge=_Bridge("agent-a"))
    out = json.loads(await _memory_source_check(state, "never written this"))
    assert out["status"] == "no_match" and out["attestation_kind"] == "recorded_text_span"
    assert out["occurrence"] == "not_assessed" and pool.calls == 0
