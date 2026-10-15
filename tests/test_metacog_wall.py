"""Metacognition Track-1 Slice A0 — the standing-wall registry (OBSERVE, shadow).

Pure tests, no database: the host-fact state machine, the nomination identity, the flag gate, and the
seed/nominate SQL are exercised with fake async ``execute``/``fetch`` callables. The invariants under test:
  • an unavailable/None snapshot → `unknown` (NEVER a fabricated `active`);
  • token present → `resolved`; token absent → `active`;
  • a provider mismatch → `unknown`;
  • nominations carry NO operation_key (we never invent a dependency) and preserve raw text + distilled;
  • disabled flag → run_observe is a no-op (no pool, no write).
"""
from __future__ import annotations

import asyncio

import pytest

from nmem_sym import metacog_wall as mw


def test_host_fact_state_machine():
    assert mw._host_fact_state(None) == "unknown"
    snap_unknown = mw.WallSnapshot(provider="github", token_present=None)
    assert mw._host_fact_state(snap_unknown) == "unknown"
    snap_absent = mw.WallSnapshot(provider="github", token_present=False)
    assert mw._host_fact_state(snap_absent) == "active"
    snap_present = mw.WallSnapshot(provider="github", token_present=True)
    assert mw._host_fact_state(snap_present) == "resolved"


def test_nreason_hash_stable_and_bounded():
    a = mw._nreason_hash("listing repositories needs an access token")
    b = mw._nreason_hash("listing repositories needs an access token")
    c = mw._nreason_hash("github code search needs an access token")
    assert a == b and a != c
    assert len(a) == 24 and a.isalnum()


class _FakeConn:
    """Records execute() calls (args) and returns canned fetch() rows."""
    def __init__(self, fetch_rows=None):
        self.executes = []
        self._fetch_rows = fetch_rows or []

    async def execute(self, sql, *args):
        self.executes.append((sql, args))
        return "OK"

    async def fetch(self, sql, *args):
        self.executes.append((sql, args))
        return list(self._fetch_rows)


def test_seed_host_facts_absent_token_is_active_no_token_leak():
    conn = _FakeConn()
    snap = mw.WallSnapshot(provider="github", token_present=False, issuer="repo_tools._cfg",
                           observed_at=123.0, tools_offered=frozenset({"repo_list_repos"}))
    n = asyncio.run(mw.seed_host_facts(conn, "agent-a", snap))
    assert n == len(mw._KNOWN_TOKEN_WALLS) == 2
    # Every upsert is INSERT ... host_fact with state 'active' and the registered tool op as key.
    states = [args[5] for (sql, args) in conn.executes]          # $6 = state
    op_keys = [args[1] for (sql, args) in conn.executes]         # $2 = wall_key == operation_key
    assert states == ["active", "active"]
    assert set(op_keys) == {"repo_list_repos", "repo_search_code"}
    # No raw token anywhere in the serialized args (secret-free invariant).
    blob = " ".join(str(a) for (_sql, args) in conn.executes for a in args)
    assert "token_present" in blob and "Bearer" not in blob


def test_seed_host_facts_provider_mismatch_is_unknown():
    conn = _FakeConn()
    snap = mw.WallSnapshot(provider="gitea", token_present=False)
    asyncio.run(mw.seed_host_facts(conn, "agent-a", snap))
    states = [args[5] for (sql, args) in conn.executes]
    assert states == ["unknown", "unknown"]   # GitHub-specific walls cannot be asserted for another provider


def test_seed_host_facts_none_snapshot_is_unknown():
    conn = _FakeConn()
    asyncio.run(mw.seed_host_facts(conn, "agent-a", None))
    assert [args[5] for (sql, args) in conn.executes] == ["unknown", "unknown"]


def test_nominations_carry_no_operation_key_and_preserve_text():
    rows = [{"nreason": "listing repositories needs an access token. wi", "goals": 722,
             "sample_reason": "Listing repositories needs an access token. Without one I can still read.",
             "any_distilled": True, "sample_goals": [1, 2, 3]}]
    conn = _FakeConn(fetch_rows=rows)
    n = asyncio.run(mw.nominate_from_failures(conn, "agent-a", min_goals=25))
    assert n == 1
    insert = [(sql, args) for (sql, args) in conn.executes if "INSERT INTO metacog_wall_registry" in sql][0]
    sql, args = insert
    assert "'failure_cluster'" in sql and "NULL" in sql     # operation_key hard-NULL for nominations
    assert args[2][:20] == "Listing repositories"           # $3 observed_text preserved verbatim
    assert args[3] is True                                  # $4 distilled preserved


def test_nominate_sql_is_discovery_normalized_reason():
    # Structural: the key is the digits->N normalized reason prefix, NOT the raw failure_signature.
    assert "regexp_replace(lower(reason_failed)" in mw._NOMINATE_SQL
    assert "count(DISTINCT goal_id)" in mw._NOMINATE_SQL
    assert "failure_signature" not in mw._NOMINATE_SQL      # we deliberately do NOT key on the granular signature


def test_run_observe_noop_when_disabled(monkeypatch):
    monkeypatch.setattr(mw, "observe_enabled", lambda: False)
    out = asyncio.run(mw.run_observe(producer_pool=object(), owner="agent-a", snapshot=None))
    assert out == {"skipped": "disabled"}


def test_run_observe_noop_without_owner(monkeypatch):
    monkeypatch.setattr(mw, "observe_enabled", lambda: True)
    out = asyncio.run(mw.run_observe(producer_pool=object(), owner="", snapshot=None))
    assert out == {"skipped": "no_owner"}
