"""Structured failure memory (Slice D+) — symbol_failures + analogical retrieval.

Mock-pool + fake-embedder tests (house style). Opt-in; default off is a no-op.
"""
import pytest

from nmem_sym import config as fcfg
from nmem_sym import failures
from nmem_sym.failures import (
    _situation_key,
    find_analogous_failures,
    record_failure,
)


class _Emb:
    """Fake embedder: deterministic tiny vector; no numpy needed."""
    def embed(self, text):
        return [0.1, 0.2, 0.3]


class _Pool:
    def __init__(self, rows=None, raise_on=None):
        self._rows = rows or []
        self._raise_on = raise_on          # 'execute' | 'fetch'
        self.execs = []
        self.fetches = []

    async def execute(self, sql, *args):
        if self._raise_on == "execute":
            raise RuntimeError("execute boom")
        self.execs.append((sql, args))

    async def fetch(self, sql, *args):
        if self._raise_on == "fetch":
            raise RuntimeError("fetch boom")
        self.fetches.append((sql, args))
        return self._rows


def _frow(sig="A", sim=0.9, key="web_research|7", action="web_research", goal=7):
    return {"id": 1, "agent_id": "", "situation_key": key, "action_type": action,
            "goal_id": goal, "failure_signature": sig, "attempted_strategy": action,
            "reason_failed": "no facts", "recovery_action": "", "preventative_rule": "",
            "seen_count": 2, "similarity": sim}


@pytest.fixture(autouse=True)
def _reset_table(monkeypatch):
    monkeypatch.setattr(failures, "_table_ready", False)


def test_situation_key():
    assert _situation_key("web_research", 7) == "web_research|7"
    assert _situation_key("code_fix", None) == "code_fix|"


# ── record_failure ───────────────────────────────────────────────

@pytest.mark.asyncio
async def test_record_failure_disabled_is_noop(monkeypatch):
    monkeypatch.setattr(fcfg.settings, "failure_memory_enabled", False)
    pool = _Pool()
    assert await record_failure(pool, _Emb(), action_type="x", goal_id=1,
                                failure_signature="sig") is False
    assert pool.execs == []                         # gated before any DDL/query


@pytest.mark.asyncio
async def test_record_failure_empty_signature_is_noop(monkeypatch):
    monkeypatch.setattr(fcfg.settings, "failure_memory_enabled", True)
    pool = _Pool()
    assert await record_failure(pool, _Emb(), action_type="x", goal_id=1,
                                failure_signature="") is False


@pytest.mark.asyncio
async def test_record_failure_upserts_and_defaults_strategy(monkeypatch):
    monkeypatch.setattr(fcfg.settings, "failure_memory_enabled", True)
    pool = _Pool()
    ok = await record_failure(
        pool, _Emb(), action_type="web_research", goal_id=7,
        failure_signature="web_research for goal 7: no facts", reason_failed="no facts")
    assert ok is True
    upserts = [c for c in pool.execs if "INSERT INTO symbol_failures" in c[0]]
    assert len(upserts) == 1
    args = upserts[0][1]
    assert args[0] == "" and args[1] == "web_research|7"     # agent_id, situation_key
    assert args[2] == "web_research" and args[3] == 7         # action_type, goal_id
    assert args[5] == "[0.1, 0.2, 0.3]"                       # embedded signature (pgvector text)
    assert args[6] == "web_research"                          # attempted_strategy ← action_type
    assert args[7] == "no facts"                              # reason_failed


@pytest.mark.asyncio
async def test_record_failure_fail_open_on_error(monkeypatch):
    monkeypatch.setattr(fcfg.settings, "failure_memory_enabled", True)
    pool = _Pool(raise_on="execute")                # DDL/upsert raises → swallowed
    assert await record_failure(pool, _Emb(), action_type="x", goal_id=1,
                                failure_signature="sig") is False


# ── find_analogous_failures ──────────────────────────────────────

@pytest.mark.asyncio
async def test_find_disabled_and_empty_query(monkeypatch):
    monkeypatch.setattr(fcfg.settings, "failure_memory_enabled", False)
    assert await find_analogous_failures(_Pool(rows=[_frow()]), _Emb(), "q") == []
    monkeypatch.setattr(fcfg.settings, "failure_memory_enabled", True)
    assert await find_analogous_failures(_Pool(rows=[_frow()]), _Emb(), "   ") == []


@pytest.mark.asyncio
async def test_find_ranks_and_filters_by_similarity(monkeypatch):
    monkeypatch.setattr(fcfg.settings, "failure_memory_enabled", True)
    rows = [_frow(sig="A", sim=0.9), _frow(sig="B", sim=0.65), _frow(sig="C", sim=0.4)]
    out = await find_analogous_failures(_Pool(rows=rows), _Emb(), "like this",
                                        min_similarity=0.6)
    assert [f.failure_signature for f in out] == ["A", "B"]   # C (0.4) dropped
    assert out[0].similarity == pytest.approx(0.9)


@pytest.mark.asyncio
async def test_find_fail_open_on_error(monkeypatch):
    monkeypatch.setattr(fcfg.settings, "failure_memory_enabled", True)
    assert await find_analogous_failures(_Pool(raise_on="fetch"), _Emb(), "q") == []


# ── bridge integration: failing outcome → failure signature ──────

@pytest.mark.asyncio
async def test_bridge_record_failure_from_outcome_builds_signature(monkeypatch):
    from nmem_sym.bridge import SymbolBridge
    from tests.test_bridge import make_mock_graph
    import nmem_sym.failures as fmod

    captured = {}

    async def fake_record(pool, embedder, **kw):
        captured.update(kw)
        return True

    monkeypatch.setattr(fmod, "record_failure", fake_record)
    bridge = SymbolBridge(make_mock_graph())
    bridge._graph._embedder = _Emb()
    await bridge._record_failure_from_outcome(
        {"action_type": "code_fix", "goal_id": 3,
         "actual_outcome": "tests failed", "status": "failure"})
    assert captured["action_type"] == "code_fix" and captured["goal_id"] == 3
    assert captured["failure_signature"] == "code_fix for goal 3: tests failed"
    assert captured["reason_failed"] == "tests failed"


@pytest.mark.asyncio
async def test_record_failure_forwards_class_and_episode_id(monkeypatch):
    """Stage A distillation forwards failure_class + episode_id to the upsert (args[10], [11])."""
    monkeypatch.setattr(fcfg.settings, "failure_memory_enabled", True)
    pool = _Pool()
    ok = await record_failure(
        pool, _Emb(), action_type="linkedin_lookup", goal_id=7,
        failure_signature="linkedin_lookup for goal 7: login required",
        reason_failed="needs auth", recovery_action="obtain a session",
        preventative_rule="linkedin needs login",
        failure_class="external_precondition", episode_id=42)
    assert ok is True
    args = [c for c in pool.execs if "INSERT INTO symbol_failures" in c[0]][0][1]
    assert args[8] == "obtain a session"        # recovery_action
    assert args[9] == "linkedin needs login"    # preventative_rule
    assert args[10] == "external_precondition"  # failure_class
    assert args[11] == 42                        # episode_id
