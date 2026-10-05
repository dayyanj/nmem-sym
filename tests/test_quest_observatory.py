"""Quest commitment kernel — K0a capture observatory (quest_observatory.py).

House-style mock-pool / monkeypatch units (always run) pin the SHADOW contract:
  * flag OFF ⇒ no proposal_id, no schedule, no write (byte-identical producers);
  * pure row-shapers json-encode correctly;
  * fire-and-forget records a correlated candidate + decision;
  * fail-open — a pool error never surfaces, only a counter;
  * backpressure drops (counted) rather than blocking a producer.
Plus a DSN-gated integration test (set NMEM_SYM_TEST_DSN) for the real schema + ON CONFLICT idempotency.
"""
from __future__ import annotations

import asyncio
import json
import os

import pytest

from nmem_sym import config as sym_config
from nmem_sym import quest_observatory as obs


# ── mock pool ──────────────────────────────────────────────────────────────────────────────────────
class _Conn:
    def __init__(self, sink, *, fail=False):
        self.sink = sink
        self.fail = fail

    async def execute(self, sql, *args):
        if self.fail:
            raise RuntimeError("boom")
        self.sink.append((sql, args))


class _Pool:
    """Supports both ensure_schema's ``acquire()`` and record_*'s ``acquire(timeout=...)``."""
    def __init__(self, *, fail=False):
        self.sink: list = []
        self.fail = fail

    def acquire(self, timeout=None):
        conn = _Conn(self.sink, fail=self.fail)

        class _Ctx:
            async def __aenter__(self_):
                return conn

            async def __aexit__(self_, *a):
                return False

        return _Ctx()


def _inserts(pool, table_frag):
    return [(s, a) for (s, a) in pool.sink if "INSERT INTO " + table_frag in s]


async def _drain():
    # schedule_* uses ensure_future; await all in-flight observer tasks to completion.
    for _ in range(10):
        if not obs._inflight:
            return
        await asyncio.gather(*list(obs._inflight), return_exceptions=True)


async def _passthrough_observer_pool(producer_pool):
    """Test shim: writes go to whatever pool the producer passed (the mock/real test pool), so these units
    keep asserting on that pool's sink. The real dedicated-pool resolution is covered in test_quest_obs_pool."""
    return producer_pool


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    obs._reset_counters_for_test()
    obs._schema_ready.clear()
    obs._inflight.clear()
    monkeypatch.setattr(obs._obspool, "get_observer_pool", _passthrough_observer_pool)
    yield
    obs._inflight.clear()


# ── flag gating (the byte-identical guarantee) ──────────────────────────────────────────────────────
def test_flag_off_mints_no_proposal_id(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "quest_kernel_shadow", False)
    assert obs.enabled() is False
    assert obs.new_proposal_id() is None


def test_flag_on_mints_hex(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "quest_kernel_shadow", True)
    assert obs.enabled() is True
    pid = obs.new_proposal_id()
    assert isinstance(pid, str) and len(pid) == 32


@pytest.mark.asyncio
async def test_schedule_noop_when_off(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "quest_kernel_shadow", False)
    pool = _Pool()
    obs.schedule_candidate(pool, None, producer="drive_intent", raw_payload={"x": 1})
    obs.schedule_decision(pool, None, legacy_outcome="minted")
    await _drain()
    assert pool.sink == []
    assert obs.counters()["candidates_scheduled"] == 0
    assert obs.counters()["decisions_scheduled"] == 0


@pytest.mark.asyncio
async def test_schedule_noop_on_none_pid_even_when_on(monkeypatch):
    # defensive: a None pid short-circuits regardless of flag (a producer that forgot to mint an id)
    monkeypatch.setattr(sym_config.settings, "quest_kernel_shadow", True)
    pool = _Pool()
    obs.schedule_candidate(pool, None, producer="drive_intent", raw_payload={"x": 1})
    await _drain()
    assert pool.sink == []
    assert obs.counters()["candidates_scheduled"] == 0


# ── pure row-shapers ──────────────────────────────────────────────────────────────────────────────
def test_build_candidate_row_json_encodes_and_nulls():
    row = obs.build_candidate_row(
        "pid1", producer="schema_gap", owner_scope="agent-a",
        raw_payload={"gap": [1, 2]}, derived_identity=None,
        identity_status="unresolved", proposed_stakes=None, coverage="upstream",
        input_snapshot=None)
    assert row[0] == "pid1" and row[1] == "schema_gap" and row[2] == "agent-a" and row[3] == "upstream"
    assert json.loads(row[4]) == {"gap": [1, 2]}      # raw_payload json-encoded
    assert row[5] is None                              # derived_identity None → None (not "null")
    assert row[6] == "unresolved" and row[7] is None
    assert row[8] is None                              # input_snapshot None → None


def test_build_candidate_row_encodes_identity_and_snapshot():
    row = obs.build_candidate_row(
        "pid2", producer="drive_intent", owner_scope=None,
        raw_payload={}, derived_identity={"entity": "node:7", "predicate": "know"},
        identity_status="resolved", proposed_stakes="low", coverage="upstream",
        input_snapshot={"open_quests": [1, 2], "graveyard": []})
    assert json.loads(row[5]) == {"entity": "node:7", "predicate": "know"}
    assert row[6] == "resolved" and row[7] == "low"
    assert json.loads(row[8]) == {"open_quests": [1, 2], "graveyard": []}


def test_build_decision_row():
    row = obs.build_decision_row("pid3", legacy_outcome="reinforced", legacy_detail={"reinforce_goal_id": 9})
    assert row[0] == "pid3" and row[1] == "reinforced"
    assert json.loads(row[2]) == {"reinforce_goal_id": 9}
    assert obs.build_decision_row("pid3", legacy_outcome="minted", legacy_detail=None)[2] is None


# ── fire-and-forget happy path ──────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_records_correlated_candidate_and_decision(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "quest_kernel_shadow", True)
    pool = _Pool()
    pid = obs.new_proposal_id()
    obs.schedule_candidate(
        pool, pid, producer="drive_intent", owner_scope="agent-a",
        raw_payload={"drive": "novelty", "target_key": "k1"},
        derived_identity=None, identity_status="unresolved", proposed_stakes=None,
        coverage="upstream", input_snapshot={"open_quests": []})
    obs.schedule_decision(pool, pid, legacy_outcome="minted", legacy_detail={"goal_id": 42})
    await _drain()

    cand = _inserts(pool, "quest_candidate_observation")
    dec = _inserts(pool, "quest_decision_observation")
    assert len(cand) == 1 and len(dec) == 1
    assert cand[0][1][0] == pid and dec[0][1][0] == pid            # correlated by proposal_id
    assert cand[0][1][1] == "drive_intent"
    assert dec[0][1][1] == "minted" and json.loads(dec[0][1][2]) == {"goal_id": 42}
    c = obs.counters()
    assert c["candidates_recorded"] == 1 and c["decisions_recorded"] == 1
    assert c["errors"] == 0 and c["timeouts"] == 0 and c["dropped"] == 0


# ── fail-open ─────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_pool_error_never_surfaces(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "quest_kernel_shadow", True)
    pool = _Pool(fail=True)
    pid = obs.new_proposal_id()
    obs.schedule_candidate(pool, pid, producer="drive_intent", raw_payload={"x": 1})
    await _drain()                                   # must not raise
    assert obs.counters()["errors"] == 1
    assert obs.counters()["candidates_recorded"] == 0


# ── backpressure drop (bounded, counted — never blocks a producer) ──────────────────────────────────
@pytest.mark.asyncio
async def test_backpressure_drops(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "quest_kernel_shadow", True)
    monkeypatch.setattr(obs, "_MAX_INFLIGHT", 0)     # force every schedule to drop
    pool = _Pool()
    obs.schedule_candidate(pool, obs.new_proposal_id(), producer="drive_intent", raw_payload={"x": 1})
    await _drain()
    assert obs.counters()["dropped"] == 1
    assert pool.sink == []


@pytest.mark.asyncio
async def test_schedule_outside_loop_is_safe(monkeypatch):
    # a sync context (no running loop) must not leave an un-awaited coroutine or raise.
    monkeypatch.setattr(sym_config.settings, "quest_kernel_shadow", True)
    pool = _Pool()
    # call the private launcher's guard via schedule from a thread without a loop
    done = {}

    def _in_thread():
        try:
            obs.schedule_candidate(pool, "pidX", producer="drive_intent", raw_payload={"x": 1})
            done["ok"] = True
        except Exception as e:  # noqa: BLE001
            done["err"] = e

    import threading
    t = threading.Thread(target=_in_thread)
    t.start()
    t.join()
    assert done.get("ok") is True and "err" not in done
    assert pool.sink == []


# ── DSN-gated integration (real schema + ON CONFLICT idempotency) ───────────────────────────────────
_DSN = os.environ.get("NMEM_SYM_TEST_DSN")


@pytest.mark.asyncio
@pytest.mark.skipif(not _DSN, reason="set NMEM_SYM_TEST_DSN to a throwaway Postgres")
async def test_integration_schema_and_idempotency(monkeypatch):
    import asyncpg
    monkeypatch.setattr(sym_config.settings, "quest_kernel_shadow", True)
    pool = await asyncpg.create_pool(_DSN, min_size=1, max_size=2)
    try:
        async with pool.acquire() as conn:
            await conn.execute("DROP TABLE IF EXISTS quest_candidate_observation, quest_decision_observation")
        obs._schema_ready.clear()
        pid = obs.new_proposal_id()
        await obs.record_candidate(
            pool, pid, producer="drive_intent", owner_scope="agent-a",
            raw_payload={"drive": "novelty"}, input_snapshot={"open_quests": [1]})
        await obs.record_candidate(                         # same id again → ON CONFLICT DO NOTHING
            pool, pid, producer="drive_intent", raw_payload={"drive": "novelty"})
        await obs.record_decision(pool, pid, legacy_outcome="minted", legacy_detail={"goal_id": 7})
        async with pool.acquire() as conn:
            n_cand = await conn.fetchval(
                "SELECT count(*) FROM quest_candidate_observation WHERE proposal_id=$1", pid)
            row = await conn.fetchrow(
                "SELECT c.producer, d.legacy_outcome, d.legacy_detail "
                "FROM quest_candidate_observation c JOIN quest_decision_observation d "
                "ON c.proposal_id=d.proposal_id WHERE c.proposal_id=$1", pid)
        assert n_cand == 1                                   # idempotent per proposal
        assert row["producer"] == "drive_intent" and row["legacy_outcome"] == "minted"
        assert json.loads(row["legacy_detail"]) == {"goal_id": 7}
    finally:
        async with pool.acquire() as conn:
            await conn.execute("DROP TABLE IF EXISTS quest_candidate_observation, quest_decision_observation")
        await pool.close()


# ── create_goal central capture (covers every producer at the sole insert) ──────────────────────────
from unittest.mock import AsyncMock, MagicMock   # noqa: E402


class _CgPool:
    """Minimal pool for create_goal: parent_id=None → no depth lookup; dedup is monkeypatched."""
    async def fetchrow(self, sql, *a):
        return {"id": 99}

    async def fetchval(self, sql, *a):
        return None


def _emb():
    e = MagicMock()
    e.embed = MagicMock(return_value=[0.1, 0.2, 0.3])
    return e


@pytest.mark.asyncio
async def test_create_goal_central_capture_mint(monkeypatch):
    from nmem_sym import goals
    monkeypatch.setattr(sym_config.settings, "quest_kernel_shadow", True)
    monkeypatch.setattr(goals, "_find_duplicate_goal", AsyncMock(return_value=None))
    monkeypatch.setattr(goals, "viz_emit", AsyncMock())
    cand, dec = MagicMock(), MagicMock()
    monkeypatch.setattr(obs, "schedule_candidate", cand)
    monkeypatch.setattr(obs, "schedule_decision", dec)
    gid = await goals.create_goal(_CgPool(), _emb(), "bridge the schema gap",
                                  source_type="schema_gap", owner_agent="agent-a")
    assert gid == 99
    cand.assert_called_once()
    assert cand.call_args.kwargs["producer"] == "schema_gap"        # producer = source_type verbatim
    assert cand.call_args.kwargs["coverage"] == "create_goal"       # honest at-insert coverage label
    pid = cand.call_args.args[1]
    dec.assert_called_once()
    assert dec.call_args.args[1] == pid                             # decision correlated to the candidate
    assert dec.call_args.kwargs["legacy_outcome"] == "minted"
    assert dec.call_args.kwargs["legacy_detail"]["goal_id"] == 99


@pytest.mark.asyncio
async def test_create_goal_central_capture_dedup(monkeypatch):
    from nmem_sym import goals
    monkeypatch.setattr(sym_config.settings, "quest_kernel_shadow", True)
    monkeypatch.setattr(goals, "_find_duplicate_goal", AsyncMock(return_value=7))
    monkeypatch.setattr(goals, "viz_emit", AsyncMock())
    cand, dec = MagicMock(), MagicMock()
    monkeypatch.setattr(obs, "schedule_candidate", cand)
    monkeypatch.setattr(obs, "schedule_decision", dec)
    gid = await goals.create_goal(_CgPool(), _emb(), "dup objective",
                                  source_type="acquisition", owner_agent="agent-a")
    assert gid == 7
    cand.assert_called_once()
    dec.assert_called_once()
    assert dec.call_args.kwargs["legacy_outcome"] == "deduped"
    assert dec.call_args.kwargs["legacy_detail"]["deduped_to"] == 7


@pytest.mark.asyncio
async def test_create_goal_no_fallback_candidate_when_off(monkeypatch):
    from nmem_sym import goals
    monkeypatch.setattr(sym_config.settings, "quest_kernel_shadow", False)
    monkeypatch.setattr(goals, "_find_duplicate_goal", AsyncMock(return_value=None))
    monkeypatch.setattr(goals, "viz_emit", AsyncMock())
    cand = MagicMock()
    monkeypatch.setattr(obs, "schedule_candidate", cand)
    await goals.create_goal(_CgPool(), _emb(), "x", source_type="decomposition")
    cand.assert_not_called()                                        # off → no self-capture → byte-identical


@pytest.mark.asyncio
async def test_create_goal_no_double_candidate_when_pid_provided(monkeypatch):
    # a producer that captured upstream threads its pid → create_goal records only the DECISION
    from nmem_sym import goals
    monkeypatch.setattr(sym_config.settings, "quest_kernel_shadow", True)
    monkeypatch.setattr(goals, "_find_duplicate_goal", AsyncMock(return_value=None))
    monkeypatch.setattr(goals, "viz_emit", AsyncMock())
    cand, dec = MagicMock(), MagicMock()
    monkeypatch.setattr(obs, "schedule_candidate", cand)
    monkeypatch.setattr(obs, "schedule_decision", dec)
    await goals.create_goal(_CgPool(), _emb(), "y", source_type="drive_intent",
                            owner_agent="agent-a", proposal_id="given-pid")
    cand.assert_not_called()                                        # producer owns the candidate
    dec.assert_called_once()
    assert dec.call_args.args[1] == "given-pid"
    assert dec.call_args.kwargs["legacy_outcome"] == "minted"


# ── codex-review fixes: synchronous freeze + contained failures ─────────────────────────────────────
@pytest.mark.asyncio
async def test_schedule_candidate_freezes_payload_synchronously(monkeypatch):
    # mutating the caller's dict AFTER scheduling must NOT change the recorded row (frozen at schedule)
    monkeypatch.setattr(sym_config.settings, "quest_kernel_shadow", True)
    pool = _Pool()
    payload = {"drive": "novelty"}
    pid = obs.new_proposal_id()
    obs.schedule_candidate(pool, pid, producer="drive_intent", raw_payload=payload)
    payload["drive"] = "MUTATED"                     # mutate immediately after scheduling
    await _drain()
    cand = _inserts(pool, "quest_candidate_observation")
    assert len(cand) == 1
    assert json.loads(cand[0][1][4]) == {"drive": "novelty"}   # original value, not MUTATED


@pytest.mark.asyncio
async def test_unserializable_payload_is_contained(monkeypatch):
    # a non-JSON-serializable payload must be contained synchronously (errors++), never raise, never task
    monkeypatch.setattr(sym_config.settings, "quest_kernel_shadow", True)
    pool = _Pool()
    obs.schedule_candidate(pool, obs.new_proposal_id(), producer="drive_intent",
                           raw_payload={"bad": object()})
    await _drain()
    assert obs.counters()["errors"] == 1
    assert obs.counters()["candidates_scheduled"] == 0
    assert pool.sink == []


@pytest.mark.asyncio
async def test_create_goal_nonstring_source_ref_key_still_creates(monkeypatch):
    # P1: a valid-but-non-string source_ref key must not break goal creation when the observatory is on
    from nmem_sym import goals
    monkeypatch.setattr(sym_config.settings, "quest_kernel_shadow", True)
    monkeypatch.setattr(goals, "_find_duplicate_goal", AsyncMock(return_value=None))
    monkeypatch.setattr(goals, "viz_emit", AsyncMock())
    gid = await goals.create_goal(_CgPool(), _emb(), "obj", source_type="external",
                                  source_ref={1: "numeric-key", "ok": "v"}, owner_agent="agent-a")
    assert gid == 99                                 # creation unaffected by the observer
