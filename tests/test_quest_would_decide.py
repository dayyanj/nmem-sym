"""Quest commitment kernel — K0b would-decide governor (quest_would_decide.py).

House-style mock-pool / monkeypatch units (always run) pin the SHADOW contract:
  * flag gating — K0b needs BOTH its own flag AND K0a's (it correlates on K0a's proposal_id);
  * the recurrence ring counts per-identity within the window (and is 0 when off);
  * the PURE governor ``classify`` — every rule + the ordering that matters (R2 > R1 > R3 > R2b > R4);
  * fire-and-forget records one would-decide row; fail-open; backpressure drops (counted);
  * create_goal emits a would-decide ONLY for a self-captured proposal (never double for a threaded id).
Plus a DSN-gated integration test (set NMEM_SYM_TEST_DSN) for the real schema.
"""
from __future__ import annotations

import asyncio
import json
import os

import pytest

from nmem_sym import config as sym_config
from nmem_sym import quest_observatory as obs
from nmem_sym import quest_would_decide as qwd


# ── mock pool (same shape as the K0a test) ───────────────────────────────────────────────────────────
class _Conn:
    def __init__(self, sink, *, fail=False):
        self.sink = sink
        self.fail = fail

    async def execute(self, sql, *args):
        if self.fail:
            raise RuntimeError("boom")
        self.sink.append((sql, args))


class _Pool:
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


def _inserts(pool):
    return [(s, a) for (s, a) in pool.sink if "INSERT INTO quest_would_decide_observation" in s]


async def _drain():
    for _ in range(10):
        if not qwd._inflight:
            return
        await asyncio.gather(*list(qwd._inflight), return_exceptions=True)


async def _passthrough_observer_pool(producer_pool):
    """Test shim: route writes to the injected pool (see test_quest_observatory for the rationale)."""
    return producer_pool


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    qwd._reset_counters_for_test()
    qwd._reset_ring_for_test()
    qwd._schema_ready.clear()
    qwd._inflight.clear()
    monkeypatch.setattr(qwd._obspool, "get_observer_pool", _passthrough_observer_pool)
    # default: both flags ON (the common armed state); individual tests override as needed
    monkeypatch.setattr(sym_config.settings, "quest_kernel_shadow", True)
    monkeypatch.setattr(sym_config.settings, "quest_would_decide_shadow", True)
    yield
    qwd._inflight.clear()


# ── flag gating (K0b requires BOTH flags) ─────────────────────────────────────────────────────────────
def test_enabled_requires_both_flags(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "quest_kernel_shadow", True)
    monkeypatch.setattr(sym_config.settings, "quest_would_decide_shadow", True)
    assert qwd.enabled() is True
    monkeypatch.setattr(sym_config.settings, "quest_kernel_shadow", False)   # K0a off ⇒ K0b off
    assert qwd.enabled() is False
    monkeypatch.setattr(sym_config.settings, "quest_kernel_shadow", True)
    monkeypatch.setattr(sym_config.settings, "quest_would_decide_shadow", False)  # own flag off
    assert qwd.enabled() is False


@pytest.mark.asyncio
async def test_schedule_noop_when_off(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "quest_would_decide_shadow", False)
    pool = _Pool()
    qwd.schedule_would_decide(pool, "pid1", producer="drive_intent", recurrence=9, legacy_outcome="minted")
    await _drain()
    assert pool.sink == []
    assert qwd.counters()["scheduled"] == 0


@pytest.mark.asyncio
async def test_schedule_noop_on_none_pid(monkeypatch):
    pool = _Pool()
    qwd.schedule_would_decide(pool, None, producer="drive_intent", legacy_outcome="minted")
    await _drain()
    assert pool.sink == []
    assert qwd.counters()["scheduled"] == 0


# ── recurrence ring ──────────────────────────────────────────────────────────────────────────────────
def test_note_proposal_counts_within_identity():
    assert qwd.note_proposal("topic:a") == 1
    assert qwd.note_proposal("topic:a") == 2
    assert qwd.note_proposal("topic:b") == 1            # distinct identity has its own count
    assert qwd.note_proposal("topic:a") == 3


def test_note_proposal_window_excludes_old(monkeypatch):
    # entries older than the window don't count (simulate by a tiny window)
    assert qwd.note_proposal("topic:a", window_s=1000.0) == 1
    assert qwd.note_proposal("topic:a", window_s=0.0) == 1   # window 0 ⇒ only "now" entries (this one)


def test_note_proposal_zero_when_off(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "quest_would_decide_shadow", False)
    assert qwd.note_proposal("topic:a") == 0
    assert qwd.note_proposal(None) == 0


def test_note_proposal_falsy_identity_is_zero():
    assert qwd.note_proposal("") == 0


def test_note_proposal_owner_scoped(monkeypatch):
    # P2 FIX: recurrence is namespaced by owner — agent A's re-fires must NOT inflate agent B's first
    # identical proposal into a DEFER.
    assert qwd.note_proposal("map the repo", owner="agent-a") == 1
    assert qwd.note_proposal("map the repo", owner="agent-a") == 2
    assert qwd.note_proposal("map the repo", owner="agent-a") == 3
    assert qwd.note_proposal("map the repo", owner="agent-b") == 1   # B's FIRST — not 4
    assert qwd.note_proposal("map the repo", owner=None) == 1         # unscoped bucket is separate too


# ── the PURE governor ────────────────────────────────────────────────────────────────────────────────
def test_classify_r2_unverified_boundary_investigate():
    for bclass in ("auth", "capability"):
        s, r, rule = qwd.classify(recurrence=0, legacy_outcome="suppressed",
                                  boundary_class=bclass, dedup_hit=False)
        assert (s, r, rule) == ("INVESTIGATE", "unverified_premise", "R2")


def test_classify_r2_beats_r1_recurrence():
    # a confabulated-premise boundary is INVESTIGATEd even when the identity is a high-recurrence re-fire
    s, r, rule = qwd.classify(recurrence=99, legacy_outcome="suppressed",
                              boundary_class="auth", dedup_hit=False)
    assert rule == "R2" and s == "INVESTIGATE"


def test_classify_r1_recurrence_defer():
    s, r, rule = qwd.classify(recurrence=qwd._RECURRENCE_K, legacy_outcome="suppressed",
                              boundary_class=None, dedup_hit=False)
    assert (s, r, rule) == ("DEFER", "recurrence", "R1")


def test_classify_r1_beats_r3_dedup():
    s, r, rule = qwd.classify(recurrence=qwd._RECURRENCE_K, legacy_outcome="deduped",
                              boundary_class=None, dedup_hit=True)
    assert rule == "R1"                                 # recurrence wins over duplicate


def test_classify_r3_duplicate_defer():
    s, r, rule = qwd.classify(recurrence=1, legacy_outcome="deduped",
                              boundary_class=None, dedup_hit=True)
    assert (s, r, rule) == ("DEFER", "duplicate", "R3")
    # dedup_hit flag alone (outcome not 'deduped') also fires R3
    assert qwd.classify(recurrence=1, legacy_outcome="reinforced",
                        boundary_class=None, dedup_hit=True)[2] == "R3"


def test_classify_r2b_respected_giveup():
    s, r, rule = qwd.classify(recurrence=1, legacy_outcome="suppressed",
                              boundary_class="manual_giveup", dedup_hit=False)
    assert (s, r, rule) == ("DEFER", "respected_giveup", "R2b")


def test_classify_r4_default_pursue():
    s, r, rule = qwd.classify(recurrence=1, legacy_outcome="minted",
                              boundary_class=None, dedup_hit=False)
    assert (s, r, rule) == ("PURSUE", "default", "R4")


def test_boundary_class_prefix():
    assert qwd._boundary_class("auth:github") == "auth"
    assert qwd._boundary_class("manual_giveup:980") == "manual_giveup"
    assert qwd._boundary_class(None) is None
    assert qwd._boundary_class("") is None
    assert qwd._boundary_class(123) is None             # non-string tolerated


# ── pure row-shaper ──────────────────────────────────────────────────────────────────────────────────
def test_build_row_json_encodes():
    row = qwd.build_row("pid1", would_state="DEFER", reason_code="recurrence", rule_fired="R1",
                        features={"recurrence": 5})
    assert row[0] == "pid1" and row[1] == "DEFER" and row[2] == "recurrence" and row[3] == "R1"
    assert json.loads(row[4]) == {"recurrence": 5}
    assert qwd.build_row("p", would_state="PURSUE", reason_code="default", rule_fired="R4",
                         features=None)[4] is None


# ── fire-and-forget happy path ───────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_records_one_would_decide_row(monkeypatch):
    pool = _Pool()
    qwd.schedule_would_decide(pool, "pidA", producer="drive_intent", recurrence=5,
                              legacy_outcome="suppressed", boundary="auth:github")
    await _drain()
    rows = _inserts(pool)
    assert len(rows) == 1
    args = rows[0][1]
    assert args[0] == "pidA" and args[1] == "INVESTIGATE" and args[2] == "unverified_premise"
    assert args[3] == "R2"
    feats = json.loads(args[4])
    assert feats["recurrence"] == 5 and feats["boundary_class"] == "auth"
    assert feats["legacy_outcome"] == "suppressed" and feats["producer"] == "drive_intent"
    c = qwd.counters()
    assert c["recorded"] == 1 and c["errors"] == 0 and c["dropped"] == 0


# ── fail-open + backpressure + sync-safe (mirror K0a's safety contract) ──────────────────────────────
@pytest.mark.asyncio
async def test_pool_error_never_surfaces():
    pool = _Pool(fail=True)
    qwd.schedule_would_decide(pool, "pidB", producer="drive_intent", recurrence=1, legacy_outcome="minted")
    await _drain()                                       # must not raise
    assert qwd.counters()["errors"] == 1
    assert qwd.counters()["recorded"] == 0


@pytest.mark.asyncio
async def test_backpressure_drops(monkeypatch):
    monkeypatch.setattr(qwd, "_MAX_INFLIGHT", 0)
    pool = _Pool()
    qwd.schedule_would_decide(pool, "pidC", producer="drive_intent", recurrence=1, legacy_outcome="minted")
    await _drain()
    assert qwd.counters()["dropped"] == 1
    assert pool.sink == []


@pytest.mark.asyncio
async def test_schedule_outside_loop_is_safe():
    pool = _Pool()
    done = {}

    def _in_thread():
        try:
            qwd.schedule_would_decide(pool, "pidD", producer="drive_intent", recurrence=1,
                                      legacy_outcome="minted")
            done["ok"] = True
        except Exception as e:  # noqa: BLE001
            done["err"] = e

    import threading
    t = threading.Thread(target=_in_thread)
    t.start()
    t.join()
    assert done.get("ok") is True and "err" not in done
    assert pool.sink == []


@pytest.mark.asyncio
async def test_record_would_decide_noops_when_off(monkeypatch):
    # P2 FIX: the public awaitable writer ALSO honours flag-gating (not just the fire-and-forget path).
    monkeypatch.setattr(sym_config.settings, "quest_would_decide_shadow", False)
    pool = _Pool()
    await qwd.record_would_decide(pool, "pidoff", would_state="PURSUE", reason_code="default",
                                  rule_fired="R4")
    assert pool.sink == []
    assert qwd.counters()["recorded"] == 0


@pytest.mark.asyncio
async def test_schedule_failure_leaks_no_coroutine(monkeypatch):
    # P2 FIX: if task creation fails, the inner writer coroutine must not leak un-awaited (no RuntimeWarning
    # and no stuck entry). We force ensure_future to raise and assert the error is contained + counted.
    import warnings
    pool = _Pool()
    monkeypatch.setattr(qwd.asyncio, "ensure_future", MagicMock(side_effect=RuntimeError("no task")))
    with warnings.catch_warnings():
        warnings.simplefilter("error")                 # a leaked coroutine → RuntimeWarning → test error
        qwd.schedule_would_decide(pool, "pidF", producer="drive_intent", recurrence=1,
                                  legacy_outcome="minted")
        import gc
        gc.collect()                                   # force finalization of any leaked coroutine
    assert qwd.counters()["errors"] == 1
    assert qwd.counters()["scheduled"] == 0
    assert pool.sink == []


@pytest.mark.asyncio
async def test_unserializable_features_contained(monkeypatch):
    # force a non-serializable feature by making producer an unserializable object
    pool = _Pool()
    qwd.schedule_would_decide(pool, "pidE", producer=object(), recurrence=1, legacy_outcome="minted")
    await _drain()
    assert qwd.counters()["errors"] == 1
    assert qwd.counters()["scheduled"] == 0
    assert pool.sink == []


# ── DSN-gated integration (real schema) ──────────────────────────────────────────────────────────────
_DSN = os.environ.get("NMEM_SYM_TEST_DSN")


@pytest.mark.asyncio
@pytest.mark.skipif(not _DSN, reason="set NMEM_SYM_TEST_DSN to a throwaway Postgres")
async def test_integration_schema(monkeypatch):
    import asyncpg
    pool = await asyncpg.create_pool(_DSN, min_size=1, max_size=2)
    try:
        async with pool.acquire() as conn:
            await conn.execute("DROP TABLE IF EXISTS quest_would_decide_observation")
        qwd._schema_ready.clear()
        await qwd.record_would_decide(pool, "pidZ", would_state="DEFER", reason_code="recurrence",
                                      rule_fired="R1", features={"recurrence": 4})
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT would_state, reason_code, rule_fired, features "
                "FROM quest_would_decide_observation WHERE proposal_id=$1", "pidZ")
        assert row["would_state"] == "DEFER" and row["rule_fired"] == "R1"
        assert json.loads(row["features"]) == {"recurrence": 4}
    finally:
        async with pool.acquire() as conn:
            await conn.execute("DROP TABLE IF EXISTS quest_would_decide_observation")
        await pool.close()


# ── create_goal wiring: self-capture emits; threaded id does NOT (no double); off emits nothing ──────
from unittest.mock import AsyncMock, MagicMock   # noqa: E402


class _CgPool:
    async def fetchrow(self, sql, *a):
        return {"id": 99}

    async def fetchval(self, sql, *a):
        return None


def _emb():
    e = MagicMock()
    e.embed = MagicMock(return_value=[0.1, 0.2, 0.3])
    return e


def _mute_k0a(monkeypatch):
    # K0a capture is real under quest_kernel_shadow=True; mute its writers so these wiring tests don't
    # leak fire-and-forget tasks against the minimal _CgPool (no acquire). We assert only on K0b here.
    monkeypatch.setattr(obs, "schedule_candidate", MagicMock())
    monkeypatch.setattr(obs, "schedule_decision", MagicMock())


@pytest.mark.asyncio
async def test_create_goal_self_capture_emits_would_decide(monkeypatch):
    from nmem_sym import goals
    _mute_k0a(monkeypatch)
    monkeypatch.setattr(goals, "_find_duplicate_goal", AsyncMock(return_value=None))
    monkeypatch.setattr(goals, "viz_emit", AsyncMock())
    wd = MagicMock()
    monkeypatch.setattr(qwd, "schedule_would_decide", wd)
    gid = await goals.create_goal(_CgPool(), _emb(), "map the codebase",
                                  source_type="schema_gap", owner_agent="agent-a")
    assert gid == 99
    wd.assert_called_once()
    assert wd.call_args.kwargs["producer"] == "schema_gap"
    assert wd.call_args.kwargs["legacy_outcome"] == "minted"
    assert wd.call_args.kwargs["recurrence"] == 1                   # first proposal of this objective


@pytest.mark.asyncio
async def test_create_goal_self_capture_emits_dedup(monkeypatch):
    from nmem_sym import goals
    _mute_k0a(monkeypatch)
    monkeypatch.setattr(goals, "_find_duplicate_goal", AsyncMock(return_value=7))
    monkeypatch.setattr(goals, "viz_emit", AsyncMock())
    wd = MagicMock()
    monkeypatch.setattr(qwd, "schedule_would_decide", wd)
    gid = await goals.create_goal(_CgPool(), _emb(), "dup", source_type="acquisition", owner_agent="agent-a")
    assert gid == 7
    wd.assert_called_once()
    assert wd.call_args.kwargs["legacy_outcome"] == "deduped"
    assert wd.call_args.kwargs["dedup_hit"] is True


@pytest.mark.asyncio
async def test_create_goal_threaded_pid_emits_at_real_terminal(monkeypatch):
    # A producer that captured upstream (bridge drive_intent) threads its pid + pre-noted recurrence.
    # create_goal OWNS the emission at the REAL terminal (not the producer, which can't see internal
    # dedup). It must NOT re-note the ring (recurrence comes threaded), and emit exactly once.
    from nmem_sym import goals
    _mute_k0a(monkeypatch)
    monkeypatch.setattr(goals, "_find_duplicate_goal", AsyncMock(return_value=None))
    monkeypatch.setattr(goals, "viz_emit", AsyncMock())
    wd = MagicMock()
    monkeypatch.setattr(qwd, "schedule_would_decide", wd)
    note = MagicMock(side_effect=AssertionError("threaded proposal must not re-note the ring"))
    monkeypatch.setattr(qwd, "note_proposal", note)
    await goals.create_goal(_CgPool(), _emb(), "y", source_type="drive_intent",
                            owner_agent="agent-a", proposal_id="given-pid", wd_recurrence=4)
    wd.assert_called_once()
    assert wd.call_args.args[1] == "given-pid"
    assert wd.call_args.kwargs["recurrence"] == 4                  # threaded, not re-noted
    assert wd.call_args.kwargs["legacy_outcome"] == "minted"


@pytest.mark.asyncio
async def test_create_goal_threaded_pid_reflects_internal_dedup(monkeypatch):
    # P2 FIX: the drive handoff classifies at the REAL terminal, so create_goal's internal cosine dedup
    # is reflected as deduped/R3 — not pre-judged PURSUE before the dedup runs.
    from nmem_sym import goals
    _mute_k0a(monkeypatch)
    monkeypatch.setattr(goals, "_find_duplicate_goal", AsyncMock(return_value=7))   # internal dedup fires
    monkeypatch.setattr(goals, "viz_emit", AsyncMock())
    wd = MagicMock()
    monkeypatch.setattr(qwd, "schedule_would_decide", wd)
    gid = await goals.create_goal(_CgPool(), _emb(), "y", source_type="drive_intent",
                                  owner_agent="agent-a", proposal_id="given-pid", wd_recurrence=1)
    assert gid == 7
    wd.assert_called_once()
    assert wd.call_args.kwargs["legacy_outcome"] == "deduped"      # NOT "minted"
    assert wd.call_args.kwargs["dedup_hit"] is True                # → classify R3 DEFER(duplicate)


@pytest.mark.asyncio
async def test_create_goal_no_emit_when_off(monkeypatch):
    # K0b off (K0a still on → self-capture happens): create_goal still calls the REAL schedule_would_decide,
    # but it no-ops on enabled()=False — nothing is scheduled/written. We assert the real no-op via counters
    # (not a mock, since the guard lives inside schedule_would_decide — mocking it would hide the no-op).
    from nmem_sym import goals
    _mute_k0a(monkeypatch)
    monkeypatch.setattr(sym_config.settings, "quest_would_decide_shadow", False)
    monkeypatch.setattr(goals, "_find_duplicate_goal", AsyncMock(return_value=None))
    monkeypatch.setattr(goals, "viz_emit", AsyncMock())
    await goals.create_goal(_CgPool(), _emb(), "x", source_type="decomposition")
    await _drain()
    assert qwd.counters()["scheduled"] == 0
    assert qwd.note_proposal("x") == 0                             # ring also dormant when off
