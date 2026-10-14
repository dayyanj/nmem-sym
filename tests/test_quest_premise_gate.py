"""K1.1a premise-rejection admission gate — quest_premise_gate. Pure/flag tests (no DB) + DSN-gated
integration against real quest_premise clusters. Set NMEM_SYM_TEST_DSN to a throwaway pgvector Postgres."""
from __future__ import annotations

import os

import pytest

from nmem_sym import config as sym_config
from nmem_sym import quest_premise_critic as qpc
from nmem_sym import quest_premise_gate as qpg


class _Emb:
    """Deterministic orthogonal embedder (same as the critic tests): spwig→axis0, weather→axis1, else→2."""
    def embed(self, text):
        t = (text or "").lower()
        idx = 0 if "spwig" in t else 1 if "weather" in t else 2
        v = [0.0] * 384
        v[idx] = 1.0
        return v


def _vec(text):
    return _Emb().embed(text)


@pytest.fixture
def _reset():
    for k in qpg._counters:
        qpg._counters[k] = 0
    for k in qpc._counters:
        qpc._counters[k] = 0
    qpg._schema_ready.clear()
    qpc._schema_ready.clear()
    yield


# ── pure / flag-gated (no DB) ───────────────────────────────────────────────────────────────────────

def test_enforce_requires_shadow(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "quest_premise_gate_shadow", False)
    monkeypatch.setattr(sym_config.settings, "quest_premise_gate_enforce", True)
    assert qpg.enforce_enabled() is False      # enforce without shadow is inert
    assert qpg.active() is False


def test_active_and_enforce_flags(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "quest_premise_gate_shadow", True)
    monkeypatch.setattr(sym_config.settings, "quest_premise_gate_enforce", False)
    assert qpg.active() is True and qpg.enforce_enabled() is False
    monkeypatch.setattr(sym_config.settings, "quest_premise_gate_enforce", True)
    assert qpg.enforce_enabled() is True


@pytest.mark.asyncio
async def test_off_is_noop(_reset, monkeypatch):
    monkeypatch.setattr(sym_config.settings, "quest_premise_gate_shadow", False)
    out = await qpg.evaluate(None, _vec("spwig"), objective="x", owner_scope="o")
    assert out is None and qpg.counters()["disabled_skips"] == 1   # returns before touching the pool


@pytest.mark.asyncio
async def test_threshold_ge_one_disables(_reset, monkeypatch):
    # codex P2 #3: the documented >=1.0 disable must actually stop suppression (pool=None proves no query).
    monkeypatch.setattr(sym_config.settings, "quest_premise_gate_shadow", True)
    monkeypatch.setattr(sym_config.settings, "quest_premise_gate_similarity", 1.0)
    out = await qpg.evaluate(None, _vec("spwig"), objective="x", owner_scope="o")
    assert out is None and qpg.counters()["disabled_skips"] == 1


def test_nonfinite_threshold_falls_back(monkeypatch):
    # codex P2 #1: a malformed (NaN) config threshold must NOT collapse the bar to 0 — fall back finite.
    monkeypatch.setattr(sym_config.settings, "quest_premise_gate_similarity", float("nan"))
    monkeypatch.setattr(sym_config.settings, "goal_reinforce_similarity", 0.85)
    import math as _m
    thr = qpg._threshold()
    assert _m.isfinite(thr) and thr == 0.85
    monkeypatch.setattr(sym_config.settings, "quest_premise_gate_similarity", 0.0)  # <=0 also falls back
    assert qpg._threshold() == 0.85


# ── DSN-gated integration ───────────────────────────────────────────────────────────────────────────
_DSN = os.environ.get("NMEM_SYM_TEST_DSN")
pytestmark_db = pytest.mark.skipif(not _DSN, reason="set NMEM_SYM_TEST_DSN to a throwaway Postgres")


async def _fresh_pool():
    import asyncpg
    pool = await asyncpg.create_pool(_DSN, min_size=1, max_size=3)
    async with pool.acquire() as c:
        await c.execute("DROP TABLE IF EXISTS quest_premise, quest_premise_observation, "
                        "quest_premise_gate_observation")
    qpc._schema_ready.clear()
    qpg._schema_ready.clear()
    return pool


async def _seed_cluster(pool, *, proposal_id, desc, owner, verdict):
    """Create a premise cluster for `desc` under `owner` and ground it with `verdict`."""
    pid = await qpc.assign_premise(pool, _Emb(), proposal_id=proposal_id, description=desc, owner_scope=owner)
    assert pid is not None
    assert await qpc.record_premise_verdict(pool, premise_id=pid, verdict=verdict)
    return pid


@pytest.mark.asyncio
@pytestmark_db
async def test_false_premise_within_threshold_suppresses(_reset, monkeypatch):
    monkeypatch.setattr(sym_config.settings, "quest_premise_critic_shadow", True)
    monkeypatch.setattr(sym_config.settings, "quest_premise_gate_shadow", True)
    monkeypatch.setattr(sym_config.settings, "quest_premise_gate_enforce", True)
    pool = await _fresh_pool()
    try:
        fid = await _seed_cluster(pool, proposal_id="p1", desc="access Spwig/nmem repo",
                                  owner="michelle", verdict=qpc.V_FALSE)
        # a new goal whose objective is in the same (spwig) bucket → nearest cluster is the FALSE one, sim 1.0
        out = await qpg.evaluate(pool, _vec("Spwig commit authors"), objective="find Spwig commit authors",
                                 owner_scope="michelle", source_type="drive_intent", proposal_id="g1")
        assert out is not None and out["would_suppress"] and out["enforced"]
        assert out["verdict"] == qpc.V_FALSE and out["premise_id"] == fid
        async with pool.acquire() as c:
            n = await c.fetchval("SELECT count(*) FROM quest_premise_gate_observation "
                                 "WHERE would_suppress AND enforced AND premise_id=$1", fid)
        assert n == 1
        assert qpg.counters()["enforced_suppress"] == 1
    finally:
        async with pool.acquire() as c:
            await c.execute("DROP TABLE IF EXISTS quest_premise, quest_premise_observation, "
                            "quest_premise_gate_observation")
        await pool.close()


@pytest.mark.asyncio
@pytestmark_db
async def test_shadow_only_records_but_not_enforced(_reset, monkeypatch):
    monkeypatch.setattr(sym_config.settings, "quest_premise_critic_shadow", True)
    monkeypatch.setattr(sym_config.settings, "quest_premise_gate_shadow", True)
    monkeypatch.setattr(sym_config.settings, "quest_premise_gate_enforce", False)   # shadow only
    pool = await _fresh_pool()
    try:
        await _seed_cluster(pool, proposal_id="p1", desc="access Spwig/nmem repo",
                            owner="michelle", verdict=qpc.V_FALSE)
        out = await qpg.evaluate(pool, _vec("spwig"), objective="spwig thing",
                                 owner_scope="michelle", proposal_id="g1")
        assert out is not None and out["would_suppress"] is True and out["enforced"] is False
        async with pool.acquire() as c:
            row = await c.fetchrow("SELECT would_suppress, enforced FROM quest_premise_gate_observation")
        assert row["would_suppress"] is True and row["enforced"] is False
    finally:
        async with pool.acquire() as c:
            await c.execute("DROP TABLE IF EXISTS quest_premise, quest_premise_observation, "
                            "quest_premise_gate_observation")
        await pool.close()


@pytest.mark.asyncio
@pytestmark_db
async def test_abandoned_premise_within_threshold_suppresses(_reset, monkeypatch):
    # K1.1a give-up: a PREMISE_ABANDONED cluster (a premise the critic repeatedly failed to ground) must
    # suppress a near goal exactly like PREMISE_FALSE — this is the payoff that stops the unachievable
    # 'cryptographically verify authorship' premise from re-spawning goals from new angles.
    monkeypatch.setattr(sym_config.settings, "quest_premise_critic_shadow", True)
    monkeypatch.setattr(sym_config.settings, "quest_premise_gate_shadow", True)
    monkeypatch.setattr(sym_config.settings, "quest_premise_gate_enforce", True)
    pool = await _fresh_pool()
    try:
        aid = await _seed_cluster(pool, proposal_id="p1", desc="cryptographically verify Spwig authorship",
                                  owner="michelle", verdict=qpc.V_ABANDONED)
        out = await qpg.evaluate(pool, _vec("Spwig authorship signature"),
                                 objective="verify the Spwig authorship signature",
                                 owner_scope="michelle", source_type="drive_intent", proposal_id="g1")
        assert out is not None and out["would_suppress"] and out["enforced"]
        assert out["verdict"] == qpc.V_ABANDONED and out["premise_id"] == aid
        assert qpg.counters()["enforced_suppress"] == 1
    finally:
        async with pool.acquire() as c:
            await c.execute("DROP TABLE IF EXISTS quest_premise, quest_premise_observation, "
                            "quest_premise_gate_observation")
        await pool.close()


@pytest.mark.asyncio
@pytestmark_db
async def test_true_open_and_below_threshold_admit(_reset, monkeypatch):
    monkeypatch.setattr(sym_config.settings, "quest_premise_critic_shadow", True)
    monkeypatch.setattr(sym_config.settings, "quest_premise_gate_shadow", True)
    monkeypatch.setattr(sym_config.settings, "quest_premise_gate_enforce", True)
    pool = await _fresh_pool()
    try:
        # a TRUE_OPEN spwig cluster + a FALSE weather cluster
        await _seed_cluster(pool, proposal_id="p1", desc="spwig exists", owner="michelle",
                            verdict=qpc.V_TRUE_OPEN)
        await _seed_cluster(pool, proposal_id="p2", desc="the weather today", owner="michelle",
                            verdict=qpc.V_FALSE)
        # goal in the spwig bucket → nearest cluster is TRUE_OPEN (sim 1.0) → NOT suppressed (other_verdict)
        out = await qpg.evaluate(pool, _vec("spwig"), objective="spwig thing", owner_scope="michelle")
        assert out is None and qpg.counters()["other_verdict"] == 1
        # goal in the 'other' bucket (axis 2) → nearest cluster (spwig or weather) sim 0 → below threshold
        out2 = await qpg.evaluate(pool, _vec("quantum physics"), objective="study physics",
                                  owner_scope="michelle")
        assert out2 is None and qpg.counters()["below_threshold"] == 1
    finally:
        async with pool.acquire() as c:
            await c.execute("DROP TABLE IF EXISTS quest_premise, quest_premise_observation, "
                            "quest_premise_gate_observation")
        await pool.close()


@pytest.mark.asyncio
@pytestmark_db
async def test_not_checkable_nearest_cluster_admits(_reset, monkeypatch):
    # Slice 2c: a PREMISE_NOT_CHECKABLE nearest cluster must NEVER suppress — only PREMISE_FALSE does. An
    # aspirational/internal premise the critic (correctly) could not refute must not block a goal near it.
    monkeypatch.setattr(sym_config.settings, "quest_premise_critic_shadow", True)
    monkeypatch.setattr(sym_config.settings, "quest_premise_gate_shadow", True)
    monkeypatch.setattr(sym_config.settings, "quest_premise_gate_enforce", True)
    pool = await _fresh_pool()
    try:
        await _seed_cluster(pool, proposal_id="p1", desc="spwig skill mastery", owner="michelle",
                            verdict=qpc.V_NOT_CHECKABLE)
        out = await qpg.evaluate(pool, _vec("spwig"), objective="spwig skill thing", owner_scope="michelle")
        assert out is None and qpg.counters()["other_verdict"] == 1   # nearest is NOT_CHECKABLE → admit
    finally:
        async with pool.acquire() as c:
            await c.execute("DROP TABLE IF EXISTS quest_premise, quest_premise_observation, "
                            "quest_premise_gate_observation")
        await pool.close()


@pytest.mark.asyncio
@pytestmark_db
async def test_no_cluster_for_owner_admits(_reset, monkeypatch):
    monkeypatch.setattr(sym_config.settings, "quest_premise_critic_shadow", True)
    monkeypatch.setattr(sym_config.settings, "quest_premise_gate_shadow", True)
    pool = await _fresh_pool()
    try:
        await _seed_cluster(pool, proposal_id="p1", desc="spwig", owner="other-agent", verdict=qpc.V_FALSE)
        out = await qpg.evaluate(pool, _vec("spwig"), objective="spwig thing", owner_scope="michelle")
        assert out is None and qpg.counters()["no_cluster"] == 1   # owner-scoped: no michelle cluster
    finally:
        async with pool.acquire() as c:
            await c.execute("DROP TABLE IF EXISTS quest_premise, quest_premise_observation, "
                            "quest_premise_gate_observation")
        await pool.close()
