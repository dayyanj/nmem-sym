"""K0c Slice 2a substrate — quest_premise_critic. Pure/flag tests (no DB) + DSN-gated integration for the
embedding-clustering, the proposal→premise map idempotency, the fair-rotation/ttl/backoff queue, and the
write-only verdict recorder. Set NMEM_SYM_TEST_DSN to a throwaway pgvector Postgres for the integration."""
from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

import pytest

from nmem_sym import config as sym_config
from nmem_sym import quest_premise_critic as qpc


class _Emb:
    """Deterministic fake embedder: orthogonal unit vectors per topic bucket → cosine 1.0 within a bucket
    (same cluster), 0.0 across buckets (new cluster), regardless of the goal_reinforce_similarity default."""
    def __init__(self):
        self.calls = 0

    def embed(self, text):
        self.calls += 1
        t = (text or "").lower()
        idx = 0 if "spwig" in t else 1 if "weather" in t else 2
        v = [0.0] * 384
        v[idx] = 1.0
        return v


class _BoomEmb:
    def embed(self, text):
        raise RuntimeError("embed down")


@pytest.fixture
def _reset(monkeypatch):
    for k in qpc._counters:
        qpc._counters[k] = 0
    qpc._schema_ready.clear()
    yield


# ── pure / flag-gated (no DB) ───────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_off_is_noop(_reset, monkeypatch):
    monkeypatch.setattr(sym_config.settings, "quest_premise_critic_shadow", False)
    out = await qpc.assign_premise(None, _Emb(), proposal_id="p1", description="x", owner_scope="a")
    assert out is None and qpc.counters()["disabled_skips"] == 1


@pytest.mark.asyncio
async def test_empty_description_is_not_a_premise(_reset, monkeypatch):
    monkeypatch.setattr(sym_config.settings, "quest_premise_critic_shadow", True)
    out = await qpc.assign_premise(None, _Emb(), proposal_id="p1", description="   ", owner_scope="a")
    assert out is None and qpc.counters()["no_description"] == 1   # F6 denominator honesty


@pytest.mark.asyncio
async def test_embed_failure_fails_open(_reset, monkeypatch):
    monkeypatch.setattr(sym_config.settings, "quest_premise_critic_shadow", True)
    out = await qpc.assign_premise(None, _BoomEmb(), proposal_id="p1", description="real text", owner_scope="a")
    assert out is None and qpc.counters()["no_embedding"] == 1


@pytest.mark.asyncio
async def test_invalid_verdict_refused(_reset, monkeypatch):
    monkeypatch.setattr(sym_config.settings, "quest_premise_critic_shadow", True)
    ok = await qpc.record_premise_verdict(None, premise_id=1, verdict="NONSENSE")
    assert ok is False and qpc.counters()["errors"] == 1          # returns before touching the pool


@pytest.mark.asyncio
async def test_pending_grounding_off_is_noop(_reset, monkeypatch):
    # P2#8: the queue entrypoint is flag-gated — returns [] before touching the pool (pool=None proves it).
    monkeypatch.setattr(sym_config.settings, "quest_premise_critic_shadow", False)
    out = await qpc.premises_pending_grounding(None, owner_scope="o")
    assert out == [] and qpc.counters()["disabled_skips"] == 1


@pytest.mark.asyncio
async def test_record_verdict_off_is_noop(_reset, monkeypatch):
    # P2#8: the recorder entrypoint is flag-gated — returns False before touching the pool.
    monkeypatch.setattr(sym_config.settings, "quest_premise_critic_shadow", False)
    ok = await qpc.record_premise_verdict(None, premise_id=1, verdict="UNKNOWN")
    assert ok is False and qpc.counters()["disabled_skips"] == 1


def test_not_checkable_is_a_valid_verdict():
    # Slice 2c: the scope verdict must be accepted by the recorder — else a host that concludes
    # NOT_CHECKABLE against an old sym module is rejected before stamping a cursor (the R1#6 skew).
    assert qpc.V_NOT_CHECKABLE == "PREMISE_NOT_CHECKABLE"
    assert qpc.V_NOT_CHECKABLE in qpc._VALID_VERDICTS


def test_abandoned_is_a_valid_verdict():
    # K1.1a give-up terminal: the recorder must accept it (it writes it) and the gate must import it.
    assert qpc.V_ABANDONED == "PREMISE_ABANDONED"
    assert qpc.V_ABANDONED in qpc._VALID_VERDICTS


def test_giveup_threshold_off_is_zero(_reset, monkeypatch):
    # Give-up disabled → threshold 0 → the terminal CASE in record_premise_verdict is inert (byte-identical).
    monkeypatch.setattr(sym_config.settings, "premise_giveup_enabled", False)
    monkeypatch.setattr(sym_config.settings, "premise_giveup_attempts", 10)
    assert qpc._giveup_threshold() == 0


def test_giveup_threshold_on_reads_attempts(_reset, monkeypatch):
    monkeypatch.setattr(sym_config.settings, "premise_giveup_enabled", True)
    monkeypatch.setattr(sym_config.settings, "premise_giveup_attempts", 4)
    assert qpc._giveup_threshold() == 4
    # attempts 0 means "never give up" even when the flag is on
    monkeypatch.setattr(sym_config.settings, "premise_giveup_attempts", 0)
    assert qpc._giveup_threshold() == 0


# ── DSN-gated integration ───────────────────────────────────────────────────────────────────────────
_DSN = os.environ.get("NMEM_SYM_TEST_DSN")
pytestmark_db = pytest.mark.skipif(not _DSN, reason="set NMEM_SYM_TEST_DSN to a throwaway Postgres")


async def _fresh_pool():
    import asyncpg
    pool = await asyncpg.create_pool(_DSN, min_size=1, max_size=3)
    async with pool.acquire() as c:
        await c.execute("DROP TABLE IF EXISTS quest_premise, quest_premise_observation")
    qpc._schema_ready.clear()
    return pool


@pytest.mark.asyncio
@pytestmark_db
async def test_clustering_new_existing_and_idempotency(_reset, monkeypatch):
    monkeypatch.setattr(sym_config.settings, "quest_premise_critic_shadow", True)
    pool = await _fresh_pool()
    try:
        emb = _Emb()
        # two DIFFERENT premises (orthogonal buckets) → two clusters
        p_spwig = await qpc.assign_premise(pool, emb, proposal_id="pr1",
                                           description="access the Spwig/nmem repo", owner_scope="a",
                                           boundary_class="auth")
        p_weather = await qpc.assign_premise(pool, emb, proposal_id="pr2",
                                             description="the weather tomorrow", owner_scope="a")
        assert p_spwig != p_weather
        # a SECOND Spwig proposal, differently phrased but same bucket + NO boundary (the minted case) →
        # SAME cluster (key is the description embedding, NOT target_key, NOT boundary_class)
        p_spwig2 = await qpc.assign_premise(pool, emb, proposal_id="pr3",
                                            description="Spwig/nmem commit authors", owner_scope="a",
                                            boundary_class=None)
        assert p_spwig2 == p_spwig
        # idempotent: re-mapping the same proposal_id does not double-count
        await qpc.assign_premise(pool, emb, proposal_id="pr1",
                                 description="access the Spwig/nmem repo", owner_scope="a")
        async with pool.acquire() as c:
            n_clusters = await c.fetchval("SELECT count(*) FROM quest_premise")
            n_obs = await c.fetchval("SELECT count(*) FROM quest_premise_observation")
            spwig = await c.fetchrow("SELECT n_proposals, boundary_classes FROM quest_premise WHERE id=$1",
                                     p_spwig)
        assert n_clusters == 2                      # spwig + weather
        assert n_obs == 3                           # pr1, pr2, pr3 (the re-map of pr1 was a no-op)
        assert spwig["n_proposals"] == 2            # pr1 + pr3 only — the idempotent pr1 re-map never re-bumped
        assert "auth" in spwig["boundary_classes"]  # merged from pr1 (diagnostic only)
    finally:
        async with pool.acquire() as c:
            await c.execute("DROP TABLE IF EXISTS quest_premise, quest_premise_observation")
        await pool.close()


@pytest.mark.asyncio
@pytestmark_db
async def test_pending_grounding_rotation_ttl_backoff(_reset, monkeypatch):
    monkeypatch.setattr(sym_config.settings, "quest_premise_critic_shadow", True)
    pool = await _fresh_pool()
    try:
        emb = _Emb()
        now = datetime(2026, 10, 8, 12, 0, tzinfo=timezone.utc)
        # three clusters via distinct buckets
        a = await qpc.assign_premise(pool, emb, proposal_id="a1", description="Spwig thing", owner_scope="o")
        b = await qpc.assign_premise(pool, emb, proposal_id="b1", description="weather thing", owner_scope="o")
        c_id = await qpc.assign_premise(pool, emb, proposal_id="c1", description="other thing", owner_scope="o")
        async with pool.acquire() as cx:
            # a: never grounded (eligible, NULLS FIRST → first)
            # b: grounded fresh (verdict recent → NOT eligible)
            await cx.execute("UPDATE quest_premise SET verdict='SELF_GENERATED_ONLY', verdict_at=$2, "
                             "last_premise_check_at=$2 WHERE id=$1", b, now - timedelta(hours=1))
            # c: grounded UNKNOWN long ago but inside backoff (streak=3 → base1h*2^3=8h; checked 2h ago → NOT eligible)
            await cx.execute("UPDATE quest_premise SET verdict='UNKNOWN', verdict_at=$2, "
                             "last_premise_check_at=$2, consecutive_unknown=3 WHERE id=$1",
                             c_id, now - timedelta(hours=2))
        pend = await qpc.premises_pending_grounding(pool, owner_scope="o", limit=10,
                                                    ttl_hours=168, backoff_base_hours=1, now=now)
        ids = [r["id"] for r in pend]
        assert a in ids                 # never grounded → eligible
        assert b not in ids             # fresh verdict → not stale, excluded
        assert c_id not in ids          # inside exponential backoff, excluded
        # now advance past c's backoff (8h) and past b's ttl → both become eligible
        later = now + timedelta(hours=200)
        pend2 = await qpc.premises_pending_grounding(pool, owner_scope="o", limit=10,
                                                     ttl_hours=168, backoff_base_hours=1, now=later)
        ids2 = [r["id"] for r in pend2]
        assert b in ids2 and c_id in ids2 and a in ids2
        assert ids2[0] == a             # NULLS FIRST: a (never checked) rotates ahead of the others
    finally:
        async with pool.acquire() as c:
            await c.execute("DROP TABLE IF EXISTS quest_premise, quest_premise_observation")
        await pool.close()


@pytest.mark.asyncio
@pytestmark_db
async def test_unknown_reprobes_on_backoff_not_ttl(_reset, monkeypatch):
    # P2#6 regression: an UNKNOWN verdict must stay eligible under the exponential BACKOFF clause, NOT be
    # suppressed for ttl_hours (which keys on a DECISIVE verdict). Before the fix, UNKNOWN stamped
    # verdict_at and the 168h TTL clause excluded the premise even after its 2h backoff had expired.
    monkeypatch.setattr(sym_config.settings, "quest_premise_critic_shadow", True)
    pool = await _fresh_pool()
    try:
        emb = _Emb()
        now = datetime(2026, 10, 8, 12, 0, tzinfo=timezone.utc)
        u = await qpc.assign_premise(pool, emb, proposal_id="u1", description="Spwig unknown", owner_scope="o")
        d = await qpc.assign_premise(pool, emb, proposal_id="d1", description="weather decisive", owner_scope="o")
        async with pool.acquire() as cx:
            # u: UNKNOWN, streak=1 (backoff 1h*2^1 = 2h), last checked 3h ago → backoff EXPIRED, TTL not
            await cx.execute("UPDATE quest_premise SET verdict='UNKNOWN', verdict_at=$2, "
                             "last_premise_check_at=$2, consecutive_unknown=1 WHERE id=$1",
                             u, now - timedelta(hours=3))
            # d: a DECISIVE verdict 3h ago, streak 0 → must stay suppressed until the TTL(168h) window
            await cx.execute("UPDATE quest_premise SET verdict='PREMISE_FALSE', verdict_at=$2, "
                             "last_premise_check_at=$2, consecutive_unknown=0 WHERE id=$1",
                             d, now - timedelta(hours=3))
        pend = await qpc.premises_pending_grounding(pool, owner_scope="o", limit=10,
                                                    ttl_hours=168, backoff_base_hours=1, now=now)
        ids = [r["id"] for r in pend]
        assert u in ids       # UNKNOWN re-probes once its backoff expires (not held for the TTL)
        assert d not in ids   # a decisive verdict stays suppressed until its TTL window
    finally:
        async with pool.acquire() as c:
            await c.execute("DROP TABLE IF EXISTS quest_premise, quest_premise_observation")
        await pool.close()


@pytest.mark.asyncio
@pytestmark_db
async def test_record_verdict_streak_and_reset(_reset, monkeypatch):
    monkeypatch.setattr(sym_config.settings, "quest_premise_critic_shadow", True)
    pool = await _fresh_pool()
    try:
        emb = _Emb()
        pid = await qpc.assign_premise(pool, emb, proposal_id="x1", description="Spwig", owner_scope="o")
        now = datetime(2026, 10, 8, 12, 0, tzinfo=timezone.utc)
        assert await qpc.record_premise_verdict(pool, premise_id=pid, verdict="UNKNOWN", now=now)
        assert await qpc.record_premise_verdict(pool, premise_id=pid, verdict="UNKNOWN",
                                                now=now + timedelta(hours=1))
        async with pool.acquire() as c:
            row = await c.fetchrow("SELECT verdict, consecutive_unknown, verdict_at, last_premise_check_at "
                                   "FROM quest_premise WHERE id=$1", pid)
        assert row["verdict"] == "UNKNOWN" and row["consecutive_unknown"] == 2   # streak accrues
        assert row["verdict_at"] is not None and row["last_premise_check_at"] is not None
        # a decisive verdict RESETS the streak
        assert await qpc.record_premise_verdict(pool, premise_id=pid, verdict="SELF_GENERATED_ONLY",
                                                confidence=0.9, evidence={"cited": ["node:1"]},
                                                now=now + timedelta(hours=2))
        async with pool.acquire() as c:
            row2 = await c.fetchrow("SELECT verdict, consecutive_unknown, verdict_confidence "
                                    "FROM quest_premise WHERE id=$1", pid)
        assert row2["verdict"] == "SELF_GENERATED_ONLY" and row2["consecutive_unknown"] == 0
        assert abs(row2["verdict_confidence"] - 0.9) < 1e-6
        assert qpc.counters()["verdicts_recorded"] == 3
    finally:
        async with pool.acquire() as c:
            await c.execute("DROP TABLE IF EXISTS quest_premise, quest_premise_observation")
        await pool.close()


@pytest.mark.asyncio
@pytestmark_db
async def test_not_checkable_persists_resets_streak_and_ttl_queued(_reset, monkeypatch):
    # Slice 2c (R1#6 cross-package path + queue semantics): a PREMISE_NOT_CHECKABLE recorded via the sym
    # recorder persists, stamps both cursors, RESETS the UNKNOWN streak, and is re-queued only after the TTL
    # (NOT the short UNKNOWN backoff) — it is decisive for the queue while the gate treats it as
    # non-suppressing (the gate side is covered in test_quest_premise_gate).
    monkeypatch.setattr(sym_config.settings, "quest_premise_critic_shadow", True)
    pool = await _fresh_pool()
    try:
        emb = _Emb()
        now = datetime(2026, 10, 8, 12, 0, tzinfo=timezone.utc)
        pid = await qpc.assign_premise(pool, emb, proposal_id="n1", description="Spwig skill", owner_scope="o")
        assert await qpc.record_premise_verdict(pool, premise_id=pid, verdict="UNKNOWN", now=now)  # build a streak
        assert await qpc.record_premise_verdict(pool, premise_id=pid, verdict=qpc.V_NOT_CHECKABLE,
                                                now=now + timedelta(hours=1))
        async with pool.acquire() as c:
            row = await c.fetchrow("SELECT verdict, consecutive_unknown, verdict_at, last_premise_check_at "
                                   "FROM quest_premise WHERE id=$1", pid)
        assert row["verdict"] == "PREMISE_NOT_CHECKABLE"
        assert row["consecutive_unknown"] == 0            # decisive → streak reset (not an UNKNOWN)
        assert row["verdict_at"] is not None and row["last_premise_check_at"] is not None
        # inside the TTL window → NOT re-queued (not force-requeued like an UNKNOWN on short backoff)
        soon = now + timedelta(hours=2)
        pend = await qpc.premises_pending_grounding(pool, owner_scope="o", ttl_hours=168,
                                                    backoff_base_hours=1, now=soon)
        assert pid not in [r["id"] for r in pend]
        # after the TTL it becomes eligible again (self-heal re-classification)
        later = now + timedelta(hours=200)
        pend2 = await qpc.premises_pending_grounding(pool, owner_scope="o", ttl_hours=168,
                                                     backoff_base_hours=1, now=later)
        assert pid in [r["id"] for r in pend2]
    finally:
        async with pool.acquire() as c:
            await c.execute("DROP TABLE IF EXISTS quest_premise, quest_premise_observation")
        await pool.close()


@pytest.mark.asyncio
@pytestmark_db
async def test_premise_giveup_retires_to_abandoned_on_unknown_streak(_reset, monkeypatch):
    # K1.1a give-up: with the terminal armed (attempts=3), the 3rd consecutive UNKNOWN is written as the
    # decisive PREMISE_ABANDONED instead of another UNKNOWN; earlier UNKNOWNs are untouched. The streak
    # column keeps climbing (records resistance). Off → byte-identical (stays UNKNOWN past the threshold).
    monkeypatch.setattr(sym_config.settings, "quest_premise_critic_shadow", True)
    monkeypatch.setattr(sym_config.settings, "premise_giveup_enabled", True)
    monkeypatch.setattr(sym_config.settings, "premise_giveup_attempts", 3)
    pool = await _fresh_pool()
    try:
        emb = _Emb()
        now = datetime(2026, 10, 14, 12, 0, tzinfo=timezone.utc)
        pid = await qpc.assign_premise(pool, emb, proposal_id="g1",
                                       description="Spwig signature", owner_scope="o")
        # UNKNOWN #1, #2 — below threshold, still UNKNOWN
        for i in range(2):
            assert await qpc.record_premise_verdict(pool, premise_id=pid, verdict="UNKNOWN",
                                                    now=now + timedelta(hours=i))
        async with pool.acquire() as c:
            r = await c.fetchrow("SELECT verdict, consecutive_unknown FROM quest_premise WHERE id=$1", pid)
        assert r["verdict"] == "UNKNOWN" and r["consecutive_unknown"] == 2
        # UNKNOWN #3 reaches the threshold → retired to PREMISE_ABANDONED (decisive), streak still records 3
        assert await qpc.record_premise_verdict(pool, premise_id=pid, verdict="UNKNOWN",
                                                now=now + timedelta(hours=3))
        async with pool.acquire() as c:
            r2 = await c.fetchrow("SELECT verdict, consecutive_unknown FROM quest_premise WHERE id=$1", pid)
        assert r2["verdict"] == qpc.V_ABANDONED and r2["consecutive_unknown"] == 3
        assert qpc.counters()["premises_abandoned"] == 1
        # a decisive verdict is NOT UNKNOWN → never collateral-abandoned, and resets the streak
        assert await qpc.record_premise_verdict(pool, premise_id=pid, verdict="SELF_GENERATED_ONLY",
                                                now=now + timedelta(hours=4))
        async with pool.acquire() as c:
            r3 = await c.fetchrow("SELECT verdict, consecutive_unknown FROM quest_premise WHERE id=$1", pid)
        assert r3["verdict"] == "SELF_GENERATED_ONLY" and r3["consecutive_unknown"] == 0
    finally:
        async with pool.acquire() as c:
            await c.execute("DROP TABLE IF EXISTS quest_premise, quest_premise_observation")
        await pool.close()


@pytest.mark.asyncio
@pytestmark_db
async def test_premise_giveup_off_stays_unknown(_reset, monkeypatch):
    # Give-up disabled → an UNKNOWN streak well past any threshold stays UNKNOWN (byte-identical).
    monkeypatch.setattr(sym_config.settings, "quest_premise_critic_shadow", True)
    monkeypatch.setattr(sym_config.settings, "premise_giveup_enabled", False)
    monkeypatch.setattr(sym_config.settings, "premise_giveup_attempts", 3)
    pool = await _fresh_pool()
    try:
        emb = _Emb()
        now = datetime(2026, 10, 14, 12, 0, tzinfo=timezone.utc)
        pid = await qpc.assign_premise(pool, emb, proposal_id="g2",
                                       description="Spwig signature", owner_scope="o")
        for i in range(5):
            assert await qpc.record_premise_verdict(pool, premise_id=pid, verdict="UNKNOWN",
                                                    now=now + timedelta(hours=i))
        async with pool.acquire() as c:
            r = await c.fetchrow("SELECT verdict, consecutive_unknown FROM quest_premise WHERE id=$1", pid)
        assert r["verdict"] == "UNKNOWN" and r["consecutive_unknown"] == 5   # no terminal when off
        assert qpc.counters()["premises_abandoned"] == 0
    finally:
        async with pool.acquire() as c:
            await c.execute("DROP TABLE IF EXISTS quest_premise, quest_premise_observation")
        await pool.close()
