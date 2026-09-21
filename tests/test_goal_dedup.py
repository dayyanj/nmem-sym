"""Goal dedup on mint (design §16) — real SQL, because the similarity pass is a pgvector query.

The defect: `create_goal` had no dedup. The persona path deduped externally before calling it;
every other producer (drive intents, decomposition, remedy acquisition) minted unconditionally.
Live on michelle 2026-09-21: 881 goals for 508 distinct objectives, ONE objective re-derived 208
times, 368 pending near-duplicate acquisition goals for one underlying need.
"""
import os
from datetime import datetime, timedelta, timezone

import pytest
import pytest_asyncio

asyncpg = pytest.importorskip("asyncpg")
from nmem_sym import config as sym_config  # noqa: E402
from nmem_sym import goals as goals_mod    # noqa: E402

_DSN = os.environ.get("NMEM_SYM_TEST_DSN")
pytestmark = [
    pytest.mark.skipif(not _DSN, reason="set NMEM_SYM_TEST_DSN to a throwaway Postgres"),
    pytest.mark.asyncio,
]

_DIM = 384


class _Embedder:
    """Deterministic vectors so similarity is controlled, not hoped for. `axis` selects which
    dimension carries the weight — same axis ⇒ similarity 1.0, different axis ⇒ 0.0."""
    def __init__(self):
        self.axis_for = {}

    def embed(self, text):
        axis = self.axis_for.get(text, 0)
        v = [0.0] * _DIM
        v[axis] = 1.0
        return v


@pytest_asyncio.fixture
async def conn():
    c = await asyncpg.connect(_DSN)
    await c.execute("CREATE EXTENSION IF NOT EXISTS vector")
    await c.execute("DROP TABLE IF EXISTS symbol_goals CASCADE")
    await c.execute(goals_mod.GOALS_TABLE_SQL)
    try:
        yield c
    finally:
        await c.execute("DROP TABLE IF EXISTS symbol_goals CASCADE")
        await c.close()


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "goal_dedup_enabled", True)
    monkeypatch.setattr(sym_config.settings, "goal_dedup_similarity", 0.92)
    monkeypatch.setattr(sym_config.settings, "goal_dedup_terminal_cooldown_hours", 24.0)


async def _mk(conn, emb, objective, **kw):
    return await goals_mod.create_goal(conn, emb, objective, owner_agent="a", **kw)


# ── exact match ──────────────────────────────────────────────────────────────

async def test_identical_objective_is_not_minted_twice(conn, on):
    emb = _Embedder()
    first = await _mk(conn, emb, "Grep for DJ-AI in the repos")
    again = await _mk(conn, emb, "Grep for DJ-AI in the repos")
    assert again == first, "the caller must get the EXISTING goal, not a duplicate"
    assert await conn.fetchval("SELECT count(*) FROM symbol_goals") == 1


async def test_flag_off_mints_the_duplicate(conn, monkeypatch):
    """Byte-identical to pre-§16 behaviour when disabled."""
    monkeypatch.setattr(sym_config.settings, "goal_dedup_enabled", False)
    emb = _Embedder()
    a = await _mk(conn, emb, "Grep for DJ-AI")
    b = await _mk(conn, emb, "Grep for DJ-AI")
    assert a != b
    assert await conn.fetchval("SELECT count(*) FROM symbol_goals") == 2


# ── similarity (the half exact match misses) ─────────────────────────────────

async def test_a_rephrasing_is_deduped(conn, on):
    """The runaway was mostly re-phrasings: the same intent at 225-296 characters across 208 goals.
    Exact match alone would have missed them."""
    emb = _Embedder()
    emb.axis_for = {"Execute a recursive grep for DJ-AI": 5,
                    "Perform a recursive grep for the string DJ-AI": 5}   # identical vectors
    first = await _mk(conn, emb, "Execute a recursive grep for DJ-AI")
    again = await _mk(conn, emb, "Perform a recursive grep for the string DJ-AI")
    assert again == first
    assert await conn.fetchval("SELECT count(*) FROM symbol_goals") == 1


async def test_a_genuinely_different_goal_is_not_merged(conn, on):
    """The expensive failure mode. A missed dedup costs one row; a false merge silently drops
    legitimate work, which is why the threshold is set high."""
    emb = _Embedder()
    emb.axis_for = {"Grep for DJ-AI": 1, "Draft the quarterly summary": 2}   # orthogonal
    a = await _mk(conn, emb, "Grep for DJ-AI")
    b = await _mk(conn, emb, "Draft the quarterly summary")
    assert a != b
    assert await conn.fetchval("SELECT count(*) FROM symbol_goals") == 2


# ── the terminal cooldown — the load-bearing half ────────────────────────────

async def test_a_recently_failed_goal_still_suppresses_a_remint(conn, on):
    """THE runaway property: michelle's repeated objective was 167x 'failed' and re-derived anyway,
    so deduping only against OPEN goals would not have stopped it."""
    emb = _Embedder()
    first = await _mk(conn, emb, "Grep for DJ-AI")
    await conn.execute("UPDATE symbol_goals SET status='failed', updated_at=NOW() WHERE id=$1",
                       first)
    again = await _mk(conn, emb, "Grep for DJ-AI")
    assert again == first
    assert await conn.fetchval("SELECT count(*) FROM symbol_goals") == 1


async def test_an_old_failure_allows_a_genuine_retry(conn, on):
    """It spaces a retry, it does not forbid one — the drive_backoff principle at goal level."""
    emb = _Embedder()
    first = await _mk(conn, emb, "Grep for DJ-AI")
    old = datetime.now(timezone.utc) - timedelta(hours=48)
    await conn.execute("UPDATE symbol_goals SET status='failed', updated_at=$2 WHERE id=$1",
                       first, old)
    again = await _mk(conn, emb, "Grep for DJ-AI")
    assert again != first, "a 48h-old failure must not block a retry under a 24h cooldown"
    assert await conn.fetchval("SELECT count(*) FROM symbol_goals") == 2


async def test_cooldown_zero_dedups_only_against_open_goals(conn, on, monkeypatch):
    monkeypatch.setattr(sym_config.settings, "goal_dedup_terminal_cooldown_hours", 0.0)
    emb = _Embedder()
    first = await _mk(conn, emb, "Grep for DJ-AI")
    await conn.execute("UPDATE symbol_goals SET status='failed', updated_at=NOW() WHERE id=$1",
                       first)
    assert await _mk(conn, emb, "Grep for DJ-AI") != first


async def test_dedup_is_scoped_per_owner(conn, on):
    emb = _Embedder()
    a = await goals_mod.create_goal(conn, emb, "Grep for DJ-AI", owner_agent="a")
    b = await goals_mod.create_goal(conn, emb, "Grep for DJ-AI", owner_agent="b")
    assert a != b, "one agent's goal must not suppress another's"
