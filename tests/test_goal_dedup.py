"""Goal dedup on mint (design §16) — real SQL, because the similarity pass is a pgvector query.

The defect: `create_goal` had no dedup. The persona path deduped externally before calling it;
every other producer (drive intents, decomposition, remedy acquisition) minted unconditionally.
Live on agent_m 2026-09-21: 881 goals for 508 distinct objectives, ONE objective re-derived 208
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
    first = await _mk(conn, emb, "Grep for AGENT_A in the repos")
    again = await _mk(conn, emb, "Grep for AGENT_A in the repos")
    assert again == first, "the caller must get the EXISTING goal, not a duplicate"
    assert await conn.fetchval("SELECT count(*) FROM symbol_goals") == 1


async def test_flag_off_mints_the_duplicate(conn, monkeypatch):
    """Byte-identical to pre-§16 behaviour when disabled."""
    monkeypatch.setattr(sym_config.settings, "goal_dedup_enabled", False)
    emb = _Embedder()
    a = await _mk(conn, emb, "Grep for AGENT_A")
    b = await _mk(conn, emb, "Grep for AGENT_A")
    assert a != b
    assert await conn.fetchval("SELECT count(*) FROM symbol_goals") == 2


# ── similarity (the half exact match misses) ─────────────────────────────────

async def test_a_rephrasing_is_deduped(conn, on):
    """The runaway was mostly re-phrasings: the same intent at 225-296 characters across 208 goals.
    Exact match alone would have missed them."""
    emb = _Embedder()
    emb.axis_for = {"Execute a recursive grep for AGENT_A": 5,
                    "Perform a recursive grep for the string AGENT_A": 5}   # identical vectors
    first = await _mk(conn, emb, "Execute a recursive grep for AGENT_A")
    again = await _mk(conn, emb, "Perform a recursive grep for the string AGENT_A")
    assert again == first
    assert await conn.fetchval("SELECT count(*) FROM symbol_goals") == 1


async def test_a_genuinely_different_goal_is_not_merged(conn, on):
    """The expensive failure mode. A missed dedup costs one row; a false merge silently drops
    legitimate work, which is why the threshold is set high."""
    emb = _Embedder()
    emb.axis_for = {"Grep for AGENT_A": 1, "Draft the quarterly summary": 2}   # orthogonal
    a = await _mk(conn, emb, "Grep for AGENT_A")
    b = await _mk(conn, emb, "Draft the quarterly summary")
    assert a != b
    assert await conn.fetchval("SELECT count(*) FROM symbol_goals") == 2


# ── the terminal cooldown — the load-bearing half ────────────────────────────

async def test_a_recently_failed_goal_still_suppresses_a_remint(conn, on):
    """THE runaway property: agent_m's repeated objective was 167x 'failed' and re-derived anyway,
    so deduping only against OPEN goals would not have stopped it."""
    emb = _Embedder()
    first = await _mk(conn, emb, "Grep for AGENT_A")
    await conn.execute("UPDATE symbol_goals SET status='failed', updated_at=NOW() WHERE id=$1",
                       first)
    again = await _mk(conn, emb, "Grep for AGENT_A")
    assert again == first
    assert await conn.fetchval("SELECT count(*) FROM symbol_goals") == 1


async def test_an_old_failure_allows_a_genuine_retry(conn, on):
    """It spaces a retry, it does not forbid one — the drive_backoff principle at goal level."""
    emb = _Embedder()
    first = await _mk(conn, emb, "Grep for AGENT_A")
    old = datetime.now(timezone.utc) - timedelta(hours=48)
    await conn.execute("UPDATE symbol_goals SET status='failed', updated_at=$2 WHERE id=$1",
                       first, old)
    again = await _mk(conn, emb, "Grep for AGENT_A")
    assert again != first, "a 48h-old failure must not block a retry under a 24h cooldown"
    assert await conn.fetchval("SELECT count(*) FROM symbol_goals") == 2


async def test_cooldown_zero_dedups_only_against_open_goals(conn, on, monkeypatch):
    monkeypatch.setattr(sym_config.settings, "goal_dedup_terminal_cooldown_hours", 0.0)
    emb = _Embedder()
    first = await _mk(conn, emb, "Grep for AGENT_A")
    await conn.execute("UPDATE symbol_goals SET status='failed', updated_at=NOW() WHERE id=$1",
                       first)
    assert await _mk(conn, emb, "Grep for AGENT_A") != first


async def test_dedup_is_scoped_per_owner(conn, on):
    emb = _Embedder()
    a = await goals_mod.create_goal(conn, emb, "Grep for AGENT_A", owner_agent="a")
    b = await goals_mod.create_goal(conn, emb, "Grep for AGENT_A", owner_agent="b")
    assert a != b, "one agent's goal must not suppress another's"


# ── D4: the terminal status must BE the verdict word (real SQL) ──────────────
# The unit tests mocked record_verdict and so could not see this: record_verdicts_bulk ledgers
# `AND h.status = $2`, deliberately reading the COMMITTED status so the ledger can never invent a
# verdict that never happened. The first implementation archived to 'archived' while ledgering
# 'unfalsified' — the archive succeeded, the ledger silently wrote nothing, and the failure was
# swallowed because the ledger is write-only observability. Caught only on the live agent.
#
# Built in an ISOLATED SCHEMA: `symbol_hypotheses` is shared by much of the suite, and an earlier
# draft of this test DROPped it on the common database and broke 25 unrelated tests.

@pytest_asyncio.fixture
async def vschema():
    c = await asyncpg.connect(_DSN)
    await c.execute("DROP SCHEMA IF EXISTS d4test CASCADE; CREATE SCHEMA d4test")
    await c.execute("SET search_path TO d4test")
    await c.execute("""CREATE TABLE symbol_hypotheses (id BIGSERIAL PRIMARY KEY,
        description TEXT, path_nodes JSONB, hypothesis_type TEXT, surprise_level TEXT,
        status TEXT, evidence_confirming INT DEFAULT 0, evidence_refuting INT DEFAULT 0)""")
    await c.execute("""CREATE TABLE symbol_hypothesis_verdicts (id BIGSERIAL PRIMARY KEY,
        hypothesis_id BIGINT, hypothesis_type TEXT, verdict TEXT, surprise_level TEXT,
        evidence_confirming INT, evidence_refuting INT, endpoint_class TEXT,
        decided_at TIMESTAMPTZ NOT NULL DEFAULT NOW())""")
    await c.execute("CREATE UNIQUE INDEX ON symbol_hypothesis_verdicts (hypothesis_id, verdict)")
    await c.execute("CREATE TABLE symbol_nodes (id BIGSERIAL PRIMARY KEY, node_type TEXT)")
    await c.execute("INSERT INTO symbol_nodes (id,node_type) VALUES (1,'c'),(2,'c')")
    try:
        yield c
    finally:
        await c.execute("DROP SCHEMA IF EXISTS d4test CASCADE")
        await c.close()


async def test_unfalsified_verdict_is_ledgered_only_when_status_matches(vschema):
    from nmem_sym import hypothesis as H
    await vschema.execute("INSERT INTO symbol_hypotheses (id,description,path_nodes,"
                          "hypothesis_type,surprise_level,status) VALUES "
                          "(1,'x','[1,2]'::jsonb,'path_bridge','moderate','unfalsified'),"
                          "(2,'y','[1,2]'::jsonb,'path_bridge','moderate','archived')")

    assert await H.record_verdict(vschema, 1, "unfalsified") is True
    assert await vschema.fetchval(
        "SELECT count(*) FROM symbol_hypothesis_verdicts WHERE hypothesis_id=1") == 1

    # The bug: status 'archived' + verdict 'unfalsified' writes NOTHING, and says so only by
    # returning False. Nothing raises; the ledger is write-only observability.
    assert await H.record_verdict(vschema, 2, "unfalsified") is False
    assert await vschema.fetchval(
        "SELECT count(*) FROM symbol_hypothesis_verdicts WHERE hypothesis_id=2") == 0
