"""Real-DB tests for T123 lever B v2 — reversible shelf + passive env-change scout.

Covers: the scout reopening a shelved boundary on a registry-generation bump (decaying, not clearing,
the cost), staying shelved when the environment is unchanged, shelving open topic-siblings, and the
clear-on-success hook. Skips unless NMEM_SYM_TEST_DSN points at a throwaway Postgres.
"""
import json
import os

import pytest
import pytest_asyncio

asyncpg = pytest.importorskip("asyncpg")
from nmem_sym import config as sym_config  # noqa: E402
from nmem_sym import goals as goals_mod     # noqa: E402
from nmem_sym import giveup                 # noqa: E402
from nmem_sym import planning               # noqa: E402
from nmem_sym import failures as failures_mod  # noqa: E402
from nmem_sym import remedy as remedy_mod   # noqa: E402

_DSN = os.environ.get("NMEM_SYM_TEST_DSN")
pytestmark = [
    pytest.mark.skipif(not _DSN, reason="set NMEM_SYM_TEST_DSN to a throwaway Postgres"),
    pytest.mark.asyncio,
]
_MIG = os.path.join(os.path.dirname(os.path.dirname(__file__)), "src", "nmem_sym", "migrations")
_OWNER = "michelle"
_V1 = [1.0] + [0.0] * 383
_V2 = [0.0, 1.0] + [0.0] * 382


@pytest_asyncio.fixture
async def conn():
    c = await asyncpg.connect(_DSN)
    await c.execute("CREATE EXTENSION IF NOT EXISTS vector")
    _tables = ("symbol_goals", "drive_backoff", "symbol_giveup_topics",
               "capability_registry", "symbol_failures")
    for t in _tables:
        await c.execute(f"DROP TABLE IF EXISTS {t} CASCADE")
    await c.execute(goals_mod.GOALS_TABLE_SQL)
    with open(os.path.join(_MIG, "023_drive_backoff.sql")) as f:
        await c.execute(f.read())
    with open(os.path.join(_MIG, "053_giveup_topics.sql")) as f:
        await c.execute(f.read())
    await c.execute(planning.CAPABILITY_REGISTRY_TABLE_SQL)
    await c.execute(failures_mod.SYMBOL_FAILURES_TABLE_SQL)
    giveup._table_ready = True
    try:
        yield c
    finally:
        giveup._table_ready = False
        for t in _tables:
            await c.execute(f"DROP TABLE IF EXISTS {t} CASCADE")
        await c.close()


@pytest.fixture
def _v2_on(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "giveup_v2_enabled", True)
    monkeypatch.setattr(sym_config.settings, "capability_giveup_enabled", True)
    monkeypatch.setattr(sym_config.settings, "giveup_rescout_count_decay", 0.5)


async def _shelved_goal(conn, *, boundary="auth:github", gen=0, emb=None):
    sref = {"origin": "chat", "shelved_boundary": boundary, "shelved_at_gen": gen}
    if emb is not None:
        sref["target_emb"] = emb
    gid = await conn.fetchval(
        "INSERT INTO symbol_goals (objective, status, priority, source_type, source_ref, plan_state, "
        "owner_agent, created_at, updated_at) VALUES ('hunt X','pending',1.5,'drive_intent',$1::jsonb,"
        "'shelved',$2,NOW(),NOW()) RETURNING id", json.dumps(sref), _OWNER)
    return gid


async def _bump_registry(conn):
    await conn.execute(
        "INSERT INTO capability_registry (agent_id, name, descriptor_hash) VALUES ($1,'tool','h')",
        _OWNER)


async def _ps(conn, gid):
    return await conn.fetchval("SELECT plan_state FROM symbol_goals WHERE id=$1", gid)


async def test_scout_reopens_on_registry_bump_and_decays(conn, _v2_on):
    gid = await _shelved_goal(conn, gen=0)
    # accrue a boundary cost of 8
    for _ in range(8):
        await giveup.record_boundary_failure(conn, owner=_OWNER, boundary_key="auth:github")
    await _bump_registry(conn)                         # registry_generation 0 → 1 (> shelved gen 0)
    n = await goals_mod.rescout_shelved_boundaries(conn, owner_agent=_OWNER)
    assert n == 1
    assert await _ps(conn, gid) == "none"              # un-shelved (re-test)
    assert await conn.fetchval("SELECT status FROM symbol_goals WHERE id=$1", gid) == "pending"
    assert await giveup.boundary_failure_count(conn, owner=_OWNER, boundary_key="auth:github") == 4  # decayed, not cleared


async def test_scout_leaves_shelved_when_env_unchanged(conn, _v2_on):
    gid = await _shelved_goal(conn, gen=5)             # shelved at a HIGH generation
    # no registry bump → current gen (0) <= shelved gen (5)
    assert await goals_mod.rescout_shelved_boundaries(conn, owner_agent=_OWNER) == 0
    assert await _ps(conn, gid) == "shelved"


async def test_scout_inert_when_v2_off(conn, monkeypatch):
    monkeypatch.setattr(sym_config.settings, "giveup_v2_enabled", False)
    monkeypatch.setattr(sym_config.settings, "capability_giveup_enabled", True)
    gid = await _shelved_goal(conn, gen=0)
    await _bump_registry(conn)
    assert await goals_mod.rescout_shelved_boundaries(conn, owner_agent=_OWNER) == 0
    assert await _ps(conn, gid) == "shelved"


async def test_scout_caps_reactivations_per_cycle(conn, _v2_on, monkeypatch):
    """Re-awakening-storm guard (Michelle's watch-item): the scout un-shelves at most
    giveup_rescout_max_per_cycle goals per cycle; the rest stay shelved (still env-eligible) and
    reopen next cycle."""
    monkeypatch.setattr(sym_config.settings, "giveup_rescout_max_per_cycle", 2)
    gids = [await _shelved_goal(conn, gen=0) for _ in range(5)]
    await _bump_registry(conn)                             # env changed for ALL five
    n = await goals_mod.rescout_shelved_boundaries(conn, owner_agent=_OWNER)
    assert n == 2                                          # capped this cycle
    states = [await _ps(conn, g) for g in gids]
    assert states.count("none") == 2 and states.count("shelved") == 3
    # next cycle drains the remainder (still env-eligible)
    n2 = await goals_mod.rescout_shelved_boundaries(conn, owner_agent=_OWNER)
    assert n2 == 2
    assert [await _ps(conn, g) for g in gids].count("none") == 4


async def test_shelve_matching_open_siblings(conn, _v2_on):
    # a shelved-topic in the store, and an OPEN goal whose target_emb matches it
    await giveup.record_giveup_topic(conn, owner=_OWNER, boundary_key="auth:github",
                                     topic_emb=_V1, objective="hunt the repo", ttl_days=14)
    open_match = await conn.fetchval(
        "INSERT INTO symbol_goals (objective, status, priority, source_type, source_ref, plan_state, "
        "owner_agent, created_at, updated_at) VALUES ('sibling','pending',1.0,'drive_intent',$1::jsonb,"
        "'none',$2,NOW(),NOW()) RETURNING id",
        json.dumps({"origin": "chat", "target_emb": _V1}), _OWNER)
    open_other = await conn.fetchval(
        "INSERT INTO symbol_goals (objective, status, priority, source_type, source_ref, plan_state, "
        "owner_agent, created_at, updated_at) VALUES ('unrelated','pending',1.0,'drive_intent',$1::jsonb,"
        "'none',$2,NOW(),NOW()) RETURNING id",
        json.dumps({"origin": "chat", "target_emb": _V2}), _OWNER)
    n = await goals_mod.shelve_matching_open_goals(conn, owner_agent=_OWNER)
    assert n == 1
    assert await _ps(conn, open_match) == "shelved"    # matched the given-up topic
    assert await _ps(conn, open_other) == "none"       # orthogonal topic untouched


async def test_clear_on_success_lifts_boundary(conn, _v2_on):
    gid = await _shelved_goal(conn, gen=0)
    # move it back to a live lane (as the scout would) so it can achieve
    await conn.execute("UPDATE symbol_goals SET plan_state='none', status='active' WHERE id=$1", gid)
    await giveup.record_boundary_failure(conn, owner=_OWNER, boundary_key="auth:github")
    await giveup.record_giveup_topic(conn, owner=_OWNER, boundary_key="auth:github",
                                     topic_emb=_V1, objective="x", ttl_days=14)
    await goals_mod.resolve_goal(conn, gid, "achieved", owner_agent=_OWNER)
    # wall proven gone → boundary fully cleared (both the cost row and the topic suppression)
    assert await giveup.boundary_failure_count(conn, owner=_OWNER, boundary_key="auth:github") == 0
    up, _ = await giveup.is_topic_given_up(conn, owner=_OWNER, topic_emb=_V1, threshold=0.9)
    assert up is False


async def test_shelved_goal_survives_retry_and_abandon_remedies(conn, _v2_on):
    # HIGH regression: a shelved goal is status='failed' underneath; the status-keyed remedies
    # (_REOPEN_SQL / _abandon) must NOT un-shelve or terminalize it.
    from nmem_sym import remedy
    gid = await conn.fetchval(
        "INSERT INTO symbol_goals (objective, status, priority, source_type, source_ref, plan_state, "
        "owner_agent, created_at, updated_at) VALUES ('walled','failed',1.0,'drive_intent',"
        "'{\"shelved_boundary\":\"auth:github\"}'::jsonb,'shelved',$1,NOW(),NOW()) RETURNING id", _OWNER)
    # retry_differently must not reopen it
    out = await remedy._retry_differently(conn, gid, _OWNER, {"preventative_rule": "x"})
    assert out == "retry_exhausted"
    assert await _ps(conn, gid) == "shelved"
    assert await conn.fetchval("SELECT status FROM symbol_goals WHERE id=$1", gid) == "failed"
    # goal_ill_posed abandon must not terminalize it
    out2 = await remedy._abandon(conn, gid, _OWNER)
    assert out2 == "abandon_deferred"
    assert await _ps(conn, gid) == "shelved"
    assert await conn.fetchval("SELECT status FROM symbol_goals WHERE id=$1", gid) == "failed"


async def test_undertaking_discharge_skips_shelved(conn, monkeypatch):
    # MED regression: the undertaking TTL discharge must not abandon a shelved undertaking.
    monkeypatch.setattr(sym_config.settings, "undertaking_giveup_enabled", True)
    monkeypatch.setattr(sym_config.settings, "undertaking_giveup_ttl_days", 7)
    gid = await conn.fetchval(
        "INSERT INTO symbol_goals (objective, status, priority, progress, source_type, source_ref, "
        "plan_state, owner_agent, created_at, updated_at) VALUES ('keep watching','pending',1.5,0,"
        "'external','{\"kind\":\"undertaking\",\"shelved_boundary\":\"auth:x\"}'::jsonb,'shelved',$1,"
        "NOW()-make_interval(days=>30),NOW()-make_interval(days=>30)) RETURNING id", _OWNER)
    assert await goals_mod.discharge_stale_undertakings(conn, owner_agent=_OWNER) == 0
    assert await _ps(conn, gid) == "shelved"
    assert await conn.fetchval("SELECT status FROM symbol_goals WHERE id=$1", gid) == "pending"


# ── T123 v2 slice 3: thrashing detection ──────────────────────────────────────────

async def _mk_failure(conn, *, goal_id, situation_key, emb, seen=1):
    await conn.execute(
        "INSERT INTO symbol_failures (agent_id, situation_key, action_type, goal_id, "
        "failure_signature, signature_embedding, seen_count, updated_at) "
        "VALUES ($1,$2,'act',$3,'sig',$4::vector,$5,NOW())",
        _OWNER, situation_key, goal_id, json.dumps(emb), seen)


@pytest.fixture
def _thrash_on(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "giveup_thrash_detect", True)
    monkeypatch.setattr(sym_config.settings, "giveup_thrash_similarity", 0.93)
    monkeypatch.setattr(sym_config.settings, "giveup_thrash_attempts", 3)


async def test_is_thrashing_clustered_repetition(conn, _thrash_on):
    # three near-identical failures on one goal → cluster seen_count sum 3 ≥ attempts(3)
    for i in range(3):
        await _mk_failure(conn, goal_id=42, situation_key=f"s{i}", emb=_V1, seen=1)
    assert await remedy_mod._is_thrashing(conn, _OWNER, 42) is True


async def test_is_thrashing_seen_count_intensity(conn, _thrash_on):
    # a SINGLE situation retried 3× (seen_count=3) is also thrashing (intensity signal)
    await _mk_failure(conn, goal_id=43, situation_key="only", emb=_V1, seen=3)
    assert await remedy_mod._is_thrashing(conn, _OWNER, 43) is True


async def test_is_thrashing_below_threshold(conn, _thrash_on):
    for i in range(2):
        await _mk_failure(conn, goal_id=44, situation_key=f"s{i}", emb=_V1, seen=1)
    assert await remedy_mod._is_thrashing(conn, _OWNER, 44) is False


async def test_is_thrashing_dissimilar_last_strategy_not_counted(conn, _thrash_on):
    # two V1 failures, then a genuinely-different (V2) most-recent one → cluster around V2 = just itself
    await _mk_failure(conn, goal_id=45, situation_key="s1", emb=_V1, seen=1)
    await _mk_failure(conn, goal_id=45, situation_key="s2", emb=_V1, seen=1)
    await _mk_failure(conn, goal_id=45, situation_key="s3", emb=_V2, seen=1)
    assert await remedy_mod._is_thrashing(conn, _OWNER, 45) is False   # a real new strategy, not thrash


async def test_is_thrashing_empty_history_fails_open(conn, _thrash_on):
    assert await remedy_mod._is_thrashing(conn, _OWNER, 999) is False
