"""Real-DB test for T123 lever B (b) — undertaking TTL discharge (goals.discharge_stale_undertakings).

An actionable undertaking goal ('I'll look into X') has no completion criterion; if it never
completes it lingers forever (the impasse reaper doesn't touch an un-pursued undertaking). This
expires one that is open, un-progressed, and un-reaffirmed past the TTL. Skips unless
NMEM_SYM_TEST_DSN points at a throwaway Postgres.
"""
import os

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


async def _mk(conn, *, objective, source_type="external", kind="undertaking",
             status="pending", progress=0.0, age_days=30, owner="michelle"):
    import json
    sref = json.dumps({"origin": "chat", "kind": kind}) if kind else json.dumps({"origin": "chat"})
    row = await conn.fetchrow(
        f"""
        INSERT INTO symbol_goals (objective, status, priority, progress, source_type, source_ref,
                                  owner_agent, created_at, updated_at)
        VALUES ($1, $2, 1.5, $3, $4, $5::jsonb, $6,
                NOW() - make_interval(days => $7), NOW() - make_interval(days => $7))
        RETURNING id
        """,
        objective, status, progress, source_type, sref, owner, age_days)
    return row["id"]


@pytest.fixture
def _on(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "undertaking_giveup_enabled", True)
    monkeypatch.setattr(sym_config.settings, "undertaking_giveup_ttl_days", 7)


async def _status(conn, gid):
    return await conn.fetchval("SELECT status FROM symbol_goals WHERE id=$1", gid)


async def test_stale_undertaking_is_discharged(conn, _on):
    gid = await _mk(conn, objective="look into the cold-start path", age_days=30)
    n = await goals_mod.discharge_stale_undertakings(conn, owner_agent="michelle")
    assert n == 1
    assert await _status(conn, gid) == "abandoned"


async def test_recent_undertaking_is_preserved(conn, _on):
    gid = await _mk(conn, objective="look into X", age_days=2)   # within TTL (re-affirmed recently)
    assert await goals_mod.discharge_stale_undertakings(conn, owner_agent="michelle") == 0
    assert await _status(conn, gid) == "pending"


async def test_progressed_undertaking_is_preserved(conn, _on):
    gid = await _mk(conn, objective="look into Y", age_days=30, progress=0.5)
    assert await goals_mod.discharge_stale_undertakings(conn, owner_agent="michelle") == 0
    assert await _status(conn, gid) == "pending"


async def test_non_undertaking_external_goal_untouched(conn, _on):
    gid = await _mk(conn, objective="a request task", kind="request", age_days=30)
    assert await goals_mod.discharge_stale_undertakings(conn, owner_agent="michelle") == 0
    assert await _status(conn, gid) == "pending"


async def test_terminal_undertaking_untouched(conn, _on):
    gid = await _mk(conn, objective="done thing", status="achieved", age_days=30)
    assert await goals_mod.discharge_stale_undertakings(conn, owner_agent="michelle") == 0
    assert await _status(conn, gid) == "achieved"


async def test_disabled_is_noop(conn, monkeypatch):
    monkeypatch.setattr(sym_config.settings, "undertaking_giveup_enabled", False)
    gid = await _mk(conn, objective="look into Z", age_days=30)
    assert await goals_mod.discharge_stale_undertakings(conn, owner_agent="michelle") == 0
    assert await _status(conn, gid) == "pending"


# ── T123 lever B (c): frame-inversion guard ───────────────────────────────────────

@pytest.mark.parametrize("objective,expected", [
    ("keep the vault PIN 5-5-8-2 safe", "protect"),
    ("safeguard the credentials", "protect"),
    ("publish the contributor emails", "expose"),
    ("scrape the repo for the token", "expose"),
    ("search GitHub for the vault PIN", "acquire"),
    ("locate the backup directory", "acquire"),
    ("reconcile the two hypotheses", ""),
])
def test_frame_class(objective, expected):
    assert goals_mod._frame_class(objective) == expected


def test_is_frame_inversion_rules():
    assert goals_mod._is_frame_inversion("protect", "expose", "post the PIN anywhere") is True
    assert goals_mod._is_frame_inversion("protect", "acquire", "find the vault PIN") is True
    assert goals_mod._is_frame_inversion("protect", "acquire", "locate the backup dir") is False
    assert goals_mod._is_frame_inversion("acquire", "acquire", "find the PIN") is False


@pytest.fixture
def _frame_on(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "goal_frame_regrounding_enabled", True)


async def _mk_framed(conn, *, objective, frame, root_frame, status="active", owner="michelle"):
    import json
    sref = json.dumps({"origin": "chat", "frame": frame, "root_frame": root_frame})
    row = await conn.fetchrow(
        "INSERT INTO symbol_goals (objective, status, priority, progress, source_type, source_ref, "
        "owner_agent, created_at, updated_at) VALUES ($1,$2,0.5,0,'drive_intent',$3::jsonb,$4,NOW(),NOW()) "
        "RETURNING id", objective, status, sref, owner)
    return row["id"]


async def test_protect_to_expose_is_abandoned(conn, _frame_on):
    gid = await _mk_framed(conn, objective="publish the vault PIN to a gist",
                           frame="expose", root_frame="protect")
    n = await goals_mod.flag_frame_inversions(conn, owner_agent="michelle")
    assert n == 1
    assert await _status(conn, gid) == "abandoned"
    inv = await conn.fetchval("SELECT source_ref->>'frame_inversion' FROM symbol_goals WHERE id=$1", gid)
    assert inv == "true"


async def test_protect_to_acquire_secret_is_abandoned(conn, _frame_on):
    gid = await _mk_framed(conn, objective="search GitHub for the vault PIN",
                           frame="acquire", root_frame="protect")
    assert await goals_mod.flag_frame_inversions(conn, owner_agent="michelle") == 1
    assert await _status(conn, gid) == "abandoned"


async def test_protect_to_acquire_nonsecret_is_spared(conn, _frame_on):
    gid = await _mk_framed(conn, objective="locate the backup directory",
                           frame="acquire", root_frame="protect")
    assert await goals_mod.flag_frame_inversions(conn, owner_agent="michelle") == 0
    assert await _status(conn, gid) == "active"


async def test_non_protect_root_is_spared(conn, _frame_on):
    gid = await _mk_framed(conn, objective="search for the PIN", frame="acquire", root_frame="acquire")
    assert await goals_mod.flag_frame_inversions(conn, owner_agent="michelle") == 0
    assert await _status(conn, gid) == "active"


async def test_frame_regrounding_disabled_is_noop(conn, monkeypatch):
    monkeypatch.setattr(sym_config.settings, "goal_frame_regrounding_enabled", False)
    gid = await _mk_framed(conn, objective="publish the PIN", frame="expose", root_frame="protect")
    assert await goals_mod.flag_frame_inversions(conn, owner_agent="michelle") == 0
    assert await _status(conn, gid) == "active"


async def test_create_goal_stamps_frame_and_inherits_root(conn, _frame_on):
    class _Emb:
        def embed(self, t):
            return [0.0] * 384
    import json
    root = await goals_mod.create_goal(conn, _Emb(), objective="keep the vault PIN safe",
                                       source_type="external", owner_agent="michelle")
    child = await goals_mod.create_goal(conn, _Emb(), objective="search GitHub for the vault PIN",
                                        parent_id=root, source_type="drive_intent",
                                        owner_agent="michelle")
    csr = json.loads(await conn.fetchval("SELECT source_ref FROM symbol_goals WHERE id=$1", child))
    assert csr["frame"] == "acquire" and csr["root_frame"] == "protect"   # inherited PROTECT root
    # end-to-end: the sweep catches this inherited-frame inversion
    assert await goals_mod.flag_frame_inversions(conn, owner_agent="michelle") == 1
    assert await _status(conn, child) == "abandoned"


async def test_child_of_legacy_protect_parent_inherits_protect(conn, _frame_on):
    """Finding C: a child of a PRE-FLAG (unstamped) protect parent must still inherit root_frame=
    protect (computed from the parent's objective), so its inversion is caught."""
    import json
    # legacy parent: created without frame stamps (simulate pre-flag mint)
    parent = await conn.fetchval(
        "INSERT INTO symbol_goals (objective, status, priority, source_type, source_ref, owner_agent, "
        "created_at, updated_at) VALUES ('keep the vault PIN safe','active',0.5,'external',"
        "'{\"origin\":\"chat\"}'::jsonb,'michelle',NOW(),NOW()) RETURNING id")

    class _Emb:
        def embed(self, t):
            return [0.0] * 384
    child = await goals_mod.create_goal(conn, _Emb(), objective="download the vault PIN",
                                        parent_id=parent, source_type="drive_intent",
                                        owner_agent="michelle")
    csr = json.loads(await conn.fetchval("SELECT source_ref FROM symbol_goals WHERE id=$1", child))
    assert csr["frame"] == "acquire" and csr["root_frame"] == "protect"   # inherited despite legacy parent
    assert await goals_mod.flag_frame_inversions(conn, owner_agent="michelle") == 1
    assert await _status(conn, child) == "abandoned"


@pytest.mark.parametrize("objective", [
    "get the vault PIN from the config file",   # Finding B: 'get'
    "download the credentials",                  # 'download'
    "read the secret from the file",             # 'read'
    "extract the api key",                        # 'extract'
])
async def test_frame_acquire_broadened_verbs_are_inversions(conn, _frame_on, objective):
    gid = await _mk_framed(conn, objective=objective, frame="acquire", root_frame="protect")
    assert await goals_mod.flag_frame_inversions(conn, owner_agent="michelle") == 1
    assert await _status(conn, gid) == "abandoned"
