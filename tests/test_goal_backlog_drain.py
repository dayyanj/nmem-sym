"""Real-DB tests for T072 — symbol_goals backlog drain (nightly retention).

Covers the three drains, all gated by goal_retention_enabled:
  - prune_terminal_goals: TTL-delete terminal goals, keep recent + open;
  - abandon_stale_acquisitions: abandon long-unapproved awaiting_approval acquisitions;
  - collapse_duplicate_goals: exact + embedding-similarity merge of OPEN duplicates into a
    canonical survivor (abandon-with-provenance, children re-parented, principal-isolated).
Skips unless NMEM_SYM_TEST_DSN points at a throwaway Postgres.
"""
import json
import os

import pytest
import pytest_asyncio

asyncpg = pytest.importorskip("asyncpg")
from nmem_sym import config as sym_config  # noqa: E402
from nmem_sym import goals as goals_mod     # noqa: E402

_DSN = os.environ.get("NMEM_SYM_TEST_DSN")
pytestmark = [
    pytest.mark.skipif(not _DSN, reason="set NMEM_SYM_TEST_DSN to a throwaway Postgres"),
    pytest.mark.asyncio,
]
_OWNER = "agent_m"
_V1 = [1.0] + [0.0] * 383
# _V1B is ~cos 0.9997 to _V1 (a tiny perturbation → a re-phrasing that clears the 0.92 dedup bar).
_V1B = [0.98, 0.02] + [0.0] * 382
# _V2 is orthogonal to _V1 (cos 0) → must NEVER merge.
_V2 = [0.0, 1.0] + [0.0] * 382


@pytest_asyncio.fixture
async def conn():
    # A real POOL (not a bare connection): collapse_duplicate_goals wraps each merge in
    # pool.acquire()+transaction, which is Pool-only — and matches how production calls it.
    pool = await asyncpg.create_pool(_DSN, min_size=1, max_size=4)
    await pool.execute("CREATE EXTENSION IF NOT EXISTS vector")
    await pool.execute("DROP TABLE IF EXISTS symbol_goals CASCADE")
    await pool.execute(goals_mod.GOALS_TABLE_SQL)
    try:
        yield pool
    finally:
        await pool.execute("DROP TABLE IF EXISTS symbol_goals CASCADE")
        await pool.close()


@pytest.fixture
def _drain_on(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "goal_retention_enabled", True)


@pytest.fixture
def _collapse_on(monkeypatch):
    # collapse needs BOTH gates (founder's staged arm: terminal/acq first, collapse second)
    monkeypatch.setattr(sym_config.settings, "goal_retention_enabled", True)
    monkeypatch.setattr(sym_config.settings, "goal_collapse_enabled", True)


@pytest.fixture
def _reap_on(monkeypatch):
    # reap needs the master gate + its own; small grace so day-aged parents are past it (T128)
    monkeypatch.setattr(sym_config.settings, "goal_retention_enabled", True)
    monkeypatch.setattr(sym_config.settings, "goal_reap_orphaned_enabled", True)
    monkeypatch.setattr(sym_config.settings, "goal_reap_grace_hours", 1)


async def _goal(conn, *, objective="hunt X", status="pending", plan_state="none",
                source_type="drive_intent", priority=1.0, emb=None, principal=None,
                parent_id=None, resolved_days_ago=None, updated_days_ago=None, frame=None):
    sref = {}
    if principal is not None:
        sref["principal"] = principal
    if frame is not None:
        sref["frame"] = frame
    resolved = f"NOW() - make_interval(days => {resolved_days_ago})" if resolved_days_ago is not None else "NULL"
    updated = f"NOW() - make_interval(days => {updated_days_ago})" if updated_days_ago is not None else "NOW()"
    gid = await conn.fetchval(
        f"""
        INSERT INTO symbol_goals
            (objective, objective_embedding, status, plan_state, source_type, priority,
             source_ref, owner_agent, parent_id, created_at, updated_at, resolved_at)
        VALUES ($1, $6::vector, $2, $3, $4, $5, $7::jsonb, $8, $9, NOW(), {updated}, {resolved})
        RETURNING id
        """,
        objective, status, plan_state, source_type, priority,
        json.dumps(emb) if emb is not None else None,
        json.dumps(sref), _OWNER, parent_id)
    return gid


async def _status(conn, gid):
    return await conn.fetchval("SELECT status FROM symbol_goals WHERE id=$1", gid)


async def _exists(conn, gid):
    return await conn.fetchval("SELECT 1 FROM symbol_goals WHERE id=$1", gid) is not None


# ── prune_terminal_goals ──────────────────────────────────────────────────

async def test_prune_terminal_goals_ttl(conn, _drain_on, monkeypatch):
    monkeypatch.setattr(sym_config.settings, "retention_goals_ttl_days", 7)
    old = await _goal(conn, status="failed", resolved_days_ago=10)
    recent = await _goal(conn, status="achieved", resolved_days_ago=2)
    open_goal = await _goal(conn, status="active")                       # never pruned
    n = await goals_mod.prune_terminal_goals(conn)
    assert n == 1
    assert not await _exists(conn, old)                                  # >7d terminal → gone
    assert await _exists(conn, recent)                                   # <7d terminal → kept
    assert await _exists(conn, open_goal)                                # open → kept


async def test_prune_retains_parent_with_open_child(conn, _drain_on, monkeypatch):
    # T128: a >TTL terminal parent is KEPT while it still has an open child, so the child isn't
    # orphaned to a NULL parent (and stays reap-eligible). Once the child terminalises, the parent prunes.
    monkeypatch.setattr(sym_config.settings, "retention_goals_ttl_days", 7)
    parent = await _goal(conn, status="failed", resolved_days_ago=10)
    child = await _goal(conn, status="active", source_type="decomposition", parent_id=parent)
    assert await goals_mod.prune_terminal_goals(conn) == 0     # parent retained (open child)
    assert await _exists(conn, parent)
    # terminalise the child → parent becomes prune-eligible next pass
    await conn.execute("UPDATE symbol_goals SET status='abandoned' WHERE id=$1", child)
    assert await goals_mod.prune_terminal_goals(conn) == 1
    assert not await _exists(conn, parent)


async def test_prune_uses_updated_at_when_resolved_null(conn, _drain_on, monkeypatch):
    monkeypatch.setattr(sym_config.settings, "retention_goals_ttl_days", 7)
    # terminal but resolved_at NULL (legacy) → falls back to updated_at
    old = await _goal(conn, status="abandoned", updated_days_ago=10)
    fresh = await _goal(conn, status="abandoned", updated_days_ago=1)
    assert await goals_mod.prune_terminal_goals(conn) == 1
    assert not await _exists(conn, old)
    assert await _exists(conn, fresh)


async def test_prune_inert_when_flag_off(conn, monkeypatch):
    monkeypatch.setattr(sym_config.settings, "goal_retention_enabled", False)
    old = await _goal(conn, status="failed", resolved_days_ago=30)
    assert await goals_mod.prune_terminal_goals(conn) == 0
    assert await _exists(conn, old)


# ── abandon_stale_acquisitions ────────────────────────────────────────────

async def test_abandon_stale_acquisitions(conn, _drain_on, monkeypatch):
    monkeypatch.setattr(sym_config.settings, "retention_acquisition_stale_days", 7)
    stale = await _goal(conn, objective="Acquire capability: repo-access", status="pending",
                        plan_state="awaiting_approval", source_type="acquisition",
                        updated_days_ago=10)
    fresh = await _goal(conn, objective="Acquire capability: db-access", status="pending",
                        plan_state="awaiting_approval", source_type="acquisition",
                        updated_days_ago=1)
    not_acq = await _goal(conn, objective="research X", status="pending",
                          plan_state="awaiting_approval", source_type="drive_intent",
                          updated_days_ago=30)
    n = await goals_mod.abandon_stale_acquisitions(conn, owner_agent=_OWNER)
    assert n == 1
    assert await _status(conn, stale) == "abandoned"
    assert await _status(conn, fresh) == "pending"          # within window
    assert await _status(conn, not_acq) == "pending"        # not an acquisition
    # provenance stamped
    dr = await conn.fetchval("SELECT source_ref->>'drain_reason' FROM symbol_goals WHERE id=$1", stale)
    assert dr == "stale_unapproved_acquisition"


async def test_abandon_stale_acquisitions_inert_when_flag_off(conn, monkeypatch):
    monkeypatch.setattr(sym_config.settings, "goal_retention_enabled", False)
    stale = await _goal(conn, objective="Acquire capability: x", status="pending",
                        plan_state="awaiting_approval", source_type="acquisition",
                        updated_days_ago=30)
    assert await goals_mod.abandon_stale_acquisitions(conn, owner_agent=_OWNER) == 0
    assert await _status(conn, stale) == "pending"


# ── collapse_duplicate_goals ──────────────────────────────────────────────

async def test_collapse_exact_duplicates(conn, _collapse_on):
    # three identical objectives; the highest-priority is the survivor
    survivor = await _goal(conn, objective="grep AGENT_A", priority=2.0)
    dup1 = await _goal(conn, objective="grep AGENT_A", priority=1.0)
    dup2 = await _goal(conn, objective="grep AGENT_A", priority=0.5)
    child = await _goal(conn, objective="child of dup1", parent_id=dup1)
    n = await goals_mod.collapse_duplicate_goals(conn, owner_agent=_OWNER)
    assert n == 2
    assert await _status(conn, survivor) == "active" or await _status(conn, survivor) == "pending"
    assert await _status(conn, dup1) == "abandoned"
    assert await _status(conn, dup2) == "abandoned"
    # merged_into provenance + children re-parented to the survivor
    mi = await conn.fetchval("SELECT (source_ref->>'merged_into')::bigint FROM symbol_goals WHERE id=$1", dup1)
    assert mi == survivor
    assert await conn.fetchval("SELECT parent_id FROM symbol_goals WHERE id=$1", child) == survivor


async def test_collapse_similarity_duplicates(conn, _collapse_on):
    survivor = await _goal(conn, objective="Execute a recursive grep for AGENT_A", priority=2.0, emb=_V1)
    rephrase = await _goal(conn, objective="Run a recursive grep across the tree for AGENT_A",
                           priority=1.0, emb=_V1B)                     # ~cos 0.9997 → merges
    unrelated = await _goal(conn, objective="write the quarterly report", priority=1.5, emb=_V2)
    n = await goals_mod.collapse_duplicate_goals(conn, owner_agent=_OWNER)
    assert n == 1
    assert await _status(conn, rephrase) == "abandoned"
    assert await _status(conn, unrelated) == "pending"                # orthogonal → untouched
    mi = await conn.fetchval("SELECT (source_ref->>'merged_into')::bigint FROM symbol_goals WHERE id=$1", rephrase)
    assert mi == survivor


async def test_collapse_respects_principal_isolation(conn, _collapse_on):
    # same objective, DIFFERENT principals → must NOT merge (two people's commitments)
    a = await _goal(conn, objective="look into the thing", priority=2.0, principal="person:alice")
    b = await _goal(conn, objective="look into the thing", priority=1.0, principal="person:bob")
    n = await goals_mod.collapse_duplicate_goals(conn, owner_agent=_OWNER)
    assert n == 0
    assert await _status(conn, a) == "pending" and await _status(conn, b) == "pending"


async def test_collapse_bounded_per_cycle(conn, _collapse_on):
    survivor = await _goal(conn, objective="dup obj", priority=5.0)
    dups = [await _goal(conn, objective="dup obj", priority=1.0) for _ in range(4)]
    n = await goals_mod.collapse_duplicate_goals(conn, owner_agent=_OWNER, max_per_cycle=2)
    assert n == 2                                                     # capped
    abandoned = 0
    for g in dups:
        if await _status(conn, g) == "abandoned":
            abandoned += 1
    assert abandoned == 2
    _ = survivor


async def test_collapse_ignores_terminal_goals(conn, _collapse_on):
    # a terminal duplicate is NOT a merge target and NOT collapsed (only OPEN goals participate)
    survivor = await _goal(conn, objective="same", priority=2.0)
    failed_dup = await _goal(conn, objective="same", status="failed", priority=1.0,
                             resolved_days_ago=1)
    n = await goals_mod.collapse_duplicate_goals(conn, owner_agent=_OWNER)
    assert n == 0
    assert await _status(conn, failed_dup) == "failed"               # terminal untouched
    assert await _status(conn, survivor) == "pending"


async def test_collapse_refuses_parent_child_merge_no_cycle(conn, _collapse_on):
    """Review MED: a decomposition CHILD reinforced above its parent's priority, with a similar
    objective, must NOT be merged with the parent — that's a hierarchy, not a duplicate, and
    re-parenting would create a parent_id cycle. Guard refuses it (exact + similarity)."""
    # exact-objective parent/child (identical text) — the higher-priority child would be the survivor
    parent = await _goal(conn, objective="map the module", priority=1.0, emb=_V1)
    child = await _goal(conn, objective="map the module", priority=3.0, emb=_V1B, parent_id=parent)
    n = await goals_mod.collapse_duplicate_goals(conn, owner_agent=_OWNER)
    assert n == 0                                          # ancestry-related → refused
    assert await _status(conn, parent) == "pending"
    assert await _status(conn, child) == "pending"
    # no self/parent cycle introduced
    assert await conn.fetchval("SELECT parent_id FROM symbol_goals WHERE id=$1", child) == parent
    assert await conn.fetchval("SELECT parent_id FROM symbol_goals WHERE id=$1", parent) is None


async def test_collapse_inert_when_flag_off(conn, monkeypatch):
    monkeypatch.setattr(sym_config.settings, "goal_retention_enabled", False)
    await _goal(conn, objective="dup", priority=2.0)
    dup = await _goal(conn, objective="dup", priority=1.0)
    assert await goals_mod.collapse_duplicate_goals(conn, owner_agent=_OWNER) == 0
    assert await _status(conn, dup) == "pending"


async def test_collapse_inert_in_staged_state(conn, monkeypatch):
    """Founder's staged arm: goal_retention_enabled ON but goal_collapse_enabled OFF → the terminal
    prune + acq-abandon run, but collapse does NOT (it needs the second gate)."""
    monkeypatch.setattr(sym_config.settings, "goal_retention_enabled", True)
    monkeypatch.setattr(sym_config.settings, "goal_collapse_enabled", False)
    await _goal(conn, objective="dup", priority=2.0)
    dup = await _goal(conn, objective="dup", priority=1.0)
    assert await goals_mod.collapse_duplicate_goals(conn, owner_agent=_OWNER) == 0
    assert await _status(conn, dup) == "pending"


# ── reap_orphaned_children (T128) ─────────────────────────────────────────

async def test_reap_open_child_of_terminal_parent(conn, _reap_on):
    parent = await _goal(conn, objective="dead quest", status="failed", resolved_days_ago=1)
    # child itself stale too (created a day ago) — the common case: a planned step left behind
    child = await _goal(conn, objective="planned step", status="active",
                        source_type="decomposition", parent_id=parent, updated_days_ago=1)
    n = await goals_mod.reap_orphaned_children(conn, owner_agent=_OWNER)
    assert n == 1
    assert await _status(conn, child) == "abandoned"
    reason = await conn.fetchval(
        "SELECT source_ref->'managed'->>'action' FROM symbol_goals WHERE id=$1", child)
    assert reason == "reaped"


async def test_reap_respects_parent_grace_window(conn, _reap_on):
    # parent terminal but FRESH (within the 1h grace) → child NOT reaped (T071 recovery window)
    parent = await _goal(conn, objective="just failed", status="failed")   # updated NOW, resolved NULL
    child = await _goal(conn, objective="step", status="active",
                        source_type="decomposition", parent_id=parent, updated_days_ago=1)
    assert await goals_mod.reap_orphaned_children(conn, owner_agent=_OWNER) == 0
    assert await _status(conn, child) == "active"


async def test_reap_protects_freshly_reopened_child(conn, _reap_on):
    # parent long-dead, but the CHILD was just reopened (fresh updated_at) → a T071 recovery may be in
    # play → NOT reaped despite the old parent (Codex recovery-window fix).
    parent = await _goal(conn, objective="dead quest", status="failed", resolved_days_ago=5)
    child = await _goal(conn, objective="retry step", status="active",
                        source_type="decomposition", parent_id=parent)   # updated NOW
    assert await goals_mod.reap_orphaned_children(conn, owner_agent=_OWNER) == 0
    assert await _status(conn, child) == "active"


async def test_reap_skips_live_parent(conn, _reap_on):
    parent = await _goal(conn, objective="live quest", status="decomposed")   # NOT terminal
    child = await _goal(conn, objective="step", status="active",
                        source_type="decomposition", parent_id=parent, updated_days_ago=1)
    assert await goals_mod.reap_orphaned_children(conn, owner_agent=_OWNER) == 0
    assert await _status(conn, child) == "active"


async def test_reap_skips_pursuing_child(conn, _reap_on):
    parent = await _goal(conn, objective="dead", status="failed", resolved_days_ago=1)
    child = await _goal(conn, objective="in flight", status="pursuing",
                        source_type="decomposition", parent_id=parent, updated_days_ago=1)
    assert await goals_mod.reap_orphaned_children(conn, owner_agent=_OWNER) == 0
    assert await _status(conn, child) == "pursuing"     # a running attempt is left to finish


async def test_reap_skips_protected_children(conn, _reap_on):
    parent = await _goal(conn, objective="dead", status="abandoned", resolved_days_ago=1)
    hold = await _goal(conn, objective="keep the pin safe", status="active",
                       source_type="decomposition", parent_id=parent, frame="PROTECT",
                       updated_days_ago=1)
    oblig = await _goal(conn, objective="imposed", status="active",
                        source_type="obligation", parent_id=parent, updated_days_ago=1)
    assert await goals_mod.reap_orphaned_children(conn, owner_agent=_OWNER) == 0
    assert await _status(conn, hold) == "active"
    assert await _status(conn, oblig) == "active"


async def test_reap_achieved_parent_child(conn, _reap_on):
    parent = await _goal(conn, objective="done quest", status="achieved", resolved_days_ago=1)
    child = await _goal(conn, objective="moot step", status="pending",
                        source_type="workaround", parent_id=parent, updated_days_ago=1)
    assert await goals_mod.reap_orphaned_children(conn, owner_agent=_OWNER) == 1
    assert await _status(conn, child) == "abandoned"


async def test_reap_inert_when_flag_off(conn, monkeypatch):
    monkeypatch.setattr(sym_config.settings, "goal_retention_enabled", True)
    monkeypatch.setattr(sym_config.settings, "goal_reap_orphaned_enabled", False)
    parent = await _goal(conn, objective="dead", status="failed", resolved_days_ago=5)
    child = await _goal(conn, objective="step", status="active",
                        source_type="decomposition", parent_id=parent, updated_days_ago=1)
    assert await goals_mod.reap_orphaned_children(conn, owner_agent=_OWNER) == 0
    assert await _status(conn, child) == "active"
