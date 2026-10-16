"""Curated plasticity — the foundational/heuristic guardrail (Phase 0) + disuse decay (Phase 2).

House style (see test_utility_plasticity / test_0_6_0_b): a RecordingPool mock asserts the SQL + dispatch
logic without a live Postgres. The behavioural end-to-end (a foundational edge's weight actually unchanged
after apply_ltd) is covered by the `make test-db` run; here we lock in that the guards emit the right
predicates and that the deliberate paths fail-closed / no-op correctly.
"""
import pytest

from nmem_sym import config as sym_config
from nmem_sym import foundational
from nmem_sym.plasticity import apply_ltd
from nmem_sym.dreamstate import decay_salience
from nmem_sym.cluster import merge_nodes

pytestmark = pytest.mark.asyncio


class RecordingPool:
    """Records execute/fetch calls; returns configured values for fetch/fetchrow."""
    def __init__(self, *, fetch_ret=None, fetchrow_ret=None):
        self.execute_calls = []
        self.fetch_calls = []
        self._fetch_ret = fetch_ret if fetch_ret is not None else []
        self._fetchrow_ret = fetchrow_ret

    async def execute(self, sql, *args):
        self.execute_calls.append((sql, args))
        return "UPDATE 1"

    async def fetch(self, sql, *args):
        self.fetch_calls.append((sql, args))
        return self._fetch_ret

    async def fetchrow(self, sql, *args):
        return self._fetchrow_ret


# ── the derivation: recompute_foundational ────────────────────────────────────────

async def test_recompute_foundational_sql(monkeypatch):
    # legacy (flag-off) path — the by-type pillar is present. Explicit now that the flag is default-on
    # (the armed path is covered by test_recompute_foundational_armed_drops_self_types).
    monkeypatch.setattr(sym_config.settings, "foundational_self_requires_anchor", False)
    pool = RecordingPool()
    await foundational.recompute_foundational(pool)
    sql, args = pool.execute_calls[0]
    assert "is_foundational = (is_identity_anchor OR node_type = ANY($1::text[]))" in sql
    # the SELF_NODE_TYPES bind — the graph-native self-model pillar
    assert set(args[0]) == set(foundational._SELF_TYPES)
    assert "self_observation" in args[0] and "self_capability" in args[0]


async def test_recompute_foundational_armed_drops_self_types(monkeypatch):
    # foundational_self_requires_anchor ON → the by-type pillar is dropped: the bind is the EMPTY list,
    # so the derivation collapses to `is_foundational = is_identity_anchor` and un-pinned self nodes
    # become mortal. (The ::text[] cast makes the empty-array bind well-typed; verified against real PG.)
    monkeypatch.setattr(sym_config.settings, "foundational_self_requires_anchor", True)
    pool = RecordingPool()
    await foundational.recompute_foundational(pool)
    sql, args = pool.execute_calls[0]
    assert "ANY($1::text[])" in sql
    assert args[0] == []     # no node_type confers foundational → only is_identity_anchor does


async def test_foundational_node_ids_filters_and_shortcuts():
    # empty input → no query, empty set
    pool0 = RecordingPool()
    assert await foundational.foundational_node_ids(pool0, []) == set()
    assert pool0.fetch_calls == []
    # non-empty → SELECT ... AND is_foundational, returns the ids that came back
    pool = RecordingPool(fetch_ret=[{"id": 7}, {"id": 9}])
    got = await foundational.foundational_node_ids(pool, [7, 8, 9])
    assert got == {7, 9}
    sql, args = pool.fetch_calls[0]
    assert "is_foundational" in sql and "id = ANY($1)" in sql
    assert args[0] == [7, 8, 9]


async def test_self_model_node_ids_filters_and_shortcuts():
    # mirrors foundational_node_ids — the self-model precheck the deliberate verbs use so they fail-closed
    # on self nodes even when the mortality flag has made them non-foundational.
    pool0 = RecordingPool()
    assert await foundational.self_model_node_ids(pool0, []) == set()
    assert pool0.fetch_calls == []
    pool = RecordingPool(fetch_ret=[{"id": 3}])
    got = await foundational.self_model_node_ids(pool, [3, 4])
    assert got == {3}
    sql, args = pool.fetch_calls[0]
    assert "node_type LIKE 'self%'" in sql and "id = ANY($1)" in sql
    assert args[0] == [3, 4]


async def test_set_identity_anchor_pins_and_refreshes(monkeypatch):
    # legacy (flag-off) path: the refresh binds the SELF_TYPES pillar. Explicit now the flag is default-on
    # (armed, _derivation_self_types() collapses to [] — asserted in test_set_identity_anchor_armed below).
    monkeypatch.setattr(sym_config.settings, "foundational_self_requires_anchor", False)
    pool = RecordingPool()
    ok = await foundational.set_identity_anchor(pool, 42, pinned=True)
    assert ok is True   # "UPDATE 1" → not "0"
    sql, args = pool.execute_calls[0]
    assert "is_identity_anchor = $2" in sql and "is_foundational = ($2 OR node_type = ANY($3::text[]))" in sql
    assert args == (42, True, foundational._SELF_TYPES)


async def test_set_identity_anchor_armed_binds_empty_types(monkeypatch):
    # armed (flag-on, the new default): the refresh collapses to is_identity_anchor only → empty type bind.
    monkeypatch.setattr(sym_config.settings, "foundational_self_requires_anchor", True)
    pool = RecordingPool()
    await foundational.set_identity_anchor(pool, 42, pinned=True)
    _sql, args = pool.execute_calls[0]
    assert args == (42, True, [])

    pool2 = RecordingPool()
    pool2.execute = _const_result(pool2, "UPDATE 0")     # node not found
    assert await foundational.set_identity_anchor(pool2, 999) is False


def _const_result(pool, result):
    async def _execute(sql, *args):
        pool.execute_calls.append((sql, args))
        return result
    return _execute


# ── the guards emit the foundational exemption ────────────────────────────────────

async def test_apply_ltd_prefilters_foundational_edges():
    # the pre-filter fetch carries the foundational exemption; only the survivors are UPDATEd
    pool = RecordingPool(fetch_ret=[{"id": 1}, {"id": 2}])
    await apply_ltd(pool, [1, 2, 3], cause="deliberate")
    fsql, _ = pool.fetch_calls[0]
    assert "NOT EXISTS" in fsql and "n.is_foundational" in fsql and "symbol_nodes n" in fsql
    usql, uargs = pool.execute_calls[0]
    assert "UPDATE symbol_edges" in usql and uargs[0] == [1, 2]      # id 3 was filtered out
    assert uargs[-1] == "deliberate"


async def test_apply_ltd_all_foundational_is_noop():
    pool = RecordingPool(fetch_ret=[])          # every edge touched a foundational node → nothing survives
    await apply_ltd(pool, [1, 2], cause="disuse")
    assert pool.execute_calls == []


async def test_apply_ltd_fail_open_when_guard_infra_absent():
    # a minimal schema (no symbol_nodes / no source_id) → the pre-filter raises → weaken the full set
    class _NoNodesPool(RecordingPool):
        async def fetch(self, sql, *args):
            self.fetch_calls.append((sql, args))
            raise Exception('relation "symbol_nodes" does not exist')
    pool = _NoNodesPool()
    await apply_ltd(pool, [1, 2], cause="contradiction")
    assert pool.execute_calls, "fail-open: LTD must still weaken when the foundational infra is absent"
    _, uargs = pool.execute_calls[0]
    assert uargs[0] == [1, 2]


async def test_apply_ltd_empty_is_noop():
    pool = RecordingPool()
    await apply_ltd(pool, [])
    assert pool.execute_calls == [] and pool.fetch_calls == []


async def test_decay_salience_sql_skips_foundational():
    pool = RecordingPool()
    await decay_salience(pool)
    sql, _ = pool.execute_calls[0]
    assert "NOT is_foundational" in sql
    assert "NOT archived" in sql   # existing guard intact


async def test_merge_nodes_refuses_foundational():
    # guard fetchrow says one side IS foundational → early return, NO mutations
    pool = RecordingPool(fetchrow_ret={"f": True, "s": False})
    await merge_nodes(pool, keep_id=1, remove_id=2, dry_run=False)
    assert pool.execute_calls == []   # bailed before any rewire/archive


async def test_merge_nodes_proceeds_when_not_foundational():
    pool = RecordingPool(fetchrow_ret={"f": False, "s": False})
    await merge_nodes(pool, keep_id=1, remove_id=2, dry_run=False)
    assert pool.execute_calls, "non-foundational merge should proceed to rewire/archive"


async def test_merge_nodes_refuses_self_model_node():
    # Structural guard: a self-model node (normalized_label LIKE 'self:%') is refused even when NOT
    # foundational — the state under foundational_self_requires_anchor — so entity resolution can't
    # collapse two distinct self-assessments by prose similarity.
    pool = RecordingPool(fetchrow_ret={"f": False, "s": True})
    await merge_nodes(pool, keep_id=1, remove_id=2, dry_run=False)
    assert pool.execute_calls == []   # bailed before any rewire/archive


async def test_merge_nodes_dry_run_is_noop():
    pool = RecordingPool(fetchrow_ret={"f": True, "s": False})
    await merge_nodes(pool, keep_id=1, remove_id=2, dry_run=True)
    assert pool.execute_calls == [] and pool.fetch_calls == []   # dry_run returns before the guard


# ── flag gating + Phase 2 disuse decay ────────────────────────────────────────────

async def test_foundational_guard_flag_default_on():
    # foundational_guard GRADUATED default-on 2026-10-03 (safety guard); disuse decay stays default-off.
    assert foundational.foundational_guard_enabled() is True
    assert sym_config.settings.disuse_decay_enabled is False


async def test_decay_by_disuse_selects_idle_edges_and_ltds(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "disuse_traversal_floor", 1)
    monkeypatch.setattr(sym_config.settings, "disuse_min_idle_days", 30)
    monkeypatch.setattr(sym_config.settings, "disuse_decay_max_per_cycle", 500)
    pool = RecordingPool(fetch_ret=[{"id": 5}, {"id": 6}])
    n = await foundational.decay_by_disuse(pool)
    assert n == 2
    # the SELECT bounds by traversal_count + idle age
    sel_sql, sel_args = pool.fetch_calls[0]
    assert "traversal_count <= $1" in sel_sql and "last_traversed" in sel_sql
    assert sel_args[0] == 1 and sel_args[1] == 30
    # then apply_ltd(cause='disuse') ran on those edges (its SQL, via the same pool)
    ltd_sql, ltd_args = pool.execute_calls[0]
    assert "UPDATE symbol_edges" in ltd_sql and "ltd_score" in ltd_sql
    assert ltd_args[0] == [5, 6] and ltd_args[-1] == "disuse"


async def test_decay_by_disuse_empty_is_noop():
    pool = RecordingPool(fetch_ret=[])
    assert await foundational.decay_by_disuse(pool) == 0
    assert pool.execute_calls == []


# ── DB-backed behavioural proof (the crux: a foundational edge is NOT weakened) ────
# Runs only against a throwaway Postgres (NMEM_SYM_TEST_DSN); rolls a minimal-but-sufficient schema.
import os

import pytest_asyncio

_DSN = os.environ.get("NMEM_SYM_TEST_DSN")
_dbonly = pytest.mark.skipif(not _DSN, reason="set NMEM_SYM_TEST_DSN to a throwaway Postgres")

_MINI_SCHEMA = """
DROP TABLE IF EXISTS symbol_edges;
DROP TABLE IF EXISTS symbol_nodes;
CREATE TABLE symbol_nodes (
    id BIGSERIAL PRIMARY KEY, label TEXT, node_type TEXT DEFAULT 'entity',
    normalized_label TEXT, groundedness INT DEFAULT 0, salience FLOAT DEFAULT 1.0,
    last_activated TIMESTAMPTZ, archived BOOLEAN NOT NULL DEFAULT FALSE,
    is_identity_anchor BOOLEAN NOT NULL DEFAULT FALSE, is_foundational BOOLEAN NOT NULL DEFAULT FALSE,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW());
CREATE TABLE symbol_edges (
    id BIGSERIAL PRIMARY KEY, source_id BIGINT, target_id BIGINT,
    ltp_score FLOAT NOT NULL DEFAULT 0.0, ltd_score FLOAT NOT NULL DEFAULT 0.0,
    weight FLOAT NOT NULL DEFAULT 0.5, myelinated BOOLEAN NOT NULL DEFAULT FALSE,
    last_ltd_cause TEXT, last_traversed TIMESTAMPTZ, traversal_count INT DEFAULT 0,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW());
"""


@pytest_asyncio.fixture
async def db():
    import asyncpg
    conn = await asyncpg.connect(_DSN)
    await conn.execute(_MINI_SCHEMA)
    yield conn
    await conn.execute("DROP TABLE IF EXISTS symbol_edges; DROP TABLE IF EXISTS symbol_nodes;")
    await conn.close()


@_dbonly
async def test_db_apply_ltd_protects_foundational_edge(db):
    a = await db.fetchval("INSERT INTO symbol_nodes (label, is_foundational) VALUES ('me', TRUE) RETURNING id")
    b = await db.fetchval("INSERT INTO symbol_nodes (label) VALUES ('topic') RETURNING id")
    c = await db.fetchval("INSERT INTO symbol_nodes (label) VALUES ('other') RETURNING id")
    ab = await db.fetchval("INSERT INTO symbol_edges (source_id, target_id) VALUES ($1,$2) RETURNING id", a, b)
    bc = await db.fetchval("INSERT INTO symbol_edges (source_id, target_id) VALUES ($1,$2) RETURNING id", b, c)
    from nmem_sym.plasticity import apply_ltd
    await apply_ltd(db, [ab, bc], cause="deliberate")
    ab_w, ab_l = await db.fetchrow("SELECT weight, ltd_score FROM symbol_edges WHERE id=$1", ab)
    bc_w, bc_l = await db.fetchrow("SELECT weight, ltd_score FROM symbol_edges WHERE id=$1", bc)
    assert ab_w == 0.5 and ab_l == 0.0        # foundational edge (touches 'me') UNCHANGED
    assert bc_w < 0.5 and bc_l > 0.0          # heuristic edge weakened


@_dbonly
async def test_db_recompute_marks_self_model_and_pins(db, monkeypatch):
    # legacy (flag-off) by-type path: a self-model node → foundational after recompute; a plain node →
    # not; an explicit pin → yes. Explicit now that foundational_self_requires_anchor is default-ON
    # (armed, self node_types no longer confer foundational — covered by
    # test_recompute_foundational_armed_drops_self_types); this exercises the by-type derivation.
    monkeypatch.setattr(sym_config.settings, "foundational_self_requires_anchor", False)
    s = await db.fetchval("INSERT INTO symbol_nodes (label, node_type) VALUES ('obs','self_observation') RETURNING id")
    p = await db.fetchval("INSERT INTO symbol_nodes (label) VALUES ('plain') RETURNING id")
    await foundational.recompute_foundational(db)
    assert await db.fetchval("SELECT is_foundational FROM symbol_nodes WHERE id=$1", s) is True
    assert await db.fetchval("SELECT is_foundational FROM symbol_nodes WHERE id=$1", p) is False
    # pin the plain node → immediately foundational
    assert await foundational.set_identity_anchor(db, p, True) is True
    assert await db.fetchval("SELECT is_foundational FROM symbol_nodes WHERE id=$1", p) is True


@_dbonly
async def test_db_decay_salience_skips_foundational(db):
    stale = "NOW() - INTERVAL '90 days'"
    f = await db.fetchval(
        f"INSERT INTO symbol_nodes (label, salience, last_activated, is_foundational) "
        f"VALUES ('id', 1.0, {stale}, TRUE) RETURNING id")
    h = await db.fetchval(
        f"INSERT INTO symbol_nodes (label, salience, last_activated) VALUES ('h', 1.0, {stale}) RETURNING id")
    from nmem_sym.dreamstate import decay_salience
    await decay_salience(db)
    assert await db.fetchval("SELECT salience FROM symbol_nodes WHERE id=$1", f) == 1.0   # foundational untouched
    assert await db.fetchval("SELECT salience FROM symbol_nodes WHERE id=$1", h) < 1.0    # heuristic decayed
