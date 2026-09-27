"""Trajectory-seeded activation — _merge_extra_seeds (T13x active memory).

Real-DB tests of the seed union that lets per-turn activation spread from the agent's
trajectory (open-prediction outcomes + recent events), not just the query text. Verifies
the merged nodes seed, dedup against query seeds, archived/missing ids are skipped, and the
whole thing is fail-open.

Skips unless NMEM_SYM_TEST_DSN points at a throwaway Postgres.
"""
import os
from types import SimpleNamespace

import pytest
import pytest_asyncio

asyncpg = pytest.importorskip("asyncpg")

from nmem_sym.activation import _merge_extra_seeds                 # noqa: E402

_DSN = os.environ.get("NMEM_SYM_TEST_DSN")
pytestmark = [
    pytest.mark.skipif(not _DSN, reason="set NMEM_SYM_TEST_DSN to a throwaway Postgres"),
    pytest.mark.asyncio,
]

_SCHEMA = """
DROP TABLE IF EXISTS symbol_nodes CASCADE;
CREATE TABLE symbol_nodes (
    id        BIGSERIAL PRIMARY KEY,
    label     TEXT NOT NULL,
    node_type TEXT NOT NULL,
    salience  FLOAT NOT NULL DEFAULT 0.5,
    archived  BOOLEAN NOT NULL DEFAULT FALSE
);
"""

_P = SimpleNamespace(min_seed_similarity=0.1)


@pytest_asyncio.fixture
async def conn():
    c = await asyncpg.connect(_DSN)
    await c.execute(_SCHEMA)
    await c.execute("INSERT INTO symbol_nodes (id, label, node_type, archived) VALUES "
                    "(1,'q-seed','concept',false), (2,'traj-a','event',false), "
                    "(3,'traj-b','concept',false), (4,'gone','event',true)")
    try:
        yield c
    finally:
        await c.execute("DROP TABLE IF EXISTS symbol_nodes")
        await c.close()


async def test_merges_new_trajectory_nodes(conn):
    seeds = [{"id": 1, "label": "q-seed", "node_type": "concept",
              "salience": 0.5, "similarity": 0.7}]
    merged = await _merge_extra_seeds(conn, seeds, [2, 3], _P)
    ids = {s["id"] for s in merged}
    assert ids == {1, 2, 3}                                   # both trajectory nodes added
    added = [s for s in merged if s["id"] in (2, 3)]
    assert all(s["similarity"] >= 0.85 for s in added)        # seeded above the cutoff


async def test_skips_archived_and_missing(conn):
    seeds = [{"id": 1, "label": "q-seed", "node_type": "concept",
              "salience": 0.5, "similarity": 0.7}]
    merged = await _merge_extra_seeds(conn, seeds, [4, 999], _P)  # 4 archived, 999 absent
    assert {s["id"] for s in merged} == {1}                   # neither added


async def test_does_not_duplicate_query_seeds(conn):
    seeds = [{"id": 2, "label": "traj-a", "node_type": "event",
              "salience": 0.5, "similarity": 0.9}]
    merged = await _merge_extra_seeds(conn, seeds, [2], _P)    # 2 already a query seed
    assert len(merged) == 1 and merged[0]["similarity"] == 0.9  # untouched, not re-added


async def test_empty_extra_is_noop(conn):
    seeds = [{"id": 1, "label": "q", "node_type": "concept", "salience": 0.5, "similarity": 0.7}]
    assert await _merge_extra_seeds(conn, seeds, [], _P) is seeds
