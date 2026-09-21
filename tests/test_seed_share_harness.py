"""The seed-share harness must measure what PRODUCTION does.

`scripts/measure_self_model_seed_share.py` reproduces `find_seed_nodes`' two-stage
query, because the measurement needs to run it WITH and WITHOUT the groundedness
factor and the shipped function does not expose that. A reproduction that drifts
measures something other than the agent's behaviour, and the conclusion drawn from
it would be worthless — the same defect class as the metrics earlier in this
workstream that reported healthy numbers about nothing.

So: the harness's weighted branch must agree with the shipped function's ordering.
"""
import importlib.util
import json
import math
import os
import pathlib
import random

import pytest

asyncpg = pytest.importorskip("asyncpg")

_DSN = os.environ.get("NMEM_SYM_TEST_DSN")

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(not _DSN, reason="set NMEM_SYM_TEST_DSN to a throwaway Postgres"),
]


def _harness():
    root = pathlib.Path(__file__).resolve().parent.parent
    path = root / "scripts" / "measure_self_model_seed_share.py"
    spec = importlib.util.spec_from_file_location("seed_share_harness", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _unit(v):
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v]


async def _seed_graph(conn, n_world=40, n_self=40):
    from nmem_sym import hypothesis as H
    here = os.path.dirname(os.path.dirname(os.path.abspath(H.__file__)))
    await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    with open(os.path.join(here, "nmem_sym", "schema.sql")) as f:
        await conn.execute(f.read())
    for t in ("symbol_edges", "symbol_hypothesis_verdicts", "symbol_hypotheses",
              "symbol_predictions", "symbol_nodes"):
        await conn.execute(f"DELETE FROM {t}")

    rng = random.Random(3)
    base = [rng.gauss(0, 1) for _ in range(384)]
    # Interleaved in embedding space and far apart in groundedness, so the
    # multiplier actually reorders the pool — otherwise the comparison is vacuous.
    for i in range(n_world):
        await conn.execute(
            "INSERT INTO symbol_nodes (label,node_type,normalized_label,embedding,"
            "groundedness) VALUES ($1,'concept',$1,$2::vector,2)",
            f"content {i}", str(_unit([x + rng.gauss(0, 0.4) for x in base])))
    for i in range(n_self):
        await conn.execute(
            "INSERT INTO symbol_nodes (label,node_type,normalized_label,embedding,"
            "groundedness) VALUES ($1,'self_coverage',$1,$2::vector,80)",
            f"self:coverage:type:d{i}",
            str(_unit([x + rng.gauss(0, 0.4) for x in base])))
    return base


async def test_the_harness_ranks_the_way_production_ranks():
    """The whole conclusion rests on this."""
    from nmem_sym import activation, config

    mod = _harness()
    conn = await asyncpg.connect(_DSN)
    try:
        base = await _seed_graph(conn)
        q = _unit(base)

        class _P:
            async def fetch(self, sql, *a):
                return await conn.fetch(sql, *a)

        top_k = 10
        shipped = await activation.find_seed_nodes(_P(), q, top_k=top_k)
        shipped_types = [r['node_type'] for r in shipped]

        harness_types, _cands, _m = await mod._seed_once(
            conn, q, top_k, config.settings.seed_candidate_mult, True)

        assert harness_types == shipped_types, (
            "the harness ranks differently from find_seed_nodes, so its numbers "
            f"describe something production does not do:\n"
            f"  shipped: {shipped_types}\n  harness: {harness_types}")
    finally:
        await conn.close()


async def test_the_unweighted_branch_actually_differs():
    """A control. If both branches agreed, `weighting_contribution` would be a
    constant 0 and the metric would be measuring nothing — which is how it read on
    my first synthetic graph, whose embeddings were too separable to reorder."""
    mod = _harness()
    conn = await asyncpg.connect(_DSN)
    try:
        base = await _seed_graph(conn)
        q = _unit(base)
        weighted, _, _ = await mod._seed_once(conn, q, 10, 4, True)
        plain, _, _ = await mod._seed_once(conn, q, 10, 4, False)
        assert weighted != plain, (
            "the groundedness factor reordered nothing on a graph built to make "
            "it reorder; the fixture, not the metric, is what this proves")
        assert sum(1 for t in weighted if t.startswith('self_')) > \
               sum(1 for t in plain if t.startswith('self_')), (
            "the weighting must favour the higher-groundedness self nodes")
    finally:
        await conn.close()


async def test_queries_are_drawn_from_world_content_only():
    """Querying with self-model labels would make the finding circular."""
    mod = _harness()
    conn = await asyncpg.connect(_DSN)
    try:
        await _seed_graph(conn)
        qs = await mod._queries(conn, 8)
        assert qs, "no queries drawn"
        for label, _emb in qs:
            assert not label.startswith('self:'), (
                f"query {label!r} is a self-model node; a self-referential query "
                f"pulling in self-telemetry is correct behaviour, not the defect")
    finally:
        await conn.close()
