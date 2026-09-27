"""T016/PRED-001: the LLM grounding judge's tri-state verdict is HONOURED.

Pre-fix an explicit "refuted" verdict was discarded and the refute-vs-expire decision was
re-derived from action-embedding similarity + age — so a judge-refuted prediction usually landed
`expired` with NO LTD and no `prediction.failed`, and the wrong causal path was never corrected.
Conversely an "unknown" verdict plus a topical action mention could manufacture a refutation.

Now: verdict "refuted" → refuted + LTD (authoritative); "unknown" → expired (genuine
non-resolution, no weak-heuristic refute); "confirmed" → confirmed. Real Postgres; the LLM judge
itself is monkeypatched (we test the routing, not the model).
"""
import os
from types import SimpleNamespace

import pytest
import pytest_asyncio

asyncpg = pytest.importorskip("asyncpg")

from nmem_sym import config                                          # noqa: E402
from nmem_sym.prediction import PredictionPlugin, PredictionConfig   # noqa: E402

_DSN = os.environ.get("NMEM_SYM_TEST_DSN")
pytestmark = [
    pytest.mark.skipif(not _DSN, reason="set NMEM_SYM_TEST_DSN to a throwaway Postgres (pgvector)"),
    pytest.mark.asyncio,
]

_VEC = "[" + ",".join(["1"] * 384) + "]"        # a fixed non-zero unit vector (sim to itself = 1)

_SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
DROP TABLE IF EXISTS symbol_predictions;
CREATE TABLE symbol_predictions (
    id BIGSERIAL PRIMARY KEY, action_description TEXT NOT NULL, outcome_label TEXT NOT NULL,
    outcome_node_id BIGINT, causal_chain JSONB, causal_path_edges JSONB, causal_path_nodes JSONB,
    confidence FLOAT DEFAULT 0.5, status TEXT NOT NULL DEFAULT 'pending',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), expected_by TIMESTAMPTZ,
    resolved_at TIMESTAMPTZ, confirmed_by JSONB
);
DROP TABLE IF EXISTS nmem_long_term_memory;
CREATE TABLE nmem_long_term_memory (
    id BIGSERIAL PRIMARY KEY, content TEXT, embedding vector(384),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
DROP TABLE IF EXISTS symbol_edges;
CREATE TABLE symbol_edges (
    id BIGSERIAL PRIMARY KEY, ltp_score FLOAT NOT NULL DEFAULT 0.0,
    ltd_score FLOAT NOT NULL DEFAULT 0.0, weight FLOAT NOT NULL DEFAULT 0.5,
    myelinated BOOLEAN NOT NULL DEFAULT FALSE, last_ltd_cause TEXT,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""


@pytest_asyncio.fixture
async def plugin():
    conn = await asyncpg.connect(_DSN)
    await conn.execute(_SCHEMA)
    # one LTM entry recorded AFTER the prediction → a non-empty candidate set (so the judge runs);
    # matching unit vector clears the 0.25 candidate floor.
    graph = SimpleNamespace(pool=conn, vllm_backends=None, vllm_model=None,
                            embedder=SimpleNamespace(embed=lambda _t: [1.0] * 384))
    p = PredictionPlugin(graph, PredictionConfig())
    orig = config.settings.prediction_deadline_resolution
    config.settings.prediction_deadline_resolution = True
    try:
        yield p, conn
    finally:
        config.settings.prediction_deadline_resolution = orig
        await conn.execute("DROP TABLE IF EXISTS symbol_predictions; "
                           "DROP TABLE IF EXISTS nmem_long_term_memory; "
                           "DROP TABLE IF EXISTS symbol_edges")
        await conn.close()


async def _overdue_pred(conn, edge_ids="[]") -> int:
    # a candidate LTM row created now (after the prediction), matching embedding
    await conn.execute("INSERT INTO nmem_long_term_memory (content, embedding) "
                       "VALUES ('some later memory', $1::vector)", _VEC)
    return await conn.fetchval(
        f"""INSERT INTO symbol_predictions
            (action_description, outcome_label, causal_path_edges, status, created_at, expected_by)
            VALUES ('do X', 'outcome Y', '{edge_ids}'::jsonb, 'pending',
                    NOW() - INTERVAL '2 hours', NOW() - INTERVAL '8 hours')
            RETURNING id""")


async def _status(conn, pid):
    return await conn.fetchval("SELECT status FROM symbol_predictions WHERE id=$1", pid)


async def test_llm_refuted_refutes_and_applies_ltd(plugin, monkeypatch):
    p, conn = plugin
    eid = await conn.fetchval("INSERT INTO symbol_edges DEFAULT VALUES RETURNING id")
    pid = await _overdue_pred(conn, edge_ids=f"[{eid}]")
    monkeypatch.setattr(p, "_llm_judge_grounding", _const("refuted"))
    st = await p.ground_predictions(prediction_ids=[pid])
    assert await _status(conn, pid) == "refuted"          # authoritative — NOT expired
    assert st.refuted == 1 and st.expired == 0
    ltd = await conn.fetchval("SELECT ltd_score FROM symbol_edges WHERE id=$1", eid)
    assert ltd > 0.0                                       # LTD actually weakened the causal path


async def test_llm_unknown_expires_not_refutes(plugin, monkeypatch):
    p, conn = plugin
    pid = await _overdue_pred(conn)
    monkeypatch.setattr(p, "_llm_judge_grounding", _const("unknown"))
    st = await p.ground_predictions(prediction_ids=[pid])
    assert await _status(conn, pid) == "expired"          # genuine non-resolution → expire
    assert st.refuted == 0 and st.expired == 1


async def test_llm_confirmed_confirms(plugin, monkeypatch):
    p, conn = plugin
    pid = await _overdue_pred(conn)
    monkeypatch.setattr(p, "_llm_judge_grounding", _const("confirmed"))
    st = await p.ground_predictions(prediction_ids=[pid])
    assert await _status(conn, pid) == "confirmed"
    assert st.confirmed == 1


def _const(verdict):
    async def _judge(*a, **k):
        return verdict
    return _judge
