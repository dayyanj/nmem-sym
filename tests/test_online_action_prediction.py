"""Online action prediction — resolve_against_outcome + temporal chaining (T13x).

Real-DB tests of the ONLINE resolver that runs at action-dispatch time (the counterpart
to dreamstate ground_predictions): it confirms/refutes THIS producer's own pending
predictions (source='action') against the now-known outcome, applies LTP/LTD, and threads
a temporal_after edge on confirmation. Exercises the actual SQL — the source scoping, the
transition guard, and the flag-gated temporal-edge write.

Skips unless NMEM_SYM_TEST_DSN points at a throwaway Postgres with pgvector (mirrors the
other real-DB prediction tests).
"""
import os
from types import SimpleNamespace

import pytest
import pytest_asyncio

asyncpg = pytest.importorskip("asyncpg")

from nmem_sym import config                                        # noqa: E402
from nmem_sym.prediction import PredictionPlugin, PredictionConfig  # noqa: E402

_DSN = os.environ.get("NMEM_SYM_TEST_DSN")
pytestmark = [
    pytest.mark.skipif(not _DSN, reason="set NMEM_SYM_TEST_DSN to a throwaway Postgres (pgvector)"),
    pytest.mark.asyncio,
]

# Minimal schema: the columns the online resolver + temporal writer + apply_ltp touch. No
# symbol_nodes FK (the temporal edge inserts arbitrary node ids, as the deadline test does).
_SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
DROP TABLE IF EXISTS symbol_predictions;
CREATE TABLE symbol_predictions (
    id                 BIGSERIAL PRIMARY KEY,
    action_description TEXT NOT NULL,
    outcome_label      TEXT NOT NULL,
    outcome_type       TEXT NOT NULL DEFAULT 'effect',
    outcome_node_id    BIGINT,
    causal_path_nodes  JSONB DEFAULT '[]',
    causal_path_edges  JSONB DEFAULT '[]',
    confidence         FLOAT DEFAULT 0.5,
    status             TEXT NOT NULL DEFAULT 'pending',
    source             TEXT NOT NULL DEFAULT 'deliberative',
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    resolved_at        TIMESTAMPTZ,
    resolved_outcome   TEXT
);
DROP TABLE IF EXISTS symbol_edges;
CREATE TABLE symbol_edges (
    id           BIGSERIAL PRIMARY KEY,
    source_id    BIGINT NOT NULL,
    target_id    BIGINT NOT NULL,
    edge_type    TEXT NOT NULL,
    weight       FLOAT NOT NULL DEFAULT 0.5,
    ltp_score    FLOAT NOT NULL DEFAULT 0.0,
    ltd_score    FLOAT NOT NULL DEFAULT 0.0,
    myelinated   BOOLEAN NOT NULL DEFAULT FALSE,
    confidence   FLOAT NOT NULL DEFAULT 0.5,
    groundedness INTEGER NOT NULL DEFAULT 0,
    source_ids   JSONB NOT NULL DEFAULT '[]',
    metadata     JSONB NOT NULL DEFAULT '{}',
    created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE UNIQUE INDEX ux_edges ON symbol_edges (source_id, target_id, edge_type);
DROP TABLE IF EXISTS nmem_long_term_memory;
CREATE TABLE nmem_long_term_memory (
    id         BIGSERIAL PRIMARY KEY,
    content    TEXT,
    embedding  vector(384),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""


def _embed(text: str):
    """Deterministic stub: 'MATCH' → e1, else e2. cosine(e1,e1)=1, cosine(e1,e2)=0, so an
    outcome text/label that both mention MATCH grounds (≥0.6); a mismatch is 'unknown'."""
    v = [0.0] * 384
    v[0 if "MATCH" in text else 1] = 1.0
    return v


@pytest_asyncio.fixture
async def plugin():
    conn = await asyncpg.connect(_DSN)
    await conn.execute(_SCHEMA)
    graph = SimpleNamespace(pool=conn, embedder=SimpleNamespace(embed=_embed))
    # Force the embedding-fallback path (no vLLM backend in the test) and keep the somatic
    # marker path out (its column isn't in this minimal schema).
    p = PredictionPlugin(graph, PredictionConfig(grounding_llm_enabled=False))
    saved = (config.settings.temporal_edge_writing, config.settings.self_model_somatic_markers)
    config.settings.self_model_somatic_markers = False
    try:
        yield p, conn
    finally:
        (config.settings.temporal_edge_writing,
         config.settings.self_model_somatic_markers) = saved
        await conn.execute("DROP TABLE IF EXISTS symbol_predictions; "
                           "DROP TABLE IF EXISTS symbol_edges; "
                           "DROP TABLE IF EXISTS nmem_long_term_memory")
        await conn.close()


async def _insert_pred(conn, *, source="action", label="outcome MATCH",
                       nodes="[]", edges="[]", outcome_node_id=None) -> int:
    return await conn.fetchval(
        """INSERT INTO symbol_predictions
           (action_description, outcome_label, causal_path_nodes, causal_path_edges,
            outcome_node_id, status, source, confidence)
           VALUES ('do X', $1, $2::jsonb, $3::jsonb, $4, 'pending', $5, 0.7)
           RETURNING id""",
        label, nodes, edges, outcome_node_id, source)


async def _status(conn, pid) -> str:
    return await conn.fetchval("SELECT status FROM symbol_predictions WHERE id=$1", pid)


async def test_confirms_matching_action_prediction(plugin):
    p, conn = plugin
    pid = await _insert_pred(conn, label="outcome MATCH")
    st = await p.resolve_against_outcome("do X", "result MATCH", success=True)
    assert await _status(conn, pid) == "confirmed"
    assert st.confirmed == 1 and st.refuted == 0


async def test_mismatch_stays_pending(plugin):
    p, conn = plugin
    # outcome text does NOT mention MATCH → cosine 0 < 0.6 → 'unknown' → left for dreamstate.
    pid = await _insert_pred(conn, label="outcome MATCH")
    st = await p.resolve_against_outcome("do X", "totally different result", success=True)
    assert await _status(conn, pid) == "pending"
    assert st.confirmed == 0 and st.refuted == 0


async def test_ignores_other_sources(plugin):
    """The online resolver is scoped to its OWN source='action' rows — a dreamstate
    'reflective' prediction sharing the action text must be left for dreamstate (codex P1)."""
    p, conn = plugin
    pid = await _insert_pred(conn, source="reflective", label="outcome MATCH")
    st = await p.resolve_against_outcome("do X", "result MATCH", success=True)
    assert await _status(conn, pid) == "pending"      # untouched
    assert st.checked == 0


async def test_double_resolve_is_idempotent(plugin):
    """Transition guard: a second resolve of an already-confirmed prediction is a no-op —
    no double confirm, no double LTP."""
    p, conn = plugin
    eid = await conn.fetchval(
        "INSERT INTO symbol_edges (source_id, target_id, edge_type) "
        "VALUES (10, 20, 'causes') RETURNING id")
    pid = await _insert_pred(conn, edges=f"[{eid}]")
    st1 = await p.resolve_against_outcome("do X", "result MATCH", success=True)
    ltp1 = await conn.fetchval("SELECT ltp_score FROM symbol_edges WHERE id=$1", eid)
    st2 = await p.resolve_against_outcome("do X", "result MATCH", success=True)
    ltp2 = await conn.fetchval("SELECT ltp_score FROM symbol_edges WHERE id=$1", eid)
    assert st1.confirmed == 1 and st2.confirmed == 0        # second pass finds nothing pending
    assert ltp2 == ltp1 and ltp1 > 0                        # LTP applied once, not twice


async def test_temporal_edge_written_on_confirm_when_enabled(plugin):
    p, conn = plugin
    config.settings.temporal_edge_writing = True
    pid = await _insert_pred(conn, nodes="[10, 20]", outcome_node_id=20)
    await p.resolve_against_outcome("do X", "result MATCH", success=True)
    row = await conn.fetchrow(
        "SELECT source_id, target_id, metadata FROM symbol_edges "
        "WHERE edge_type='temporal_after'")
    assert row is not None
    assert row["source_id"] == 10 and row["target_id"] == 20   # seed(path[0]) → outcome
    import json
    meta = row["metadata"] if isinstance(row["metadata"], dict) else json.loads(row["metadata"])
    assert meta.get("verdict") == "confirmed"
    assert meta.get("provenance") == "prediction_resolution"


async def test_no_temporal_edge_when_flag_off(plugin):
    p, conn = plugin
    config.settings.temporal_edge_writing = False
    await _insert_pred(conn, nodes="[10, 20]", outcome_node_id=20)
    await p.resolve_against_outcome("do X", "result MATCH", success=True)
    n = await conn.fetchval("SELECT count(*) FROM symbol_edges WHERE edge_type='temporal_after'")
    assert n == 0
