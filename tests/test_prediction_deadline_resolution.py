"""Deadline-tied prediction resolution (prediction_deadline_resolution).

Real-DB test of the pressure-OUT half of the uncertainty loop: an overdue prediction (its
`expected_by` deadline passed) must become resolution-eligible on the DEADLINE, not only once it
is `grounding_lookback_hours` old by `created_at`. Without this a young-but-overdue prediction
lingers 'pending', its uncertainty concern can't discharge, and the drive saturates.

Exercises the ACTUAL ground_predictions eligibility SQL (empty LTM → no confirm/refute evidence →
the age/deadline gate decides expire-vs-stay-pending). Skips unless NMEM_SYM_TEST_DSN points at a
throwaway Postgres with pgvector (mirrors the nmem/drive_backoff real-DB convention).
"""
import os
from types import SimpleNamespace

import pytest
import pytest_asyncio

asyncpg = pytest.importorskip("asyncpg")

from nmem_sym import config                                   # noqa: E402
from nmem_sym.prediction import PredictionPlugin, PredictionConfig  # noqa: E402

_DSN = os.environ.get("NMEM_SYM_TEST_DSN")
pytestmark = [
    pytest.mark.skipif(not _DSN, reason="set NMEM_SYM_TEST_DSN to a throwaway Postgres (pgvector)"),
    pytest.mark.asyncio,
]

# Minimal schema: just the columns ground_predictions reads/writes (no symbol_nodes FK, no vector
# index) + an empty LTM so every grounding search returns no evidence.
_SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
DROP TABLE IF EXISTS symbol_predictions;
CREATE TABLE symbol_predictions (
    id                 BIGSERIAL PRIMARY KEY,
    action_description TEXT NOT NULL,
    outcome_label      TEXT NOT NULL,
    outcome_node_id    BIGINT,
    causal_chain       JSONB,
    causal_path_edges  JSONB,
    causal_path_nodes  JSONB,
    confidence         FLOAT DEFAULT 0.5,
    status             TEXT NOT NULL DEFAULT 'pending',
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    expected_by        TIMESTAMPTZ,
    resolved_at        TIMESTAMPTZ,
    confirmed_by       JSONB
);
DROP TABLE IF EXISTS nmem_long_term_memory;
CREATE TABLE nmem_long_term_memory (
    id         BIGSERIAL PRIMARY KEY,
    content    TEXT,
    embedding  vector(384),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""


@pytest_asyncio.fixture
async def plugin():
    conn = await asyncpg.connect(_DSN)
    await conn.execute(_SCHEMA)
    graph = SimpleNamespace(pool=conn,
                            embedder=SimpleNamespace(embed=lambda _t: [0.0] * 384))
    p = PredictionPlugin(graph, PredictionConfig())
    orig = config.settings.prediction_deadline_resolution
    try:
        yield p, conn
    finally:
        config.settings.prediction_deadline_resolution = orig
        await conn.execute("DROP TABLE IF EXISTS symbol_predictions; "
                           "DROP TABLE IF EXISTS nmem_long_term_memory")
        await conn.close()


async def _insert(conn, *, created_ago: str, expected_offset: str) -> int:
    return await conn.fetchval(
        f"""INSERT INTO symbol_predictions
            (action_description, outcome_label, causal_path_edges, status, created_at, expected_by)
            VALUES ('do X', 'outcome Y', '[]'::jsonb, 'pending',
                    NOW() - INTERVAL '{created_ago}', NOW() + INTERVAL '{expected_offset}')
            RETURNING id""")


async def _status(conn, pid: int) -> str:
    return await conn.fetchval("SELECT status FROM symbol_predictions WHERE id = $1", pid)


async def test_deadline_passed_expires_when_on(plugin):
    p, conn = plugin
    config.settings.prediction_deadline_resolution = True
    # young (2h old, well under the 48h TTL) but 8h past its deadline (beyond the 6h grace)
    pid = await _insert(conn, created_ago="2 hours", expected_offset="-8 hours")
    st = await p.ground_predictions(prediction_ids=[pid])
    assert await _status(conn, pid) == "expired"      # resolved on the DEADLINE, not created_at+48h
    assert st.expired == 1


async def test_deadline_passed_stays_pending_when_off(plugin):
    p, conn = plugin
    config.settings.prediction_deadline_resolution = False   # legacy: created_at-gated only
    pid = await _insert(conn, created_ago="2 hours", expected_offset="-8 hours")
    await p.ground_predictions(prediction_ids=[pid])
    assert await _status(conn, pid) == "pending"      # young → not created_at+48h eligible → lingers


async def test_future_deadline_stays_pending_when_on(plugin):
    p, conn = plugin
    config.settings.prediction_deadline_resolution = True
    # deadline still in the future → not overdue → must NOT resolve, flag on notwithstanding
    pid = await _insert(conn, created_ago="2 hours", expected_offset="6 hours")
    await p.ground_predictions(prediction_ids=[pid])
    assert await _status(conn, pid) == "pending"


async def test_within_grace_stays_pending_when_on(plugin):
    p, conn = plugin
    config.settings.prediction_deadline_resolution = True
    # only 2h past the deadline — inside the 6h grace → not yet eligible
    pid = await _insert(conn, created_ago="2 hours", expected_offset="-2 hours")
    await p.ground_predictions(prediction_ids=[pid])
    assert await _status(conn, pid) == "pending"


async def test_eligible_row_not_starved_by_older_not_yet_eligible(plugin):
    """PRED-002 batch fairness: the LIMIT-100 grounding batch must prioritise ACTUAL resolution
    eligibility, not raw age. 100 OLDER rows that are within grace (deadline passed only 2h ago,
    < 6h grace → not eligible) must NOT crowd out a newer already-eligible row (deadline passed 8h
    ago). Pre-fix the oldest-first order filled the batch with the un-resolvable rows and the
    eligible one was never checked."""
    p, conn = plugin
    config.settings.prediction_deadline_resolution = True
    for _ in range(100):                                   # older, but inside the 6h grace → NOT eligible
        await _insert(conn, created_ago="50 hours", expected_offset="-2 hours")
    eligible = await _insert(conn, created_ago="30 hours", expected_offset="-8 hours")   # past grace
    await p.ground_predictions()                           # non-targeted scheduled pass, LIMIT 100
    assert await _status(conn, eligible) == "expired"      # prioritised into the batch and resolved


async def test_old_row_with_future_deadline_stays_pending(plugin):
    """T017/PRED-002: a prediction OLDER than the created_at TTL (60h > 48h) but whose explicit
    deadline is still in the FUTURE must NOT resolve — the created_at age arm is guarded
    `expected_by IS NULL`, so a slow effect is never penalised before its own expected time.
    Pre-fix the un-guarded OR fired the age arm and this expired at 60h despite 36h remaining."""
    p, conn = plugin
    config.settings.prediction_deadline_resolution = True
    pid = await _insert(conn, created_ago="60 hours", expected_offset="36 hours")
    st = await p.ground_predictions(prediction_ids=[pid])
    assert await _status(conn, pid) == "pending"      # deadline not yet passed → stays pending
    assert st.expired == 0 and st.refuted == 0
