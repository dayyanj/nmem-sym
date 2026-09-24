"""T047 — record_surfacing_outcome must persist a goal-LESS (chat) grade.

A chat turn passes no goal_id. The old SQL did `jsonb_set(metadata, '{goal_id}', to_jsonb($5::bigint))`
which, with $5 NULL, evaluates to SQL NULL and violates the ledger's `metadata NOT NULL` constraint —
the bridge swallowed the error, so EVERY chat row stayed ungraded (codex caught this; an AsyncMock
unit test could not). This exercises the real SQL.
"""
import os
from types import SimpleNamespace

import pytest

_DSN = os.environ.get("NMEM_SYM_TEST_DSN")
pytestmark = [
    pytest.mark.skipif(not _DSN, reason="set NMEM_SYM_TEST_DSN to a throwaway Postgres"),
    pytest.mark.asyncio,
]

_LEDGER = """
DROP TABLE IF EXISTS symbol_surfacing_ledger CASCADE;
CREATE TABLE symbol_surfacing_ledger (
    id BIGSERIAL PRIMARY KEY, turn_id TEXT NOT NULL, agent_id TEXT NOT NULL DEFAULT '',
    surfaced_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), surface_kind TEXT NOT NULL,
    hypothesis_ids JSONB NOT NULL DEFAULT '[]'::jsonb, edge_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    node_ids JSONB NOT NULL DEFAULT '[]'::jsonb, rank_scores JSONB NOT NULL DEFAULT '{}'::jsonb,
    used_ids JSONB NOT NULL DEFAULT '[]'::jsonb, produced_answer TEXT NOT NULL DEFAULT '',
    outcome FLOAT, outcome_source TEXT, credited_at TIMESTAMPTZ,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb);
"""


async def _bridge_and_conn():
    import asyncpg
    from nmem_sym import config
    from nmem_sym.bridge import SymbolBridge
    config.settings.surfacing_ledger_enabled = True
    conn = await asyncpg.connect(_DSN)
    await conn.execute(_LEDGER)
    bridge = SymbolBridge.__new__(SymbolBridge)      # bypass __init__; record_surfacing_outcome only needs _graph.pool
    bridge._graph = SimpleNamespace(pool=conn)
    return bridge, conn


async def _seed(conn, turn_id):
    await conn.execute(
        "INSERT INTO symbol_surfacing_ledger (turn_id, surface_kind, metadata) "
        "VALUES ($1, 'hypothesis', '{}'::jsonb)", turn_id)


async def test_goal_less_chat_grade_persists():
    import json
    bridge, conn = await _bridge_and_conn()
    try:
        await _seed(conn, "chat-turn-1")
        n = await bridge.record_surfacing_outcome(
            turn_id="chat-turn-1", goal_id=None, outcome=0.5, source="chat", produced_answer="the answer")
        assert n == 1                                    # the row WAS stamped (no NOT-NULL violation)
        row = await conn.fetchrow(
            "SELECT outcome, outcome_source, produced_answer, metadata "
            "FROM symbol_surfacing_ledger WHERE turn_id='chat-turn-1'")
        assert row["outcome"] == 0.5
        assert row["outcome_source"] == "chat"
        assert row["produced_answer"] == "the answer"
        assert json.loads(row["metadata"]) == {}         # metadata intact, no goal_id key for a chat turn
    finally:
        await conn.execute("DROP TABLE IF EXISTS symbol_surfacing_ledger CASCADE")
        await conn.close()


async def test_goal_backed_grade_still_stamps_goal_id():
    import json
    bridge, conn = await _bridge_and_conn()
    try:
        await _seed(conn, "goal-turn-1")
        await bridge.record_surfacing_outcome(
            turn_id="goal-turn-1", goal_id=42, outcome=1.0, source="goal", produced_answer="note")
        meta = await conn.fetchval(
            "SELECT metadata FROM symbol_surfacing_ledger WHERE turn_id='goal-turn-1'")
        assert json.loads(meta)["goal_id"] == 42          # goal path unchanged
    finally:
        await conn.execute("DROP TABLE IF EXISTS symbol_surfacing_ledger CASCADE")
        await conn.close()
