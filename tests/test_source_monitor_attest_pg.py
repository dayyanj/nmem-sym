"""S2b — REAL-Postgres attestation (DSN-gated).

Exercises the real FTS funnel + the author predicate (role IN assistant/proactive) + owner scoping that
fakes can't: a peer role='user' message with the exact words is INVISIBLE; another agent's row is excluded;
a proactive match is candidate_only (non-authored); a case-only difference is candidate_only; an authored
assistant verbatim match attests.

Run via the throwaway Postgres only (NEVER a real DB — this DROPs tables):
    make db-up && NMEM_SYM_TEST_DSN=postgresql://nmem:throwaway@127.0.0.1:55433/nmem_sym_test \
        .venv/bin/python -m pytest tests/test_source_monitor_attest_pg.py -q ; make db-down
"""
from __future__ import annotations

import os

import pytest

from nmem_sym import source_monitor_attest as A

DSN = os.environ.get("NMEM_SYM_TEST_DSN")
pytestmark = [pytest.mark.skipif(not DSN, reason="needs NMEM_SYM_TEST_DSN (throwaway Postgres)"),
              pytest.mark.asyncio]

OWNER = "agent-a"

_CHAT_DDL = [
    """CREATE TABLE IF NOT EXISTS chat_messages (
        id BIGSERIAL PRIMARY KEY, agent_id TEXT NOT NULL, speaker TEXT NOT NULL,
        role TEXT NOT NULL, content TEXT NOT NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT now())""",
    "CREATE INDEX IF NOT EXISTS chat_messages_fts ON chat_messages USING GIN (to_tsvector('english', content))",
]


async def _pool():
    import asyncpg
    return await asyncpg.create_pool(DSN, min_size=1, max_size=4)


async def _fresh(pool):
    async with pool.acquire() as conn:
        await conn.execute("DROP TABLE IF EXISTS chat_messages CASCADE")
        for ddl in _CHAT_DDL:
            await conn.execute(ddl)
        ids = {}
        ids["own"] = await conn.fetchval(
            "INSERT INTO chat_messages (agent_id, speaker, role, content) "
            "VALUES ($1,'u','assistant',$2) RETURNING id", OWNER, "I shipped the payment feature to staging")
        ids["case"] = await conn.fetchval(
            "INSERT INTO chat_messages (agent_id, speaker, role, content) "
            "VALUES ($1,'u','assistant',$2) RETURNING id", OWNER, "I APPLIED US POLICY to the config")
        ids["proactive"] = await conn.fetchval(
            "INSERT INTO chat_messages (agent_id, speaker, role, content) "
            "VALUES ($1,'u','proactive',$2) RETURNING id", OWNER, "peer relay: migrate the server tonight")
        ids["peer_user"] = await conn.fetchval(
            "INSERT INTO chat_messages (agent_id, speaker, role, content) "
            "VALUES ($1,'u','user',$2) RETURNING id", OWNER, "did you delete the database yesterday")
        ids["other_agent"] = await conn.fetchval(
            "INSERT INTO chat_messages (agent_id, speaker, role, content) "
            "VALUES ('other-agent','u','assistant',$1) RETURNING id",
            "I shipped the payment feature to staging")
        return ids


def _src(pool, owner=OWNER, canonical=OWNER):
    async def fetch(sql, owner_key, span, limit):
        async with pool.acquire() as conn:
            return await conn.fetch(sql, owner_key, span, limit)
    return A.AttestSource(fetch=fetch, owner_key=owner, canonical_owner=canonical)


async def test_authored_assistant_verbatim_attests():
    pool = await _pool()
    try:
        ids = await _fresh(pool)
        r = await A.attest_claim(owner=OWNER, text_span="I shipped the payment feature", source=_src(pool))
        assert r["status"] == A.ATTESTED_TEXT and r["message_id"] == ids["own"]
        assert r["recorded_message"].startswith("I shipped the payment feature")
    finally:
        await pool.close()


async def test_case_difference_is_candidate_only():
    pool = await _pool()
    try:
        await _fresh(pool)
        r = await A.attest_claim(owner=OWNER, text_span="i applied us policy", source=_src(pool))
        assert r["status"] == A.CANDIDATE_ONLY   # retrieved by FTS, but raw case-sensitive miss
    finally:
        await pool.close()


async def test_peer_user_row_is_invisible():
    pool = await _pool()
    try:
        await _fresh(pool)
        # the ONLY row containing these words is role='user' → excluded by the author predicate → no_match
        r = await A.attest_claim(owner=OWNER, text_span="delete the database", source=_src(pool))
        assert r["status"] == A.NO_MATCH
    finally:
        await pool.close()


async def test_proactive_match_is_candidate_only_non_authored():
    pool = await _pool()
    try:
        await _fresh(pool)
        r = await A.attest_claim(owner=OWNER, text_span="migrate the server", source=_src(pool))
        assert r["status"] == A.CANDIDATE_ONLY and r["reason"] == A.R_NON_AUTHORED_ROLE
    finally:
        await pool.close()


async def test_other_agent_row_excluded_by_owner_scope():
    pool = await _pool()
    try:
        await _fresh(pool)
        # scope OWNER: the matching assistant row belongs to 'other-agent' but OWNER has one too (ids['own'])
        # → attest OWNER's, never the other agent's
        r = await A.attest_claim(owner=OWNER, text_span="I shipped the payment feature", source=_src(pool))
        assert r["status"] == A.ATTESTED_TEXT
        # a span that exists ONLY under other-agent would be no_match for OWNER
        async with pool.acquire() as conn:
            await conn.execute("DELETE FROM chat_messages WHERE agent_id = $1 AND role='assistant' "
                               "AND content LIKE 'I shipped%'", OWNER)
        r2 = await A.attest_claim(owner=OWNER, text_span="I shipped the payment feature", source=_src(pool))
        assert r2["status"] == A.NO_MATCH
    finally:
        await pool.close()
