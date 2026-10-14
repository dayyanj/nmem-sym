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
    # the PRODUCTION lookup index — the requester-scope WHERE (agent_id, speaker, …) rides it
    "CREATE INDEX IF NOT EXISTS chat_messages_lookup ON chat_messages (agent_id, speaker, id DESC)",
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


# The fixture's OWNER rows are all stored with speaker='u', so the in-scope requester is 'u'.
WHO = "u"


def _src(pool, owner=OWNER, canonical=OWNER):
    async def fetch(sql, owner_key, requester, span, limit):
        async with pool.acquire() as conn:
            return await conn.fetch(sql, owner_key, requester, span, limit)
    return A.AttestSource(fetch=fetch, owner_key=owner, canonical_owner=canonical)


async def test_authored_assistant_verbatim_attests():
    pool = await _pool()
    try:
        ids = await _fresh(pool)
        r = await A.attest_claim(owner=OWNER, text_span="I shipped the payment feature", source=_src(pool), requester=WHO)
        assert r["status"] == A.ATTESTED_TEXT and r["message_id"] == ids["own"]
        assert r["recorded_message"].startswith("I shipped the payment feature")
    finally:
        await pool.close()


async def test_case_difference_is_candidate_only():
    pool = await _pool()
    try:
        await _fresh(pool)
        r = await A.attest_claim(owner=OWNER, text_span="i applied us policy", source=_src(pool), requester=WHO)
        assert r["status"] == A.CANDIDATE_ONLY   # retrieved by FTS, but raw case-sensitive miss
    finally:
        await pool.close()


async def test_peer_user_row_is_invisible():
    pool = await _pool()
    try:
        await _fresh(pool)
        # the ONLY row containing these words is role='user' → excluded by the author predicate → no_match
        r = await A.attest_claim(owner=OWNER, text_span="delete the database", source=_src(pool), requester=WHO)
        assert r["status"] == A.NO_MATCH
    finally:
        await pool.close()


async def test_proactive_match_is_candidate_only_non_authored():
    pool = await _pool()
    try:
        await _fresh(pool)
        r = await A.attest_claim(owner=OWNER, text_span="migrate the server", source=_src(pool), requester=WHO)
        assert r["status"] == A.CANDIDATE_ONLY and r["reason"] == A.R_NON_AUTHORED_ROLE
    finally:
        await pool.close()


async def test_other_agent_row_excluded_by_owner_scope():
    pool = await _pool()
    try:
        await _fresh(pool)
        # scope OWNER: the matching assistant row belongs to 'other-agent' but OWNER has one too (ids['own'])
        # → attest OWNER's, never the other agent's
        r = await A.attest_claim(owner=OWNER, text_span="I shipped the payment feature", source=_src(pool), requester=WHO)
        assert r["status"] == A.ATTESTED_TEXT
        # a span that exists ONLY under other-agent would be no_match for OWNER
        async with pool.acquire() as conn:
            await conn.execute("DELETE FROM chat_messages WHERE agent_id = $1 AND role='assistant' "
                               "AND content LIKE 'I shipped%'", OWNER)
        r2 = await A.attest_claim(owner=OWNER, text_span="I shipped the payment feature", source=_src(pool), requester=WHO)
        assert r2["status"] == A.NO_MATCH
    finally:
        await pool.close()


async def _bare(pool):
    """Empty chat_messages with the production indexes — for the paired-DB invisibility test."""
    async with pool.acquire() as conn:
        await conn.execute("DROP TABLE IF EXISTS chat_messages CASCADE")
        for ddl in _CHAT_DDL:
            await conn.execute(ddl)


async def test_invisibility_other_speaker_rows_do_not_change_payload():
    """Codex acceptance criterion: for fixed requester + query + VISIBLE rows, adding other-speaker
    (hidden) rows at ANY rank — above, tied, below the cutoff, beyond LIMIT, and a budget-failing one —
    must not change the returned payload. Visible ids are frozen (inserted first); only hidden rows vary."""
    pool = await _pool()
    try:
        await _bare(pool)
        async with pool.acquire() as conn:
            # VISIBLE (speaker='u'): one exact match + one FTS-overlapping near-miss. ids frozen here.
            vid = await conn.fetchval(
                "INSERT INTO chat_messages (agent_id, speaker, role, content) "
                "VALUES ($1,'u','assistant',$2) RETURNING id", OWNER, "I shipped the payment feature to staging")
            await conn.execute(
                "INSERT INTO chat_messages (agent_id, speaker, role, content) "
                "VALUES ($1,'u','assistant',$2)", OWNER, "notes about the payment feature rollout plan")
        span = "I shipped the payment feature"
        base = await A.attest_claim(owner=OWNER, text_span=span, source=_src(pool), requester=WHO, limit=5)
        assert base["status"] == A.ATTESTED_TEXT and base["message_id"] == vid
        assert base["other_matches_in_fetched_candidates"] == 0

        # HIDDEN (speaker='eve'): exact matches that would out-rank/tie/displace, several beyond LIMIT, and
        # a budget-failing giant — all must be structurally invisible to requester 'u'.
        async with pool.acquire() as conn:
            for i in range(8):
                await conn.execute(
                    "INSERT INTO chat_messages (agent_id, speaker, role, content) "
                    "VALUES ($1,'eve','assistant',$2)", OWNER,
                    "I shipped the payment feature " + ("to prod " * (i + 1)))
            await conn.execute(                              # a budget-failing hidden giant
                "INSERT INTO chat_messages (agent_id, speaker, role, content) "
                "VALUES ($1,'eve','assistant',$2)", OWNER,
                "I shipped the payment feature " + ("x" * (A._MAX_CONTENT + 200)))
        withH = await A.attest_claim(owner=OWNER, text_span=span, source=_src(pool), requester=WHO, limit=5)
        assert withH == base                                 # whole-dict identical — nothing leaked

        # limit=1 stress: a hidden row can't steal the single slot from the visible match
        lim1 = await A.attest_claim(owner=OWNER, text_span=span, source=_src(pool), requester=WHO, limit=1)
        assert lim1["status"] == A.ATTESTED_TEXT and lim1["message_id"] == vid

        # a span ONLY hidden rows contain → no_match for 'u' (indistinguishable from never-said)
        async with pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO chat_messages (agent_id, speaker, role, content) "
                "VALUES ($1,'eve','assistant',$2)", OWNER, "the recovery phrase is amber orchard velvet canyon")
        r = await A.attest_claim(owner=OWNER, text_span="the recovery phrase is amber orchard velvet canyon",
                                 source=_src(pool), requester=WHO)
        assert r["status"] == A.NO_MATCH and r["reason"] == A.R_NO_MATCH
    finally:
        await pool.close()
