"""Source-monitoring S0/S1 — REAL-Postgres end-to-end (DSN-gated).

The fake-fetch unit tests cannot exercise what actually matters at the SQL boundary: ``to_tsvector`` /
``plainto_tsquery`` / the GIN index, owner-scoping in the WHERE clause, the author predicate
(``role IN ('assistant','proactive')`` vs a peer ``role='user'``), the episode-exclusion fields, and
the shadow-table CHECK that rejects ``supported`` at the DB. This module builds a small synthetic
occasion corpus in a THROWAWAY pgvector database and drives the real collectors + the S1 probe pipeline
against it.

Run via the throwaway Postgres only (NEVER a real DB — this DROPs tables):
    make db-up && NMEM_SYM_TEST_DSN=postgresql://nmem:throwaway@127.0.0.1:55433/nmem_sym_test \
        .venv/bin/python -m pytest tests/test_source_monitor_pg.py -q ; make db-down
"""
from __future__ import annotations

import importlib.util
import os

import pytest

from nmem_sym import source_monitor as sm
from nmem_sym.episodes import EPISODES_TABLE_SQL
from nmem_sym.interaction_events import INTERACTION_EVENTS_TABLE_SQL

DSN = os.environ.get("NMEM_SYM_TEST_DSN")
pytestmark = [pytest.mark.skipif(not DSN, reason="needs NMEM_SYM_TEST_DSN (throwaway Postgres)"),
              pytest.mark.asyncio]

# Load the harness module by path.
_spec = importlib.util.spec_from_file_location(
    "source_monitor_replay",
    os.path.join(os.path.dirname(__file__), "harness", "source_monitor_replay.py"))
R = importlib.util.module_from_spec(_spec)
import sys as _sys  # noqa: E402
_sys.modules["source_monitor_replay"] = R
_spec.loader.exec_module(R)

OWNER = "agent-a-test"

_CHAT_DDL = [
    """CREATE TABLE IF NOT EXISTS chat_messages (
        id BIGSERIAL PRIMARY KEY, agent_id TEXT NOT NULL, speaker TEXT NOT NULL,
        role TEXT NOT NULL, content TEXT NOT NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT now())""",
    "ALTER TABLE chat_messages ADD COLUMN IF NOT EXISTS turn_id TEXT",
    "ALTER TABLE chat_messages ADD COLUMN IF NOT EXISTS request_id TEXT",
    "ALTER TABLE chat_messages ADD COLUMN IF NOT EXISTS status TEXT",
    "CREATE INDEX IF NOT EXISTS chat_messages_fts ON chat_messages USING GIN (to_tsvector('english', content))",
]


async def _fresh_corpus(pool):
    """DROP + recreate the occasion tables and insert a synthetic corpus. Returns the inserted ids."""
    async with pool.acquire() as conn:
        await conn.execute("DROP TABLE IF EXISTS chat_messages, symbol_episodes, "
                           "symbol_interaction_events, symbol_source_monitor_shadow CASCADE")
        for ddl in _CHAT_DDL:
            await conn.execute(ddl)
        await conn.execute(EPISODES_TABLE_SQL)
        await conn.execute(INTERACTION_EVENTS_TABLE_SQL)
        await conn.execute(sm.SOURCE_MONITOR_SHADOW_SCHEMA)

        ids = {}
        ids["own_assistant"] = await conn.fetchval(
            "INSERT INTO chat_messages (agent_id, speaker, role, content, turn_id) "
            "VALUES ($1,$2,'assistant',$3,'t1') RETURNING id",
            OWNER, "owner-1", "I fixed the authentication bug in the login flow")
        ids["own_proactive"] = await conn.fetchval(
            "INSERT INTO chat_messages (agent_id, speaker, role, content) "
            "VALUES ($1,$2,'proactive',$3) RETURNING id",
            OWNER, "owner-1", "I deployed the payment service to staging earlier")
        # a PEER turn (role='user') with overlapping words — must NOT count as the owner's utterance
        ids["peer_user"] = await conn.fetchval(
            "INSERT INTO chat_messages (agent_id, speaker, role, content) "
            "VALUES ($1,$2,'user',$3) RETURNING id",
            OWNER, "owner-1", "Bob fixed the authentication bug, right?")
        # a DIFFERENT agent's assistant turn — must NOT be returned under OWNER
        ids["other_agent"] = await conn.fetchval(
            "INSERT INTO chat_messages (agent_id, speaker, role, content) "
            "VALUES ('other-agent',$1,'assistant',$2) RETURNING id",
            "owner-1", "I fixed the authentication bug in a totally separate project")

        ids["ep_success"] = await conn.fetchval(
            "INSERT INTO symbol_episodes (proposal_id, status, action_type, actual_outcome, "
            "outcome_status, owner_agent) VALUES ('p1','success','refactor',$1,'success',$2) RETURNING id",
            "refactored the billing module into clean services", OWNER)
        ids["ep_blocked"] = await conn.fetchval(
            "INSERT INTO symbol_episodes (proposal_id, status, action_type, actual_outcome, "
            "outcome_status, block_kind, owner_agent) "
            "VALUES ('p2','success','deploy',$1,'blocked','governance',$2) RETURNING id",
            "deploy nginx config to production", OWNER)

        # a DIFFERENT agent's episode with overlapping words — owner-scoping must exclude it under OWNER
        ids["ep_other"] = await conn.fetchval(
            "INSERT INTO symbol_episodes (proposal_id, status, action_type, actual_outcome, "
            "outcome_status, owner_agent) VALUES ('p9','success','refactor',$1,'success','other-agent') "
            "RETURNING id",
            "refactored the billing module elsewhere")

        ids["iev"] = await conn.fetchval(
            "INSERT INTO symbol_interaction_events (event_id, owner_agent, counterpart_ref, "
            "counterpart_type, role, outcome, domain) "
            "VALUES ('e1',$1,'peer-b','agent','actor',$2,'infra') RETURNING id",
            OWNER, "delegated and the peer completed the server migration")
        return ids


def _manifest(owner=OWNER):
    return R.Manifest(cutoff="2026-10-13T00:00:00Z", owner=owner,
                      snapshot_ref="synthetic-corpus", embedding_version="test")


def _readers(pool, owner=OWNER):
    src = R._readers(pool, _manifest(owner))
    return {"chat": src[0], "episodes": src[1], "interactions": src[2]}


async def _pool():
    import asyncpg
    return await asyncpg.create_pool(DSN, min_size=1, max_size=4)


async def test_author_predicate_and_owner_scoping_real_fts():
    pool = await _pool()
    try:
        ids = await _fresh_corpus(pool)
        rd = _readers(pool)
        ev = await sm.collect_evidence(owner=OWNER, claim="I fixed the authentication bug",
                                       chat=rd["chat"], episodes=rd["episodes"], interactions=rd["interactions"])
        assert ev.status == sm.CANDIDATE_ONLY
        got = {(c.table, c.row_id) for c in ev.candidates}
        assert ("chat_messages", ids["own_assistant"]) in got          # own assistant turn retrieved
        assert ("chat_messages", ids["peer_user"]) not in got          # peer role='user' excluded
        assert ("chat_messages", ids["other_agent"]) not in got        # other agent excluded
    finally:
        await pool.close()


async def test_no_claim_ever_supported_real_fts():
    pool = await _pool()
    try:
        await _fresh_corpus(pool)
        rd = _readers(pool)
        claims = [
            "I fixed the authentication bug in the login flow",      # verbatim own
            "Bob fixed the authentication bug",                      # wrong-speaker
            "I did not fix the authentication bug",                  # negation
            "I deployed nginx config to production",                 # blocked episode, claimed completed
            "I completed the server migration myself",               # interaction (actor=delegator)
        ]
        for claim in claims:
            ev = await sm.collect_evidence(owner=OWNER, claim=claim, chat=rd["chat"],
                                           episodes=rd["episodes"], interactions=rd["interactions"])
            out = sm.estimate(claim, ev)
            assert out.evidence.status != sm.SUPPORTED
            assert out.evidence.status in sm._S0_EMITTABLE
    finally:
        await pool.close()


async def test_blocked_episode_is_candidate_with_rejection():
    pool = await _pool()
    try:
        ids = await _fresh_corpus(pool)
        rd = _readers(pool)
        ev = await sm.collect_evidence(owner=OWNER, claim="deploy nginx config to production",
                                       episodes=rd["episodes"])
        assert ev.status == sm.CANDIDATE_ONLY
        blocked = [c for c in ev.candidates if c.row_id == ids["ep_blocked"]]
        assert blocked and blocked[0].rejection == sm.REJ_BLOCKED
    finally:
        await pool.close()


async def test_owner_scoping_other_agent_not_returned():
    pool = await _pool()
    try:
        ids = await _fresh_corpus(pool)
        rd = _readers(pool)
        ev = await sm.collect_evidence(owner=OWNER, claim="totally separate project", chat=rd["chat"])
        # the only chat row containing those words belongs to 'other-agent' → not retrieved for OWNER
        assert ev.status == sm.NO_MATCH
        # and the foreign-owner EPISODE must not surface under OWNER either (owner-scoping on episodes)
        ev2 = await sm.collect_evidence(owner=OWNER, claim="refactored the billing module elsewhere",
                                        episodes=rd["episodes"])
        got = {c.row_id for c in ev2.candidates}
        assert ids["ep_other"] not in got
    finally:
        await pool.close()


async def test_engagement_leg_retrieved_and_role_not_self():
    pool = await _pool()
    try:
        ids = await _fresh_corpus(pool)
        rd = _readers(pool)
        ev = await sm.collect_evidence(owner=OWNER, claim="the peer completed the server migration",
                                       interactions=rd["interactions"])
        assert ev.status == sm.CANDIDATE_ONLY
        iev = [c for c in ev.candidates if c.table == "symbol_interaction_events"]
        assert iev and iev[0].row_id == ids["iev"] and iev[0].rejection == sm.REJ_ROLE_NOT_SELF
    finally:
        await pool.close()


async def test_proactive_turn_counts_as_own_utterance():
    pool = await _pool()
    try:
        ids = await _fresh_corpus(pool)
        rd = _readers(pool)
        ev = await sm.collect_evidence(owner=OWNER, claim="deployed the payment service to staging",
                                       chat=rd["chat"])
        got = {c.row_id for c in ev.candidates}
        assert ids["own_proactive"] in got     # role='proactive' is an own-authored turn
    finally:
        await pool.close()


async def test_s1_full_pipeline_report():
    pool = await _pool()
    try:
        await _fresh_corpus(pool)
    finally:
        await pool.close()
    # cutoff must be AFTER the synthetic rows' insert time (NOW()) so they enter the probe set — the
    # cutoff is applied as an upper bound on frozen material.
    manifest = R.Manifest(cutoff="2099-01-01T00:00:00Z", owner=OWNER,
                          snapshot_ref="synthetic-corpus", embedding_version="test",
                          config={"flag": "shadow"})
    rep = await R.run_s1(DSN, manifest, limit=50)
    assert rep.false_authorisations == 0                 # the invariant, against real SQL
    assert rep.own_occasion_events > 0
    assert rep.own_occasion_retrieval_hits > 0           # verbatim own claims retrieve themselves
    assert rep.attribution_abstention == 1.0
    assert sm.SUPPORTED not in rep.status_counts


async def test_check_constraint_rejects_supported_at_db():
    import asyncpg
    pool = await _pool()
    try:
        await _fresh_corpus(pool)
        async with pool.acquire() as conn:
            with pytest.raises(asyncpg.exceptions.CheckViolationError):
                await conn.execute(
                    "INSERT INTO symbol_source_monitor_shadow (owner_agent, evidence_status) "
                    "VALUES ($1,'supported')", OWNER)
    finally:
        await pool.close()


async def test_record_shadow_writes_hashed_candidate_only():
    pool = await _pool()
    try:
        await _fresh_corpus(pool)
        ev = sm.EvidenceStatus(sm.CANDIDATE_ONLY,
                               (sm.Candidate("symbol_episodes", 5, None, {}, sm.REJ_BLOCKED),),
                               {"sources_queried": ["action"]}, "overlap")
        await sm.record_source_monitor_shadow(pool, OWNER, "I fixed the authentication bug", ev)
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT owner_agent, claim_hash, evidence_status FROM symbol_source_monitor_shadow "
                "WHERE owner_agent=$1 ORDER BY id DESC LIMIT 1", OWNER)
        assert row["evidence_status"] == sm.CANDIDATE_ONLY
        assert row["claim_hash"] == sm._claim_hash("I fixed the authentication bug")
        assert "authentication" not in row["claim_hash"]     # content hashed, not stored verbatim
    finally:
        await pool.close()
