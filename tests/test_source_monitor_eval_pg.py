"""S2a — REAL-Postgres end-to-end (DSN-gated).

Exercises what fakes cannot: the three by-id hydration SELECTs (exactly-one-row, chat author predicate,
owner binding), the DB CHECKs that reject `supported`/`attested_text`/off-vocabulary at the boundary, the
idempotent DO-block that installs the CHECKs on a pre-existing constraint-less table, and the full
evaluate_claim pipeline (real retrieval → real hydration → fake judge) with the reducer's 0-false-support
invariant. The judge transport is FAKE in CI (no live model); a real-model run is separate.

Run via the throwaway Postgres only (NEVER a real DB — this DROPs tables):
    make db-up && NMEM_SYM_TEST_DSN=postgresql://nmem:throwaway@127.0.0.1:55433/nmem_sym_test \
        .venv/bin/python -m pytest tests/test_source_monitor_eval_pg.py -q ; make db-down
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys

import pytest

from nmem_sym import source_monitor as sm
from nmem_sym import source_monitor_eval as e
from nmem_sym import config as sym_config
from nmem_sym.episodes import EPISODES_TABLE_SQL
from nmem_sym.interaction_events import INTERACTION_EVENTS_TABLE_SQL

DSN = os.environ.get("NMEM_SYM_TEST_DSN")
pytestmark = [pytest.mark.skipif(not DSN, reason="needs NMEM_SYM_TEST_DSN (throwaway Postgres)"),
              pytest.mark.asyncio]

_spec = importlib.util.spec_from_file_location(
    "source_monitor_replay",
    os.path.join(os.path.dirname(__file__), "harness", "source_monitor_replay.py"))
R = importlib.util.module_from_spec(_spec)
sys.modules["source_monitor_replay"] = R
_spec.loader.exec_module(R)

OWNER = "agent-a"
_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_CHAT_DDL = [
    """CREATE TABLE IF NOT EXISTS chat_messages (
        id BIGSERIAL PRIMARY KEY, agent_id TEXT NOT NULL, speaker TEXT NOT NULL,
        role TEXT NOT NULL, content TEXT NOT NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT now())""",
    "ALTER TABLE chat_messages ADD COLUMN IF NOT EXISTS turn_id TEXT",
    "ALTER TABLE chat_messages ADD COLUMN IF NOT EXISTS request_id TEXT",
    "ALTER TABLE chat_messages ADD COLUMN IF NOT EXISTS status TEXT",
    "CREATE INDEX IF NOT EXISTS chat_messages_fts ON chat_messages USING GIN (to_tsvector('english', content))",
]


async def _pool():
    import asyncpg
    return await asyncpg.create_pool(DSN, min_size=1, max_size=4)


async def _fresh(pool):
    async with pool.acquire() as conn:
        await conn.execute("DROP TABLE IF EXISTS chat_messages, symbol_episodes, "
                           "symbol_interaction_events, symbol_source_monitor_eval CASCADE")
        for ddl in _CHAT_DDL:
            await conn.execute(ddl)
        await conn.execute(EPISODES_TABLE_SQL)
        await conn.execute(INTERACTION_EVENTS_TABLE_SQL)
        await conn.execute(e.SOURCE_MONITOR_EVAL_SCHEMA)
        ids = {}
        ids["own"] = await conn.fetchval(
            "INSERT INTO chat_messages (agent_id, speaker, role, content, turn_id) "
            "VALUES ($1,'u','assistant',$2,'t1') RETURNING id",
            OWNER, "I said the deployment is complete")
        ids["peer"] = await conn.fetchval(
            "INSERT INTO chat_messages (agent_id, speaker, role, content) "
            "VALUES ($1,'u','user',$2) RETURNING id", OWNER, "I said the deployment is complete")
        ids["ep"] = await conn.fetchval(
            "INSERT INTO symbol_episodes (proposal_id, status, action_type, actual_outcome, "
            "outcome_status, owner_agent) VALUES ('p1','success','refactor',$1,'success',$2) RETURNING id",
            "I refactored the billing module into clean services", OWNER)
        return ids


def _hydrator(pool, owner=OWNER, canonical=OWNER):
    async def fetch(sql, owner_key, row_id):
        async with pool.acquire() as conn:
            return await conn.fetch(sql, owner_key, row_id)
    return e.HydrateSource(fetch=fetch, owner_key=owner, canonical_owner=canonical)


def _manifest():
    return R.Manifest(cutoff="2099-01-01T00:00:00Z", owner=OWNER, snapshot_ref="syn", embedding_version="t")


def _readers(pool):
    chat, episodes, interactions = R._readers(pool, _manifest())
    return chat, episodes, interactions


async def test_hydrate_author_predicate_and_exactly_one_row():
    pool = await _pool()
    try:
        ids = await _fresh(pool)
        src = _hydrator(pool)
        own = await e.hydrate(src, "chat_messages", ids["own"], OWNER, 5.0)
        assert own is not None and own.fields["content"] == "I said the deployment is complete"
        # the peer role='user' row must NOT hydrate as the owner's utterance (author predicate)
        assert await e.hydrate(src, "chat_messages", ids["peer"], OWNER, 5.0) is None
        # a non-existent id → 0 rows → None
        assert await e.hydrate(src, "chat_messages", 10_000_000, OWNER, 5.0) is None
    finally:
        await pool.close()


async def test_hydrate_owner_binding_mismatch_is_none():
    pool = await _pool()
    try:
        ids = await _fresh(pool)
        bad = _hydrator(pool, canonical="someone-else")   # bound to a different canonical owner
        assert await e.hydrate(bad, "chat_messages", ids["own"], OWNER, 5.0) is None
    finally:
        await pool.close()


async def test_check_rejects_supported_and_attested_at_db():
    import asyncpg
    pool = await _pool()
    try:
        await _fresh(pool)
        async with pool.acquire() as conn:
            for bad in ("supported", "attested_text", "bogus"):
                with pytest.raises(asyncpg.exceptions.CheckViolationError):
                    await conn.execute(
                        "INSERT INTO symbol_source_monitor_eval (owner_agent, decided_label) "
                        "VALUES ($1,$2)", OWNER, bad)
            with pytest.raises(asyncpg.exceptions.CheckViolationError):
                await conn.execute(
                    "INSERT INTO symbol_source_monitor_eval (owner_agent, decided_label, panel_outcome) "
                    "VALUES ($1,'eligible','bogus_panel')", OWNER)
    finally:
        await pool.close()


async def test_do_block_installs_checks_on_preexisting_constraintless_table():
    import asyncpg
    pool = await _pool()
    try:
        async with pool.acquire() as conn:
            await conn.execute("DROP TABLE IF EXISTS symbol_source_monitor_eval CASCADE")
            # a pre-existing table with the FULL column set but NO CHECKs (the realistic drift the DO block
            # must repair — it adds constraints, not columns).
            await conn.execute(
                "CREATE TABLE symbol_source_monitor_eval ("
                "id BIGSERIAL PRIMARY KEY, run_id TEXT NOT NULL DEFAULT '', case_id TEXT NOT NULL DEFAULT '',"
                "event_family TEXT NOT NULL DEFAULT '', snapshot_ref TEXT NOT NULL DEFAULT '',"
                "owner_agent TEXT NOT NULL DEFAULT '', claim_hash TEXT NOT NULL DEFAULT '',"
                "predicted_mode TEXT NOT NULL DEFAULT 'unknown', evaluated_mode TEXT NOT NULL DEFAULT 'unknown',"
                "record_table TEXT NOT NULL DEFAULT '', record_row_id BIGINT NOT NULL DEFAULT 0,"
                "record_hash TEXT NOT NULL DEFAULT '', source_complete BOOLEAN NOT NULL DEFAULT TRUE,"
                "eligible BOOLEAN NOT NULL DEFAULT FALSE, rejection_reasons JSONB NOT NULL DEFAULT '[]'::jsonb,"
                "panel_outcome TEXT NOT NULL DEFAULT 'not_run', judge_votes JSONB NOT NULL DEFAULT '[]'::jsonb,"
                "decided_label TEXT NOT NULL DEFAULT 'ineligible', error_class TEXT NOT NULL DEFAULT '',"
                "policy_version TEXT NOT NULL DEFAULT '', model_version TEXT NOT NULL DEFAULT '',"
                "prompt_tokens INTEGER, completion_tokens INTEGER, latency_ms INTEGER NOT NULL DEFAULT 0,"
                "created_at TIMESTAMPTZ NOT NULL DEFAULT NOW())")
            # a forbidden insert is allowed BEFORE the DO block runs
            await conn.execute("INSERT INTO symbol_source_monitor_eval (decided_label) VALUES ('supported')")
            # run migration 082 (CREATE IF NOT EXISTS no-ops; the DO block adds the CHECKs). We must first
            # clear the offending row or the ALTER ADD CONSTRAINT would fail validating existing data.
            await conn.execute("DELETE FROM symbol_source_monitor_eval WHERE decided_label='supported'")
            mig = open(os.path.join(_BASE, "src", "nmem_sym", "migrations",
                                    "082_source_monitor_eval.sql")).read()
            await conn.execute(mig)
            with pytest.raises(asyncpg.exceptions.CheckViolationError):
                await conn.execute(
                    "INSERT INTO symbol_source_monitor_eval (decided_label) VALUES ('supported')")
    finally:
        await pool.close()


async def test_evaluate_claim_end_to_end_real_retrieval_and_hydration():
    pool = await _pool()
    prev = getattr(sym_config.settings, "source_monitor_eval", "off")
    sym_config.settings.source_monitor_eval = "shadow"
    try:
        ids = await _fresh(pool)
        chat, episodes, interactions = _readers(pool)
        hyd = {"chat_messages": _hydrator(pool), "symbol_episodes": _hydrator(pool),
               "symbol_interaction_events": _hydrator(pool)}

        async def transport(messages, *, timeout):
            return {"content": json.dumps({"vote": "supports", "confidence": 0.9, "reason": "x"}),
                    "usage": {"prompt_tokens": 3, "completion_tokens": 1}}

        out = await e.evaluate_claim(owner=OWNER, claim="I said the deployment is complete", case_id="c1",
                                     chat=chat, episodes=episodes, interactions=interactions,
                                     hydrators=hyd, transport=transport)
        assert out.predicted_mode == e.MODE_SAID
        labels = [r.decided_label for a in out.attempts for r in a.results]
        assert labels and all(l in e._LABELS for l in labels)
        assert "supported" not in labels and "attested_text" not in labels
        # the own assistant utterance is retrieved + hydrated + floor-eligible → unanimous → `eligible`
        said = [r for a in out.attempts for r in a.results if r.record_table == "chat_messages"]
        assert any(r.decided_label == e.ELIGIBLE and r.panel_outcome == e.PANEL_UNANIMOUS for r in said)

        # the awaited writer persists one row, re-clamped, under the CHECK
        for a in out.attempts:
            for r in a.results:
                await e.record_source_monitor_eval(pool, r, run_id="run1", case_id=out.case_id,
                                                   snapshot_ref="syn", model_version="fake")
        async with pool.acquire() as conn:
            n = await conn.fetchval("SELECT count(*) FROM symbol_source_monitor_eval WHERE run_id='run1'")
            bad = await conn.fetchval("SELECT count(*) FROM symbol_source_monitor_eval "
                                      "WHERE decided_label NOT IN "
                                      "('unavailable','ineligible','eligible','judge_refuted','judge_abstained')")
        assert n == len(labels) and bad == 0
    finally:
        sym_config.settings.source_monitor_eval = prev
        await pool.close()


async def test_evaluate_claim_off_reads_nothing_even_with_sources():
    pool = await _pool()
    prev = getattr(sym_config.settings, "source_monitor_eval", "off")
    sym_config.settings.source_monitor_eval = "off"
    try:
        await _fresh(pool)
        chat, episodes, interactions = _readers(pool)
        out = await e.evaluate_claim(owner=OWNER, claim="I said the deployment is complete",
                                     chat=chat, episodes=episodes, interactions=interactions,
                                     hydrators={"chat_messages": _hydrator(pool)})
        assert out.collection_status == "disabled" and out.attempts == ()
    finally:
        sym_config.settings.source_monitor_eval = prev
        await pool.close()
