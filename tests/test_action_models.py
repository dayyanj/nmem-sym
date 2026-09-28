"""Specialized per-action-type predictors — Beta prior forecast/observe (T13x Phase-2).

Real-DB tests of the frequency model that makes the online loop fire on a low-reliability
graph: observe-always (the prior learns from every outcome), predict-when-confident (abstain
cold / on the fence), and confidence = the posterior mean (clears the store floor).

Skips unless NMEM_SYM_TEST_DSN points at a throwaway Postgres.
"""
import os

import pytest
import pytest_asyncio

asyncpg = pytest.importorskip("asyncpg")

from nmem_sym import config                                    # noqa: E402
from nmem_sym import action_models as am                       # noqa: E402

_DSN = os.environ.get("NMEM_SYM_TEST_DSN")
pytestmark = [
    pytest.mark.skipif(not _DSN, reason="set NMEM_SYM_TEST_DSN to a throwaway Postgres"),
    pytest.mark.asyncio,
]


@pytest_asyncio.fixture
async def conn():
    c = await asyncpg.connect(_DSN)
    await c.execute("DROP TABLE IF EXISTS symbol_action_priors")
    await c.execute(am.ACTION_PRIORS_SCHEMA)
    saved = (config.settings.action_prior_min_obs, config.settings.action_prior_margin)
    config.settings.action_prior_min_obs = 3
    config.settings.action_prior_margin = 0.15
    try:
        yield c
    finally:
        (config.settings.action_prior_min_obs,
         config.settings.action_prior_margin) = saved
        await c.execute("DROP TABLE IF EXISTS symbol_action_priors")
        await c.close()


async def test_cold_prior_abstains(conn):
    assert await am.forecast(conn, "tool", "web_fetch", "success") is None      # no rows yet
    await am.observe(conn, "tool", "web_fetch", "success", True)
    await am.observe(conn, "tool", "web_fetch", "success", True)
    assert await am.forecast(conn, "tool", "web_fetch", "success") is None      # n=2 < min_obs=3


async def test_predicts_success_when_confident(conn):
    for _ in range(6):
        await am.observe(conn, "tool", "web_fetch", "success", True)           # all successes
    fc = await am.forecast(conn, "tool", "web_fetch", "success")
    assert fc is not None and fc.predicted is True and fc.dim == "success"
    assert fc.confidence >= 0.6 and fc.label == "will succeed"       # clears the 0.3 store floor


async def test_predicts_failure_when_mostly_failing(conn):
    for hit in (False, False, False, False, True):
        await am.observe(conn, "tool", "flaky", "success", hit)                # 1/5 success → mean ~0.29
    fc = await am.forecast(conn, "tool", "flaky", "success")
    assert fc is not None and fc.predicted is False and fc.label == "will fail"


async def test_on_the_fence_abstains(conn):
    for hit in (True, False, True, False, True, False):            # 50/50 → |mean-0.5| < margin
        await am.observe(conn, "tool", "coin", "success", hit)
    assert await am.forecast(conn, "tool", "coin", "success") is None          # honest abstention, no vacuous guess


async def test_message_reply_dim_and_keying(conn):
    for _ in range(5):
        await am.observe(conn, "message", "person:DJ", "reply", True)
    fc = await am.forecast(conn, "message", "person:DJ", "reply")
    assert fc is not None and fc.dim == "reply" and fc.label == "will get a reply"
    # a different addressee is a different prior (keying works)
    assert await am.forecast(conn, "message", "person:Someone", "reply") is None


async def test_unrecognized_type_is_none(conn):
    assert am.dims_for("bogus") == ()
    assert await am.forecast(conn, "bogus", "k", "success") is None


# ── latency dim (continuous) ──────────────────────────────────────────────────

async def test_message_has_reply_and_latency_dims():
    assert am.dims_for("message") == ("reply", "latency")


async def test_latency_forecast_predicts_bucket(conn):
    # consistent ~2-minute replies → "within minutes", confident
    for s in (110, 120, 130, 125, 115):
        await am.observe_latency(conn, "message", "person:DJ", s)
    lf = await am.forecast_latency(conn, "message", "person:DJ")
    assert lf is not None and lf.dim == "latency"
    assert lf.bucket == "within minutes" and lf.label == "reply within minutes"
    assert lf.confidence >= 0.5 and 100 <= lf.mean <= 140


async def test_latency_bucket_boundaries():
    assert am._latency_bucket(60) == "within minutes"
    assert am._latency_bucket(1800) == "within the hour"
    assert am._latency_bucket(3600 * 5) == "within a day"
    assert am._latency_bucket(86400 * 3) == "more than a day"


async def test_latency_abstains_when_too_variable(conn):
    # wildly spread latencies → CV ≥ 1 → abstain (no vacuous timing guess)
    for s in (5, 5, 5, 6000, 6000):
        await am.observe_latency(conn, "message", "person:Chaos", s)
    assert await am.forecast_latency(conn, "message", "person:Chaos") is None


async def test_latency_cold_abstains(conn):
    await am.observe_latency(conn, "message", "person:New", 100)
    assert await am.forecast_latency(conn, "message", "person:New") is None   # n=1 < 3


# ── plugin-level: predict_online_action / resolve_against_outcome routing ──

from types import SimpleNamespace                              # noqa: E402
from nmem_sym.prediction import PredictionPlugin, PredictionConfig  # noqa: E402

_PRED_SCHEMA = """
DROP TABLE IF EXISTS symbol_predictions;
CREATE TABLE symbol_predictions (
    id BIGSERIAL PRIMARY KEY,
    action_description TEXT NOT NULL,
    outcome_label TEXT NOT NULL,
    outcome_type TEXT NOT NULL DEFAULT 'effect',
    activation_strength FLOAT, path_reliability FLOAT, confidence FLOAT,
    status TEXT NOT NULL DEFAULT 'pending', source TEXT NOT NULL DEFAULT 'deliberative',
    activation_params JSONB, expected_by TIMESTAMPTZ, resolved_at TIMESTAMPTZ,
    resolved_outcome TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""


@pytest_asyncio.fixture
async def plugin(conn):
    await conn.execute(_PRED_SCHEMA)
    p = PredictionPlugin(SimpleNamespace(pool=conn, embedder=None), PredictionConfig())
    saved = config.settings.action_specialized_models
    config.settings.action_specialized_models = True
    try:
        yield p, conn
    finally:
        config.settings.action_specialized_models = saved
        await conn.execute("DROP TABLE IF EXISTS symbol_predictions")


async def test_predict_abstains_then_stores_then_scores(plugin):
    p, conn = plugin
    act = "web_fetch: {url}"
    # cold → abstain (no row)
    assert await p.predict_online_action(act, action_type="tool", action_key="web_fetch") == 0
    assert await conn.fetchval("SELECT count(*) FROM symbol_predictions") == 0
    # build a confident 'success' prior via observe-always through resolve
    for _ in range(5):
        await p.resolve_against_outcome(act, "ok", success=True,
                                        action_type="tool", action_key="web_fetch")
    # now it predicts + stores, confidence clears the store floor
    assert await p.predict_online_action(act, action_type="tool", action_key="web_fetch") == 1
    row = await conn.fetchrow(
        "SELECT id, outcome_label, confidence, source, status "
        "FROM symbol_predictions WHERE status='pending'")
    assert row["source"] == "action" and row["outcome_label"] == "will succeed"
    assert row["confidence"] >= 0.3
    # resolve a SUCCESS → the prediction (predicted success) is confirmed
    st = await p.resolve_against_outcome(act, "ok", success=True,
                                         action_type="tool", action_key="web_fetch")
    assert st.confirmed == 1
    assert await conn.fetchval(
        "SELECT status FROM symbol_predictions WHERE id=$1", row["id"]) == "confirmed"


async def test_wrong_prediction_is_refuted(plugin):
    p, conn = plugin
    act = "deploy: prod"
    for _ in range(5):                                          # confident 'success' prior
        await p.resolve_against_outcome(act, "ok", success=True,
                                        action_type="tool", action_key="deploy")
    await p.predict_online_action(act, action_type="tool", action_key="deploy")   # predicts success
    st = await p.resolve_against_outcome(act, "boom: permission denied", success=False,  # but it FAILED
                                         action_type="tool", action_key="deploy")
    assert st.refuted == 1                                      # predicted success, got failure
    # the "why" is stored so the wake can render the reason, not a bare miss
    why = await conn.fetchval(
        "SELECT resolved_outcome FROM symbol_predictions WHERE status='refuted' "
        "ORDER BY resolved_at DESC LIMIT 1")
    assert why == "boom: permission denied"


async def test_message_predicts_both_reply_and_latency(plugin):
    p, conn = plugin
    act = "reach out to person:DJ: hi"
    # warm BOTH dims: 5 replies, each ~2 min → reply prior + latency prior mature
    for _ in range(5):
        await p.resolve_against_outcome(act, "hey", success=True,
                                        action_type="message", action_key="person:DJ",
                                        latency_s=120)
    # predict stores TWO rows — one per dim
    n = await p.predict_online_action(act, action_type="message", action_key="person:DJ")
    assert n == 2
    got = {r["outcome_label"] for r in await conn.fetch(
        "SELECT outcome_label FROM symbol_predictions WHERE status='pending'")}
    assert got == {"will get a reply", "reply within minutes"}
    # a reply in ~2 min → BOTH confirmed (replied; bucket 'within minutes' matches)
    st = await p.resolve_against_outcome(act, "hey", success=True,
                                         action_type="message", action_key="person:DJ",
                                         latency_s=125)
    assert st.confirmed == 2 and st.refuted == 0


async def test_message_reply_without_timing_leaves_latency_pending(plugin):
    p, conn = plugin
    act = "reach out to person:DJ2: hi"
    for _ in range(5):
        await p.resolve_against_outcome(act, "hey", success=True,
                                        action_type="message", action_key="person:DJ2",
                                        latency_s=120)
    await p.predict_online_action(act, action_type="message", action_key="person:DJ2")
    # reply arrived but latency unknown → reply confirmed, latency prediction LEFT PENDING
    st = await p.resolve_against_outcome(act, "hey", success=True,
                                         action_type="message", action_key="person:DJ2",
                                         latency_s=None)
    assert st.confirmed == 1                        # the reply dim only
    pend = await conn.fetchval(
        "SELECT count(*) FROM symbol_predictions WHERE status='pending' "
        "AND activation_params->>'dim'='latency'")
    assert pend == 1                                # latency stays pending (not falsely refuted)


async def test_message_no_reply_refutes_both(plugin):
    p, conn = plugin
    act = "reach out to person:Ghost: hi"
    for _ in range(5):                                  # a confident "will reply, within minutes" prior
        await p.resolve_against_outcome(act, "hey", success=True,
                                        action_type="message", action_key="person:Ghost",
                                        latency_s=120)
    await p.predict_online_action(act, action_type="message", action_key="person:Ghost")
    # this time NO reply → reply refuted (predicted reply) + latency refuted (no response to time)
    st = await p.resolve_against_outcome(act, "", success=False,
                                         action_type="message", action_key="person:Ghost",
                                         latency_s=None)
    assert st.refuted == 2 and st.confirmed == 0
