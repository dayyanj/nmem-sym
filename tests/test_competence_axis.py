"""Real-DB tests for the Phase-3 competence projection consumer (nmem_sym/competence_axis.py).

Proves (not just exercises): a clean completed run RECOVERS the coarse + scoped EWMA; an
agent_attributed error DENTS it; a provider-fault / wall / budget run records NOTHING (the T006
guarantee — a false failure can never pin competence low); the coarse and scoped destinations fold
from the SAME sample under SEPARATE receipts; a replayed event is a DUPLICATE with no second sample;
and a flag-on clean-success sample produces the SAME coarse-row mutation the legacy writer does.
Skips unless NMEM_SYM_TEST_DSN points at a throwaway Postgres (and nmem core is importable)."""
import os
from datetime import datetime, timezone

import pytest
import pytest_asyncio

asyncpg = pytest.importorskip("asyncpg")
pytest.importorskip("nmem.spine")           # core must be installed; else skip (don't fail collection)
pytest.importorskip("nmem_sym.competence_axis")

from nmem_sym import config  # noqa: E402
from nmem_sym.capability import SELF_CAPABILITY_SCOPED_TABLE_SQL, SELF_CAPABILITY_TABLE_SQL  # noqa: E402
from nmem_sym.competence_axis import apply_competence_evidence, ensure_competence_schema  # noqa: E402

_DSN = os.environ.get("NMEM_SYM_TEST_DSN")
pytestmark = [
    pytest.mark.skipif(not _DSN, reason="set NMEM_SYM_TEST_DSN to a throwaway Postgres"),
    pytest.mark.asyncio,
]

_T0 = datetime(2026, 10, 1, 12, 0, 0, tzinfo=timezone.utc)
_AGENT = "agent:agent_m"
_CAP = "pursue_knowledge"
_NODE = 4242


def _wire(outcome_class, *, attribution="unknown", children=None, event_id="ev1",
          owner=_AGENT, subtype=None, created_at=_T0):
    w = {
        "schema_version": 1, "subject_kind": "run", "event_id": event_id, "owner_scope": owner,
        "outcome_class": outcome_class, "attribution": attribution,
        "child_class_counts": {} if children is None else children,
        "created_at": created_at.isoformat(),
    }
    if outcome_class == "error":
        w["error_subtype"] = subtype or "execution_fault"
    return w


_SUCCESS = dict(outcome_class="success_no_deliverable", children={"success_no_deliverable": 2})
_AGENT_ERR = dict(outcome_class="error", attribution="agent", subtype="invalid_arguments",
                  children={"error": 1})


async def _reset(conn):
    await conn.execute("DROP TABLE IF EXISTS spine_receipts; DROP TABLE IF EXISTS spine_outbox; "
                       "DROP TABLE IF EXISTS self_capability_stats; "
                       "DROP TABLE IF EXISTS self_capability_scoped")


@pytest_asyncio.fixture
async def pool():
    p = await asyncpg.create_pool(_DSN, min_size=2, max_size=8)
    async with p.acquire() as c:
        await _reset(c)
    await ensure_competence_schema(p)
    try:
        yield p
    finally:
        async with p.acquire() as c:
            await _reset(c)
        await p.close()


async def _coarse(pool, cap=_CAP, agent=_AGENT):
    async with pool.acquire() as c:
        return await c.fetchrow(
            "SELECT success_count, failure_count, sample_size, mean_task_success "
            "FROM self_capability_stats WHERE agent_id=$1 AND capability=$2", agent, cap)


async def _scoped(pool, node=_NODE, agent=_AGENT):
    async with pool.acquire() as c:
        return await c.fetchrow(
            "SELECT success_count, failure_count, sample_size, sum_task_success "
            "FROM self_capability_scoped WHERE agent_id=$1 AND scope_node_id=$2 AND capability=''",
            agent, node)


async def _receipt_consumers(pool, event_id="ev1"):
    async with pool.acquire() as c:
        rows = await c.fetch("SELECT consumer FROM spine_receipts WHERE event_id=$1 ORDER BY consumer",
                             event_id)
    return [r["consumer"] for r in rows]


# ── the policy, landed on real rows ───────────────────────────────────────────────────────────────

async def test_clean_success_recovers_coarse_and_scoped(pool):
    res = await apply_competence_evidence(pool, _wire(**_SUCCESS), capability=_CAP,
                                          agent_id=_AGENT, scope_node_id=_NODE, now=_T0)
    assert res.sample == 1.0 and res.reason == "clean_success"
    assert res.coarse == "applied" and res.scoped == "applied"
    cr = await _coarse(pool)
    assert (cr["success_count"], cr["failure_count"], cr["sample_size"]) == (1, 0, 1)
    assert cr["mean_task_success"] == 1.0                       # first insert seeds the mean at the sample
    sr = await _scoped(pool)
    assert (sr["success_count"], sr["sample_size"], sr["sum_task_success"]) == (1, 1, 1.0)
    assert await _receipt_consumers(pool) == ["coarse_competence", "scoped_competence"]


async def test_agent_error_dents_the_recovered_mean(pool):
    await apply_competence_evidence(pool, _wire(**_SUCCESS, event_id="ok"), capability=_CAP,
                                    agent_id=_AGENT, scope_node_id=_NODE, now=_T0)
    res = await apply_competence_evidence(pool, _wire(**_AGENT_ERR, event_id="bad"), capability=_CAP,
                                          agent_id=_AGENT, scope_node_id=_NODE, now=_T0)
    assert res.sample == 0.0 and res.reason == "agent_error" and res.coarse == "applied"
    cr = await _coarse(pool)
    alpha = float(config.settings.capability_mean_alpha)
    assert (cr["success_count"], cr["failure_count"], cr["sample_size"]) == (1, 1, 2)
    assert cr["mean_task_success"] == pytest.approx((1 - alpha) * 1.0 + alpha * 0.0)   # EWMA dent


@pytest.mark.parametrize("wire_kw,reason", [
    (dict(outcome_class="error", attribution="environment", subtype="provider_fault"), "error_not_agent"),
    (dict(outcome_class="error", attribution="unknown", subtype="verification_rejected"), "error_not_agent"),
    (dict(outcome_class="constraint_blocked", children={"constraint_blocked": 1}), "constraint_blocked"),
    (dict(outcome_class="budget_exhausted"), "non_competence_class"),
    (dict(outcome_class="success_no_deliverable"), "success_zero_children"),      # zero-work self-cert
])
async def test_non_competence_runs_record_nothing(pool, wire_kw, reason):
    res = await apply_competence_evidence(pool, _wire(**wire_kw), capability=_CAP,
                                          agent_id=_AGENT, scope_node_id=_NODE, now=_T0)
    assert res.sample is None and res.reason == reason
    assert res.coarse is None and res.scoped is None
    assert await _coarse(pool) is None and await _scoped(pool) is None     # NOT a 0.0 dent, NOT any row
    assert await _receipt_consumers(pool) == []


# ── idempotency: a replayed event is a DUPLICATE with no second sample ──────────────────────────────

async def test_replay_is_duplicate_with_no_second_sample(pool):
    w = _wire(**_SUCCESS)
    first = await apply_competence_evidence(pool, w, capability=_CAP, agent_id=_AGENT,
                                            scope_node_id=_NODE, now=_T0)
    second = await apply_competence_evidence(pool, w, capability=_CAP, agent_id=_AGENT,
                                             scope_node_id=_NODE, now=_T0)
    assert first.coarse == "applied" and first.scoped == "applied"
    assert second.coarse == "duplicate" and second.scoped == "duplicate"
    cr = await _coarse(pool)
    assert cr["sample_size"] == 1 and cr["success_count"] == 1          # NOT inflated by the replay
    sr = await _scoped(pool)
    assert sr["sample_size"] == 1 and sr["sum_task_success"] == 1.0


async def test_coarse_and_scoped_receipts_are_independent(pool):
    # drop ONLY the coarse receipt → a replay re-applies coarse but scoped stays deduped
    w = _wire(**_SUCCESS)
    await apply_competence_evidence(pool, w, capability=_CAP, agent_id=_AGENT,
                                    scope_node_id=_NODE, now=_T0)
    async with pool.acquire() as c:
        await c.execute("DELETE FROM spine_receipts WHERE consumer='coarse_competence'")
    res = await apply_competence_evidence(pool, w, capability=_CAP, agent_id=_AGENT,
                                          scope_node_id=_NODE, now=_T0)
    assert res.coarse == "applied" and res.scoped == "duplicate"
    cr = await _coarse(pool)
    assert cr["sample_size"] == 2                                       # coarse re-applied (no scoped double)
    sr = await _scoped(pool)
    assert sr["sample_size"] == 1


async def test_coarse_only_when_no_scope_node(pool):
    res = await apply_competence_evidence(pool, _wire(**_SUCCESS), capability=_CAP,
                                          agent_id=_AGENT, scope_node_id=None, now=_T0)
    assert res.coarse == "applied" and res.scoped is None
    assert await _coarse(pool) is not None and await _scoped(pool) is None


# ── robustness: malformed identity / naive clock never abort the projection ─────────────────────────

async def test_missing_or_blank_event_id_is_a_coverage_gap_not_a_raise(pool):
    blank = _wire(**_SUCCESS); blank["event_id"] = ""
    missing = _wire(**_SUCCESS); missing.pop("event_id")
    for w in (blank, missing):
        res = await apply_competence_evidence(pool, w, capability=_CAP, agent_id=_AGENT,
                                              scope_node_id=_NODE, now=_T0)
        assert res.sample is None and res.coverage_gap and res.reason == "malformed_event_id"
        assert await _coarse(pool) is None                           # nothing written


async def test_naive_now_fallback_still_applies(pool):
    # created_at absent AND a naive `now` — the receipt timestamp must still be tz-aware (not abort)
    w = _wire(**_SUCCESS); w.pop("created_at")
    res = await apply_competence_evidence(pool, w, capability=_CAP, agent_id=_AGENT,
                                          scope_node_id=None, now=datetime(2026, 10, 2, 9, 0, 0))
    assert res.coarse == "applied" and await _coarse(pool) is not None


# ── differential: a flag-on sample lands exactly like the legacy writer's mutation ──────────────────

async def test_matches_legacy_coarse_mutation(pool, monkeypatch):
    from nmem_sym.capability import record_capability_outcome
    monkeypatch.setattr(config.settings, "self_capability_enabled", True)
    # new seam (agent A, clean success → 1.0) vs legacy writer (agent B, success=True)
    await apply_competence_evidence(pool, _wire(**_SUCCESS), capability=_CAP,
                                    agent_id="agent:A", scope_node_id=None, now=_T0)
    await record_capability_outcome(pool, capability=_CAP, success=True, agent_id="agent:B")
    a, b = await _coarse(pool, agent="agent:A"), await _coarse(pool, agent="agent:B")
    assert (a["success_count"], a["failure_count"], a["sample_size"], a["mean_task_success"]) \
        == (b["success_count"], b["failure_count"], b["sample_size"], b["mean_task_success"])
