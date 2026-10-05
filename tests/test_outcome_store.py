"""Real-DB tests for the shadow OutcomeEvidence store (nmem_sym/outcome_store.py). Idempotent
persistence (zero consumer effect), envelope round-trip, validation, owner-scoped class histogram.
Skips without NMEM_SYM_TEST_DSN; applies migration 070."""
import os
from datetime import datetime, timedelta, timezone

import pytest
import pytest_asyncio

asyncpg = pytest.importorskip("asyncpg")

from nmem_sym import outcome_store as os_  # noqa: E402

_DSN = os.environ.get("NMEM_SYM_TEST_DSN")
pytestmark = [
    pytest.mark.skipif(not _DSN, reason="set NMEM_SYM_TEST_DSN to a throwaway Postgres"),
    pytest.mark.asyncio,
]

_MIG = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                    "src", "nmem_sym", "migrations", "070_outcome_evidence.sql")
_T0 = datetime(2026, 10, 1, 12, 0, 0, tzinfo=timezone.utc)
_OWNER = "agent:agent_m"


def _wire(**over):
    w = {"schema_version": 1, "event_id": "e1", "owner_scope": _OWNER, "subject_kind": "call",
         "outcome_class": "success_with_deliverable", "tool_name": "web_fetch", "action_key": None,
         "goal_id": 42, "created_at": _T0.isoformat(), "attribution": "unknown",
         "deliverable_refs": ["mem:9"], "child_class_counts": {}, "child_event_refs": []}
    w.update(over)
    return w


@pytest_asyncio.fixture
async def pool():
    p = await asyncpg.create_pool(_DSN, min_size=2, max_size=6)
    async with p.acquire() as c:
        await c.execute("DROP TABLE IF EXISTS outcome_evidence")
        with open(_MIG) as f:
            await c.execute(f.read())
    try:
        yield p
    finally:
        async with p.acquire() as c:
            await c.execute("DROP TABLE IF EXISTS outcome_evidence")
        await p.close()


async def test_record_idempotent_and_roundtrip(pool):
    assert await os_.record_evidence(pool, _wire(event_id="e1"), now=_T0) is True
    assert await os_.record_evidence(pool, _wire(event_id="e1", outcome_class="error"), now=_T0) is False  # dup
    got = await os_.get_evidence(pool, "e1")
    assert got is not None and got.outcome_class == "success_with_deliverable"   # original kept
    assert got.goal_id == 42 and got.subject_kind == "call"
    assert got.envelope["deliverable_refs"] == ["mem:9"]                         # full envelope preserved
    assert await os_.get_evidence(pool, "missing") is None


async def test_validation(pool):
    for bad in ({"event_id": ""}, {"owner_scope": "  "}, {"outcome_class": None}, {"goal_id": True},
                {"subject_kind": "weird"}, {"outcome_class": "not_a_class"}, {"schema_version": 2},
                {"created_at": "2026-10-01T12:00:00"},                      # naive
                {"outcome_class": "constraint_blocked"}):                   # no provenance
        with pytest.raises(ValueError):
            await os_.record_evidence(pool, _wire(**bad), now=_T0)


async def test_constraint_blocked_with_provenance_stores(pool):
    w = _wire(event_id="cb1", outcome_class="constraint_blocked", tool_name="repo_write",
              deliverable_refs=[], constraint_kind="authorization", constraint_issuer="autonomy-gate",
              constraint_operation="repo_write", constraint_scope="tool:repo_write")
    assert await os_.record_evidence(pool, w, now=_T0) is True
    assert (await os_.get_evidence(pool, "cb1")).outcome_class == "constraint_blocked"


async def test_shadow_axis_end_to_end_preserves_producer_classes(pool):
    """The 2b path: producer builds the axis from RAW facts → host assembles owner-scoped wires via
    the SAME nmem_act.outcome_axis functions → store persists. Asserts the persisted class == the
    producer's decision (no desync) + idempotent re-delivery."""
    from datetime import timezone

    from nmem_act.autonomy import AutonomyGate, AutonomyLevel  # noqa: F401 (import-parity smoke)
    from nmem_act.outcome_axis import (
        assemble_child_evidence, assemble_run_evidence, build_outcome_axis, resolve_run_terminal)
    from nmem_act.runner import _governance_denial
    from nmem_act.tool_calling import ToolStep
    from nmem_act.types import ActionProposal, CapabilityClass, Outcome, OutcomeStatus

    def _step(action, status=OutcomeStatus.SUCCESS, obs=None):
        return ToolStep(ActionProposal(action_type=action, capability_class=CapabilityClass.READ_ONLY),
                        Outcome("p", status, observations=obs or {}))

    history = [_step("web_fetch"),
               _step("repo_write", OutcomeStatus.BLOCKED,
                     {"denial": _governance_denial("repo_write", "needs approval")})]
    from nmem_act.execution_kernel import Blocker
    blk = Blocker(reason_class="auth:repo_write", capability="repo_write", evidence={}, block_kind="governance")
    terminal = resolve_run_terminal(history, verdict=None, capped=False, cancelled=False,
                                    selector_error=None, blocker=blk, decision_reason="",
                                    evidence_rejected=False)
    axis = build_outcome_axis(history, terminal)

    now = datetime(2026, 10, 1, 13, 0, 0, tzinfo=timezone.utc)
    wires = [assemble_child_evidence(c, owner_scope=_OWNER, created_at=now, goal_id=5).to_wire()
             for c in axis["children"]]
    wires.append(assemble_run_evidence(axis, owner_scope=_OWNER, created_at=now, goal_id=5,
                                       tool_name="llm_tool_call").to_wire())

    inserted = 0
    for w in wires:
        if await os_.record_evidence(pool, w, now=now):
            inserted += 1
    assert inserted == 3                                            # 2 children + 1 run
    # persisted child classes == producer's decided classes
    for c in axis["children"]:
        assert (await os_.get_evidence(pool, c["event_id"])).outcome_class == c["outcome_class"]
    run = await os_.get_evidence(pool, axis["run"]["event_id"])
    assert run.subject_kind == "run" and run.outcome_class == "constraint_blocked"   # DENIED → wall
    # idempotent: re-delivering the same envelopes inserts nothing
    redelivered = 0
    for w in wires:
        if await os_.record_evidence(pool, w, now=now):
            redelivered += 1
    assert redelivered == 0


async def test_class_counts_owner_and_subject_scoped(pool):
    await os_.record_evidence(pool, _wire(event_id="a", outcome_class="success_with_deliverable", subject_kind="call"), now=_T0)
    await os_.record_evidence(pool, _wire(event_id="b", outcome_class="error", subject_kind="call"), now=_T0)
    await os_.record_evidence(pool, _wire(event_id="c", outcome_class="budget_exhausted", subject_kind="run"), now=_T0)
    await os_.record_evidence(pool, _wire(event_id="d", owner_scope="agent:agent_t", outcome_class="error", subject_kind="call"), now=_T0)

    assert await os_.class_counts(pool, _OWNER) == {"success_with_deliverable": 1, "error": 1, "budget_exhausted": 1}
    assert await os_.class_counts(pool, _OWNER, subject_kind="run") == {"budget_exhausted": 1}
    assert await os_.class_counts(pool, "agent:agent_t") == {"error": 1}           # owner-scoped
    assert await os_.class_counts(pool, _OWNER, since=_T0 + timedelta(hours=1)) == {}   # time-scoped
