"""Stage A — failure post-mortem distillation (postmortem.distill_failures).

Mock-pool + fake-embedder + monkeypatched LLM (house style). Default off = no-op.
"""
import pytest

from nmem_sym import config as sym_config
from nmem_sym import failures, postmortem, remedy

pytestmark = pytest.mark.asyncio


class _Emb:
    def embed(self, text):
        return [0.1, 0.2, 0.3]


class _Pool:
    def __init__(self, rows=None):
        self._rows = rows or []
        self.execs = []
        self.fetches = []

    async def fetch(self, sql, *args):
        self.fetches.append((sql, args))
        return self._rows

    async def execute(self, sql, *args):
        self.execs.append((sql, args))


def _ep(id=1, action="linkedin_lookup", goal=7, block_kind=None,
        outcome="login required", status="failure"):
    return {"id": id, "proposal_id": f"p{id}", "source": f"goal:{goal}",
            "action_type": action, "goal_id": goal, "status": status,
            "outcome_status": "blocked" if block_kind else status,
            "actual_outcome": outcome, "error_text": None, "block_kind": block_kind,
            "verification_reason": None, "attempted_strategy": action}


def _stamped(pool):
    return any("postmortem_at" in sql for sql, _ in pool.execs)


@pytest.fixture
def _lesson(monkeypatch):
    """Stub the LLM distiller + analogical lookup so no network/DB is touched."""
    async def fake_distill(ep, analogous, *, backends, model, timeout_s):
        return {"reason_failed": "target needs auth",
                "recovery_action": "obtain a session",
                "preventative_rule": "linkedin needs login",
                "failure_class": "external_precondition"}
    monkeypatch.setattr(postmortem, "_distill_one", fake_distill)

    async def fake_find(*a, **k):
        return []
    monkeypatch.setattr(failures, "find_analogous_failures", fake_find)


async def test_off_is_noop():
    pool = _Pool(rows=[_ep()])
    out = await postmortem.distill_failures(
        pool, _Emb(), backends=["http://x"], model="m", mode="off")
    assert out == {"considered": 0, "distilled": 0, "written": 0}
    assert pool.execs == []                       # nothing fetched or stamped


async def test_no_backends_is_noop(_lesson):
    pool = _Pool(rows=[_ep()])
    out = await postmortem.distill_failures(
        pool, _Emb(), backends=[], model="m", mode="active")
    assert out["considered"] == 0


async def test_canary_distills_stamps_but_never_writes(_lesson, monkeypatch):
    wrote = []
    async def spy(*a, **k):
        wrote.append(k)
        return True
    monkeypatch.setattr(failures, "record_failure", spy)
    pool = _Pool(rows=[_ep(id=5)])
    out = await postmortem.distill_failures(
        pool, _Emb(), backends=["http://x"], model="m", mode="canary")
    assert out == {"considered": 1, "distilled": 1, "written": 0}
    assert wrote == []                            # canary writes nothing
    assert _stamped(pool)                         # but still retires the episode


async def test_active_writes_and_forwards_fields(_lesson, monkeypatch):
    wrote = []
    async def spy(pool, emb, **k):
        wrote.append(k)
        return True
    monkeypatch.setattr(failures, "record_failure", spy)
    # Isolate from the Phase-B.2 remedy path (this test asserts field-forwarding + stamping): on the
    # bare fake pool apply_remedy would transiently error, which — post-T073 — correctly blocks the
    # stamp. Stub it to a benign terminal outcome so the stamping assertion reflects lesson-persist.
    async def remedy_noop(*a, **k):
        return "noop"
    monkeypatch.setattr(remedy, "apply_remedy", remedy_noop)
    pool = _Pool(rows=[_ep(id=9, goal=7)])
    out = await postmortem.distill_failures(
        pool, _Emb(), backends=["http://x"], model="m",
        agent_id="michelle", mode="active")
    assert out["written"] == 1
    k = wrote[0]
    assert k["failure_class"] == "external_precondition"
    assert k["remedy"] == "capability_gap"        # external_precondition → capability_gap
    assert k["episode_id"] == 9
    assert k["agent_id"] == "michelle"
    assert k["recovery_action"] == "obtain a session"
    assert _stamped(pool)


async def test_governance_block_forces_policy_blocked(_lesson, monkeypatch):
    """Structural safety: even though the LLM classified external_precondition, a
    runner-stamped governance block is FORCED to policy_blocked — never a capability gap."""
    wrote = []
    async def spy(pool, emb, **k):
        wrote.append(k)
        return True
    monkeypatch.setattr(failures, "record_failure", spy)
    pool = _Pool(rows=[_ep(id=3, block_kind="governance")])
    await postmortem.distill_failures(
        pool, _Emb(), backends=["http://x"], model="m", mode="active")
    assert wrote[0]["failure_class"] == "policy_blocked"
    assert wrote[0]["remedy"] == "respect_policy"   # governance → respect_policy, never acquire


async def test_owner_scoped_when_agent_id_given(_lesson, monkeypatch):
    """With an owner, the select is owner-scoped (owner_agent = $2) so a shared graph only
    distils this agent's failures; without one, the unscoped select is used."""
    async def spy(pool, emb, **k):
        return True
    monkeypatch.setattr(failures, "record_failure", spy)

    pool = _Pool(rows=[_ep(id=1)])
    await postmortem.distill_failures(
        pool, _Emb(), backends=["http://x"], model="m", agent_id="michelle", mode="active")
    sql, args = pool.fetches[0]
    assert "owner_agent = $2" in sql
    assert args == (20, "michelle")           # (limit, agent_id)

    pool2 = _Pool(rows=[_ep(id=2)])
    await postmortem.distill_failures(
        pool2, _Emb(), backends=["http://x"], model="m", mode="active")   # no agent_id
    sql2, args2 = pool2.fetches[0]
    assert "owner_agent" not in sql2
    assert args2 == (20,)


async def test_undistillable_episode_not_stamped_retries(monkeypatch):
    """A distillation that yields nothing (transient LLM error / unparseable) must NOT stamp —
    a transient failure must not permanently retire the episode (codex P2); it retries a later
    cycle (bounded by postmortem_max_per_cycle)."""
    async def none_distill(*a, **k):
        return None
    monkeypatch.setattr(postmortem, "_distill_one", none_distill)
    async def fake_find(*a, **k):
        return []
    monkeypatch.setattr(failures, "find_analogous_failures", fake_find)
    pool = _Pool(rows=[_ep(id=11)])
    out = await postmortem.distill_failures(
        pool, _Emb(), backends=["http://x"], model="m", mode="active")
    assert out["distilled"] == 0
    assert not _stamped(pool)          # NOT retired — retry next cycle


# ── T073: a TRANSIENT remedy error must not retire the (unchanged) episode ──

async def test_transient_remedy_error_does_not_stamp(_lesson, monkeypatch):
    """T073: the lesson persisted, but apply_remedy hit a TRANSIENT transport blip
    ('transient_error') → the goal is UNCHANGED, so the episode stays undistilled to retry later."""
    monkeypatch.setattr(sym_config.settings, "postmortem_remedy_goals", True)
    async def wrote_ok(*a, **k):
        return True
    monkeypatch.setattr(failures, "record_failure", wrote_ok)
    async def remedy_errors(*a, **k):
        return "transient_error"                          # transient non-attempt sentinel
    monkeypatch.setattr(remedy, "apply_remedy", remedy_errors)
    pool = _Pool(rows=[_ep(id=21)])
    out = await postmortem.distill_failures(
        pool, _Emb(), backends=["http://x"], model="m", agent_id="michelle", mode="active")
    assert out["written"] == 1                            # lesson DID persist
    assert not _stamped(pool)                             # but episode NOT retired — retry


async def test_deterministic_remedy_error_still_stamps(_lesson, monkeypatch):
    """Review Finding 1: a DETERMINISTIC remedy failure ('error', a poison row) must still RETIRE
    the episode — otherwise it re-distills+re-remedies (LLM cost) every cycle forever."""
    monkeypatch.setattr(sym_config.settings, "postmortem_remedy_goals", True)
    async def wrote_ok(*a, **k):
        return True
    monkeypatch.setattr(failures, "record_failure", wrote_ok)
    async def remedy_errors(*a, **k):
        return "error"                                    # deterministic failure — bounded, retire
    monkeypatch.setattr(remedy, "apply_remedy", remedy_errors)
    pool = _Pool(rows=[_ep(id=23)])
    out = await postmortem.distill_failures(
        pool, _Emb(), backends=["http://x"], model="m", agent_id="michelle", mode="active")
    assert out["written"] == 1
    assert _stamped(pool)                                 # retired — no unbounded retry loop


async def test_terminal_remedy_outcome_still_stamps(_lesson, monkeypatch):
    """A legitimate terminal remedy outcome (workaround/acquisition/capability_gap/…) retires the
    episode as before — only the transient 'error' sentinel blocks the stamp."""
    monkeypatch.setattr(sym_config.settings, "postmortem_remedy_goals", True)
    async def wrote_ok(*a, **k):
        return True
    monkeypatch.setattr(failures, "record_failure", wrote_ok)
    async def remedy_ok(*a, **k):
        return "workaround:repo_search"                  # a real terminal outcome
    monkeypatch.setattr(remedy, "apply_remedy", remedy_ok)
    pool = _Pool(rows=[_ep(id=22)])
    out = await postmortem.distill_failures(
        pool, _Emb(), backends=["http://x"], model="m", agent_id="michelle", mode="active")
    assert out["written"] == 1
    assert _stamped(pool)                                 # retired normally
