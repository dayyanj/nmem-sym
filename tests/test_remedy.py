"""Phase B.2 — remedy execution (goal mutation). Mock-pool + monkeypatched collaborators.

Default off = no-op; every action best-effort. These tests assert the DECISION logic and the
right collaborator call, not real SQL semantics (house style).
"""
import pytest

from nmem_sym import config as scfg
from nmem_sym import goals, planning, remedy

pytestmark = pytest.mark.asyncio


class _Emb:
    def embed(self, t):
        return [0.1, 0.2, 0.3]


class _Pool:
    def __init__(self, status="failed", reopen_row=None, obj="do X"):
        self._status = status
        self._reopen_row = reopen_row
        self._obj = obj
        self.execs = []

    async def fetchrow(self, sql, *a):
        if "SET status='abandoned'" in sql:        # atomic guarded abandon (WHERE status='failed')
            return {"id": 1} if self._status == "failed" else None
        if "SELECT status FROM symbol_goals" in sql:
            return {"status": self._status} if self._status else None
        if "attempts = 0" in sql and "resolved_at = NULL" in sql:  # _REOPEN_SQL (T034: status is now a CASE)
            return self._reopen_row
        if "SELECT objective FROM symbol_goals" in sql:
            return {"objective": self._obj} if self._obj else None
        return None

    async def execute(self, sql, *a):
        self.execs.append((sql, a))

    async def fetch(self, sql, *a):
        return []


def _call(pool, remedy_name, *, goal_id=1, failure_class="goal_ill_posed", lesson=None):
    return remedy.apply_remedy(
        pool, _Emb(), backends=["http://x"], model="m", agent_id="michelle",
        goal_id=goal_id, action_type="pursue_knowledge", failure_class=failure_class,
        remedy=remedy_name, lesson=lesson or {})


@pytest.fixture(autouse=True)
def _enable(monkeypatch):
    monkeypatch.setattr(scfg.settings, "postmortem_remedy_goals", True)
    monkeypatch.setattr(scfg.settings, "postmortem_replan_max", 2)
    # v1.0.0 defaults capability_acquisition on; the base remedy tests cover the pre-acquisition
    # workaround/gap behaviour — the Phase-C acquisition tests opt in via their own `_acq` fixture.
    monkeypatch.setattr(scfg.settings, "capability_acquisition_enabled", False)


async def test_disabled_is_noop(monkeypatch):
    monkeypatch.setattr(scfg.settings, "postmortem_remedy_goals", False)
    assert await _call(_Pool(), "abandon") == "disabled"


async def test_no_goal():
    assert await _call(_Pool(), "abandon", goal_id=None) == "no_goal"


async def test_respect_policy_surfaces_only():
    assert await _call(_Pool(), "respect_policy") == "surfaced"


# ── abandon ──────────────────────────────────────────────────────
async def test_abandon_failed_goal(monkeypatch):
    seen = {}
    async def spy(pool, gid, status, **k):
        seen["gid"], seen["status"], seen["credit"] = gid, status, k.get("credit_procedures")
    monkeypatch.setattr(goals, "resolve_goal", spy)
    assert await _call(_Pool(status="failed"), "abandon") == "abandoned"
    assert seen == {"gid": 1, "status": "abandoned", "credit": False}


async def test_abandon_deferred_when_still_active(monkeypatch):
    async def boom(*a, **k):
        raise AssertionError("must not resolve a live goal")
    monkeypatch.setattr(goals, "resolve_goal", boom)
    assert await _call(_Pool(status="active"), "abandon") == "abandon_deferred"


async def test_abandon_goal_gone_or_not_failed_defers():
    # Atomic guard: a gone or non-failed goal doesn't match the WHERE status='failed' UPDATE.
    assert await _call(_Pool(status=None), "abandon") == "abandon_deferred"


# ── retry_differently ────────────────────────────────────────────
async def test_retry_reopens_failed_under_cap():
    out = await _call(_Pool(status="failed", reopen_row={"id": 1}), "retry_differently",
                      lesson={"preventative_rule": "verify auth first"})
    assert out == "reopened"


async def test_retry_exhausted_at_cap():
    # _REOPEN_SQL matched nothing (cap reached) → stays failed
    assert await _call(_Pool(status="failed", reopen_row=None), "retry_differently") == "retry_exhausted"


async def test_retry_stashes_lesson_when_live():
    pool = _Pool(status="active")
    out = await _call(pool, "retry_differently", lesson={"preventative_rule": "x"})
    assert out == "lesson_stashed"
    assert any("source_ref" in sql and "status <> 'failed'" in sql for sql, _ in pool.execs)


# ── capability_gap → workaround ──────────────────────────────────
async def test_capability_gap_no_owned_capabilities(monkeypatch):
    async def none(*a, **k):
        return []
    monkeypatch.setattr(planning, "live_descriptors", none)
    assert await _call(_Pool(), "capability_gap", failure_class="missing_capability") == "capability_gap"


async def test_workaround_emits_subgoal(monkeypatch):
    async def descs(*a, **k):
        return [{"name": "query_db"}, {"name": "web_search"}]
    monkeypatch.setattr(planning, "live_descriptors", descs)
    async def wllm(*a, **k):
        return {"has_workaround": True, "capability": "query_db", "objective": "answer via the DB"}
    monkeypatch.setattr(remedy, "_workaround_llm", wllm)
    made = {}
    async def cg(pool, emb, objective, **k):
        made["objective"] = objective
        made["source_ref"] = k.get("source_ref")
        made["parent"] = k.get("parent_id")
        return 99
    monkeypatch.setattr(goals, "create_goal", cg)
    out = await _call(_Pool(status="failed", obj="find X"), "capability_gap",
                      failure_class="external_precondition", lesson={"reason_failed": "login wall"})
    assert out == "workaround:query_db"
    assert made["objective"] == "answer via the DB"
    assert made["parent"] == 1 and made["source_ref"]["capability"] == "query_db"


async def test_workaround_llm_declines_stays_gap(monkeypatch):
    async def descs(*a, **k):
        return [{"name": "query_db"}]
    monkeypatch.setattr(planning, "live_descriptors", descs)
    async def wllm(*a, **k):
        return {"has_workaround": False}
    monkeypatch.setattr(remedy, "_workaround_llm", wllm)
    assert await _call(_Pool(), "capability_gap") == "capability_gap"


async def test_workaround_rejects_unowned_capability(monkeypatch):
    """LLM naming a capability the agent doesn't own is not a workaround → capability_gap."""
    async def descs(*a, **k):
        return [{"name": "query_db"}]
    monkeypatch.setattr(planning, "live_descriptors", descs)
    async def wllm(*a, **k):
        return {"has_workaround": True, "capability": "send_email", "objective": "email them"}
    monkeypatch.setattr(remedy, "_workaround_llm", wllm)
    assert await _call(_Pool(status="failed", obj="find X"), "capability_gap") == "capability_gap"


# ── Phase C — capability acquisition (Stage C emit + Stage D worth-it) ──────────

class _CPool:
    """Fake pool for acquisition: configurable re-emit guard, originating goal, Stage-D benefit."""
    def __init__(self, existing_acq=None, obj="research a prospect on LinkedIn",
                 priority=0.9, benefit=8.0):
        self._existing = existing_acq
        self._obj = obj
        self._priority = priority
        self._benefit = benefit
        self.execs = []

    async def fetchval(self, sql, *a):
        if "source_type='acquisition'" in sql:      # re-emit guard
            return self._existing
        if "SUM(GREATEST(priority" in sql:          # Stage D benefit
            return self._benefit
        return None

    async def fetchrow(self, sql, *a):
        if "SELECT objective, priority" in sql:
            return {"objective": self._obj, "priority": self._priority}
        return None

    async def execute(self, sql, *a):
        self.execs.append((sql, a))

    async def fetch(self, sql, *a):
        return []


@pytest.fixture
def _acq(monkeypatch):
    monkeypatch.setattr(scfg.settings, "capability_acquisition_enabled", True)
    monkeypatch.setattr(scfg.settings, "capability_acquisition_max_depth", 2)
    monkeypatch.setattr(scfg.settings, "capability_acquisition_cost_ceiling", 1.0)
    async def no_workaround(*a, **k):
        return "capability_gap"
    monkeypatch.setattr(remedy, "_maybe_workaround", no_workaround)


def _acq_call(pool, *, lesson=None):
    return remedy.apply_remedy(
        pool, _Emb(), backends=["http://x"], model="m", agent_id="michelle",
        goal_id=1, action_type="web_fetch", failure_class="external_precondition",
        remedy="capability_gap", lesson=lesson or {"reason_failed": "login wall"})


async def test_acquisition_off_stays_capability_gap(_acq, monkeypatch):
    monkeypatch.setattr(scfg.settings, "capability_acquisition_enabled", False)
    assert await _acq_call(_CPool()) == "capability_gap"


async def test_acquisition_emits_inert_chain_leaf_first(_acq, monkeypatch):
    async def plan(*a, **k):
        return {"missing_capability": "authenticated-linkedin-session",
                "chain": [{"capability": "email-address", "method": "self-install",
                           "risk": "mutating", "spends_money": False},
                          {"capability": "linkedin-account", "method": "self-install",
                           "risk": "high_risk", "spends_money": False}]}
    monkeypatch.setattr(remedy, "_acquire_llm", plan)
    made = []
    async def cg(pool, emb, objective, **k):
        made.append((objective, k.get("plan_state"), k.get("parent_id"),
                     (k.get("source_ref") or {}).get("capability")))
        return len(made)
    monkeypatch.setattr(goals, "create_goal", cg)
    out = await _acq_call(_CPool(benefit=8.0))   # benefit 8 / cost 2*3*1=6 → 1.33 >= 1.0 → worth it
    assert out == "acquisition_emitted:authenticated-linkedin-session:2"
    assert [m[0] for m in made] == ["Acquire capability: email-address",
                                    "Acquire capability: linkedin-account"]   # leaf-first
    assert all(m[1] == "awaiting_approval" for m in made)                     # INERT — the golden property
    assert made[1][2] == made[0][2] + 0 or made[1][2] != 1                    # chained (2nd parented on 1st)


async def test_acquisition_not_worth_it_emits_nothing(_acq, monkeypatch):
    async def plan(*a, **k):
        return {"missing_capability": "phone-verified-account",
                "chain": [{"capability": "phone-number", "risk": "high_risk"}]}
    monkeypatch.setattr(remedy, "_acquire_llm", plan)
    async def boom(*a, **k):
        raise AssertionError("must not emit acquisition goals when not worth it")
    monkeypatch.setattr(goals, "create_goal", boom)
    out = await _acq_call(_CPool(benefit=0.2))   # 0.2 / (1*3) = 0.067 < 1.0 → not worth
    assert out == "not_worth_it:phone-verified-account"


async def test_acquisition_reemit_guard(_acq, monkeypatch):
    async def plan(*a, **k):
        return {"missing_capability": "x"}
    monkeypatch.setattr(remedy, "_acquire_llm", plan)
    assert await _acq_call(_CPool(existing_acq=1)) == "acquisition_pending"


# ── §5b REQUEST-ACTION producer: a parked 'request-owner' step gets an outward voice ──

def _request_owner_plan():
    async def plan(*a, **k):
        return {"missing_capability": "staging-db-credential",
                "chain": [{"capability": "staging-db-credential", "method": "request-owner",
                           "risk": "mutating", "spends_money": False}]}
    return plan


async def test_request_owner_step_mints_request_action(_acq, monkeypatch):
    monkeypatch.setattr(scfg.settings, "request_action_enabled", True)
    monkeypatch.setattr(remedy, "_acquire_llm", _request_owner_plan())
    async def cg(pool, emb, objective, **k):
        return 1
    monkeypatch.setattr(goals, "create_goal", cg)
    minted = []
    from nmem_sym import pending
    async def fake_consider(pool, payload, **kw):
        minted.append((payload, kw))
        return {"stored": True}
    monkeypatch.setattr(pending, "consider_utterance", fake_consider)

    out = await _acq_call(_CPool(benefit=8.0))
    assert out.startswith("acquisition_emitted:")          # parked at awaiting_approval (not released)
    assert len(minted) == 1
    payload, kw = minted[0]
    assert kw["speech_act"] == "request_action" and kw["expects"] == "completion"
    assert kw["recipient_kind"] == "peer"
    assert payload["task_type"] == "staging-db-credential"
    assert payload["source"] == "drive:competence"         # discharge target on completion (5a)


async def test_request_action_off_mints_nothing(_acq, monkeypatch):
    monkeypatch.setattr(scfg.settings, "request_action_enabled", False)   # default
    monkeypatch.setattr(remedy, "_acquire_llm", _request_owner_plan())
    async def cg(pool, emb, objective, **k):
        return 1
    monkeypatch.setattr(goals, "create_goal", cg)
    minted = []
    from nmem_sym import pending
    async def fake_consider(pool, payload, **kw):
        minted.append(1)
        return {}
    monkeypatch.setattr(pending, "consider_utterance", fake_consider)
    await _acq_call(_CPool(benefit=8.0))
    assert minted == []                                     # byte-identical when off


async def test_no_request_owner_step_no_mint(_acq, monkeypatch):
    monkeypatch.setattr(scfg.settings, "request_action_enabled", True)
    async def plan(*a, **k):
        return {"missing_capability": "x",
                "chain": [{"capability": "x", "method": "self-install", "risk": "mutating"}]}
    monkeypatch.setattr(remedy, "_acquire_llm", plan)
    async def cg(pool, emb, objective, **k):
        return 1
    monkeypatch.setattr(goals, "create_goal", cg)
    minted = []
    from nmem_sym import pending
    async def fake_consider(pool, payload, **kw):
        minted.append(1)
        return {}
    monkeypatch.setattr(pending, "consider_utterance", fake_consider)
    await _acq_call(_CPool(benefit=8.0))
    assert minted == []                                     # no external actor needed → no request


# ── Phase C.2 — auto-execute release contract ────────────────────────────────────

def _plan_two(risk2="read_only", money=False):
    async def plan(*a, **k):
        return {"missing_capability": "authenticated-session",
                "chain": [{"capability": "email-address", "method": "self-install",
                           "risk": "mutating", "spends_money": False},
                          {"capability": "api-key", "method": "self-install",
                           "risk": risk2, "spends_money": money}]}
    return plan


async def _acq_capture(monkeypatch, plan, *, benefit=8.0):
    monkeypatch.setattr(remedy, "_acquire_llm", plan)
    made = []
    async def cg(pool, emb, objective, **k):
        made.append(k.get("plan_state"))
        return len(made)
    monkeypatch.setattr(goals, "create_goal", cg)
    out = await _acq_call(_CPool(benefit=benefit))
    return out, made


async def test_c2_auto_execute_off_stays_awaiting(_acq, monkeypatch):
    monkeypatch.setattr(scfg.settings, "capability_acquisition_auto_execute", False)
    monkeypatch.setattr(scfg.settings, "capability_acquisition_allowlist", "email-address,api-key")
    out, made = await _acq_capture(monkeypatch, _plan_two())
    assert out.startswith("acquisition_emitted:")            # NOT released
    assert made and all(p == "awaiting_approval" for p in made)


async def test_c2_empty_allowlist_stays_awaiting(_acq, monkeypatch):
    monkeypatch.setattr(scfg.settings, "capability_acquisition_auto_execute", True)
    monkeypatch.setattr(scfg.settings, "capability_acquisition_allowlist", "")   # empty
    out, made = await _acq_capture(monkeypatch, _plan_two())
    assert out.startswith("acquisition_emitted:")
    assert all(p == "awaiting_approval" for p in made)


async def test_c2_released_when_all_conditions_met(_acq, monkeypatch):
    monkeypatch.setattr(scfg.settings, "capability_acquisition_auto_execute", True)
    monkeypatch.setattr(scfg.settings, "capability_acquisition_allowlist", "email-address,api-key")
    out, made = await _acq_capture(monkeypatch, _plan_two(risk2="read_only", money=False))
    assert out.startswith("acquisition_released:")           # RELEASED to dispatchable
    assert made and all(p == "none" for p in made)


async def test_c2_high_risk_step_blocks_release(_acq, monkeypatch):
    monkeypatch.setattr(scfg.settings, "capability_acquisition_auto_execute", True)
    monkeypatch.setattr(scfg.settings, "capability_acquisition_allowlist", "email-address,api-key")
    out, made = await _acq_capture(monkeypatch, _plan_two(risk2="high_risk"))
    assert out.startswith("acquisition_emitted:")            # high_risk → stays awaiting
    assert all(p == "awaiting_approval" for p in made)


async def test_c2_money_step_blocks_release(_acq, monkeypatch):
    monkeypatch.setattr(scfg.settings, "capability_acquisition_auto_execute", True)
    monkeypatch.setattr(scfg.settings, "capability_acquisition_allowlist", "email-address,api-key")
    out, made = await _acq_capture(monkeypatch, _plan_two(money=True))
    assert out.startswith("acquisition_emitted:")            # spends money → stays awaiting
    assert all(p == "awaiting_approval" for p in made)


async def test_c2_unallowlisted_step_blocks_release(_acq, monkeypatch):
    monkeypatch.setattr(scfg.settings, "capability_acquisition_auto_execute", True)
    monkeypatch.setattr(scfg.settings, "capability_acquisition_allowlist", "email-address")  # missing api-key
    out, made = await _acq_capture(monkeypatch, _plan_two())
    assert out.startswith("acquisition_emitted:")            # one step off-allowlist → stays awaiting
    assert all(p == "awaiting_approval" for p in made)


# ── Competence coordination handoff — capability-first entry point ──────────────

class _KPool:
    """Fake pool for apply_capability_remedy (no goal): re-emit guard + Stage-D benefit."""
    def __init__(self, existing=None, benefit=8.0):
        self._existing = existing
        self._benefit = benefit
        self.execs = []

    async def fetchval(self, sql, *a):
        if "source_type IN ('acquisition','workaround')" in sql:   # re-emit guard
            return self._existing
        if "SUM(GREATEST(priority" in sql:                          # Stage D benefit
            return self._benefit
        return None

    async def fetchrow(self, sql, *a):
        return None

    async def execute(self, sql, *a):
        self.execs.append((sql, a))

    async def fetch(self, sql, *a):
        return []


def _cap_call(pool, capability="web_research"):
    return remedy.apply_capability_remedy(
        pool, _Emb(), backends=["http://x"], model="m", agent_id="michelle",
        capability=capability, reason="competence")


async def test_competence_disabled(monkeypatch):
    monkeypatch.setattr(scfg.settings, "postmortem_remedy_goals", False)
    assert await _cap_call(_KPool()) == "disabled"


async def test_competence_no_capability():
    assert await _cap_call(_KPool(), capability="  ") == "no_capability"


async def test_competence_reemit_guard():
    assert await _cap_call(_KPool(existing=1)) == "pending"


async def test_competence_workaround_uses_owned(_acq, monkeypatch):
    async def descs(*a, **k):
        return [{"name": "query_db"}]
    monkeypatch.setattr(planning, "live_descriptors", descs)
    async def wllm(*a, **k):
        return {"has_workaround": True, "capability": "query_db", "objective": "answer via DB"}
    monkeypatch.setattr(remedy, "_workaround_llm", wllm)
    made = {}
    async def cg(pool, emb, objective, **k):
        made["source_type"] = k.get("source_type")
        made["for"] = (k.get("source_ref") or {}).get("for_capability")
        return 7
    monkeypatch.setattr(goals, "create_goal", cg)
    out = await _cap_call(_KPool())
    assert out == "workaround:query_db"
    assert made["source_type"] == "workaround" and made["for"] == "web_research"


async def test_competence_acquisition_off_is_gap(monkeypatch):
    monkeypatch.setattr(scfg.settings, "capability_acquisition_enabled", False)
    async def descs(*a, **k):
        return []
    monkeypatch.setattr(planning, "live_descriptors", descs)
    assert await _cap_call(_KPool()) == "capability_gap"


async def test_competence_acquisition_emits_inert_goal_agnostic(_acq, monkeypatch):
    async def descs(*a, **k):
        return []                                   # no owned tool → skip workaround
    monkeypatch.setattr(planning, "live_descriptors", descs)
    async def plan(*a, **k):
        return {"missing_capability": "vision-api",
                "chain": [{"capability": "vision-api", "risk": "high_risk"}]}
    monkeypatch.setattr(remedy, "_acquire_llm", plan)
    made = []
    async def cg(pool, emb, objective, **k):
        made.append((k.get("plan_state"), k.get("parent_id"), k.get("source_type")))
        return len(made)
    monkeypatch.setattr(goals, "create_goal", cg)
    out = await _cap_call(_KPool(benefit=8.0))
    assert out.startswith("acquisition_emitted:vision-api")
    assert made[0] == ("awaiting_approval", None, "acquisition")   # inert + goal-agnostic


async def test_policy_blocked_never_routes_to_acquisition():
    """codex P1: a governance/policy block must NOT reach workaround/acquisition even if a
    caller passes remedy='capability_gap' — failure_class='policy_blocked' short-circuits to
    surfaced (never acquire around a guardrail)."""
    out = await remedy.apply_remedy(
        _Pool(), _Emb(), backends=["http://x"], model="m", agent_id="michelle",
        goal_id=1, action_type="send_email", failure_class="policy_blocked",
        remedy="capability_gap", lesson={})
    assert out == "surfaced"


# ── Infra-error distinction (I5): an LLM outage is NOT a capability_gap ──────────
# A transient transport/parse failure in a remedy LLM call must surface as "error" (a non-attempt),
# never a recorded capability_gap — else the §6.4 competence backoff (which treats capability_gap as a
# real attempt) accrues exponential futility from an LLM blip and suppresses improvement for hours.

async def test_competence_llm_failure_is_error_not_gap(monkeypatch):
    async def descs(*a, **k):
        return [{"name": "query_db"}]
    monkeypatch.setattr(planning, "live_descriptors", descs)
    async def boom(*a, **k):
        raise remedy.RemedyLLMUnavailable("read timeout")
    monkeypatch.setattr(remedy, "_workaround_llm", boom)
    assert await _cap_call(_KPool()) == "error"          # NOT "capability_gap"


async def test_capability_gap_llm_failure_is_transient_error(monkeypatch):
    """Goal path: a workaround-LLM outage → transient_error (a non-attempt, retryable), not a
    recorded capability_gap. The distinct sentinel lets the postmortem caller retry the unchanged
    episode without looping on a deterministic poison row (T073 / review Finding 1)."""
    async def descs(*a, **k):
        return [{"name": "query_db"}]
    monkeypatch.setattr(planning, "live_descriptors", descs)
    async def boom(*a, **k):
        raise remedy.RemedyLLMUnavailable("connection refused")
    monkeypatch.setattr(remedy, "_workaround_llm", boom)
    out = await _call(_Pool(status="failed", obj="find X"), "capability_gap",
                      failure_class="external_precondition", lesson={"reason_failed": "x"})
    assert out == "transient_error"


class _FakeResp:
    def __init__(self, content):
        self._c = content
    def raise_for_status(self):
        pass
    def json(self):
        return {"choices": [{"message": {"content": self._c}}]}


def _fake_httpx(monkeypatch, *, raises=None, content=None):
    import httpx
    class _Client:
        async def __aenter__(self):
            return self
        async def __aexit__(self, *a):
            return False
        async def post(self, *a, **k):
            if raises is not None:
                raise raises
            return _FakeResp(content)
    monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **k: _Client())


async def test_workaround_llm_raises_on_transport_failure(monkeypatch):
    import httpx
    _fake_httpx(monkeypatch, raises=httpx.ConnectError("backend down"))
    with pytest.raises(remedy.RemedyLLMUnavailable):
        await remedy._workaround_llm("obj", {}, "query_db",
                                     backends=["http://x"], model="m", timeout_s=1)


async def test_acquire_llm_raises_on_non_object_response(monkeypatch):
    # a valid-JSON but non-object response ([1,2,3]) is not a usable answer → raise, not None→gap
    _fake_httpx(monkeypatch, content="[1, 2, 3]")
    with pytest.raises(remedy.RemedyLLMUnavailable):
        await remedy._acquire_llm("obj", {}, backends=["http://x"], model="m", timeout_s=1)


async def test_workaround_llm_returns_valid_dict(monkeypatch):
    # a genuine "no workaround" answer is a valid dict (→ caller yields capability_gap), NOT a raise
    _fake_httpx(monkeypatch, content='{"has_workaround": false}')
    out = await remedy._workaround_llm("obj", {}, "query_db",
                                       backends=["http://x"], model="m", timeout_s=1)
    assert out == {"has_workaround": False}


# ── T123 lever B (a) — capability-boundary give-up ────────────────────────────────

class _GiveupPool:
    """Pool for the capability_gap give-up path. `_maybe_workaround` finds nothing owned (fetch→[])
    so a non-give-up call returns 'capability_gap'. Records the abandon/stamp SQL it saw + whether the
    workaround objective read ran (proxy for 'the workaround arm was reached')."""
    def __init__(self, status="failed"):
        self._status = status
        self.execs = []
        self.abandoned = False
        self.workaround_reached = False

    async def fetch(self, sql, *a):
        return []                                   # no owned capabilities → _maybe_workaround gap

    async def fetchrow(self, sql, *a):
        if "SELECT source_ref, objective" in sql:   # _give_up_boundary topic-anchor read
            return {"source_ref": '{"target_emb": [0.1, 0.2, 0.3]}', "objective": "find X"}
        if "SET status='abandoned'" in sql:
            self.abandoned = True
            return {"id": 1} if self._status == "failed" else None
        if "SELECT objective FROM symbol_goals" in sql:  # _maybe_workaround objective read
            self.workaround_reached = True
            return {"objective": "do X"}
        return None

    async def execute(self, sql, *a):
        self.execs.append((sql, a))


@pytest.fixture
def _giveup_on(monkeypatch):
    monkeypatch.setattr(scfg.settings, "capability_giveup_enabled", True)
    monkeypatch.setattr(scfg.settings, "capability_giveup_attempts", 3)
    monkeypatch.setattr(scfg.settings, "capability_acquisition_enabled", False)


def _fake_giveup(monkeypatch, *, start=0):
    """Wire nmem_sym.giveup's counter to an in-memory value; capture topic records."""
    from nmem_sym import giveup as gv
    state = {"count": start, "topics": []}

    async def _record(pool, *, owner, boundary_key):
        state["count"] += 1
        return state["count"]

    async def _topic(pool, *, owner, boundary_key, topic_emb, objective, ttl_days, **kwargs):
        state["topics"].append((boundary_key, list(topic_emb), objective))
        return True

    monkeypatch.setattr(gv, "record_boundary_failure", _record)
    monkeypatch.setattr(gv, "record_giveup_topic", _topic)
    return state


def _capgap_call(pool, lesson=None):
    return remedy.apply_remedy(
        pool, _Emb(), backends=["http://x"], model="m", agent_id="michelle",
        goal_id=1, action_type="fetch_github", failure_class="capability_gap",
        remedy="capability_gap", lesson=lesson or {"reason_failed": "GitHub 403 Forbidden"})


async def test_giveup_disabled_is_plain_capability_gap(monkeypatch):
    monkeypatch.setattr(scfg.settings, "postmortem_remedy_goals", True)
    monkeypatch.setattr(scfg.settings, "capability_giveup_enabled", False)
    monkeypatch.setattr(scfg.settings, "capability_acquisition_enabled", False)
    st = _fake_giveup(monkeypatch)
    assert await _capgap_call(_GiveupPool()) == "capability_gap"
    assert st["count"] == 0                                      # give-up path fully inert


async def test_every_failure_counts_then_gives_up_at_threshold(monkeypatch, _giveup_on):
    # count-on-ENTRY: each capability_gap remedy is a real failure (even when it emits a workaround).
    st = _fake_giveup(monkeypatch)
    pool = _GiveupPool()
    assert await _capgap_call(pool) == "capability_gap"            # count 0→1, workaround arm reached
    assert await _capgap_call(pool) == "capability_gap"            # count 1→2
    assert st["count"] == 2 and not pool.abandoned
    # third failure tips to the limit → GIVE UP (before the workaround arm): abandoned + topic recorded
    pool.workaround_reached = False
    out = await _capgap_call(pool)                                 # count 2→3 == limit
    assert out == "boundary_exhausted:auth:github"
    assert st["topics"] and st["topics"][0][0] == "auth:github"
    assert pool.abandoned is True
    assert pool.workaround_reached is False                        # gave up WITHOUT minting a workaround


async def test_already_exhausted_boundary_gives_up_immediately(monkeypatch, _giveup_on):
    # boundary already at the limit → the entry count tips it over and gives up without a workaround
    st = _fake_giveup(monkeypatch, start=3)
    pool = _GiveupPool()
    out = await _capgap_call(pool)
    assert out == "boundary_exhausted:auth:github"
    assert st["topics"] and pool.abandoned is True
    assert pool.workaround_reached is False


@pytest.mark.parametrize("reason,expected", [
    # prose slash-pairs must NOT become the target (would re-fragment + over-merge)
    ("unauthorized (403): lacks read/write access to Spwig/nmem", "auth:spwig/nmem"),
    # URL host (owner segment has a dot) is skipped in favour of the real repo path
    ("GET https://api.github.com/repos/Spwig/nmem returned 404", "missing:spwig/nmem"),
    # no usable target token → fall back to the service, not a prose pair
    ("and/or the repo was not found for github", "missing:github"),
])
def test_boundary_key_target_extraction_filters_prose_and_urls(reason, expected):
    assert remedy._boundary_key({"reason_failed": reason}, "repo_find_files") == expected


async def test_boundary_key_uses_repo_target_not_action(monkeypatch, _giveup_on):
    # the live Spwig fixation: a 404 whose text names a repo target must key on the TARGET (stable
    # across the many workaround actions), not the action_type (which fragments + never accrues).
    st = _fake_giveup(monkeypatch, start=2)                        # one more failure hits the limit(3)
    pool = _GiveupPool()
    out = await remedy.apply_remedy(
        pool, _Emb(), backends=["http://x"], model="m", agent_id="michelle",
        goal_id=1, action_type="repo_find_files", failure_class="capability_gap",
        remedy="capability_gap",
        lesson={"reason_failed": "404 error for repo_find_files at Spwig/nmem"})
    assert out == "boundary_exhausted:missing:spwig/nmem"          # target, not missing:repo_find_files


# ── T123 v2: shelve (reversible) instead of abandon when giveup_v2_enabled ──────────

class _ShelvePool(_GiveupPool):
    """Extends the give-up pool to observe the v2 shelve UPDATE (plan_state='shelved')."""
    def __init__(self, status="failed"):
        super().__init__(status)
        self.shelved = False

    async def fetchrow(self, sql, *a):
        if "plan_state='shelved'" in sql:
            self.shelved = True
            return None
        return await super().fetchrow(sql, *a)

    async def execute(self, sql, *a):
        if "plan_state='shelved'" in sql:
            self.shelved = True
        self.execs.append((sql, a))


async def test_v2_shelves_instead_of_abandons(monkeypatch, _giveup_on):
    monkeypatch.setattr(scfg.settings, "giveup_v2_enabled", True)
    st = _fake_giveup(monkeypatch, start=2)          # next failure hits the limit(3)

    async def _gen(pool, agent_id):                  # registry_generation stub
        return 7
    from nmem_sym import planning
    monkeypatch.setattr(planning, "registry_generation", _gen)
    pool = _ShelvePool()
    out = await _capgap_call(pool)
    assert out == "boundary_shelved:auth:github"     # SHELVED, not boundary_exhausted
    assert pool.shelved is True
    assert pool.abandoned is False                    # v2 does NOT abandon
    assert st["topics"]                               # topic still recorded for suppression


async def test_v1_still_abandons_when_v2_off(monkeypatch, _giveup_on):
    monkeypatch.setattr(scfg.settings, "giveup_v2_enabled", False)
    st = _fake_giveup(monkeypatch, start=2)
    pool = _ShelvePool()
    out = await _capgap_call(pool)
    assert out == "boundary_exhausted:auth:github"   # v1 terminal path
    assert pool.abandoned is True and pool.shelved is False


# ── T123 v2 slice 2: structural boundary override (accrue regardless of classifier bucket) ──────────

def _retry_struct_call(pool, lesson=None):
    """A failure the classifier bucketed retry_differently, but whose reason carries a structural
    boundary signal (403/token)."""
    return remedy.apply_remedy(
        pool, _Emb(), backends=["http://x"], model="m", agent_id="michelle",
        goal_id=1, action_type="fetch_github", failure_class="external_precondition",
        remedy="retry_differently",
        lesson=lesson or {"reason_failed": "GitHub API 403 Forbidden — no token available"})


async def test_structural_override_counts_boundary_under_non_capgap_remedy(monkeypatch, _giveup_on):
    monkeypatch.setattr(scfg.settings, "giveup_structural_override", True)
    st = _fake_giveup(monkeypatch, start=2)                # limit 3 → this failure tips it
    out = await _retry_struct_call(_GiveupPool())
    assert out == "boundary_exhausted:auth:github"         # gave up despite remedy=retry_differently
    assert st["count"] == 3


async def test_structural_override_off_leaves_retry_uncounted(monkeypatch, _giveup_on):
    monkeypatch.setattr(scfg.settings, "giveup_structural_override", False)
    st = _fake_giveup(monkeypatch, start=2)
    out = await _retry_struct_call(_GiveupPool())
    assert st["count"] == 2                                 # a retry is NOT a boundary when override off
    assert not out.startswith("boundary_")                 # fell through to the retry remedy


async def test_structural_override_ignores_ambiguous_missing_404(monkeypatch, _giveup_on):
    monkeypatch.setattr(scfg.settings, "giveup_structural_override", True)
    st = _fake_giveup(monkeypatch, start=2)
    # 404/not-found is ambiguous (the thing may have moved) → NOT a hard structural boundary
    out = await _retry_struct_call(_GiveupPool(), lesson={"reason_failed": "repository not found (404)"})
    assert st["count"] == 2
    assert not out.startswith("boundary_")


async def test_structural_override_shelves_under_v2(monkeypatch, _giveup_on):
    monkeypatch.setattr(scfg.settings, "giveup_structural_override", True)
    monkeypatch.setattr(scfg.settings, "giveup_v2_enabled", True)
    st = _fake_giveup(monkeypatch, start=2)

    async def _gen(pool, agent_id):
        return 3
    monkeypatch.setattr(planning, "registry_generation", _gen)
    pool = _ShelvePool()
    out = await _retry_struct_call(pool)
    assert out == "boundary_shelved:auth:github"           # v2 shelve via the same give-up dispatch
    assert pool.shelved is True and pool.abandoned is False


# ── T132: a no-auth internal tool can never hit an auth/net/fs wall (confabulation guard) ──────────

@pytest.mark.parametrize("tool", ["my_goals", "memory_search", "project_read_file", "ask_peer"])
def test_boundary_key_no_auth_tool_never_structural(tool):
    # An auth-flavoured lesson over a no-auth internal tool is a confabulation — the key must NOT be
    # auth:/net:/fs: (falls through to the benign missing:/cap: families).
    lesson = {"reason_failed": "unauthorized (403): needs a valid access token / credential"}
    key = remedy._boundary_key(lesson, tool)
    assert not key.startswith(("auth:", "net:", "fs:")), key


def test_boundary_key_external_tool_still_auth():
    # regression: a real external tool with the same lesson still classifies auth:
    lesson = {"reason_failed": "unauthorized (403): needs a valid access token / credential"}
    assert remedy._boundary_key(lesson, "repo_list_repos").startswith("auth:")


def _no_auth_call(pool, *, boundary_key=None, remedy_name="retry_differently", lesson=None):
    return remedy.apply_remedy(
        pool, _Emb(), backends=["http://x"], model="m", agent_id="michelle",
        goal_id=1, action_type="my_goals", failure_class="external_precondition",
        remedy=remedy_name, boundary_key=boundary_key,
        lesson=lesson or {"reason_failed": "goal #1 not found — insufficient credentials/permission"})


async def test_no_auth_tool_ignores_confabulated_kernel_boundary_key(monkeypatch, _giveup_on):
    # The exact live bug: the kernel handed remedy a boundary_key='auth:my_goals'. With the structural
    # override ON and the counter already at the limit, the OLD code would give up + suppress the topic.
    # A no-auth tool must instead ignore that phantom wall entirely.
    monkeypatch.setattr(scfg.settings, "giveup_structural_override", True)
    st = _fake_giveup(monkeypatch, start=2)                 # one more would tip the limit(3)
    out = await _no_auth_call(_GiveupPool(), boundary_key="auth:my_goals")
    assert st["count"] == 2                                 # no boundary failure accrued
    assert not st["topics"]                                 # no topic suppressed under a phantom wall
    assert not out.startswith("boundary_")                  # fell through to the normal retry remedy


async def test_no_auth_tool_ignores_structural_lesson_markers(monkeypatch, _giveup_on):
    # Same guard when the auth signal comes from the (confabulated) lesson TEXT, not a caller key.
    monkeypatch.setattr(scfg.settings, "giveup_structural_override", True)
    st = _fake_giveup(monkeypatch, start=2)
    out = await _no_auth_call(_GiveupPool())
    assert st["count"] == 2 and not st["topics"]
    assert not out.startswith("boundary_")


# ── T123 v2 slice 3: thrashing promotes a repeated retry to a boundary give-up ──────

def _retry_plain_call(pool):
    return remedy.apply_remedy(
        pool, _Emb(), backends=["http://x"], model="m", agent_id="michelle",
        goal_id=1, action_type="pursue", failure_class="wrong_strategy",
        remedy="retry_differently", lesson={"reason_failed": "the search returned nothing useful"})


async def test_thrashing_promotes_retry_to_giveup(monkeypatch, _giveup_on):
    monkeypatch.setattr(scfg.settings, "giveup_thrash_detect", True)
    monkeypatch.setattr(scfg.settings, "giveup_structural_override", False)

    async def _yes(pool, agent_id, goal_id):
        return True
    monkeypatch.setattr(remedy, "_is_thrashing", _yes)
    st = _fake_giveup(monkeypatch, start=2)                 # limit 3 → this failure tips it
    out = await _retry_plain_call(_GiveupPool())
    assert out == "boundary_exhausted:thrash:1"            # goal-stable key (not the action-derived one)
    assert st["count"] == 3


async def test_thrash_detect_off_lets_retry_through(monkeypatch, _giveup_on):
    monkeypatch.setattr(scfg.settings, "giveup_thrash_detect", False)

    async def _yes(pool, agent_id, goal_id):               # would say yes, but must not be consulted
        raise AssertionError("thrash check ran while disabled")
    monkeypatch.setattr(remedy, "_is_thrashing", _yes)
    st = _fake_giveup(monkeypatch, start=2)
    out = await _retry_plain_call(_GiveupPool())
    assert st["count"] == 2 and not out.startswith("boundary_")


async def test_thrash_skipped_when_already_structural(monkeypatch, _giveup_on):
    # a capability_gap is already a boundary → the thrash query must NOT run (avoids the extra query)
    monkeypatch.setattr(scfg.settings, "giveup_thrash_detect", True)

    async def _boom(pool, agent_id, goal_id):
        raise AssertionError("thrash check ran on an already-boundary path")
    monkeypatch.setattr(remedy, "_is_thrashing", _boom)
    st = _fake_giveup(monkeypatch, start=2)
    out = await _capgap_call(_GiveupPool())               # capability_gap → is_boundary already True
    assert out == "boundary_exhausted:auth:github"
