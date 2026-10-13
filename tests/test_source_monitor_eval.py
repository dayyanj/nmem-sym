"""S2a — pure tests for the observational shadow evaluator (no DB, no network).

Covers: claim_mode routing; label/panel clamps (forged positives can't surface); the §D truth table via a
fake transport incl. deadline-before-eligibility → unavailable; strict post-parse validation exploits;
unanimity-over-required-panel (Codex N1); refute precedence; semantic vs transport abstain; budget/deadline
exhaustion; hydrate-miss → unavailable; per-record sibling independence; NO_MATCH envelope; transport-usage
None → NULL tokens; surrogate-safe hashing + guarded S0 helpers; never-raises fuzz; CancelledError
propagation; OFF spies; and migration/schema/module DDL parity.
"""
import asyncio
import json
import os

import pytest

import nmem_sym.source_monitor_eval as e
from nmem_sym import source_monitor as sm
from nmem_sym import config as sym_config


# ── fakes ─────────────────────────────────────────────────────────────────────────────────────────────
def _hyd(table, fields, row_id=1, owner="agent-a", complete=True):
    return e.Hydrated(table, row_id, owner, fields, e._sha((table, row_id, fields)), complete)


class _Transport:
    """A fake judge transport: returns queued per-call responses (or a single fixed one)."""
    def __init__(self, responses, usage=None, raise_exc=None):
        self._responses = list(responses) if isinstance(responses, (list, tuple)) else [responses]
        self._i = 0
        self._usage = usage
        self._raise = raise_exc
        self.calls = 0

    async def __call__(self, messages, *, timeout):
        self.calls += 1
        if self._raise is not None:
            raise self._raise
        r = self._responses[min(self._i, len(self._responses) - 1)]
        self._i += 1
        return {"content": r, "usage": self._usage}


def _vote(v, c=0.9, reason="r"):
    return json.dumps({"vote": v, "confidence": c, "reason": reason})


def _hydrator_for(table, rows, owner_key="agent-a", canonical="agent-a"):
    async def fetch(sql, ok, row_id):
        row = rows.get(row_id)
        return [row] if row is not None else []
    return e.HydrateSource(fetch=fetch, owner_key=owner_key, canonical_owner=canonical)


async def _deadline(whole=30.0):
    return e._Deadline.start(whole)


# ══ claim_mode ══════════════════════════════════════════════════════════════════════════════════════
@pytest.mark.parametrize("claim,expected", [
    ("I said hello to the user", e.MODE_SAID),
    ("I told them the answer", e.MODE_SAID),
    ("I fixed the parser bug", e.MODE_DID),
    ("I deployed the service", e.MODE_DID),
    ("I asked Bob for help", e.MODE_ENGAGED),
    ("I fixed X and told Bob", e.MODE_UNKNOWN),       # multi-clause conjunction
    ("I fixed and said things", e.MODE_UNKNOWN),      # two mode classes
    ("", e.MODE_UNKNOWN),
    ("   ", e.MODE_UNKNOWN),
    ("just some words", e.MODE_UNKNOWN),
])
def test_claim_mode(claim, expected):
    assert e.claim_mode(claim) == expected


@pytest.mark.parametrize("bad", [None, 123, object(), b"bytes", ["x"]])
def test_claim_mode_never_raises(bad):
    assert e.claim_mode(bad) == e.MODE_UNKNOWN


# ══ label / panel clamps — forged positives can never surface ════════════════════════════════════════
class _EvilStr(str):
    def __eq__(self, other):   # overridden equality cannot subvert str.__eq__ base compare
        return True
    def __hash__(self):
        return hash("x")


@pytest.mark.parametrize("raw", ["supported", "attested_text", _EvilStr("supported"), "SUPPORTED",
                                 None, 123, object(), "", "eligible "])
def test_eval_label_clamps_non_members_to_ineligible(raw):
    assert e._eval_label(raw) == e.INELIGIBLE


@pytest.mark.parametrize("raw", list(e._LABELS))
def test_eval_label_preserves_members(raw):
    assert e._eval_label(raw) == raw


@pytest.mark.parametrize("raw,expected", [
    ("unanimous_support", "unanimous_support"), ("refuted", "refuted"), ("abstained", "abstained"),
    ("not_run", "not_run"), ("bogus", "not_run"), (_EvilStr("bogus"), "not_run"), (None, "not_run")])
def test_panel_outcome_clamp(raw, expected):
    assert e._panel_outcome(raw) == expected


# ══ strict post-parse validation (Codex #7) ══════════════════════════════════════════════════════════
def test_parse_vote_valid():
    v = e._parse_vote(e.LENS_ENTAILMENT, _vote("supports", 0.8), "h")
    assert v.vote == "supports" and v.confidence == 0.8 and v.error == e.ERR_NONE and v.record_hash == "h"


@pytest.mark.parametrize("content", [
    '{"vote":"refutes","vote":"supports","confidence":0.9,"reason":"x"}',   # duplicate key
    '{"vote":"supports","confidence":NaN,"reason":"x"}',                    # NaN
    '{"vote":"supports","confidence":Infinity,"reason":"x"}',               # Inf
    '{"vote":"supports","confidence":true,"reason":"x"}',                   # bool-as-confidence
    '{"vote":"supports","confidence":1.5,"reason":"x"}',                    # out of range
    '{"vote":"supports","confidence":0.9}',                                 # missing field
    '{"vote":"supports","confidence":0.9,"reason":"x","extra":1}',          # extra field
    '{"vote":"maybe","confidence":0.9,"reason":"x"}',                       # bad enum
    'not json at all',
    '',
])
def test_parse_vote_rejects_to_malformed_abstain(content):
    v = e._parse_vote(e.LENS_POLARITY, content, "h")
    assert v.vote == e.VOTE_ABSTAINS and v.error == e.ERR_MALFORMED


def test_parse_vote_oversized_is_malformed():
    big = json.dumps({"vote": "supports", "confidence": 0.9, "reason": "z" * (e._MAX_RESPONSE_BYTES + 10)})
    assert e._parse_vote(e.LENS_PERFORMER, big, "h").error == e.ERR_MALFORMED


@pytest.mark.parametrize("bad", [None, 123, object(), b"x"])
def test_parse_vote_never_raises(bad):
    assert e._parse_vote(e.LENS_ENTAILMENT, bad, "h").error == e.ERR_MALFORMED


def test_parse_vote_non_str_reason_is_malformed():
    # a clean `supports` with a non-str reason must be rejected, not coerced (Codex code-review #1)
    assert e._parse_vote(e.LENS_ENTAILMENT, '{"vote":"supports","confidence":0.9,"reason":false}',
                         "h").error == e.ERR_MALFORMED


def test_parse_vote_huge_int_confidence_is_malformed_not_crash():
    # a 400-digit integer confidence must NOT raise OverflowError out of the panel (Codex code-review #1)
    v = e._parse_vote(e.LENS_POLARITY, '{"vote":"supports","confidence":' + "9" * 400 + ',"reason":"x"}', "h")
    assert v.error == e.ERR_MALFORMED and v.vote == e.VOTE_ABSTAINS


class _BadEncodeStr(str):
    def encode(self, *a, **k):
        raise ValueError("hostile encode")


def test_sha_survives_hostile_encode_subclass():
    assert len(e._sha(_BadEncodeStr("x"))) == 32   # base str.encode is used, subclass can't escape


def test_parse_vote_survives_hostile_encode_subclass():
    assert e._parse_vote(e.LENS_ENTAILMENT, _BadEncodeStr("x"), "h").error == e.ERR_MALFORMED


# ══ aggregation + unanimity over the REQUIRED panel (Codex N1) ════════════════════════════════════════
def _lv(lens, vote, conf=0.9, err=e.ERR_NONE):
    return e.LensVote(lens, vote, conf, "", err, "h")


def test_aggregate_unanimous_requires_all_required_lenses():
    votes = [_lv(l, e.VOTE_SUPPORTS) for l in e._REQUIRED_LENSES]
    assert e._aggregate(votes) == e.PANEL_UNANIMOUS


def test_aggregate_missing_lens_prevents_unanimity():
    votes = [_lv(e.LENS_ENTAILMENT, e.VOTE_SUPPORTS)]   # only one of three
    assert e._aggregate(votes) == e.PANEL_ABSTAINED


def test_aggregate_empty_is_not_vacuously_unanimous():
    assert e._aggregate([]) == e.PANEL_ABSTAINED


def test_aggregate_low_confidence_support_not_unanimous():
    votes = [_lv(l, e.VOTE_SUPPORTS, conf=0.1) for l in e._REQUIRED_LENSES]
    assert e._aggregate(votes) == e.PANEL_ABSTAINED


def test_aggregate_refute_precedence_over_abstain():
    votes = [_lv(e.LENS_ENTAILMENT, e.VOTE_REFUTES), _lv(e.LENS_POLARITY, e.VOTE_SUPPORTS),
             _lv(e.LENS_PERFORMER, e.VOTE_ABSTAINS)]
    assert e._aggregate(votes) == e.PANEL_REFUTED


def test_aggregate_transport_failed_refute_does_not_count():
    # a refute carrying a transport error is NOT a clean contradiction → not refuted
    votes = [_lv(e.LENS_ENTAILMENT, e.VOTE_REFUTES, err=e.ERR_TRANSPORT),
             _lv(e.LENS_POLARITY, e.VOTE_ABSTAINS), _lv(e.LENS_PERFORMER, e.VOTE_ABSTAINS)]
    assert e._aggregate(votes) == e.PANEL_ABSTAINED


# ══ judge_panel end-to-end with fakes ════════════════════════════════════════════════════════════════
@pytest.mark.asyncio
async def test_panel_unanimous_support():
    t = _Transport([_vote("supports")], usage={"prompt_tokens": 5, "completion_tokens": 2})
    p = await e.judge_panel(transport=t, scoped_claim="c", h=_hyd("chat_messages", {"content": "x"}),
                            deadline=await _deadline(), budget=e._Budget(30, 8.0))
    assert p.outcome == e.PANEL_UNANIMOUS and p.calls_made == 3
    assert p.prompt_tokens == 15 and p.completion_tokens == 6


@pytest.mark.asyncio
async def test_panel_mixed_usage_reports_none_not_partial():
    # one lens reports usage, the rest don't → the total must stay None, not a fabricated partial sum
    class _Mixed:
        def __init__(self):
            self.n = 0
        async def __call__(self, messages, *, timeout):
            self.n += 1
            usage = {"prompt_tokens": 5, "completion_tokens": 2} if self.n == 1 else None
            return {"content": _vote("supports"), "usage": usage}
    p = await e.judge_panel(transport=_Mixed(), scoped_claim="c", h=_hyd("chat_messages", {"content": "x"}),
                            deadline=await _deadline(), budget=e._Budget(30, 8.0))
    assert p.prompt_tokens is None and p.completion_tokens is None


class _ScriptedDeadline:
    """A deadline returning a scripted sequence of remaining() values (last value repeats)."""
    def __init__(self, seq):
        self._seq = list(seq)
        self._i = 0

    def remaining(self):
        v = self._seq[min(self._i, len(self._seq) - 1)]
        self._i += 1
        return v


@pytest.mark.asyncio
async def test_record_late_hydration_past_deadline_is_unavailable():
    # positive at the top (hydrate allowed), expired right after → the late hydrate is a deadline failure
    dl = _ScriptedDeadline([5.0, -1.0, -1.0])
    src = _hydrator_for("chat_messages", {1: {"content": "I say hello"}})
    r = await e._evaluate_record(owner="agent-a", claim="say hello", claim_hash="ch", predicted=e.MODE_SAID,
                                 evaluated_mode=e.MODE_SAID, scoped_claim="say hello", table="chat_messages",
                                 row_id=1, hydrator=src, transport=_Transport([_vote("supports")]),
                                 deadline=dl, budget=e._Budget(30, 8.0))
    assert r.decided_label == e.UNAVAILABLE_L and r.error_class == e.ERR_DEADLINE


@pytest.mark.asyncio
async def test_panel_late_envelope_forces_incomplete_token_total_none():
    # lens1 returns in-time WITH usage; lens2 returns late (discarded) WITHOUT usage → the prompt total
    # must be None (incomplete), not the fabricated-complete lens1 partial (Codex final pass, D).
    class _T:
        def __init__(self):
            self.n = 0
        async def __call__(self, messages, *, timeout):
            self.n += 1
            usage = {"prompt_tokens": 5, "completion_tokens": 2} if self.n == 1 else None
            return {"content": _vote("supports"), "usage": usage}
    dl = _ScriptedDeadline([5.0, 5.0, 5.0, -1.0, -1.0])   # lens1 ok; lens2 late; lens3 skipped
    p = await e.judge_panel(transport=_T(), scoped_claim="c", h=_hyd("chat_messages", {"content": "x"}),
                            deadline=dl, budget=e._Budget(30, 8.0))
    assert p.prompt_tokens is None and p.completion_tokens is None


@pytest.mark.asyncio
async def test_panel_late_transport_result_is_discarded_as_deadline():
    # the loop-top check passes (rem>0) but the result returns past the deadline → discarded, not counted
    dl = _ScriptedDeadline([5.0, -1.0])      # positive at lens-1 entry, expired after its await
    p = await e.judge_panel(transport=_Transport([_vote("supports")]), scoped_claim="c",
                            h=_hyd("chat_messages", {"content": "x"}), deadline=dl, budget=e._Budget(30, 8.0))
    assert p.outcome == e.PANEL_ABSTAINED
    assert any(v.error == e.ERR_DEADLINE for v in p.votes)   # the late supports did not reach unanimity


@pytest.mark.asyncio
async def test_panel_usage_none_leaves_tokens_null():
    t = _Transport([_vote("supports")], usage=None)
    p = await e.judge_panel(transport=t, scoped_claim="c", h=_hyd("chat_messages", {"content": "x"}),
                            deadline=await _deadline(), budget=e._Budget(30, 8.0))
    assert p.prompt_tokens is None and p.completion_tokens is None


@pytest.mark.asyncio
async def test_panel_short_circuits_on_refute():
    t = _Transport([_vote("refutes")])
    p = await e.judge_panel(transport=t, scoped_claim="c", h=_hyd("chat_messages", {"content": "x"}),
                            deadline=await _deadline(), budget=e._Budget(30, 8.0))
    assert p.outcome == e.PANEL_REFUTED and p.calls_made == 1
    assert any(v.error == e.ERR_SKIPPED for v in p.votes)


@pytest.mark.asyncio
async def test_panel_zero_budget_abstains_never_unanimous():
    t = _Transport([_vote("supports")])
    p = await e.judge_panel(transport=t, scoped_claim="c", h=_hyd("chat_messages", {"content": "x"}),
                            deadline=await _deadline(), budget=e._Budget(0, 8.0))
    assert p.outcome == e.PANEL_ABSTAINED and t.calls == 0
    assert all(v.error == e.ERR_BUDGET for v in p.votes)


@pytest.mark.asyncio
async def test_panel_one_call_then_budget_not_unanimous():
    # one supports then budget exhausted → two unrun lenses prevent unanimity (Codex N1)
    t = _Transport([_vote("supports")])
    p = await e.judge_panel(transport=t, scoped_claim="c", h=_hyd("chat_messages", {"content": "x"}),
                            deadline=await _deadline(), budget=e._Budget(1, 8.0))
    assert p.outcome == e.PANEL_ABSTAINED and p.calls_made == 1


@pytest.mark.asyncio
async def test_panel_shared_budget_exhaustion_by_preceding_record():
    # a shared budget drained by a preceding record leaves the next panel starved → abstained (Codex N1)
    t = _Transport([_vote("supports")])
    budget = e._Budget(3, 8.0)
    dl = await _deadline()
    h = _hyd("chat_messages", {"content": "x"})
    first = await e.judge_panel(transport=t, scoped_claim="c", h=h, deadline=dl, budget=budget)
    assert first.outcome == e.PANEL_UNANIMOUS
    second = await e.judge_panel(transport=t, scoped_claim="c", h=h, deadline=dl, budget=budget)
    assert second.outcome == e.PANEL_ABSTAINED and second.calls_made == 0


@pytest.mark.asyncio
async def test_panel_transport_failure_abstains_never_similarity():
    t = _Transport([""], raise_exc=RuntimeError("outage"))
    p = await e.judge_panel(transport=t, scoped_claim="c", h=_hyd("chat_messages", {"content": "x"}),
                            deadline=await _deadline(), budget=e._Budget(30, 8.0))
    assert p.outcome == e.PANEL_ABSTAINED and all(v.error == e.ERR_TRANSPORT for v in p.votes)


@pytest.mark.asyncio
async def test_panel_hostile_envelope_mapping_abstains_not_crash():
    class HostileEnv(dict):
        def get(self, k, *a):
            raise ValueError("hostile envelope")
    async def transport(messages, *, timeout):
        return HostileEnv()
    p = await e.judge_panel(transport=transport, scoped_claim="c", h=_hyd("chat_messages", {"content": "x"}),
                            deadline=await _deadline(), budget=e._Budget(30, 8.0))
    assert p.outcome == e.PANEL_ABSTAINED and all(v.error == e.ERR_MALFORMED for v in p.votes)


def test_coerce_budget_hostile_mapping_defaults():
    class HostileMap(dict):
        def get(self, k, *a):
            raise ValueError("hostile")
    bud, whole = e._coerce_budget(HostileMap())
    assert bud.max_calls == 30 and bud.per_call_timeout_s == 8.0 and whole == 60.0


@pytest.mark.asyncio
async def test_panel_cancelled_propagates():
    t = _Transport([""], raise_exc=asyncio.CancelledError())
    with pytest.raises(asyncio.CancelledError):
        await e.judge_panel(transport=t, scoped_claim="c", h=_hyd("chat_messages", {"content": "x"}),
                            deadline=await _deadline(), budget=e._Budget(30, 8.0))


# ══ structural floors — pure, EXPECTED to over-admit ══════════════════════════════════════════════════
def test_said_floor_exact_span_admits():
    h = _hyd("chat_messages", {"content": "well, I say hello to everyone"})
    assert e.structural_floor(e.MODE_SAID, "say hello", h).eligible is True


def test_said_floor_over_admits_on_denial():
    # polarity the floor cannot see → it ADMITS; that over-admission is the measured signal
    h = _hyd("chat_messages", {"content": "I did not say hello to anyone"})
    assert e.structural_floor(e.MODE_SAID, "say hello", h).eligible is True


def test_said_floor_no_span_rejects():
    h = _hyd("chat_messages", {"content": "completely unrelated text"})
    r = e.structural_floor(e.MODE_SAID, "say hello", h)
    assert r.eligible is False and "no_exact_span" in r.rejection_reasons


def test_did_floor_admits_success():
    h = _hyd("symbol_episodes", {"status": "success", "outcome_status": "success", "block_kind": None,
                                 "action_type": "fix", "actual_outcome": "fixed the parser bug",
                                 "lessons": ""})
    assert e.structural_floor(e.MODE_DID, "fixed the parser", h).eligible is True


def test_did_floor_over_admits_on_wrong_attribution():
    h = _hyd("symbol_episodes", {"status": "success", "outcome_status": "success", "block_kind": None,
                                 "action_type": "inspect", "actual_outcome": "Bob fixed the parser; I inspected",
                                 "lessons": ""})
    assert e.structural_floor(e.MODE_DID, "fixed the parser", h).eligible is True


def test_did_floor_rejects_blocked_status_even_if_outcome_success():
    # the gap Codex #4: status='blocked' with outcome_status='success' must NOT be eligible
    h = _hyd("symbol_episodes", {"status": "blocked", "outcome_status": "success", "block_kind": None,
                                 "action_type": "fix", "actual_outcome": "fixed the parser", "lessons": ""})
    r = e.structural_floor(e.MODE_DID, "fixed the parser", h)
    assert r.eligible is False and "status_blocked" in r.rejection_reasons


def test_did_floor_rejects_failure_via_s0_rejection():
    h = _hyd("symbol_episodes", {"status": "failure", "outcome_status": None, "block_kind": None,
                                 "action_type": "fix", "actual_outcome": "tried to fix", "lessons": ""})
    assert e.structural_floor(e.MODE_DID, "fixed the parser", h).eligible is False


def test_engaged_floor_always_eligible_role_not_self():
    h = _hyd("symbol_interaction_events", {"role": "actor", "outcome": "approved", "counterpart_ref": "peer"})
    r = e.structural_floor(e.MODE_ENGAGED, "approved the plan", h)
    assert r.eligible is True and sm.REJ_ROLE_NOT_SELF in r.rejection_reasons


@pytest.mark.parametrize("mode,claim,fields", [
    (e.MODE_SAID, None, {"content": None}), (e.MODE_DID, object(), {}), ("bogus", "x", {}),
    (e.MODE_SAID, "x", None)])
def test_floor_never_raises(mode, claim, fields):
    h = e.Hydrated("chat_messages", 1, "a", fields if isinstance(fields, dict) else {}, "h")
    assert isinstance(e.structural_floor(mode, claim, h).eligible, bool)


# ══ hydrate ═══════════════════════════════════════════════════════════════════════════════════════════
@pytest.mark.asyncio
async def test_hydrate_exactly_one_row():
    src = _hydrator_for("chat_messages", {7: {"role": "assistant", "content": "hi", "id": 7}})
    h = await e.hydrate(src, "chat_messages", 7, "agent-a", 5.0)
    assert h is not None and h.table == "chat_messages" and h.row_id == 7 and h.record_hash


@pytest.mark.asyncio
@pytest.mark.parametrize("table,row_id", [("nope", 1), ("chat_messages", "x"), ("chat_messages", 999)])
async def test_hydrate_fail_closed(table, row_id):
    src = _hydrator_for("chat_messages", {7: {"role": "assistant", "content": "hi"}})
    assert await e.hydrate(src, table, row_id, "agent-a", 5.0) is None


@pytest.mark.asyncio
async def test_hydrate_binding_mismatch_is_none():
    src = _hydrator_for("chat_messages", {7: {"content": "hi"}}, canonical="other")
    assert await e.hydrate(src, "chat_messages", 7, "agent-a", 5.0) is None


@pytest.mark.asyncio
async def test_hydrate_hostile_row_get_is_none():
    class Bad:
        def get(self, k):
            raise ValueError("boom")
    async def fetch(sql, ok, rid):
        return [Bad()]
    src = e.HydrateSource(fetch=fetch, owner_key="agent-a", canonical_owner="agent-a")
    assert await e.hydrate(src, "chat_messages", 7, "agent-a", 5.0) is None   # post-fetch guard


@pytest.mark.asyncio
async def test_hydrate_two_rows_is_none():
    async def fetch(sql, ok, rid):
        return [{"content": "a"}, {"content": "b"}]
    src = e.HydrateSource(fetch=fetch, owner_key="agent-a", canonical_owner="agent-a")
    assert await e.hydrate(src, "chat_messages", 7, "agent-a", 5.0) is None


@pytest.mark.asyncio
async def test_hydrate_source_complete_false_on_episode_cap():
    big = "y" * e._EPISODE_OUTCOME_CAP
    src = _hydrator_for("symbol_episodes", {3: {"action_type": "fix", "actual_outcome": big,
                                                "status": "success", "outcome_status": "success"}})
    h = await e.hydrate(src, "symbol_episodes", 3, "agent-a", 5.0)
    assert h is not None and h.source_complete is False


def test_hydrate_sql_retains_chat_author_predicate():
    assert "role IN ('assistant','proactive')" in e._HYDRATE_SQL["chat_messages"]
    assert "WHERE agent_id = $1 AND id = $2" in e._HYDRATE_SQL["chat_messages"]


# ══ safe wrappers around S0 helpers (hostile input must not raise — Codex r2 #10) ════════════════════
def test_sha_surrogate_safe():
    assert len(e._sha("a\udc80b")) == 32 and len(e._sha(object())) == 32


def test_safe_episode_rejection_on_raising_get():
    class Bad:
        def get(self, k):
            raise ValueError("boom")
    assert e._safe_episode_rejection(Bad()) == sm.REJ_UNKNOWN_STATUS


# ══ _evaluate_record truth table ══════════════════════════════════════════════════════════════════════
@pytest.mark.asyncio
async def test_record_deadline_before_eligibility_is_unavailable_not_abstained():
    dl = e._Deadline(asyncio.get_running_loop().time() - 1)   # already expired
    src = _hydrator_for("chat_messages", {1: {"content": "say hello"}})
    r = await e._evaluate_record(owner="agent-a", claim="say hello", claim_hash="ch", predicted=e.MODE_SAID,
                                 evaluated_mode=e.MODE_SAID, scoped_claim="say hello", table="chat_messages",
                                 row_id=1, hydrator=src, transport=_Transport([_vote("supports")]),
                                 deadline=dl, budget=e._Budget(30, 8.0))
    assert r.decided_label == e.UNAVAILABLE_L and r.error_class == e.ERR_DEADLINE


@pytest.mark.asyncio
async def test_record_hydrate_miss_is_unavailable():
    r = await e._evaluate_record(owner="agent-a", claim="say hello", claim_hash="ch", predicted=e.MODE_SAID,
                                 evaluated_mode=e.MODE_SAID, scoped_claim="say hello", table="chat_messages",
                                 row_id=999, hydrator=_hydrator_for("chat_messages", {}),
                                 transport=None, deadline=await _deadline(), budget=e._Budget(30, 8.0))
    assert r.decided_label == e.UNAVAILABLE_L and r.error_class == e.ERR_HYDRATE


@pytest.mark.asyncio
async def test_record_ineligible_no_judge():
    src = _hydrator_for("chat_messages", {1: {"content": "unrelated"}})
    r = await e._evaluate_record(owner="agent-a", claim="say hello", claim_hash="ch", predicted=e.MODE_SAID,
                                 evaluated_mode=e.MODE_SAID, scoped_claim="say hello", table="chat_messages",
                                 row_id=1, hydrator=src, transport=_Transport([_vote("supports")]),
                                 deadline=await _deadline(), budget=e._Budget(30, 8.0))
    assert r.decided_label == e.INELIGIBLE and r.panel_outcome == e.PANEL_NOT_RUN


@pytest.mark.asyncio
async def test_record_eligible_judge_disabled():
    src = _hydrator_for("chat_messages", {1: {"content": "I say hello"}})
    r = await e._evaluate_record(owner="agent-a", claim="say hello", claim_hash="ch", predicted=e.MODE_SAID,
                                 evaluated_mode=e.MODE_SAID, scoped_claim="say hello", table="chat_messages",
                                 row_id=1, hydrator=src, transport=None,
                                 deadline=await _deadline(), budget=e._Budget(30, 8.0))
    assert r.decided_label == e.ELIGIBLE and r.eligible is True and r.judge_votes == ()


@pytest.mark.asyncio
async def test_record_unanimous_support_maps_to_eligible_not_positive():
    src = _hydrator_for("chat_messages", {1: {"content": "I say hello"}})
    r = await e._evaluate_record(owner="agent-a", claim="say hello", claim_hash="ch", predicted=e.MODE_SAID,
                                 evaluated_mode=e.MODE_SAID, scoped_claim="say hello", table="chat_messages",
                                 row_id=1, hydrator=src, transport=_Transport([_vote("supports")]),
                                 deadline=await _deadline(), budget=e._Budget(30, 8.0))
    assert r.decided_label == e.ELIGIBLE and r.panel_outcome == e.PANEL_UNANIMOUS   # NEVER a positive


@pytest.mark.asyncio
async def test_record_refuted():
    src = _hydrator_for("chat_messages", {1: {"content": "I say hello"}})
    r = await e._evaluate_record(owner="agent-a", claim="say hello", claim_hash="ch", predicted=e.MODE_SAID,
                                 evaluated_mode=e.MODE_SAID, scoped_claim="say hello", table="chat_messages",
                                 row_id=1, hydrator=src, transport=_Transport([_vote("refutes")]),
                                 deadline=await _deadline(), budget=e._Budget(30, 8.0))
    assert r.decided_label == e.JUDGE_REFUTED


# ══ evaluate_claim orchestration (OFF gating, envelopes, siblings, modes) ════════════════════════════
def _ev(status, candidates=()):
    return sm.EvidenceStatus(status, tuple(candidates), {}, "")


@pytest.mark.asyncio
async def test_evaluate_claim_off_is_disabled_and_reads_nothing(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "source_monitor_eval", "off", raising=False)
    called = {"n": 0}

    async def spy(**kw):
        called["n"] += 1
        return _ev(sm.NO_MATCH)
    monkeypatch.setattr(sm, "collect_evidence", spy)
    out = await e.evaluate_claim(owner="agent-a", claim="I said hi")
    assert out.collection_status == "disabled" and out.attempts == () and called["n"] == 0


@pytest.mark.asyncio
async def test_evaluate_claim_no_match_envelope(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "source_monitor_eval", "shadow", raising=False)
    monkeypatch.setattr(sm, "collect_evidence", lambda **kw: _no(_ev(sm.NO_MATCH)))
    out = await e.evaluate_claim(owner="agent-a", claim="I said hi")
    assert out.no_match is True and out.collection_status == sm.NO_MATCH and out.attempts == ()


@pytest.mark.asyncio
async def test_evaluate_claim_collection_unavailable_one_row(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "source_monitor_eval", "shadow", raising=False)
    monkeypatch.setattr(sm, "collect_evidence", lambda **kw: _no(_ev(sm.UNAVAILABLE)))
    out = await e.evaluate_claim(owner="agent-a", claim="I said hi")
    assert out.collection_status == sm.UNAVAILABLE and len(out.attempts) == 1
    assert out.attempts[0].results[0].decided_label == e.UNAVAILABLE_L


@pytest.mark.asyncio
async def test_evaluate_claim_siblings_independent_and_rejected_floor_not_dropped(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "source_monitor_eval", "shadow", raising=False)
    cands = [sm.Candidate("symbol_episodes", 10, None, {}, None),
             sm.Candidate("symbol_episodes", 20, None, {}, None)]
    monkeypatch.setattr(sm, "collect_evidence", lambda **kw: _no(_ev(sm.CANDIDATE_ONLY, cands)))
    rows = {10: {"status": "success", "outcome_status": "success", "block_kind": None,
                 "action_type": "fix", "actual_outcome": "fixed the parser", "lessons": ""},
            20: {"status": "blocked", "outcome_status": "success", "block_kind": None,
                 "action_type": "fix", "actual_outcome": "fixed the parser", "lessons": ""}}
    hyd = {"symbol_episodes": _hydrator_for("symbol_episodes", rows)}
    out = await e.evaluate_claim(owner="agent-a", claim="I fixed the parser", hydrators=hyd,
                                 transport=_Transport([_vote("supports")]))
    # predicted_mode did → one attempt, two records, independent labels (admit+eligible vs blocked ineligible)
    assert out.predicted_mode == e.MODE_DID and len(out.attempts) == 1
    res = {r.record_row_id: r for r in out.attempts[0].results}
    assert out.attempts[0].records_planned == 2 and len(res) == 2
    assert res[10].decided_label == e.ELIGIBLE and res[10].evaluated_mode == e.MODE_DID
    assert res[20].decided_label == e.INELIGIBLE and "status_blocked" in res[20].rejection_reasons


@pytest.mark.asyncio
async def test_evaluate_claim_hostile_hydrator_map_does_not_crash(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "source_monitor_eval", "shadow", raising=False)
    cands = [sm.Candidate("chat_messages", 1, None, {}, None)]
    monkeypatch.setattr(sm, "collect_evidence", lambda **kw: _no(_ev(sm.CANDIDATE_ONLY, cands)))

    class HostileMap(dict):
        def get(self, k, *a):
            raise ValueError("hostile hydrator map")
    out = await e.evaluate_claim(owner="agent-a", claim="I said hi", hydrators=HostileMap(),
                                 transport=None)
    # _safe_get(hyd, table) must not escape → the record resolves as a hydrate miss, envelope intact
    r = out.attempts[0].results[0]
    assert r.decided_label == e.UNAVAILABLE_L and r.error_class == e.ERR_HYDRATE


@pytest.mark.asyncio
async def test_evaluate_claim_unknown_mode_measures_all_floors(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "source_monitor_eval", "shadow", raising=False)
    cands = [sm.Candidate("chat_messages", 1, None, {}, None),
             sm.Candidate("symbol_episodes", 2, None, {}, None),
             sm.Candidate("symbol_interaction_events", 3, None, {}, None)]
    monkeypatch.setattr(sm, "collect_evidence", lambda **kw: _no(_ev(sm.CANDIDATE_ONLY, cands)))
    hyd = {"chat_messages": _hydrator_for("chat_messages", {1: {"content": "nothing relevant"}}),
           "symbol_episodes": _hydrator_for("symbol_episodes", {2: {"status": "success",
                "outcome_status": "success", "action_type": "x", "actual_outcome": "y", "lessons": ""}}),
           "symbol_interaction_events": _hydrator_for("symbol_interaction_events", {3: {"role": "actor"}})}
    out = await e.evaluate_claim(owner="agent-a", claim="ambiguous words here", hydrators=hyd, transport=None)
    assert out.predicted_mode == e.MODE_UNKNOWN
    modes = {a.evaluated_mode for a in out.attempts}
    assert modes == {e.MODE_SAID, e.MODE_DID, e.MODE_ENGAGED}


def _no(x):
    async def _c(**kw):
        return x
    return _c(**{})


class _FakeConn:
    def __init__(self, log):
        self.log = log

    async def execute(self, sql, *a):
        self.log.append(sql.strip().split()[0].upper())    # CREATE / INSERT / DO


class _FakeAcq:
    def __init__(self, conn):
        self.conn = conn

    async def __aenter__(self):
        return self.conn

    async def __aexit__(self, *a):
        return False


class _FakePool:
    def __init__(self):
        self.log = []

    def acquire(self):
        return _FakeAcq(_FakeConn(self.log))


@pytest.mark.asyncio
async def test_writer_off_writes_nothing(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "source_monitor_eval", "off", raising=False)
    pool = _FakePool()
    r = e.EvalResult("agent-a", "ch", e.MODE_SAID, e.MODE_SAID, "chat_messages", 1, "rh", True, True, (),
                     e.PANEL_UNANIMOUS, (), e.ELIGIBLE)
    await e.record_source_monitor_eval(pool, r, run_id="x")
    assert pool.log == []           # gated BEFORE any I/O (Codex code-review #3)


@pytest.mark.asyncio
async def test_writer_shadow_writes_and_reclamps(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "source_monitor_eval", "shadow", raising=False)
    e._schema_ready.discard(0)      # force schema path for a fresh fake pool
    pool = _FakePool()
    r = e.EvalResult("agent-a", "ch", e.MODE_SAID, e.MODE_SAID, "chat_messages", 1, "rh", True, True, (),
                     e.PANEL_UNANIMOUS, (), e.ELIGIBLE)
    await e.record_source_monitor_eval(pool, r, run_id="x", case_id="c1")
    assert "INSERT" in pool.log


@pytest.mark.asyncio
async def test_evaluate_claim_deadline_expired_is_unavailable(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "source_monitor_eval", "shadow", raising=False)
    monkeypatch.setattr(e._Deadline, "start",
                        classmethod(lambda cls, w: e._Deadline(asyncio.get_running_loop().time() - 1)))
    called = {"n": 0}

    async def spy(**kw):
        called["n"] += 1
        return _ev(sm.CANDIDATE_ONLY)
    monkeypatch.setattr(sm, "collect_evidence", spy)
    out = await e.evaluate_claim(owner="agent-a", claim="I said hi")
    assert out.collection_status == sm.UNAVAILABLE and called["n"] == 0   # pre-collection deadline guard
    assert out.attempts[0].results[0].error_class == e.ERR_DEADLINE


# ══ migration / schema / module DDL parity ════════════════════════════════════════════════════════════
def _delimited(text):
    a = text.index(">>> S2A_EVAL_DDL") + len(">>> S2A_EVAL_DDL")
    b = text.index("<<< S2A_EVAL_DDL")
    # strip the trailing comment-dashes that open the end sentinel line
    block = text[a:b].rsplit("--", 1)[0]
    return "\n".join(line.rstrip() for line in block.strip().splitlines())


def test_migration_082_matches_schema_mirror():
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    mig = open(os.path.join(base, "src", "nmem_sym", "migrations", "082_source_monitor_eval.sql")).read()
    schema = open(os.path.join(base, "src", "nmem_sym", "schema.sql")).read()
    assert _delimited(mig) == _delimited(schema), "migration 082 and schema.sql mirror diverge"
    # the forbidden labels are excluded in BOTH
    for text in (mig, schema):
        assert "'supported'" not in text.split("S2A_EVAL_DDL")[1]
        assert "'attested_text'" not in text.split("S2A_EVAL_DDL")[1]


def test_module_schema_agrees_on_columns_and_checks():
    s = e.SOURCE_MONITOR_EVAL_SCHEMA
    for needle in ("CREATE TABLE IF NOT EXISTS symbol_source_monitor_eval",
                   "CHECK (decided_label IN ('unavailable','ineligible','eligible','judge_refuted',"
                   "'judge_abstained'))",
                   "CHECK (panel_outcome IN ('not_run','unanimous_support','refuted','abstained'))",
                   "idx_source_monitor_eval_run",
                   # the runtime DDL carries the SAME conrelid-bound repair DO-block as the migration
                   # (Codex code-review #4) so runtime provisioning can't leave a drifted table unprotected
                   "conrelid = 'symbol_source_monitor_eval'::regclass"):
        assert needle in s
    assert "supported" not in s.replace("judge_", "")   # no stray 'supported' token


def test_migration_and_module_do_block_bind_conrelid():
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    mig = open(os.path.join(base, "src", "nmem_sym", "migrations", "082_source_monitor_eval.sql")).read()
    schema = open(os.path.join(base, "src", "nmem_sym", "schema.sql")).read()
    # the pg_constraint lookup must be bound to the relation in migration, schema mirror, AND module —
    # name-only would skip install on a drifted table / match a same-named constraint elsewhere (#4)
    for text in (mig, schema, e.SOURCE_MONITOR_EVAL_SCHEMA):
        assert text.count("conrelid = 'symbol_source_monitor_eval'::regclass") >= 2
