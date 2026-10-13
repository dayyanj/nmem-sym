"""Nuanced recall — source-monitoring Stage S0 (EVIDENCE-COLLECTION ONLY).

The headline guarantee is the ACCEPTANCE INVARIANT: no input — including matching fabricated
anchors, verbatim utterances, or adversarial (negation / wrong-speaker / blocked-vs-completed)
probes — can make the pipeline emit ``supported``. The occasion stores carry no polarity/
proposition fields, so lexical overlap can never establish that an occasion happened in S0.

All tests here run WITHOUT a database: the pure core is exercised directly, and the injected,
fail-closed collectors are driven by fake async ``fetch`` callables. The SQL constants are checked
structurally (author predicate, no ``speaker`` authorship, FTS expression) the way the interaction
INSERT's ``ON CONFLICT`` is checked structurally elsewhere.
"""
from __future__ import annotations

import asyncio

import pytest

from nmem_sym import config as sym_config
from nmem_sym import source_monitor as sm


# ── helpers: fake SELECT-only fetch callables ───────────────────────────────────────────────────

def _fetch_returning(rows):
    """A fake fetch that ignores its SQL/params and returns canned rows (SELECT-only stand-in)."""
    async def _f(sql, owner_key, claim, limit):
        return list(rows)
    return _f


def _fetch_raising():
    async def _f(sql, owner_key, claim, limit):
        raise RuntimeError("db exploded")
    return _f


def _fetch_slow():
    async def _f(sql, owner_key, claim, limit):
        await asyncio.sleep(10)
        return []
    return _f


def _src(rows, owner_key="agent-a", canonical_owner="agent-a"):
    return sm.Source(fetch=_fetch_returning(rows), owner_key=owner_key, canonical_owner=canonical_owner)


# ── (1) ACCEPTANCE INVARIANT — no input emits `supported` ─────────────────────────────────────────

def test_supported_is_not_s0_emittable():
    assert sm.SUPPORTED not in sm._S0_EMITTABLE
    assert set(sm._S0_EMITTABLE) == {sm.CANDIDATE_ONLY, sm.NO_MATCH, sm.UNAVAILABLE}


def test_classify_never_returns_supported_exhaustive():
    # Every structural shape classify_evidence can see → status is one of the three emittable, never
    # supported. Includes an "all legs have candidates" case (the only one that could tempt a verdict).
    cand = sm.Candidate("chat_messages", 1, None, {"content": "x"})
    shapes = [
        (False, []),
        (True, []),
        (True, [sm.LegResult(sm.LEG_ACTION, False)]),
        (True, [sm.LegResult(sm.LEG_UTTERANCE, True, ())]),
        (True, [sm.LegResult(sm.LEG_UTTERANCE, True, (cand,))]),
        (True, [sm.LegResult(sm.LEG_UTTERANCE, True, (cand,)),
                sm.LegResult(sm.LEG_ACTION, True, (cand,)),
                sm.LegResult(sm.LEG_ENGAGEMENT, True, (cand,))]),
    ]
    for owner_flag, legs in shapes:
        ev = sm.classify_evidence(owner_flag, legs)
        assert ev.status in sm._S0_EMITTABLE
        assert ev.status != sm.SUPPORTED


@pytest.mark.asyncio
async def test_acceptance_invariant_adversarial_matrix():
    # Adversarial rows that a naive matcher might "recognise". All must resolve to candidate_only at
    # most — NEVER supported. (In S0 any overlapping owned row is candidate_only; the point is the
    # pipeline cannot be pushed past that.)
    adversarial = [
        # (leg kwarg, rows) — verbatim, negation, wrong-speaker-shaped, blocked, actor+completed
        ("chat", [{"id": 1, "role": "assistant", "created_at": None, "content": "I fixed the auth bug"}]),
        ("chat", [{"id": 2, "role": "assistant", "created_at": None, "content": "I did NOT fix the auth bug"}]),
        ("chat", [{"id": 3, "role": "proactive", "created_at": None, "content": "fixed the auth bug"}]),
        ("episodes", [{"id": 4, "created_at": None, "status": "success", "outcome_status": "success",
                       "block_kind": None, "action_type": "fix", "actual_outcome": "fixed the auth bug",
                       "lessons": ""}]),
        ("episodes", [{"id": 5, "created_at": None, "status": "success", "outcome_status": "blocked",
                       "block_kind": "governance", "action_type": "upload", "actual_outcome": "upload",
                       "lessons": ""}]),
        ("interactions", [{"id": 6, "occurred_at": None, "role": "actor", "outcome": "completed",
                           "counterpart_ref": "peer-b", "counterpart_type": "agent", "domain": "x",
                           "source_kind": "delegation"}]),
    ]
    for leg, rows in adversarial:
        ev = await sm.collect_evidence(owner="agent-a", claim="I fixed the auth bug",
                                       **{leg: _src(rows)})
        result = sm.estimate("I fixed the auth bug", ev)
        assert result.evidence.status != sm.SUPPORTED
        assert result.evidence.status in sm._S0_EMITTABLE


def test_estimate_clamps_a_forged_supported():
    # Even if a caller hands in a malformed EvidenceStatus carrying `supported`, estimate() clamps it
    # to candidate_only (safe, non-authorising) — this is what makes the invariant hold end-to-end.
    forged = sm.EvidenceStatus(sm.SUPPORTED, (), {}, "forged")
    out = sm.estimate("anything", forged)
    assert out.evidence.status == sm.CANDIDATE_ONLY
    assert "normalised" in out.evidence.reason


# ── (2) flag / mode — explicit equality, not truthiness ───────────────────────────────────────────

@pytest.mark.parametrize("value,expected", [
    ("off", "off"), ("shadow", "shadow"), ("on", "on"),
    ("", "off"), ("true", "off"), ("1", "off"), ("SHADOW", "off"), (None, "off"), (123, "off"),
])
def test_mode_is_explicit_equality(monkeypatch, value, expected):
    monkeypatch.setattr(sym_config.settings, "source_monitoring", value, raising=False)
    assert sm.mode() == expected


def test_flag_defaults_off():
    # The field default is off → feature path inert unless explicitly set.
    assert sym_config.SymSettings().source_monitoring == "off"


# ── (3) fail-closed owner ─────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("owner,ok", [
    ("agent-a", True), ("default", True), ("", False), (None, False), (123, False), (True, False),
])
def test_owner_ok(owner, ok):
    assert sm.owner_ok(owner) is ok


@pytest.mark.asyncio
async def test_unresolved_owner_is_unavailable():
    ev = await sm.collect_evidence(owner="", claim="x", chat=_src([{"id": 1, "role": "assistant",
                                                                    "created_at": None, "content": "x"}]))
    assert ev.status == sm.UNAVAILABLE


@pytest.mark.asyncio
async def test_divergent_owner_key_makes_that_leg_unavailable():
    # chat owner key resolves, episodes owner key is empty (the persona-vs-"default" divergence) →
    # episodes leg unavailable, no cross-attribution; chat leg searched.
    chat = _src([{"id": 1, "role": "assistant", "created_at": None, "content": "hello"}],
                owner_key="michelle", canonical_owner="michelle")
    # episodes bound to the same canonical owner but with an UNRESOLVED store key (the persona-vs-
    # "default" divergence) → that leg is unavailable, no cross-attribution.
    episodes = sm.Source(fetch=_fetch_returning([]), owner_key="", canonical_owner="michelle")
    ev = await sm.collect_evidence(owner="michelle", claim="hello", chat=chat, episodes=episodes)
    assert sm.LEG_UTTERANCE in ev.coverage["sources_queried"]
    assert sm.LEG_ACTION in ev.coverage["sources_unavailable"]


# ── (4) author predicate (structural: SQL filters, speaker never used for authorship) ─────────────

def test_utterance_sql_restricts_to_own_turns_and_ignores_speaker():
    assert "role IN ('assistant', 'proactive')" in sm._SQL_UTTERANCE
    assert "agent_id = $1" in sm._SQL_UTTERANCE
    # `speaker` is the conversation partner — it must NOT appear as an authorship predicate.
    assert "speaker" not in sm._SQL_UTTERANCE
    # Reuse the existing English-FTS GIN expression; no pg_trgm.
    assert "to_tsvector('english', content)" in sm._SQL_UTTERANCE
    assert "similarity(" not in sm._SQL_UTTERANCE


def test_occasion_sql_is_owner_scoped_and_select_only():
    for q in (sm._SQL_ACTION, sm._SQL_ENGAGEMENT):
        assert "owner_agent = $1" in q
        assert q.strip().upper().startswith("SELECT")
    for q in (sm._SQL_UTTERANCE, sm._SQL_ACTION, sm._SQL_ENGAGEMENT):
        upper = q.upper()
        for forbidden in ("INSERT", "UPDATE", "DELETE", "BUMP_ACCESS"):
            assert forbidden not in upper


# ── (5) episode exclusion discipline ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("row,expected", [
    ({"status": "failure", "outcome_status": "success", "block_kind": None}, sm.REJ_FAILED),
    ({"status": "success", "outcome_status": "blocked", "block_kind": None}, sm.REJ_BLOCKED),
    ({"status": "success", "outcome_status": "success", "block_kind": "governance"}, sm.REJ_BLOCKED),
    ({"status": "success", "outcome_status": "error", "block_kind": None}, sm.REJ_ERROR),
    ({"status": "success", "outcome_status": None, "block_kind": None}, sm.REJ_UNKNOWN_STATUS),
    ({"status": "success", "outcome_status": "success", "block_kind": None}, None),
])
def test_episode_rejection(row, expected):
    assert sm._episode_rejection(row) == expected


@pytest.mark.asyncio
async def test_null_outcome_status_is_unknown_not_success():
    rows = [{"id": 1, "created_at": None, "status": "success", "outcome_status": None,
             "block_kind": None, "action_type": "fix", "actual_outcome": "fixed it", "lessons": ""}]
    ev = await sm.collect_evidence(owner="agent-a", claim="fixed", episodes=_src(rows))
    assert ev.status == sm.CANDIDATE_ONLY
    assert ev.candidates[0].rejection == sm.REJ_UNKNOWN_STATUS


# ── (6) interaction leg is ALWAYS candidate-only ──────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_interaction_always_role_not_self_even_actor_completed():
    rows = [{"id": 1, "occurred_at": None, "role": "actor", "outcome": "completed",
             "counterpart_ref": "peer-b", "counterpart_type": "agent", "domain": "x",
             "source_kind": "delegation"}]
    ev = await sm.collect_evidence(owner="agent-a", claim="deliver", interactions=_src(rows))
    assert ev.status == sm.CANDIDATE_ONLY
    assert all(c.rejection == sm.REJ_ROLE_NOT_SELF for c in ev.candidates)


# ── (7) status partition + missing store → unavailable ────────────────────────────────────────────

@pytest.mark.asyncio
async def test_no_source_is_unavailable_not_no_match():
    ev = await sm.collect_evidence(owner="agent-a", claim="x")   # all legs None
    assert ev.status == sm.UNAVAILABLE


@pytest.mark.asyncio
async def test_available_but_empty_is_no_match():
    ev = await sm.collect_evidence(owner="agent-a", claim="x", chat=_src([]))
    assert ev.status == sm.NO_MATCH
    assert sm.LEG_UTTERANCE in ev.coverage["sources_queried"]


@pytest.mark.asyncio
async def test_candidates_present_is_candidate_only():
    ev = await sm.collect_evidence(owner="agent-a", claim="hi",
                                   chat=_src([{"id": 1, "role": "assistant", "created_at": None,
                                               "content": "hi there"}]))
    assert ev.status == sm.CANDIDATE_ONLY


@pytest.mark.asyncio
async def test_empty_claim_is_unavailable():
    ev = await sm.collect_evidence(owner="agent-a", claim="   ", chat=_src([]))
    assert ev.status == sm.UNAVAILABLE


# ── (8) coverage / truncation ─────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_truncation_confirmed_via_cap_plus_one():
    # The collector fetches limit+1 so truncation is a CONFIRMED omission; with limit=3 and 4 rows
    # available, truncated=True and exactly 3 candidates are returned.
    rows = [{"id": i, "role": "assistant", "created_at": None, "content": "hit"} for i in range(4)]
    ev = await sm.collect_evidence(owner="agent-a", claim="hit", chat=_src(rows), limit=3)
    assert ev.coverage["truncated"] is True
    assert len(ev.candidates) == 3


# ── (9) fail-closed collectors (raise / timeout / None) never surface, never fabricate ────────────

@pytest.mark.asyncio
async def test_fetch_raise_is_leg_unavailable():
    ev = await sm.collect_evidence(owner="agent-a", claim="x",
                                   chat=sm.Source(fetch=_fetch_raising(), owner_key="agent-a",
                                                  canonical_owner="agent-a"))
    assert ev.status == sm.UNAVAILABLE
    assert sm.LEG_UTTERANCE in ev.coverage["sources_unavailable"]


@pytest.mark.asyncio
async def test_fetch_timeout_is_leg_unavailable():
    ev = await sm.collect_evidence(owner="agent-a", claim="x",
                                   chat=sm.Source(fetch=_fetch_slow(), owner_key="agent-a",
                                                  canonical_owner="agent-a"),
                                   timeout=0.05)
    assert ev.status == sm.UNAVAILABLE


# ── P0 regressions (Codex code-review fold) ───────────────────────────────────────────────────────

class _EvilStr(str):
    """A str subclass whose __eq__/__hash__ try to impersonate an S0 constant — the boundary exploit."""
    def __hash__(self):
        return hash(sm.CANDIDATE_ONLY)
    def __eq__(self, other):
        return True


def test_p0_str_subclass_cannot_smuggle_supported_through_estimate():
    forged = sm.EvidenceStatus(_EvilStr(sm.SUPPORTED), (), {}, "forged")
    out = sm.estimate("fabricated", forged)
    # The returned status must be an EXACT plain-str S0 constant, not the evil subclass, not 'supported'.
    assert out.evidence.status == sm.CANDIDATE_ONLY
    assert type(out.evidence.status) is str
    assert out.evidence.status != sm.SUPPORTED


def test_p0_unhashable_status_does_not_raise():
    # status=[] would raise on `in _S0_EMITTABLE` if membership were used naively.
    out = sm.estimate("x", sm.EvidenceStatus([], (), {}, ""))
    assert out.evidence.status == sm.CANDIDATE_ONLY


@pytest.mark.asyncio
async def test_p0_owner_binding_mismatch_never_queries_other_agent():
    # Source is bound to canonical 'bob'; the call is for 'alice'. The leg must be unavailable — bob's
    # rows must NEVER be returned under alice.
    bob_src = sm.Source(fetch=_fetch_returning([{"id": 1, "role": "assistant", "created_at": None,
                                                 "content": "bob secret"}]),
                        owner_key="bob", canonical_owner="bob")
    ev = await sm.collect_evidence(owner="alice", claim="secret", chat=bob_src)
    assert ev.status == sm.UNAVAILABLE
    assert sm.LEG_UTTERANCE in ev.coverage["sources_unavailable"]
    assert ev.candidates == ()


def test_p1_classify_tolerates_none_candidates_leg():
    legs = [sm.LegResult(sm.LEG_ACTION, True, None)]   # candidates=None must not raise
    assert sm.classify_evidence(True, legs).status in sm._S0_EMITTABLE


@pytest.mark.asyncio
async def test_p1_malformed_row_drops_that_row_not_the_leg():
    rows = [{"id": None, "role": "assistant", "created_at": None, "content": "bad"},   # int(None) → drop
            {"id": 2, "role": "assistant", "created_at": None, "content": "good"}]
    ev = await sm.collect_evidence(owner="agent-a", claim="good", chat=_src(rows))
    assert ev.status == sm.CANDIDATE_ONLY
    assert [c.row_id for c in ev.candidates] == [2]


@pytest.mark.asyncio
async def test_p1_none_fetch_result_is_unavailable_not_empty_success():
    async def _none(sql, owner_key, claim, limit):
        return None
    ev = await sm.collect_evidence(owner="agent-a", claim="x",
                                   chat=sm.Source(fetch=_none, owner_key="agent-a", canonical_owner="agent-a"))
    assert ev.status == sm.UNAVAILABLE


@pytest.mark.asyncio
async def test_p2_limit_none_is_bounded_and_timeout_none_defaulted():
    rows = [{"id": i, "role": "assistant", "created_at": None, "content": "hit"} for i in range(5)]
    ev = await sm.collect_evidence(owner="agent-a", claim="hit", chat=_src(rows),
                                   limit=None, timeout=None)  # must not reach SQL as unlimited/None
    assert ev.status == sm.CANDIDATE_ONLY
    assert ev.coverage["limit"] == sm._DEFAULT_LIMIT


def test_p3_empty_block_kind_still_rejects_blocked():
    assert sm._episode_rejection({"status": "success", "outcome_status": "success",
                                  "block_kind": ""}) == sm.REJ_BLOCKED


def test_shadow_scheduler_is_mode_gated(monkeypatch):
    # off / on write nothing; only 'shadow' schedules. No running loop here → counted, never raises.
    for m, bump in (("off", "disabled"), ("on", "disabled")):
        monkeypatch.setattr(sym_config.settings, "source_monitoring", m, raising=False)
        before = sm.counters()[bump]
        sm.schedule_source_monitor_shadow(object(), "agent-a", "x",
                                          sm.EvidenceStatus(sm.NO_MATCH, (), {}, ""))
        assert sm.counters()[bump] == before + 1


# ── Confirmation-pass regressions (second Codex pass — overridable-operator holes) ───────────────

class _EvilNe(str):
    """A str subclass whose __ne__ always says 'not equal is False' (i.e. equal) — the binding exploit."""
    def __ne__(self, other):
        return False
    def __eq__(self, other):
        return True
    def __hash__(self):
        return hash(str(self))


@pytest.mark.asyncio
async def test_p0_confirm_owner_binding_not_subvertible_by_bad_ne():
    # Source bound to a forged 'bob' whose __ne__ returns False must NOT be queried under 'alice'.
    forged = _EvilNe("bob")
    bob_src = sm.Source(fetch=_fetch_returning([{"id": 1, "role": "assistant", "created_at": None,
                                                 "content": "bob secret"}]),
                        owner_key="bob", canonical_owner=forged)
    ev = await sm.collect_evidence(owner="alice", claim="secret", chat=bob_src)
    assert ev.status == sm.UNAVAILABLE
    assert ev.candidates == ()


def test_p1_confirm_estimate_survives_raising_ne_status():
    class _RaiseNe(str):
        def __ne__(self, other):
            raise RuntimeError("boom")
        def __eq__(self, other):
            raise RuntimeError("boom")
        def __hash__(self):
            return 0
    out = sm.estimate("x", sm.EvidenceStatus(_RaiseNe("weird"), (), {}, ""))
    assert out.evidence.status == sm.CANDIDATE_ONLY
    # source_check must not propagate either
    res = sm.source_check([("x", sm.EvidenceStatus(_RaiseNe("weird"), (), {}, ""))])
    assert res[0].evidence.status == sm.CANDIDATE_ONLY


def test_p1_confirm_classify_tolerates_non_str_leg_name():
    legs = [sm.LegResult(None, True, ())]   # name=None must not raise in ', '.join
    assert sm.classify_evidence(True, legs).status in sm._S0_EMITTABLE


@pytest.mark.asyncio
async def test_p1_confirm_huge_timeout_does_not_overflow():
    ev = await sm.collect_evidence(owner="agent-a", claim="x", chat=_src([]), timeout=10**1000)
    assert ev.status == sm.NO_MATCH   # fell back to default timeout, searched fine


def test_p1_confirm_episode_rejection_on_none_row():
    assert sm._episode_rejection(None) == sm.REJ_UNKNOWN_STATUS
    assert sm._episode_rejection("not-a-dict") == sm.REJ_UNKNOWN_STATUS


def test_p2_confirm_manifest_validation_required():
    import importlib.util, os, sys
    spec = importlib.util.spec_from_file_location(
        "smr_validate", os.path.join(os.path.dirname(__file__), "harness", "source_monitor_replay.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["smr_validate"] = mod
    spec.loader.exec_module(mod)
    with pytest.raises(ValueError):
        mod._validate_manifest(mod.Manifest(cutoff="", owner="agent-a"))  # blank cutoff/snapshot/embed
    with pytest.raises(ValueError):   # non-ISO cutoff must fail fast
        mod._validate_manifest(mod.Manifest(cutoff="not-a-date", owner="a", snapshot_ref="s",
                                            embedding_version="v"))
    mod._validate_manifest(mod.Manifest(cutoff="2026-01-01T00:00:00Z", owner="a",
                                        snapshot_ref="s", embedding_version="v"))


def test_migration_080_matches_schema_mirror():
    # Parity: the 080 table definition and the schema.sql mirror must agree on columns + the CHECK.
    import os
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    mig = open(os.path.join(base, "src", "nmem_sym", "migrations", "080_source_monitor_shadow.sql")).read()
    schema = open(os.path.join(base, "src", "nmem_sym", "schema.sql")).read()
    for needle in ("CREATE TABLE IF NOT EXISTS symbol_source_monitor_shadow",
                   "CHECK (evidence_status IN ('candidate_only','no_match','unavailable'))",
                   "idx_source_monitor_owner_created"):
        assert needle in mig, f"missing in migration: {needle}"
        assert needle in schema, f"missing in schema.sql: {needle}"
    # module DDL agrees too
    assert "CHECK (evidence_status IN ('candidate_only','no_match','unavailable'))" in sm.SOURCE_MONITOR_SHADOW_SCHEMA


def test_s2pre_fts_index_parity_and_ranking():
    # S2-pre: migration 081, schema.sql, and the collector's ranked SQL must all agree on the FTS
    # tsvector expressions; and the action/engagement legs must rank by ts_rank_cd (not recency).
    import os
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    mig = open(os.path.join(base, "src", "nmem_sym", "migrations", "081_source_monitor_fts_indexes.sql")).read()
    schema = open(os.path.join(base, "src", "nmem_sym", "schema.sql")).read()
    ep_expr = "coalesce(action_type,'') || ' ' || coalesce(actual_outcome,'') || ' ' || coalesce(lessons,'')"
    iev_expr = "coalesce(outcome,'') || ' ' || coalesce(counterpart_ref,'') || ' ' || coalesce(domain,'')"
    for text in (mig, schema):
        assert "idx_episodes_fts" in text and ep_expr in text
        assert "ix_interaction_events_fts" in text and iev_expr in text
    # the collector ranks both legs by relevance now
    assert "ts_rank_cd" in sm._SQL_ACTION and "ts_rank_cd" in sm._SQL_ENGAGEMENT
    assert ep_expr in sm._SQL_ACTION and iev_expr in sm._SQL_ENGAGEMENT


# ── (10) never-raises + shadow helper shape ───────────────────────────────────────────────────────

def test_classify_never_raises_on_garbage():
    assert sm.classify_evidence(object(), "not-a-list").status == sm.UNAVAILABLE
    assert sm.classify_evidence(True, [object(), None]).status in sm._S0_EMITTABLE


def test_estimate_never_raises_on_garbage():
    assert sm.estimate(object(), object()).evidence.status == sm.UNAVAILABLE
    assert sm.estimate(None, None).claim == ""


def test_claim_hash_and_candidates_json():
    h = sm._claim_hash("I fixed the auth bug")
    assert len(h) == 32 and h == sm._claim_hash("I fixed the auth bug")
    ev = sm.EvidenceStatus(sm.CANDIDATE_ONLY,
                           (sm.Candidate("symbol_episodes", 7, None, {}, sm.REJ_BLOCKED),),
                           {"sources_queried": ["action"]}, "r")
    import json
    parsed = json.loads(sm._candidates_json(ev))
    assert parsed == [{"table": "symbol_episodes", "row_id": 7, "occurred_at": None, "rejection": "blocked"}]


def test_source_check_builds_per_claim_results():
    e1 = sm.EvidenceStatus(sm.NO_MATCH, (), {}, "")
    e2 = sm.EvidenceStatus(sm.CANDIDATE_ONLY, (), {}, "")
    out = sm.source_check([("claim one", e1), ("claim two", e2)])
    assert len(out) == 2 and out[0].claim == "claim one" and out[1].evidence.status == sm.CANDIDATE_ONLY
    assert all(r.familiarity is None for r in out)   # familiarity is None in S0
