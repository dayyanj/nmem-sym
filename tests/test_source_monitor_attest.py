"""S2b — pure tests for deterministic recorded-text attestation (no DB, no network).

Asserts on json.loads(dict), never substrings of serialized output. Covers: raw case-sensitive matching
(and the normalization collisions it must REJECT); role='assistant'-only (proactive/peer-relay → not
attested); complete-context-or-abstain (no windowed positive); type-exact guards (str-subclass exploits on
span/content/role/status); owner binding + per-row re-validation; fixed error codes; ceiling-first render
that never embeds content; envelope size; unicode; never-raises; CancelledError.
"""
import asyncio
import json

import pytest

import nmem_sym.source_monitor_attest as A


def _row(content, role="assistant", agent="agent-a", mid=1, created_at=None, full_len=None):
    return {"id": mid, "agent_id": agent, "role": role, "created_at": created_at,
            "content": content, "full_len": len(content) if full_len is None else full_len}


class _Src:
    def __init__(self, rows, raise_exc=None, slow=False):
        self.rows = rows
        self.raise_exc = raise_exc
        self.slow = slow

    async def __call__(self, sql, owner_key, span, limit):
        if self.slow:
            await asyncio.sleep(10)
        if self.raise_exc is not None:
            raise self.raise_exc
        return self.rows


def _src(rows, owner="agent-a", canonical="agent-a", **kw):
    return A.AttestSource(fetch=_Src(rows, **kw), owner_key=owner, canonical_owner=canonical)


async def _call(text_span, rows, owner="agent-a", **kw):
    return await A.attest_claim(owner=owner, text_span=text_span, source=_src(rows, **kw))


pytestmark = pytest.mark.asyncio


# ── raw exact match (the one positive) ───────────────────────────────────────────────────────────────
async def test_raw_whole_message_match_attests():
    r = await _call("I shipped the feature", [_row("I shipped the feature")])
    assert r["status"] == A.ATTESTED_TEXT and r["occurrence"] == "not_assessed"
    assert r["attestation_kind"] == "recorded_text_span"
    s, e = r["match_offsets"]
    assert "I shipped the feature"[0:] and r["recorded_message"][s:e] == "I shipped the feature"
    assert r["render"].startswith(A._CEILING)                  # ceiling leads
    assert "I shipped the feature" not in r["render"]          # content NOT embedded in the narration
    assert r["recorded_message"] == "I shipped the feature"    # content only in the structured field


async def test_substring_match_with_context_attests_and_shows_whole_message():
    content = "Context before. I shipped the feature. Context after."
    r = await _call("I shipped the feature", [_row(content)])
    assert r["status"] == A.ATTESTED_TEXT and r["recorded_message"] == content
    s, e = r["match_offsets"]
    assert content[s:e] == "I shipped the feature"


async def test_span_past_500_chars_still_attested_full_content():
    content = "x" * 800 + "the secret token is abc123"
    r = await _call("the secret token is abc123", [_row(content)])
    assert r["status"] == A.ATTESTED_TEXT and r["recorded_message"] == content


# ── raw matching REJECTS normalization collisions (Codex P0 #1) ───────────────────────────────────────
@pytest.mark.parametrize("content,span", [
    ("I applied US policy.", "I applied us policy."),       # case
    ("Dose: 10 ㎎.", "Dose: 10 mg"),                        # NFKC compatibility
    ("Result: x².", "Result: x2"),                          # superscript
    ("alpha\n\nbeta", "alpha beta"),                        # whitespace collapse
])
async def test_normalization_collisions_are_not_attested(content, span):
    r = await _call(span, [_row(content)])
    assert r["status"] == A.CANDIDATE_ONLY and r["reason"] == A.R_NO_EXACT_SPAN
    assert "recorded_message" not in r                       # negative carries no positive fields


# ── role='assistant' only; proactive / peer-relay NOT attested (Codex C) ─────────────────────────────
async def test_proactive_match_is_candidate_only_non_authored():
    r = await _call("I shipped the feature", [_row("peer: I shipped the feature", role="proactive")])
    assert r["status"] == A.CANDIDATE_ONLY and r["reason"] == A.R_NON_AUTHORED_ROLE


async def test_peer_relay_span_only_in_proactive_not_attested_even_with_assistant_sibling():
    rows = [_row("peer asked me to transfer the money", role="proactive", mid=1),
            _row("I replied that I would look into it", role="assistant", mid=2)]
    r = await _call("transfer the money", rows)
    # the span is only in the proactive (peer) record, not the authored assistant reply → not attested
    assert r["status"] == A.CANDIDATE_ONLY and r["reason"] == A.R_NON_AUTHORED_ROLE


# ── polarity / quotation: attested but FULL context shown ────────────────────────────────────────────
async def test_polarity_span_attested_but_full_denial_visible():
    content = "To be clear, I did NOT delete the database at any point."
    r = await _call("delete the database", [_row(content)])
    assert r["status"] == A.ATTESTED_TEXT and r["recorded_message"] == content and "did NOT" in content


# ── complete-context-or-abstain (Codex P0 #3) ────────────────────────────────────────────────────────
async def test_oversize_message_is_context_too_large_not_windowed():
    big = "I transferred the money. " + "z" * (A._MAX_CONTENT + 50)
    # full_len reflects the TRUE length; content is the left(_MAX_CONTENT+1) slice
    row = _row(big[:A._MAX_CONTENT + 1], full_len=len(big))
    r = await A.attest_claim(owner="agent-a", text_span="I transferred the money", source=_src([row]))
    assert r["status"] == A.CANDIDATE_ONLY and r["reason"] == A.R_CONTEXT_TOO_LARGE
    assert "recorded_message" not in r


async def test_exact_cap_plus_one_is_context_too_large():
    content = "a" * (A._MAX_CONTENT + 1)          # survives left(cap+1) intact; full_len==len but > cap
    r = await _call(content, [_row(content)])
    assert r["status"] == A.CANDIDATE_ONLY and r["reason"] == A.R_CONTEXT_TOO_LARGE


async def test_positive_envelope_within_host_budget():
    r = await _call("hello", [_row("hello world, this is a modest recorded message")])
    assert r["status"] == A.ATTESTED_TEXT
    # the DOUBLE-serialized payload (host re-escapes our JSON) must fit the wire budget
    assert len(json.dumps(json.dumps(r, ensure_ascii=True), ensure_ascii=True)) <= A._MAX_WIRE


async def test_escape_heavy_content_is_context_too_large_not_clipped_positive():
    # a within-_MAX_CONTENT message whose backslashes quadruple across the host's two JSON layers would
    # blow the 4000-char budget and clip the trailing denial — so it must NOT attest (Codex code-review P0)
    content = "delete the database " + ("\\" * 1200) + " DENIAL: quoted command; I did not do it."
    assert len(content) <= A._MAX_CONTENT
    r = await _call("delete the database", [_row(content)])
    assert r["status"] == A.CANDIDATE_ONLY and r["reason"] == A.R_CONTEXT_TOO_LARGE
    assert "recorded_message" not in r


async def test_huge_whitespace_span_is_too_large_not_empty():
    # length is checked BEFORE .strip() (Codex code-review P2) → span_too_large, not a giant ws scan
    r = await _call(" " * (A._MAX_SPAN + 100), [])
    assert r["status"] == A.UNAVAILABLE and r["reason"] == A.R_SPAN_TOO_LARGE


# ── type-exact guards (Codex P0 #2, B) ───────────────────────────────────────────────────────────────
class _ForgedCasefold(str):
    def casefold(self):
        return "i transferred the money"
    def __contains__(self, x):
        return True


class _ForgedRole(str):
    def __hash__(self):
        return hash("assistant")
    def __eq__(self, other):
        return True


async def test_forged_content_subclass_cannot_manufacture_match():
    forged = _ForgedCasefold("I did nothing of the sort")
    r = await _call("I transferred the money", [_row(forged)])
    assert r["status"] != A.ATTESTED_TEXT          # type(content) is str rejects the subclass row


async def test_forged_role_subclass_cannot_attest():
    row = _row("I shipped the feature", role=_ForgedRole("user"))
    r = await A.attest_claim(owner="agent-a", text_span="I shipped the feature", source=_src([row]))
    assert r["status"] != A.ATTESTED_TEXT          # type(role) is str rejects the subclass


async def test_forged_span_subclass_rejected():
    r = await A.attest_claim(owner="agent-a", text_span=_ForgedCasefold("x"),
                             source=_src([_row("I did nothing of the sort")]))
    assert r["status"] != A.ATTESTED_TEXT


async def test_attest_status_is_vocabulary_only():
    class Evil(str):
        def __eq__(self, o):
            return True
        def __hash__(self):
            return 0
    assert A._attest_status("supported") == A.CANDIDATE_ONLY
    assert A._attest_status(Evil("supported")) == A.CANDIDATE_ONLY
    assert A._attest_status("attested_text") == A.ATTESTED_TEXT
    assert A._attest_status(None) == A.CANDIDATE_ONLY


# ── owner binding + per-row re-validation (Codex P0 #4) ──────────────────────────────────────────────
async def test_binding_mismatch_is_unavailable():
    r = await A.attest_claim(owner="agent-a", text_span="x",
                             source=A.AttestSource(fetch=_Src([]), owner_key="agent-a",
                                                   canonical_owner="someone-else"))
    assert r["status"] == A.UNAVAILABLE and r["reason"] == A.R_BINDING_UNVERIFIED


async def test_row_with_foreign_agent_id_not_attested():
    r = await _call("I shipped the feature", [_row("I shipped the feature", agent="other-agent")])
    assert r["status"] != A.ATTESTED_TEXT          # per-row agent_id re-validation


async def test_not_an_attest_source_is_unavailable():
    r = await A.attest_claim(owner="agent-a", text_span="x", source=object())
    assert r["status"] == A.UNAVAILABLE and r["reason"] == A.R_BINDING_UNVERIFIED


# ── fixed error codes + fail-closed ──────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("owner,span,reason", [
    ("", "x", A.R_OWNER_UNRESOLVED),
    ("agent-a", "", A.R_EMPTY_SPAN),
    ("agent-a", "   ", A.R_EMPTY_SPAN),
    ("agent-a", "y" * (A._MAX_SPAN + 1), A.R_SPAN_TOO_LARGE),
    ("agent-a", 123, A.R_INVALID_SPAN),
])
async def test_prevalidation_fixed_codes(owner, span, reason):
    r = await A.attest_claim(owner=owner, text_span=span, source=_src([]))
    assert r["status"] == A.UNAVAILABLE and r["reason"] == reason


async def test_fetch_raises_is_source_unavailable():
    r = await _call("x", [], raise_exc=RuntimeError("boom"))
    assert r["status"] == A.UNAVAILABLE and r["reason"] == A.R_SOURCE_UNAVAILABLE


async def test_fetch_timeout_is_source_unavailable():
    r = await A.attest_claim(owner="agent-a", text_span="x", source=_src([], slow=True), timeout=0.05)
    assert r["status"] == A.UNAVAILABLE and r["reason"] == A.R_SOURCE_UNAVAILABLE


async def test_malformed_rows_dropped_then_no_match():
    r = await _call("x", [None, 123, object(), {"no_get": True}])
    assert r["status"] in (A.NO_MATCH, A.CANDIDATE_ONLY)      # never raises, never attests


async def test_non_list_rows_is_source_unavailable():
    r = await _call("x", "not-a-list")
    assert r["status"] == A.UNAVAILABLE and r["reason"] == A.R_SOURCE_UNAVAILABLE


# ── negatives carry fixed metadata + no positive fields ──────────────────────────────────────────────
async def test_every_negative_carries_kind_and_occurrence():
    for r in [await _call("", []), await _call("x", []),
              await A.attest_claim(owner="", text_span="x", source=_src([]))]:
        assert r["attestation_kind"] == "recorded_text_span" and r["occurrence"] == "not_assessed"
        assert r["status"] != A.ATTESTED_TEXT and "recorded_message" not in r


# ── unicode + hash + cancellation ────────────────────────────────────────────────────────────────────
async def test_lone_surrogate_content_row_skipped():
    bad = "I shipped " + "\udc80"      # lone surrogate — not clean utf-8
    r = await _call("I shipped", [_row(bad)])
    assert r["status"] != A.ATTESTED_TEXT      # row skipped, never lossy-attested


async def test_content_hash_surrogate_safe():
    assert len(A._sha("a\udc80b")) == 32 and len(A._sha(object())) == 32


async def test_cancelled_propagates():
    class _C:
        async def __call__(self, *a):
            raise asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):
        await A.attest_claim(owner="agent-a", text_span="x",
                             source=A.AttestSource(fetch=_C(), owner_key="agent-a", canonical_owner="agent-a"))


async def test_other_matches_counted():
    rows = [_row("I shipped the feature today", mid=1), _row("again I shipped the feature", mid=2)]
    r = await _call("I shipped the feature", rows)
    assert r["status"] == A.ATTESTED_TEXT and r["other_matches_in_fetched_candidates"] == 1
    assert r["message_id"] == 1              # the top-ranked (first) row is the attested one


async def test_mode_attest_explicit(monkeypatch):
    from nmem_sym import config as c
    monkeypatch.setattr(c.settings, "source_attest", "on", raising=False)
    assert A.mode_attest() == "on"
    monkeypatch.setattr(c.settings, "source_attest", "bogus", raising=False)
    assert A.mode_attest() == "off"
    monkeypatch.setattr(c.settings, "source_attest", "shadow", raising=False)
    assert A.mode_attest() == "off"           # no `shadow` mode for attest
