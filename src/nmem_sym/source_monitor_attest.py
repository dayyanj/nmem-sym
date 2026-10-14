"""Nuanced recall — source-monitoring Stage S2b: `attested_text`, the one deterministic positive.

S2b answers ONE question deterministically and interactively: *does the agent's OWN recorded message
contain a given exact character sequence?* It attests recorded WORDS only — it does NOT establish that the
statement is true, that any action happened, that anything was delivered, or to whom. It needs NO
entailment and therefore NO model: eligibility is a **raw, case-sensitive substring** of the FULL text of
an owned **assistant** utterance.

This is the FIRST interactive/agent-facing surface and the FIRST reachable positive in the whole
source-monitoring arc, so the bar is: a mistaken affirmation cannot create it, and it claims strictly less
than any occurrence. Hard rules (see nuanced-recall-S2b-build-spec.md v3, Codex-reconciled):

- **Raw, case-sensitive matching** — NOT S2a's over-admitting NFKC/casefold/whitespace normalization (which
  would make "exact text" a lie: "us"≠"US", "10 ㎎"≈"10 mg", "a\\n\\nb"≈"a b"). Normalization never
  attests; only the raw `text_span in content` predicate does.
- **Type-exact** — `type(text_span) is str` AND `type(content) is str` AND `type(role) is str` before ANY
  string op, so a `str` subclass overriding `casefold`/`find`/`__contains__`/`__eq__`/`__hash__` cannot
  manufacture a match. Role membership compares via ``_str_eq`` (trusted constant on the LHS).
- **role='assistant' ONLY** — a `proactive` row embeds inbound peer text + the agent's reply (host
  `_surface_peer`), so a span found only in the peer text is NOT the agent's words → `candidate_only`,
  never `attested_text`.
- **Complete context or abstain** — a positive renders the WHOLE message (polarity/quotation visible). A
  message that doesn't fit the host response budget → `candidate_only/context_too_large`, never windowed.
- **Ceiling leads the wire output** — the host truncates a tool result to outcome[:200]/content[:4000], so
  the non-occurrence ceiling is the FIRST field and the first sentence, and the whole serialized positive
  fits the budget.
- **Requester-scoped (confidentiality gate v3)** — the candidate set is restricted IN SQL to rows the
  current authenticated interlocutor was party to (`chat_messages.speaker == requester`), so a sensitive
  exact utterance the agent made to someone else is structurally invisible to a third party (not by
  detecting sensitivity). An absent/invalid requester fails closed to a plain `no_match`. This gives
  PAYLOAD invariance against other-speaker rows, NOT timing/availability invariance.
- **Owner-bound, fail-closed, SELECT-only, never-raises** (except CancelledError); fixed public error
  codes; the model never supplies the owner or the requester. This gate makes the oracle safe under a
  SHARED agent, but is NOT sufficient for multi-human arming on its own — general-recall/memory-search
  paths are an independent disclosure route (deferred audit).

Flag ``NMEM_SYM_SOURCE_ATTEST`` ∈ {off, on}, default off → the MCP tool is execution-inert.
"""
from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

from nmem_sym.source_monitor import CANDIDATE_ONLY, NO_MATCH, UNAVAILABLE, _str_eq, owner_ok

log = logging.getLogger(__name__)

# ── Status vocabulary (attested_text is a DISTINCT weaker positive; `supported` stays unreachable) ─────
ATTESTED_TEXT = "attested_text"
_ATTEST_EMITTABLE = (ATTESTED_TEXT, CANDIDATE_ONLY, NO_MATCH, UNAVAILABLE)

ATTESTATION_KIND = "recorded_text_span"
OCCURRENCE_NOT_ASSESSED = "not_assessed"

# ── Fixed public error / reason codes (never raw exception text) ───────────────────────────────────────
R_NOT_WIRED = "not_wired"
R_DISABLED = "disabled"
R_OWNER_UNRESOLVED = "owner_unresolved"
R_EMPTY_SPAN = "empty_span"
R_SPAN_TOO_LARGE = "span_too_large"
R_INVALID_SPAN = "invalid_span"
R_SOURCE_UNAVAILABLE = "source_unavailable"
R_BINDING_UNVERIFIED = "binding_unverified"
R_NO_EXACT_SPAN = "no_exact_span"
R_CONTEXT_TOO_LARGE = "context_too_large"
R_NON_AUTHORED_ROLE = "non_authored_role"
R_NO_MATCH = "no_match_among_candidates"
R_INTERNAL = "internal_error"

# ── Bounds ───────────────────────────────────────────────────────────────────────────────────────────
_MAX_SPAN = 2000           # a text_span longer than this is rejected pre-I/O
_MAX_CONTENT = 1500        # a message longer than this can't render complete context within the host budget
# The host embeds our JSON result as a STRING inside its own JSON wrapper and re-budgets the serialized
# wrapper at ~4000 chars (outcome[:200] + observations.content[:4000], then chat_tools re-serializes +
# clips) — so escape-heavy content inflates across TWO json layers. We budget the DOUBLE-serialized payload
# (json.dumps(json.dumps(result))), which captures that re-escaping, and keep margin for the host's sibling
# wrapper fields; over budget → candidate_only/context_too_large, never a context-clipped positive.
_MAX_WIRE = 3000
_DEFAULT_LIMIT = 10
_MAX_LIMIT = 50
_DEFAULT_TIMEOUT = 5.0
_MAX_TIMEOUT = 30.0

# The ceiling — FIRST field + first sentence, so even the host's outcome[:200] projection carries it.
_CEILING = ("Recorded-text match only — this does NOT establish truth, action, delivery, or recipient.")


def _attest_status(raw: object) -> str:
    """Vocabulary enforcement ONLY (mirrors ``_s0_status``): re-derive to a canonical built-in constant via
    ``str.__eq__`` (subclass-proof), else CANDIDATE_ONLY (safe non-attesting direction). This does NOT
    validate evidence — a positive is CONSTRUCTED only after every check in ``attest_claim`` passes."""
    for canon in _ATTEST_EMITTABLE:
        if _str_eq(canon, raw):
            return canon
    return CANDIDATE_ONLY


def mode_attest() -> str:
    from nmem_sym import config
    v = getattr(config.settings, "source_attest", "off")
    return v if (type(v) is str and v in ("off", "on")) else "off"


def _sha(s: object) -> str:
    import hashlib
    try:
        txt = s if type(s) is str else str(s)
    except Exception:  # noqa: BLE001
        txt = ""
    try:
        b = str.encode(txt, "utf-8", "surrogatepass")
    except Exception:  # noqa: BLE001
        b = str.encode(txt, "utf-8", "replace")
    return hashlib.sha256(b).hexdigest()[:32]


def _clean_utf8(s: str) -> bool:
    """True if a (type-exact) str encodes to UTF-8 with no lone surrogate. We SKIP a malformed-unicode row
    rather than lossy-coerce it as evidence."""
    try:
        s.encode("utf-8")
        return True
    except Exception:  # noqa: BLE001
        return False


def _iso(cat: object) -> str:
    if isinstance(cat, datetime):
        try:
            return cat.isoformat()
        except Exception:  # noqa: BLE001
            return ""
    return ""


# ── Injected, owner-bound, SELECT-only source (mirrors S0's binding contract) ──────────────────────────
# (sql, owner_key, requester, span, limit) — a conforming reader MUST execute the supplied scope-before-
# limit query faithfully; a reader that fetches unscoped top-N and discards in Python recreates the
# candidate-displacement leak (Codex confidentiality-gate review P0a).
AttestFetch = Callable[[str, str, str, str, int], Awaitable[Sequence[Mapping]]]


@dataclass(frozen=True, slots=True)
class AttestSource:
    fetch: AttestFetch
    owner_key: str          # the validated owner id used in the WHERE clause
    canonical_owner: str    # the agent identity this source is bound to (checked against the call)


# Confidentiality gate (requester-scoped oracle): the candidate set is restricted IN SQL to the rows the
# current authenticated interlocutor (`$2` = requester, stored as `chat_messages.speaker`) was party to,
# BEFORE ranking/LIMIT — so another person's rows are never fetched, ranked, or counted, and cannot
# displace a visible candidate (Codex P0a) nor be confirmed via the exact-match oracle (Codex P0b). The
# index (agent_id, speaker, id DESC) supports the added equality. `speaker` is selected only for a
# defensive per-row re-check and is never surfaced in the result.
# FTS is ONLY the candidate funnel; the RAW substring check in code is the authority. `left(content, N+1)`
# bounds transfer; `length(content)` detects oversize without shipping it. role IN (assistant, proactive)
# retrieves candidates — but ONLY an assistant row can be the POSITIVE (proactive is mixed-authorship).
_ATTEST_SQL = f"""
    SELECT id, agent_id, speaker, role, created_at,
           left(content, {_MAX_CONTENT + 1}) AS content, length(content) AS full_len
    FROM chat_messages
    WHERE agent_id = $1
      AND speaker = $2
      AND role IN ('assistant', 'proactive')
      AND to_tsvector('english', content) @@ plainto_tsquery('english', $3)
    ORDER BY ts_rank_cd(to_tsvector('english', content), plainto_tsquery('english', $3)) DESC, id DESC
    LIMIT $4
"""


def _norm_limit(limit: object) -> int:
    return limit if (type(limit) is int and 1 <= limit <= _MAX_LIMIT) else _DEFAULT_LIMIT


def _norm_timeout(timeout: object) -> float:
    if type(timeout) in (int, float) and 0 < timeout <= _MAX_TIMEOUT:
        try:
            return float(timeout)
        except Exception:  # noqa: BLE001
            return _DEFAULT_TIMEOUT
    return _DEFAULT_TIMEOUT


def _negative(status: str, reason: str, render: str) -> dict:
    """The SINGLE negative/non-positive constructor — every non-attesting return carries the fixed
    attestation_kind + occurrence and NO positive fields (no recorded_message/offsets/hash)."""
    return {"render": render, "status": _attest_status(status), "reason": reason,
            "attestation_kind": ATTESTATION_KIND, "occurrence": OCCURRENCE_NOT_ASSESSED}


_NEG_RENDER = {
    R_NOT_WIRED: "Source-check unavailable (nmem-sym not wired).",
    R_DISABLED: "Source-check is turned off.",
    R_OWNER_UNRESOLVED: "Source-check unavailable: your identity could not be resolved.",
    R_EMPTY_SPAN: "Provide a non-empty exact text to check.",
    R_SPAN_TOO_LARGE: "That text is too long to check.",
    R_INVALID_SPAN: "That text could not be processed.",
    R_SOURCE_UNAVAILABLE: "Source-check unavailable: your records could not be read.",
    R_BINDING_UNVERIFIED: "Source-check unavailable: record source could not be verified.",
    R_NO_EXACT_SPAN: ("Your records overlap that text, but no recorded assistant message of yours contains "
                      "it verbatim — NOT found as an exact recorded quote."),
    R_CONTEXT_TOO_LARGE: ("A recorded message contains that text but is too large to show in full; "
                          "not attested (complete context is required)."),
    R_NON_AUTHORED_ROLE: ("That exact text appears only in a relayed/proactive record (which embeds others' "
                          "words), not in a message you authored — NOT attested as your own words."),
    R_NO_MATCH: ("No recorded assistant message of yours containing that exact text was found among the "
                 "retrieved candidates (this is not proof you never said it)."),
    R_INTERNAL: "Source-check could not be completed.",
}


def _neg(status: str, reason: str) -> dict:
    return _negative(status, reason, _NEG_RENDER.get(reason, _CEILING))


def _valid_span(span: object) -> str | None:
    """Return a fixed error reason if the span is unusable, else None. Rejects (never coerces) a non-exact
    str, empty/whitespace-only, oversized, or invalid-unicode span BEFORE any I/O."""
    if type(span) is not str:
        return R_INVALID_SPAN
    if len(span) > _MAX_SPAN:              # length BEFORE .strip() so a huge ws-only input isn't scanned
        return R_SPAN_TOO_LARGE
    if not span or not span.strip():
        return R_EMPTY_SPAN
    if not _clean_utf8(span):
        return R_INVALID_SPAN
    return None


def _positive(content: str, message_id: int, cat: object, start: int, end: int, other: int) -> dict:
    """Build the attested-text positive — ceiling FIRST, content ONLY in the structured
    ``recorded_message`` field (never interpolated into ``render``)."""
    iso = _iso(cat)
    render = (f"{_CEILING} Your recorded assistant message id {message_id}"
              + (f" on {iso}" if iso else "")
              + " contains the exact character sequence you asked about; see the recorded_message field for"
                " the full stored text, which may contain the sequence inside a denial, quotation,"
                " hypothetical, or question.")
    return {
        "render": render,
        "status": ATTESTED_TEXT,
        "attestation_kind": ATTESTATION_KIND,
        "occurrence": OCCURRENCE_NOT_ASSESSED,
        "message_id": message_id,
        "recorded_date": iso,
        "content_hash": _sha(content),
        "match_offsets": [start, end],
        "context_complete": True,
        "whole_message": True,
        "recorded_message": content,
        "other_matches_in_fetched_candidates": other,
        "reason": "",
    }


async def attest_claim(*, owner: str, text_span: str, source: object, requester: object,
                       limit: int = _DEFAULT_LIMIT, timeout: float = _DEFAULT_TIMEOUT) -> dict:
    """Deterministic, REQUESTER-SCOPED recorded-text attestation. NEVER raises except ``CancelledError``.
    Returns a validated JSON-ready dict whose ``status`` ∈ {attested_text, candidate_only, no_match,
    unavailable}. A positive is constructed ONLY after requester scope, owner binding, row shape,
    role=assistant, complete-context, raw substring, verified offsets, and envelope-size all pass.

    ``requester`` is the current authenticated interlocutor (host-supplied, never a model parameter). The
    oracle only ever consults rows that person was party to (``chat_messages.speaker == requester``), so a
    sensitive exact utterance the agent made to someone else is structurally invisible here — NOT by
    detecting sensitivity. An absent/invalid requester (autonomous call, unauthenticated, external MCP
    client) FAILS CLOSED to a plain ``no_match`` BEFORE any owner binding or I/O, indistinguishable from a
    genuine in-scope miss (confidentiality-gate v3). Scope caveat: this gives PAYLOAD invariance against
    other-speaker rows, not timing/availability invariance — see the build spec."""
    try:
        if type(requester) is not str or not requester:
            # Fail closed with no fetch and no owner binding: the absent-requester negative is byte-identical
            # to a genuine in-scope miss, so it reveals nothing about the agent's wider history.
            return _neg(NO_MATCH, R_NO_MATCH)
        if not owner_ok(owner):
            return _neg(UNAVAILABLE, R_OWNER_UNRESOLVED)
        bad = _valid_span(text_span)
        if bad is not None:
            return _neg(UNAVAILABLE, bad)
        if not isinstance(source, AttestSource) or not _str_eq(owner, source.canonical_owner) \
                or not owner_ok(source.owner_key):
            return _neg(UNAVAILABLE, R_BINDING_UNVERIFIED)
        lim, tmo = _norm_limit(limit), _norm_timeout(timeout)
        try:
            rows = await asyncio.wait_for(
                source.fetch(_ATTEST_SQL, source.owner_key, requester, text_span, lim), timeout=tmo)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 — a read must never surface into the caller
            log.debug("source_monitor_attest fetch failed (ignored): %s", e)
            return _neg(UNAVAILABLE, R_SOURCE_UNAVAILABLE)
        if not isinstance(rows, (list, tuple)):
            return _neg(UNAVAILABLE, R_SOURCE_UNAVAILABLE)

        positives: list[tuple] = []     # (content, message_id, created_at, start, end)
        saw_owned_candidate = False
        saw_too_large = False
        saw_proactive_match = False
        import itertools
        for r in itertools.islice(rows, lim):   # bound post-fetch work WITHOUT materializing an over-return
            try:
                g = getattr(r, "get", None)
                if not callable(g):
                    continue
                content, agent_id, role = g("content"), g("agent_id"), g("role")
                full_len, mid, cat = g("full_len"), g("id"), g("created_at")
                speaker = g("speaker")
                if type(agent_id) is not str or not _str_eq(source.owner_key, agent_id):
                    continue                                   # defensive owner re-validation per row
                # Defensive requester-scope re-check (belt over the SQL `speaker = $2` filter) — BEFORE any
                # candidate/reason flag, so a non-conforming reader that returns another speaker's row can
                # never influence even a negative status (Codex gate review P1).
                if type(speaker) is not str or not _str_eq(requester, speaker):
                    continue
                if type(role) is not str:
                    continue
                if type(content) is not str:
                    continue
                saw_owned_candidate = True
                if text_span not in content:                   # RAW, case-sensitive — the authority
                    continue
                if not _str_eq("assistant", role):             # proactive = mixed-authorship → not a positive
                    saw_proactive_match = True
                    continue
                if type(full_len) is not int or type(mid) is not int:
                    continue
                if not (full_len <= _MAX_CONTENT and len(content) == full_len):   # complete-context-or-abstain
                    saw_too_large = True
                    continue
                if not _clean_utf8(content):
                    continue
                start = content.find(text_span)
                end = start + len(text_span)
                if start < 0 or content[start:end] != text_span:   # verified raw offsets, else skip
                    continue
                positives.append((content, mid, cat, start, end))
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001 — drop a malformed row, never raise
                log.debug("source_monitor_attest dropped a row (ignored): %s", e)
                continue

        if positives:
            content, mid, cat, start, end = positives[0]
            result = _positive(content, mid, cat, start, end, other=len(positives) - 1)
            try:
                # Budget the DOUBLE-serialized payload (the host re-escapes our JSON as a string in its own
                # wrapper): json.dumps(json.dumps(result)) captures the re-escaping inflation (Codex
                # code-review P0). Over budget → NOT a context-clipped positive.
                inner = json.dumps(result, ensure_ascii=True)
                wire = json.dumps(inner, ensure_ascii=True)
                if len(wire) > _MAX_WIRE:
                    return _neg(CANDIDATE_ONLY, R_CONTEXT_TOO_LARGE)
            except Exception:  # noqa: BLE001
                return _neg(CANDIDATE_ONLY, R_CONTEXT_TOO_LARGE)
            result["status"] = _attest_status(result["status"])   # vocabulary clamp at the boundary
            return result
        if saw_too_large:
            return _neg(CANDIDATE_ONLY, R_CONTEXT_TOO_LARGE)
        if saw_proactive_match:
            return _neg(CANDIDATE_ONLY, R_NON_AUTHORED_ROLE)
        if saw_owned_candidate:
            return _neg(CANDIDATE_ONLY, R_NO_EXACT_SPAN)
        return _neg(NO_MATCH, R_NO_MATCH)
    except asyncio.CancelledError:
        raise
    except Exception as e:  # noqa: BLE001 — the whole op never surfaces into the caller
        log.debug("source_monitor_attest internal error (ignored): %s", e)
        return _neg(UNAVAILABLE, R_INTERNAL)
