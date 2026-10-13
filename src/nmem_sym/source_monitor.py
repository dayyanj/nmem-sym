"""Nuanced recall — source-monitoring, Stage S0: EVIDENCE-COLLECTION ONLY.

Source-monitoring answers, for a claim, whether there is a RECORD that the OWNER actually
said/did it on a specific occasion — as distinct from the claim merely *resembling* things
in a store the agent can read (familiarity). The headline risk is **false recollection**: a
``supported`` verdict (which would license a deterministic "the record shows…" citation) must
NEVER be emitted for a claim that did not happen, that the owner merely observed, or that was
blocked/failed.

**S0 does NOT ship a reachable ``supported``.** Establishing that an occasion happened requires
a restricted, independently-checkable predicate (object + polarity + mode + every asserted
qualifier) matched to a record carrying those structured facts — and the occasion stores do not
carry them: ``chat_messages.content`` is free text with no polarity field ("I did NOT fix X"
lexically matches a claim "I fixed X"); ``symbol_episodes`` completion fields are exclusions, not
proof of the claimed act (a success row may read "Bob fixed it; I inspected"); and
``symbol_interaction_events.role='actor'`` is relative to the producer's event (for a delegation
it is the delegator, not the performer). So S0 COLLECTS and characterises candidate records
honestly and never asserts occurrence. The reachable statuses are ``candidate_only`` / ``no_match``
/ ``unavailable``. ``SUPPORTED`` exists in the vocabulary but is UNREACHABLE — enforced in THREE
independent layers so neither a Python-API boundary exploit nor a careless future edit can surface
it: (1) ``classify_evidence`` has no branch that returns it; (2) ``_s0_status`` re-derives the status
to a canonical built-in constant via ``str.__eq__`` (a caller's overridden ``__eq__``/``__hash__``
cannot subvert it) and clamps anything else — including a literal "supported" — to CANDIDATE_ONLY;
(3) the shadow table carries a CHECK constraint rejecting it at the DB. ``test_source_monitor.py``
asserts the end-to-end invariant.

Design: ``nuanced-recall-S0-build-spec.md`` (v2, Codex-reconciled) + the S0 code-review fold. House
pattern mirrors ``goal_close_gate`` — a PURE, STRICT-typed, NEVER-raising core separated from injected,
fail-closed, SELECT-only DB collectors and a bounded, mode-gated, fire-and-forget shadow writer. Flag
``NMEM_SYM_SOURCE_MONITORING`` ∈ {off, shadow, on}; OFF byte-identical; ``on`` inert/reserved in S0.
Familiarity is ``None`` in S0 (knowledge and occasion stores are NOT a clean content partition).
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime

log = logging.getLogger(__name__)

# ── Evidence status vocabulary ────────────────────────────────────────────────────────────────
SUPPORTED = "supported"              # in the vocabulary, but UNREACHABLE in S0 (see module docstring)
CANDIDATE_ONLY = "candidate_only"    # owned rows lexically overlap; the occasion is NOT established
NO_MATCH = "no_match"                # a source was searched; nothing cleared the lexical floor
UNAVAILABLE = "unavailable"          # owner unresolved, binding unverified, or no source could be read

# The ONLY statuses S0 may emit. SUPPORTED is deliberately excluded.
_S0_EMITTABLE = (CANDIDATE_ONLY, NO_MATCH, UNAVAILABLE)   # a tuple of plain-str constants (LHS of ==)

# ── Legs (one per occasion store) ─────────────────────────────────────────────────────────────
LEG_UTTERANCE = "utterance"      # chat_messages  — "I said X"
LEG_ACTION = "action"            # symbol_episodes — "I did/attempted X"
LEG_ENGAGEMENT = "engagement"    # symbol_interaction_events — "I engaged Y"

# ── Candidate rejection reasons (metadata only; never promote to occurrence in S0) ──────────────
REJ_FAILED = "failed"               # episode status='failure'
REJ_BLOCKED = "blocked"             # outcome_status='blocked' or block_kind present
REJ_ERROR = "error"                 # outcome_status='error'
REJ_UNKNOWN_STATUS = "unknown"      # outcome_status IS NULL — unknown, NOT success (abstain)
REJ_ROLE_NOT_SELF = "role_not_self" # interaction role is not the self-performer (always, in S0)

# ── Bounds (validated before any I/O) ─────────────────────────────────────────────────────────
_DEFAULT_LIMIT = 20
_MAX_LIMIT = 200
_DEFAULT_TIMEOUT = 5.0
_MAX_TIMEOUT = 30.0


def _str_eq(canon: str, other: object) -> bool:
    """Equality a caller-supplied str subclass CANNOT subvert. ``canon`` MUST be one of our own plain-str
    constants (the LHS); comparison uses ``str.__eq__`` (the base op, which an overridden
    ``__eq__``/``__ne__`` cannot interfere with) and requires ``other`` to be a str. NEVER raises. Used
    for both the status invariant and the owner-binding check — the two places untrusted strings meet a
    trusted constant."""
    if not isinstance(other, str):
        return False
    try:
        return str.__eq__(canon, other) is True
    except Exception:  # noqa: BLE001
        return False


def _s0_status(raw: object) -> str:
    """Re-derive an S0-emittable status as a CANONICAL built-in constant. Robust against a caller-
    supplied str subclass with overridden ``__eq__``/``__hash__``: we compare with ``str.__eq__``
    (the base comparison, which the subclass cannot override) and RETURN our own plain-str constant,
    never the caller's object. Anything that is not exactly one of the three S0 constants — including a
    literal ``"supported"``, a non-str, or an unhashable — clamps to CANDIDATE_ONLY (the safe, NON-
    authorising direction). This is the layer that makes "no input emits supported" hold at the API
    boundary, not just inside classify_evidence."""
    for canon in _S0_EMITTABLE:
        if _str_eq(canon, raw):   # base comparison; a subclass __eq__/__hash__ cannot interfere
            return canon
    return CANDIDATE_ONLY


@dataclass(frozen=True, slots=True)
class Candidate:
    """One owned occasion row that lexically overlaps the claim. Carries the row's resolved
    structured fields and a ``rejection`` reason when the fields already exclude the claim's
    strongest reading. A Candidate NEVER asserts the occasion — it is a record to be characterised."""
    table: str
    row_id: int
    occurred_at: datetime | None
    fields: Mapping[str, object]
    rejection: str | None = None


@dataclass(frozen=True, slots=True)
class LegResult:
    """Outcome of collecting one leg. ``available`` is False when the source was absent, its canonical-
    owner binding was unverified, its owner key was unresolved, or the read failed/timed out."""
    name: str
    available: bool
    candidates: tuple[Candidate, ...] = ()
    truncated: bool = False
    reason: str = ""


@dataclass(frozen=True, slots=True)
class Familiarity:
    """Resemblance to the accessible KNOWLEDGE store. ``None`` similarity in S0 (deferred)."""
    similarity: float | None = None
    uncalibrated: bool = True


@dataclass(frozen=True, slots=True)
class EvidenceStatus:
    """Per-claim evidence verdict. ``status`` is always one of the S0 constants — never SUPPORTED."""
    status: str
    candidates: tuple[Candidate, ...] = ()
    coverage: Mapping[str, object] = field(default_factory=dict)
    reason: str = ""


@dataclass(frozen=True, slots=True)
class ClaimResult:
    """The S0 result for one atomic claim. ``familiarity`` is None in S0."""
    claim: str
    evidence: EvidenceStatus
    familiarity: Familiarity | None = None


# ── PURE CORE (STRICT-typed, NEVER raises, structurally cannot emit SUPPORTED) ──────────────────

def classify_evidence(owner_ok: object, legs: object) -> EvidenceStatus:
    """PURE. From the owner-resolution flag and per-leg collection results → the S0 evidence status.

    The ONLY reachable outcomes are UNAVAILABLE / NO_MATCH / CANDIDATE_ONLY. There is deliberately no
    branch that returns SUPPORTED. Conservative and fail-closed: an unresolved owner or a total source
    outage is UNAVAILABLE (cannot determine), not NO_MATCH. STRICT-typed and NEVER raises — any
    malformed input collapses to the safe non-authorising direction."""
    if owner_ok is not True:          # only an explicit True counts (a truthy non-bool must not pass)
        return EvidenceStatus(UNAVAILABLE, (), {"reason": "owner_unresolved"},
                              "owner unresolved — cannot determine")
    try:
        leg_list = [l for l in legs if isinstance(l, LegResult)]
    except Exception:  # noqa: BLE001 — a non-iterable `legs` must not raise through a pure fn
        return EvidenceStatus(UNAVAILABLE, (), {"reason": "malformed_legs"}, "malformed legs → unavailable")

    def _name(l):   # a non-str leg name must not raise through ', '.join
        return l.name if type(l.name) is str else "?"
    queried = [_name(l) for l in leg_list if l.available is True]
    unavailable = [_name(l) for l in leg_list if l.available is not True]
    truncated = any(l.available is True and l.truncated is True for l in leg_list)
    coverage = {"sources_queried": queried, "sources_unavailable": unavailable, "truncated": truncated}

    if not queried:
        return EvidenceStatus(UNAVAILABLE, (), coverage, "no evidence source available")

    candidates: list[Candidate] = []
    for l in leg_list:
        if l.available is not True:
            continue
        cand_iter = l.candidates if isinstance(l.candidates, (tuple, list)) else ()
        candidates.extend(c for c in cand_iter if isinstance(c, Candidate))
    if not candidates:
        return EvidenceStatus(NO_MATCH, (), coverage,
                              f"no supporting occasion found (searched {', '.join(queried)})")
    return EvidenceStatus(CANDIDATE_ONLY, tuple(candidates), coverage,
                          "owned records overlap the claim; the specific occasion is not established")


def estimate(claim: object, evidence: object, *, familiarity: Familiarity | None = None) -> ClaimResult:
    """PURE. Assemble the per-claim S0 result. NEVER raises. The evidence status is re-derived through
    ``_s0_status`` so SUPPORTED can never surface here even if a caller hands in a malformed or forged
    EvidenceStatus (incl. a str-subclass "supported"). Familiarity is carried as an annotation only and
    never influences the status (it is None in S0)."""
    claim_str = claim if type(claim) is str else ""
    if not isinstance(evidence, EvidenceStatus):
        return ClaimResult(claim_str, EvidenceStatus(UNAVAILABLE, (), {"reason": "malformed_evidence"},
                                                     "malformed evidence"), familiarity)
    canon = _s0_status(evidence.status)
    cands = evidence.candidates if isinstance(evidence.candidates, tuple) else ()
    cov = evidence.coverage if isinstance(evidence.coverage, Mapping) else {}
    reason = evidence.reason if type(evidence.reason) is str else ""
    if not _str_eq(canon, evidence.status):   # safe comparison — a raising __ne__ cannot escape here
        reason = f"status normalised → {canon} (S0 invariant)"
    return ClaimResult(claim_str, EvidenceStatus(canon, cands, cov, reason), familiarity)


def source_check(claim_evidence: object) -> tuple[ClaimResult, ...]:
    """PURE. Build the per-atomic-claim result tuple. No aggregation / "weakest" ordering and no
    citation rendering in S0 (both belong to the deferred ``supported`` contract). NEVER raises."""
    out: list[ClaimResult] = []
    try:
        pairs = list(claim_evidence)
    except Exception:  # noqa: BLE001
        return ()
    for item in pairs:
        try:
            claim, ev = item
        except Exception:  # noqa: BLE001 — a malformed pair becomes a safe unavailable result
            out.append(estimate("", None))
            continue
        out.append(estimate(claim, ev))
    return tuple(out)


# ── Owner gate ──────────────────────────────────────────────────────────────────────────────────

def owner_ok(owner: object) -> bool:
    """True only for a non-empty EXACT str owner. ``effective_owner()`` returns '' for a truly
    anonymous isolated agent, and NULL-owned rows must never be read — so a falsy / non-str / str-
    subclass owner is rejected (UNAVAILABLE), never a cross-owner read."""
    return type(owner) is str and bool(owner)


# ── INJECTED, FAIL-CLOSED, SELECT-ONLY COLLECTORS ───────────────────────────────────────────────
#
# No single shared Postgres pool exists, and the owner KEY can differ per store (an isolated persona
# writes chat under its persona id but episodes under ``recall_agent_id`` = "default"). So each leg
# takes its own ``Source``: an injected read-only fetch, the host-validated owner key for THAT store,
# AND the canonical owner that key is bound to. ``collect_evidence`` rejects a leg whose
# ``canonical_owner`` does not equal the call's canonical owner (binding check, not a comment) — so a
# source keyed to another agent can never be queried under this owner.

Fetch = Callable[..., Awaitable[Sequence[Mapping]]]


@dataclass(frozen=True, slots=True)
class Source:
    fetch: Fetch
    owner_key: str          # the validated owner id used in THIS store's WHERE clause
    canonical_owner: str    # the agent identity this source is bound to (checked against the call)


# chat_messages: reuse the EXISTING English-FTS GIN index on to_tsvector('english', content)
# (nmem/agent_core/chat_transcript.py) — pg_trgm is NOT provisioned. Only the owner's OWN turns:
# role='assistant' (ordinary reply) or 'proactive' (agent reportback). ``speaker`` is the conversation
# PARTNER, never the author, so it is NOT used for authorship. id DESC breaks rank ties deterministically.
_SQL_UTTERANCE = """
    SELECT id, role, status, turn_id, request_id, created_at, left(content, 500) AS content
    FROM chat_messages
    WHERE agent_id = $1
      AND role IN ('assistant', 'proactive')
      AND to_tsvector('english', content) @@ plainto_tsquery('english', $2)
    ORDER BY ts_rank_cd(to_tsvector('english', content), plainto_tsquery('english', $2)) DESC,
             id DESC
    LIMIT $3
"""

# S2-pre: rank by RELEVANCE (ts_rank_cd) first, then recency, then id — matching the utterance leg.
# S1 measured the recency-first ordering dropping the target record outside LIMIT on a large, repetitive
# store (interaction verbatim retrieval 76% vs chat/episode 100%). The tsvector expr matches the WHERE and
# the migration-081 GIN index exactly so the @@ filter is index-accelerated.
_SQL_ACTION = """
    SELECT id, created_at, status, outcome_status, block_kind,
           action_type, left(actual_outcome, 500) AS actual_outcome, left(lessons, 300) AS lessons
    FROM symbol_episodes
    WHERE owner_agent = $1
      AND to_tsvector('english',
            coalesce(action_type,'') || ' ' || coalesce(actual_outcome,'') || ' ' || coalesce(lessons,''))
          @@ plainto_tsquery('english', $2)
    ORDER BY ts_rank_cd(to_tsvector('english',
               coalesce(action_type,'') || ' ' || coalesce(actual_outcome,'') || ' ' || coalesce(lessons,'')),
               plainto_tsquery('english', $2)) DESC,
             created_at DESC, id DESC
    LIMIT $3
"""

_SQL_ENGAGEMENT = """
    SELECT id, occurred_at, role, outcome, counterpart_ref, counterpart_type, domain,
           source_kind, source_ref
    FROM symbol_interaction_events
    WHERE owner_agent = $1
      AND to_tsvector('english',
            coalesce(outcome,'') || ' ' || coalesce(counterpart_ref,'') || ' ' || coalesce(domain,''))
          @@ plainto_tsquery('english', $2)
    ORDER BY ts_rank_cd(to_tsvector('english',
               coalesce(outcome,'') || ' ' || coalesce(counterpart_ref,'') || ' ' || coalesce(domain,'')),
               plainto_tsquery('english', $2)) DESC,
             occurred_at DESC, id DESC
    LIMIT $3
"""


def _norm_limit(limit: object) -> int:
    return limit if (type(limit) is int and 1 <= limit <= _MAX_LIMIT) else _DEFAULT_LIMIT


def _norm_timeout(timeout: object) -> float:
    # Compare BEFORE float() so a pathological int (e.g. 10**1000 → OverflowError on float()) or a
    # NaN/inf float simply falls through to the default. NEVER raises.
    if type(timeout) in (int, float) and 0 < timeout <= _MAX_TIMEOUT:
        try:
            return float(timeout)
        except Exception:  # noqa: BLE001
            return _DEFAULT_TIMEOUT
    return _DEFAULT_TIMEOUT


async def _run_fetch(src: Source | None, sql: str, claim: str, name: str, canonical_owner: str,
                     limit: int, timeout: float) -> tuple[bool, list[Mapping], bool, str]:
    """Execute one leg's SELECT, fail-closed. Returns (available, rows, truncated, reason). A None
    source / unverified binding / unresolved owner key / timeout / malformed result / any exception →
    available=False (never raises). Fetches ``limit+1`` so truncation is a CONFIRMED omission."""
    if not isinstance(src, Source):
        return False, [], False, "source_absent"
    # Binding check with SAFE equality — `canonical_owner` is the trusted plain-str call owner (gated by
    # owner_ok); `src.canonical_owner` is caller-supplied and may be a str subclass with an overridden
    # __ne__/__eq__. A raw `!=` is subvertible (a forged "bob" whose __ne__ returns False would be
    # queried under "alice"), so compare via str.__eq__ with the trusted constant on the left.
    if not _str_eq(canonical_owner, src.canonical_owner):
        return False, [], False, "binding_unverified"
    if not owner_ok(src.owner_key):
        return False, [], False, "owner_key_unresolved"
    try:
        rows = await asyncio.wait_for(src.fetch(sql, src.owner_key, claim, limit + 1), timeout=timeout)
    except asyncio.TimeoutError:
        log.debug("source_monitor leg %s timed out (ignored)", name)
        return False, [], False, "timeout"
    except asyncio.CancelledError:   # normal cancellation must propagate
        raise
    except Exception as e:  # noqa: BLE001 — a read must never surface into the caller
        log.debug("source_monitor leg %s failed (ignored): %s", name, e)
        return False, [], False, "error"
    if not isinstance(rows, (list, tuple)):
        return False, [], False, "malformed_result"
    rows = list(rows)
    truncated = len(rows) > limit
    return True, rows[:limit], truncated, ""


def _episode_rejection(row: Mapping) -> str | None:
    """§2 exclusion discipline — a rejection is metadata, never a verdict. NULL outcome_status is
    UNKNOWN (abstain), not success; ANY non-null block_kind (incl. '') rejects (the writer preserves
    an empty string, so `is not None` is the honest test). Failure-first ordering is conservative.
    A malformed row (no mapping ``.get``) abstains as UNKNOWN rather than raising. Duck-typed on
    ``.get`` rather than ``isinstance(Mapping)`` because asyncpg.Record is NOT a Mapping subclass yet
    exposes ``.get`` — a strict Mapping check would wrongly treat every real DB row as unknown."""
    g = getattr(row, "get", None)   # duck-typed: dict + asyncpg.Record have a callable .get; None/str/list don't
    if not callable(g):
        return REJ_UNKNOWN_STATUS
    status = g("status")
    outcome_status = g("outcome_status")
    block_kind = g("block_kind")
    if status == "failure":
        return REJ_FAILED
    if outcome_status == "blocked" or block_kind is not None:
        return REJ_BLOCKED
    if outcome_status == "error":
        return REJ_ERROR
    if outcome_status is None:
        return REJ_UNKNOWN_STATUS
    return None


def _as_candidate(builder, rows: list[Mapping]) -> tuple[Candidate, ...]:
    """Convert rows → candidates, dropping any single malformed row (fail-closed per row) rather than
    nulling the whole leg. NEVER raises."""
    out: list[Candidate] = []
    for r in rows:
        try:
            out.append(builder(r))
        except Exception as e:  # noqa: BLE001
            log.debug("source_monitor dropped a malformed row (ignored): %s", e)
    return tuple(out)


async def _collect_utterances(src, claim, canonical_owner, limit, timeout) -> LegResult:
    avail, rows, trunc, reason = await _run_fetch(src, _SQL_UTTERANCE, claim, LEG_UTTERANCE,
                                                  canonical_owner, limit, timeout)
    if not avail:
        return LegResult(LEG_UTTERANCE, False, (), False, reason)
    cands = _as_candidate(lambda r: Candidate(
        "chat_messages", int(r["id"]), r.get("created_at"),
        {"role": r.get("role"), "status": r.get("status"), "turn_id": r.get("turn_id"),
         "request_id": r.get("request_id"), "content": r.get("content")}, None), rows)
    return LegResult(LEG_UTTERANCE, True, cands, trunc)


async def _collect_actions(src, claim, canonical_owner, limit, timeout) -> LegResult:
    avail, rows, trunc, reason = await _run_fetch(src, _SQL_ACTION, claim, LEG_ACTION,
                                                  canonical_owner, limit, timeout)
    if not avail:
        return LegResult(LEG_ACTION, False, (), False, reason)
    cands = _as_candidate(lambda r: Candidate(
        "symbol_episodes", int(r["id"]), r.get("created_at"),
        {"status": r.get("status"), "outcome_status": r.get("outcome_status"),
         "block_kind": r.get("block_kind"), "action_type": r.get("action_type"),
         "actual_outcome": r.get("actual_outcome")}, _episode_rejection(r)), rows)
    return LegResult(LEG_ACTION, True, cands, trunc)


async def _collect_engagements(src, claim, canonical_owner, limit, timeout) -> LegResult:
    avail, rows, trunc, reason = await _run_fetch(src, _SQL_ENGAGEMENT, claim, LEG_ENGAGEMENT,
                                                  canonical_owner, limit, timeout)
    if not avail:
        return LegResult(LEG_ENGAGEMENT, False, (), False, reason)
    # ALWAYS candidate-only in S0: role='actor' is producer-relative (delegator / approving authority),
    # role='engager' is attention not execution — none establishes self-performance.
    cands = _as_candidate(lambda r: Candidate(
        "symbol_interaction_events", int(r["id"]), r.get("occurred_at"),
        {"role": r.get("role"), "outcome": r.get("outcome"), "counterpart_ref": r.get("counterpart_ref"),
         "domain": r.get("domain"), "source_kind": r.get("source_kind"), "source_ref": r.get("source_ref")},
        REJ_ROLE_NOT_SELF), rows)
    return LegResult(LEG_ENGAGEMENT, True, cands, trunc)


async def collect_evidence(*, owner: str, claim: str,
                           chat: Source | None = None,
                           episodes: Source | None = None,
                           interactions: Source | None = None,
                           limit: int = _DEFAULT_LIMIT,
                           timeout: float = _DEFAULT_TIMEOUT) -> EvidenceStatus:
    """Collect candidate evidence across the three occasion legs (each injected, binding-checked, and
    fail-closed) and classify. ``owner`` is the agent's canonical identity (owner gate + the binding
    check each Source must satisfy); each ``Source`` carries its own validated store owner key. Reads
    are SELECT-only; nothing mutates state. NEVER raises."""
    if not owner_ok(owner):
        return classify_evidence(False, [])
    if type(claim) is not str or not claim.strip():
        return EvidenceStatus(UNAVAILABLE, (), {"reason": "empty_claim"}, "no claim text to search")
    lim, tmo = _norm_limit(limit), _norm_timeout(timeout)
    results = await asyncio.gather(
        _collect_utterances(chat, claim, owner, lim, tmo),
        _collect_actions(episodes, claim, owner, lim, tmo),
        _collect_engagements(interactions, claim, owner, lim, tmo),
        return_exceptions=True,
    )
    names = (LEG_UTTERANCE, LEG_ACTION, LEG_ENGAGEMENT)
    legs = [r if isinstance(r, LegResult) else LegResult(n, False, (), False, "error")
            for n, r in zip(names, results)]
    coverage_extra = {"limit": lim}
    ev = classify_evidence(True, legs)
    cov = dict(ev.coverage)
    cov.update(coverage_extra)
    return EvidenceStatus(ev.status, ev.candidates, cov, ev.reason)


# ── Flag ────────────────────────────────────────────────────────────────────────────────────────

_MODES = ("off", "shadow", "on")


def mode() -> str:
    """The validated source-monitoring mode — explicit equality, NEVER string truthiness. An
    unrecognised value is 'off' (fail-safe). In S0 'on' is inert/reserved; only 'shadow' drives the
    offline recorder."""
    from nmem_sym import config
    v = getattr(config.settings, "source_monitoring", "off")
    return v if (type(v) is str and v in _MODES) else "off"


# ── Shadow recorder (offline / harness-driven in S0; bounded + mode-gated) ──────────────────────

SOURCE_MONITOR_SHADOW_SCHEMA = """
CREATE TABLE IF NOT EXISTS symbol_source_monitor_shadow (
    id              BIGSERIAL PRIMARY KEY,
    owner_agent     TEXT NOT NULL DEFAULT '',
    claim_hash      TEXT NOT NULL DEFAULT '',
    evidence_status TEXT NOT NULL CHECK (evidence_status IN ('candidate_only','no_match','unavailable')),
    candidates      JSONB NOT NULL DEFAULT '[]'::jsonb,
    coverage        JSONB NOT NULL DEFAULT '{}'::jsonb,
    reason          TEXT NOT NULL DEFAULT '',
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_source_monitor_owner_created
    ON symbol_source_monitor_shadow (owner_agent, created_at DESC);
"""

_schema_lock = asyncio.Lock()
_schema_ready: set[int] = set()


async def ensure_schema(pool) -> None:
    """Create the shadow table (idempotent) per pool. In production migration 080 provisions it, so
    this is a fast no-op; kept so the offline harness can run against a bare DB."""
    key = id(pool)
    if key in _schema_ready:
        return
    async with _schema_lock:
        if key in _schema_ready:
            return
        async with pool.acquire() as conn:
            await conn.execute(SOURCE_MONITOR_SHADOW_SCHEMA)
        _schema_ready.add(key)


def _claim_hash(claim: str) -> str:
    import hashlib
    return hashlib.sha256((claim if type(claim) is str else "").encode("utf-8")).hexdigest()[:32]


def _candidates_json(ev: EvidenceStatus) -> str:
    import json
    cands = ev.candidates if isinstance(ev.candidates, tuple) else ()
    out = [{"table": c.table, "row_id": c.row_id,
            "occurred_at": c.occurred_at.isoformat() if isinstance(c.occurred_at, datetime) else None,
            "rejection": c.rejection} for c in cands if isinstance(c, Candidate)]
    return json.dumps(out)


async def record_source_monitor_shadow(pool, owner: str, claim: str, ev: EvidenceStatus) -> None:
    """Persist one S0 evidence observation (offline / harness). Content is hashed, not stored verbatim.
    The status is re-derived via ``_s0_status`` at the writer boundary, so a forged 'supported' can
    never be persisted (and the table CHECK would reject it regardless)."""
    import json
    status = _s0_status(getattr(ev, "status", None))
    cov = dict(ev.coverage) if isinstance(getattr(ev, "coverage", None), Mapping) else {}
    reason = ev.reason if type(getattr(ev, "reason", None)) is str else ""
    await ensure_schema(pool)
    async with pool.acquire() as conn:
        await conn.execute(
            "INSERT INTO symbol_source_monitor_shadow "
            "(owner_agent, claim_hash, evidence_status, candidates, coverage, reason) "
            "VALUES ($1,$2,$3,$4::jsonb,$5::jsonb,$6)",
            owner, _claim_hash(claim), status, _candidates_json(ev), json.dumps(cov), reason)


# fire-and-forget: mode-gated, bounded (mirrors goal_close_gate). Offline/harness only in S0 — there is
# no live host hook. A shadow write must never block or surface into a caller.
_inflight: set = set()
_MAX_INFLIGHT = 1
_SHADOW_TIMEOUT = 15.0
_counters = {"scheduled": 0, "dropped": 0, "recorded": 0, "timeouts": 0, "errors": 0,
             "cancelled": 0, "no_loop": 0, "disabled": 0}


def counters() -> dict:
    return dict(_counters)


def _on_done(task) -> None:
    _inflight.discard(task)
    try:
        if task.cancelled():
            _counters["cancelled"] += 1
    except Exception:  # noqa: BLE001
        pass


async def _bounded_record(pool, owner, claim, ev) -> None:
    try:
        await asyncio.wait_for(record_source_monitor_shadow(pool, owner, claim, ev),
                               timeout=_SHADOW_TIMEOUT)
        _counters["recorded"] += 1
    except asyncio.TimeoutError:
        _counters["timeouts"] += 1
        log.debug("source_monitor shadow timed out (ignored)")
    except asyncio.CancelledError:
        raise
    except Exception as e:  # noqa: BLE001 — a detached recorder must never surface
        _counters["errors"] += 1
        log.debug("source_monitor shadow record failed (ignored): %s", e)


def schedule_source_monitor_shadow(pool, owner: str, claim: str, ev: EvidenceStatus) -> None:
    """Fire-and-forget one S0 observation. Gated by ``mode() == 'shadow'`` (off / reserved 'on' write
    nothing). Returns immediately; NEVER raises or blocks; drops under backpressure (counted)."""
    try:
        if mode() != "shadow":
            _counters["disabled"] += 1
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            _counters["no_loop"] += 1
            return
        if len(_inflight) >= _MAX_INFLIGHT:
            _counters["dropped"] += 1
            return
        _counters["scheduled"] += 1
        task = asyncio.ensure_future(_bounded_record(pool, owner, claim, ev))
        _inflight.add(task)
        task.add_done_callback(_on_done)
    except Exception as e:  # noqa: BLE001 — scheduling must never affect the caller
        _counters["errors"] += 1
        log.debug("source_monitor shadow scheduling failed (ignored): %s", e)
