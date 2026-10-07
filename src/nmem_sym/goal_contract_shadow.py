"""Bucket 5 — Phase 2 (first slice): shadow completion CONTRACTS.

Phase 1b judges every close with one coarse proxy ("did a run establish a deliverable?"). Phase 2
makes the WORK-TYPE explicit so the verifier matches the goal — the sharp, falsifiable claim being the
semantic inversion: the same ``empty_result`` evidence is UNSATISFIED for a `lookup` (acquisition — not
found) but SATISFIED for a `negative_search` (scoped absence — absence was the answer).

First slice (Codex-reconciled design + code review, `docs/bucket5-phase2-completion-contracts-design.md`):
  * deterministic classification of a goal's objective → a task_type (word-boundary predicates, NOT an
    LLM judge); an explicit negation defines negative_search; otherwise the EARLIEST (primary) verb
    wins; an explicitly COMPOSITE objective (two coordinated requirement types) → ``needs_spec``;
  * typed assessment for `lookup` + `negative_search` (LEAF, CONTRACTED goals only); inquiry/artifact
    classified for COVERAGE only (``deferred``); unknown → ``uncontracted``; ambiguous external →
    ``needs_spec``;
  * TWO axes — ``contract_status`` (contracted|uncontracted|needs_spec) and ``assessment``
    (satisfied|unsatisfied|unknown|deferred) — never conflating "not satisfied" with "couldn't assess";
  * ``empty_result`` is REQUIRED for a negative-search to be satisfied (``success_no_deliverable`` is
    NOT proof of absence); ``indeterminate``/error-only → ``unknown``; deliverable+empty (conflict) →
    ``unknown`` (missing≠zero; no silent pick);
  * an IMMUTABLE observation (close-time INFERRED contract) with classifier version + FULL objective
    snapshot + the evidence snapshot + the paired Phase-1b-equivalent coarse verdict over the SAME read.

SHADOW ONLY — changes no closure; additive; dormant until ``NMEM_SYM_GOAL_CONTRACTS_SHADOW``; flag OFF
byte-identical. Independent of ``goal_completion_shadow`` (own flag, table, read, fire-and-forget
budget), observing the SAME ``resolve_goal`` chokepoint. Pure classifier/verifier/coarse functions
(unit-testable with dicts; NEVER raise). Observer is bounded + acquire-timed so it can't starve the
live pool, and keeps counters so dropped observations don't silently vanish from the denominator.
Schema: migration 073. ``now`` injected.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime

log = logging.getLogger(__name__)

CLASSIFIER_VERSION = 3   # v3 = v2 + meta-frame guard (failure/prediction objectives are NOT lookups)

# task types
LOOKUP = "lookup"
NEGATIVE_SEARCH = "negative_search"
INQUIRY = "inquiry"
ARTIFACT = "artifact"
UNKNOWN_TYPE = "unknown"

# contract status
CONTRACTED = "contracted"
UNCONTRACTED = "uncontracted"
NEEDS_SPEC = "needs_spec"

# assessment
SATISFIED = "satisfied"
UNSATISFIED = "unsatisfied"
UNKNOWN = "unknown"
DEFERRED = "deferred"

# run outcome classes (mirror nmem_act.outcomes; a drift just lands in the "other" bucket, never raises)
_DELIVERABLE = "success_with_deliverable"
_NO_DELIVERABLE = "success_no_deliverable"
_EMPTY = "empty_result"

# NEGATION: ONLY unambiguous imperative absence-checks (tightened — bare "there are no" / "no such" /
# "does not exist" appear in descriptive clauses and caused false positives). An explicit negation
# DEFINES a negative-search regardless of other verbs.
_NEG_MARKERS = ("confirm no", "confirm there are no", "confirm there is no", "confirm that there are no",
                "verify no", "verify there are no", "verify there is no", "verify that there are no",
                "ensure no", "ensure there are no", "ensure that there are no", "rule out",
                "check that no", "check there are no", "confirm the absence of", "verify the absence of")
# STEMS matched at a WORD START (so "allocate"≠"locat", "research"≠"search"): prefix, no end boundary.
_LOOKUP_MARKERS = ("identif", "locat", "retriev", "determin", "find the", "find out", "look up",
                   "fetch", "obtain", "discover", "trace the", "read the content", "access the",
                   "list the", "search", "query the", "pull the", "catalog")
_INQUIRY_MARKERS = ("synthesi", "analy", "define", "defining", "develop a", "develop an", "design a",
                    "explain", "evaluate the", "map the", "outline", "characteri", "understand",
                    "investigat", "examine")
_ARTIFACT_MARKERS = ("create a", "create the", "implement", "write a", "write the", "add a",
                     "build a", "generate a", "produce a", "commit", "refactor", "modify the")

_POS_MARKERS = ((LOOKUP, _LOOKUP_MARKERS), (INQUIRY, _INQUIRY_MARKERS), (ARTIFACT, _ARTIFACT_MARKERS))

# META-FRAME: objectives that RECORD / ESTABLISH a failure to act — reflective meta-cognition, NOT an
# actionable acquisition — even when they embed a lookup verb ("failure to LOCATE X", "Establish: failure
# to identify Y"). The Stage-A audit found these mis-typed as `lookup` and then FALSE-BLOCKED (a meta goal
# legitimately closes with no deliverable). An explicit frame marker anywhere in the body demotes the
# objective out of the gated lookup/negative-search population (→ INQUIRY, uncontracted). Checked AFTER a
# genuine negation (a real "confirm there are no X" absence-check wins).
# ONLY the unambiguous ACTION-NEGATING "<incapacity> TO <verb>" frames — these cannot be a noun target.
# Deliberately NOT prediction/anticipation stems ("predicting", "anticipat*"): those routinely appear as
# participle/adjective MODIFIERS of a real lookup's target ("Identify the ANTICIPATED delivery date",
# "retrieve the model PREDICTING churn") and would false-demote genuine lookups; and a true meta
# prediction goal ("predicting tool-call failures") carries no lookup verb, so it already lands outside
# the gated population without a guard.
_META_FRAME_MARKERS = ("failure to ", "inability to ", "unable to ")
_META_FRAME_RE = re.compile(r"\b(?:" + "|".join(re.escape(m) for m in _META_FRAME_MARKERS) + ")")


def _compile(m: str) -> "re.Pattern":
    # word-START boundary always (so "allocate"≠"locat"); add an END boundary when the marker ends in
    # a short article ("design a" must NOT match "design artifact") — but NOT for content-word enders
    # like "read the content" (which must still match "contents").
    end = r"\b" if m.split()[-1] in ("a", "an", "the", "no") else ""
    return re.compile(r"\b" + re.escape(m) + end)


# NEG phrases bounded BOTH ends (short trailing words like "no" must be whole words).
_NEG_RE = tuple((m, re.compile(r"\b" + re.escape(m) + r"\b")) for m in _NEG_MARKERS)
_POS_RE = tuple((t, tuple((m, _compile(m)) for m in ms)) for t, ms in _POS_MARKERS)
_COORDINATORS = (" and ", " then ", ";", " as well as ", " plus ")

_EXTERNAL_SOURCES = frozenset({"external", "user", "obligation", "chat", "request"})


@dataclass(frozen=True, slots=True)
class Classification:
    task_type: str
    contract_status: str
    reason: str
    matched_rule: str = ""
    candidate_types: tuple[str, ...] = field(default_factory=tuple)


def classify_goal(objective, source_type=None) -> Classification:
    """Deterministically classify a goal objective → task_type + contract_status. NEVER raises — a
    malformed/empty objective is ``uncontracted``. Records matched rule + ALL candidate types
    (ambiguity signal), never a numeric confidence."""
    if type(objective) is not str or not objective.strip():
        return Classification(UNKNOWN_TYPE, UNCONTRACTED, "empty-or-nonstring-objective")
    o = objective.strip().lower()
    body = o[len("establish:"):].strip() if o.startswith("establish:") else o

    neg = next((m for m, rx in _NEG_RE if rx.search(body)), None)
    pos: list[tuple[int, str, str]] = []     # (index, task_type, marker)
    for ttype, res in _POS_RE:
        best: tuple[int, str] | None = None
        for m, rx in res:
            mt = rx.search(body)
            if mt is not None and (best is None or mt.start() < best[0]):
                best = (mt.start(), m)
        if best is not None:
            pos.append((best[0], ttype, best[1]))
    candidates = ([NEGATIVE_SEARCH] if neg else []) + [t for _, t, _ in sorted(pos)]
    distinct = set(candidates)

    # COMPOSITE check FIRST (incl. negative_search as a candidate type): explicitly coordinated,
    # heterogeneous requirements → one inferred requirement can't speak for the whole, so don't
    # silently contract it (a lookup+report or absence-check+create must NOT be assessed off one
    # clause). Defer as needs_spec (recorded, not assessed).
    if len(distinct) >= 2 and any(c in body for c in _COORDINATORS):
        marker = neg if neg is not None else min(pos)[2]
        return Classification(next(iter(candidates)), NEEDS_SPEC, "composite-requirements", marker,
                              tuple(candidates))
    if neg is not None:
        # an explicit absence-check is the governing requirement regardless of other verbs/position.
        return Classification(NEGATIVE_SEARCH, CONTRACTED, "negation-phrase", neg, tuple(candidates))
    meta = _META_FRAME_RE.search(body)
    if meta is not None:
        # a failure/prediction frame governs: this is reflective meta-cognition, not a gated acquisition.
        return Classification(INQUIRY, UNCONTRACTED, "meta-failure-or-prediction-frame", meta.group(0),
                              tuple(candidates))
    if pos:
        _, ttype, marker = min(pos)            # earliest (primary) verb wins
        return Classification(ttype, CONTRACTED, "primary-verb", marker, tuple(candidates))
    st = (source_type or "").strip().lower() if isinstance(source_type, str) else ""
    if st in _EXTERNAL_SOURCES:
        return Classification(UNKNOWN_TYPE, NEEDS_SPEC, f"external-ask-no-acceptance-criterion:{st}")
    return Classification(UNKNOWN_TYPE, UNCONTRACTED, "no-task-verb-matched")


def _clean_counts(rc) -> dict:
    """Only genuine positive int counts (reject bool-as-int and non-dict)."""
    if not isinstance(rc, dict):
        return {}
    return {k: v for k, v in rc.items() if type(v) is int and v > 0}


def assess(task_type: str, run_class_counts, *, is_leaf: bool) -> tuple[str, str]:
    """Typed requirement assessment from the goal's RUN outcome-class counts → (verdict, reason).
    NEVER raises. Deferral (parent / coverage-only type) is decided BEFORE touching evidence.
    ``empty_result`` is required for a negative-search to be SATISFIED; ``indeterminate``/error-only
    and deliverable+empty CONFLICT → ``unknown`` (missing≠zero)."""
    if not is_leaf:
        return DEFERRED, "parent-not-in-first-slice (leaf-only)"
    if task_type not in (LOOKUP, NEGATIVE_SEARCH):
        return DEFERRED, f"type-not-verified-this-slice:{task_type}"
    rc = _clean_counts(run_class_counts)
    n = sum(rc.values())
    deliverable = rc.get(_DELIVERABLE, 0) > 0
    empty = rc.get(_EMPTY, 0) > 0
    no_deliverable = rc.get(_NO_DELIVERABLE, 0) > 0
    if deliverable and empty:
        return UNKNOWN, "conflicting evidence (deliverable + empty)"
    if task_type == LOOKUP:
        if deliverable:
            return SATISFIED, "a run established the target deliverable"
        if empty or no_deliverable:
            return UNSATISFIED, "ran but obtained nothing (empty / no deliverable)"
        return UNKNOWN, ("no run evidence" if n == 0 else "only indeterminate/error runs")
    # NEGATIVE_SEARCH — the inversion. Only a real empty_result proves scoped absence; a bare
    # no-deliverable run (acknowledgement / no-op) does NOT.
    if deliverable:
        return UNSATISFIED, "a run found something → the scoped-absence claim is contradicted"
    if empty:
        # NOTE: count-only evidence can't prove the SCOPE/COVERAGE the objective asked for (one empty
        # directory ≠ "nowhere in the repo") — scope verification is a Phase-3 refinement.
        return SATISFIED, "empty_result → absence confirmed (scope/coverage unverified — Phase-3)"
    if no_deliverable:
        return UNKNOWN, "ran with no deliverable but no explicit empty_result → absence unproven"
    return UNKNOWN, ("no run evidence" if n == 0 else "only indeterminate/error runs")


def coarse_verdict(resolved_status: str, run_class_counts, *, is_leaf: bool) -> str:
    """The Phase-1b-equivalent coarse verdict over the SAME evidence read (own-basis leaf flavour; a
    parent → ``child_set_deferred``), so the stored pairing isn't a different snapshot."""
    if not is_leaf:
        return "child_set_deferred"
    rc = _clean_counts(run_class_counts)
    if resolved_status in ("failed", "abandoned"):
        return "attempts_ended_not_terminal"
    if resolved_status == "achieved":
        if rc.get(_DELIVERABLE, 0) > 0:
            return "supports_achieved"
        return "insufficient_for_achieved" if sum(rc.values()) > 0 else "unknown_for_achieved"
    return "unexpected_status"


# ── DB seam ──────────────────────────────────────────────────────────────────────────────────────────

GOAL_CONTRACT_SHADOW_SCHEMA = """
CREATE TABLE IF NOT EXISTS goal_contract_shadow (
    id                 BIGSERIAL PRIMARY KEY,
    goal_id            BIGINT      NOT NULL,
    owner_scope        TEXT,
    resolved_status    TEXT        NOT NULL,
    closure_path       TEXT        NOT NULL,
    is_leaf            BOOLEAN     NOT NULL,
    objective_snapshot TEXT,                         -- FULL close-time objective (NOT the original commitment)
    source_type        TEXT,
    classifier_version INT         NOT NULL,
    task_type          TEXT        NOT NULL,
    contract_status    TEXT        NOT NULL,
    contract_reason    TEXT,
    matched_rule       TEXT,
    candidate_types    TEXT,
    assessment         TEXT        NOT NULL,
    assessment_reason  TEXT,
    coarse_verdict     TEXT        NOT NULL,          -- paired Phase-1b-equivalent, same evidence read
    run_class_counts   JSONB       NOT NULL,
    n_runs             INT         NOT NULL,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_goal_contract_shadow_xtab
    ON goal_contract_shadow (task_type, resolved_status, assessment);
CREATE INDEX IF NOT EXISTS idx_goal_contract_shadow_goal
    ON goal_contract_shadow (goal_id);
"""

_schema_lock = asyncio.Lock()
_schema_ready: set[int] = set()


async def ensure_schema(pool) -> None:
    """Create the contract-shadow table (idempotent) + ``outcome_evidence`` (JOIN target). Per pool."""
    key = id(pool)
    if key in _schema_ready:
        return
    async with _schema_lock:
        if key in _schema_ready:
            return
        from . import outcome_store
        await outcome_store.ensure_schema(pool)
        async with pool.acquire() as conn:
            await conn.execute(GOAL_CONTRACT_SHADOW_SCHEMA)
        _schema_ready.add(key)


# fire-and-forget scheduling. A goal transition must NEVER await shadow I/O. Independent budget;
# _MAX_INFLIGHT=1 + an acquire timeout so the observer can't occupy more than one pool connection or
# wait on a saturated pool (it drops instead). Counters keep dropped/failed observations visible.
_inflight: set = set()
_MAX_INFLIGHT = 1
_SHADOW_TIMEOUT = 15.0
_ACQUIRE_TIMEOUT = 2.0
_counters = {"scheduled": 0, "dropped": 0, "recorded": 0, "timeouts": 0, "errors": 0}


def counters() -> dict:
    """Observer accounting — so dropped/failed observations don't silently leave the denominator."""
    return dict(_counters)


async def _bounded_record(pool, goal_id, resolved_status, closure_path, owner_scope) -> None:
    try:
        await asyncio.wait_for(
            record_contract_shadow(pool, goal_id, resolved_status, closure_path=closure_path,
                                   owner_scope=owner_scope),
            timeout=_SHADOW_TIMEOUT)
    except asyncio.TimeoutError:
        _counters["timeouts"] += 1
        log.debug("goal contract shadow for #%s timed out (ignored)", goal_id)
    except Exception as e:  # noqa: BLE001 — a detached observer must never surface
        _counters["errors"] += 1
        log.debug("goal contract shadow for #%s ended early (ignored): %s", goal_id, e)


def schedule_contract_shadow(pool, goal_id: int, resolved_status: str, *, closure_path: str,
                             owner_scope: str | None = None) -> None:
    """Fire-and-forget one contract observation. Returns immediately; NEVER raises or blocks; drops
    under backpressure (counted); self-cancels a stuck one."""
    try:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        if len(_inflight) >= _MAX_INFLIGHT:
            _counters["dropped"] += 1
            log.debug("goal contract shadow: %d in flight — dropping observation for #%s",
                      len(_inflight), goal_id)
            return
        _counters["scheduled"] += 1
        task = asyncio.ensure_future(
            _bounded_record(pool, goal_id, resolved_status, closure_path, owner_scope))
        _inflight.add(task)
        task.add_done_callback(_inflight.discard)
    except Exception as e:  # noqa: BLE001 — scheduling must never affect resolution
        log.debug("goal contract shadow scheduling for #%s failed (ignored): %s", goal_id, e)


async def record_contract_shadow(
    pool, goal_id: int, resolved_status: str, *, closure_path: str,
    owner_scope: str | None = None, now: datetime | None = None,
) -> dict | None:
    """Observe one confirmed resolution: classify the goal's objective, assess its typed contract
    against its RUN evidence (ONE read, reused for the coarse pairing), append an immutable
    observation. Assessment runs ONLY for a CONTRACTED goal; uncontracted/needs_spec → deferred.
    SHADOW ONLY — touches no goal. Self-guarded (fail-open)."""
    try:
        await ensure_schema(pool)
        async with pool.acquire(timeout=_ACQUIRE_TIMEOUT) as conn:
            meta = await conn.fetchrow(
                "SELECT objective, source_type, "
                "       NOT EXISTS(SELECT 1 FROM symbol_goals c WHERE c.parent_id = $1) AS is_leaf "
                "FROM symbol_goals WHERE id = $1", goal_id)
            if meta is None:
                return None
            is_leaf = bool(meta["is_leaf"])
            rows = await conn.fetch(
                "SELECT outcome_class, count(*) AS n FROM outcome_evidence "
                "WHERE goal_id = $1 AND subject_kind = 'run' GROUP BY outcome_class", goal_id)
            rc = {r["outcome_class"]: int(r["n"]) for r in rows}
            cls = classify_goal(meta["objective"], meta["source_type"])
            if cls.contract_status == CONTRACTED:
                verdict, reason = assess(cls.task_type, rc, is_leaf=is_leaf)
            else:
                verdict, reason = DEFERRED, f"not-contracted:{cls.contract_status}"
            coarse = coarse_verdict(resolved_status, rc, is_leaf=is_leaf)
            await conn.execute(
                """
                INSERT INTO goal_contract_shadow
                    (goal_id, owner_scope, resolved_status, closure_path, is_leaf, objective_snapshot,
                     source_type, classifier_version, task_type, contract_status, contract_reason,
                     matched_rule, candidate_types, assessment, assessment_reason, coarse_verdict,
                     run_class_counts, n_runs, created_at)
                VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17::text::jsonb,$18,
                        COALESCE($19, NOW()))
                """,
                goal_id, owner_scope, resolved_status, closure_path, is_leaf, meta["objective"],
                meta["source_type"], CLASSIFIER_VERSION, cls.task_type, cls.contract_status,
                cls.reason, cls.matched_rule, ",".join(cls.candidate_types), verdict, reason, coarse,
                json.dumps(rc), sum(rc.values()), now,
            )
        _counters["recorded"] += 1
        return {"task_type": cls.task_type, "contract_status": cls.contract_status,
                "assessment": verdict, "coarse": coarse}
    except Exception as e:  # noqa: BLE001 — a shadow observation must NEVER break a goal transition
        _counters["errors"] += 1
        log.debug("goal contract shadow for #%s failed (ignored): %s", goal_id, e)
        return None


async def contract_stats(pool, *, owner_scope: str | None = None,
                         since: datetime | None = None) -> list[dict]:
    """The Phase-2 cross-tab: task_type × contract_status × resolved_status × assessment counts from
    one grouped read — the honest 'disagreement among observed resolutions' metric. Pair with
    :func:`counters` so dropped observations stay visible in the denominator."""
    clauses: list[str] = []
    args: list = []
    if owner_scope is not None:
        args.append(owner_scope)
        clauses.append(f"owner_scope = ${len(args)}")
    if since is not None:
        args.append(since)
        clauses.append(f"created_at >= ${len(args)}")
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            f"SELECT task_type, contract_status, resolved_status, assessment, count(*) AS n "
            f"FROM goal_contract_shadow{where} GROUP BY 1,2,3,4 ORDER BY n DESC", *args)
    return [dict(r) for r in rows]
