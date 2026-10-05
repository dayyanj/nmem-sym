"""Quest commitment kernel — K0a CAPTURE OBSERVATORY (SHADOW, measure-only).

The first slice of the quest commitment kernel (``_design/quest-commitment-layer-design.md`` §V2.2.6/
§V2.2.7, after codex passes 1-3 + the host-contract pin). PURE OBSERVATION: at a goal PRODUCER's
proposal point — UPSTREAM of the legacy dedup/reinforce/suppress/enrich decisions — record an immutable
CANDIDATE row (what was proposed + a FROZEN snapshot of the inputs the legacy decision will read), then
at the producer's terminal decision record a correlated DECISION row (what the LEGACY system actually
did). The two are correlated by a synchronously-minted ``proposal_id``.

This measures, per producer, the TRUE candidate arrival rate and the legacy decision distribution — the
substrate that will show whether a commitment gate would catch the known fixation clusters BEFORE any
gate is built (codex pass-1 §13 P1.8: counterfactual honesty needs proposal-time capture, not a reading
taken after the legacy path already ran). It writes ONLY these two tables, takes NO outward action, and
changes NO behaviour.

Honesty discipline (codex pass-3 §V2.2.9 P2.3): capture is placed UPSTREAM of the producer's own filters
where feasible; where a producer's dropped count is only knowable to the HOST (e.g. chat extraction
before ``inject_goal``), the candidate's ``coverage`` records this is library-only ``create_goal_attempt``
coverage — so a partial denominator is never read as complete. And the ``input_snapshot`` is a FROZEN
copy of what the decision reads, never a timestamp pointing at mutable goal rows (pass-3 P2.3).

SHADOW ONLY — dormant unless ``NMEM_SYM_QUEST_KERNEL_SHADOW``. Flag OFF (default) ⇒ ``new_proposal_id``
returns ``None``, every ``schedule_*`` no-ops on that ``None`` ⇒ no id minted, no schedule, no write ⇒
each producer byte-identical. Fire-and-forget with a bounded in-flight budget + counters
(dropped/failed observations stay visible); never raises, never blocks a producer.
"""
from __future__ import annotations

import asyncio
import json
import logging
import uuid

from . import config
from . import quest_obs_pool as _obspool

log = logging.getLogger(__name__)

# ── producer / outcome vocab (stable strings; analysis groups on these) ────────────────────────────
PRODUCERS = (
    "drive_intent", "obligation", "decomposition",
    "remedy_workaround", "remedy_acquisition", "remedy_competence",
    "schema_gap", "external",
)
# what the LEGACY path did with a proposal
OUTCOMES = ("minted", "deduped", "reinforced", "suppressed", "skipped", "blocked")
# honesty labels for how complete this producer's candidate capture is:
#   upstream    — captured at the producer's proposal point, ABOVE its own dedup/suppress filters
#                 (true arrival rate). Only drive_intent, so far.
#   create_goal — captured at the sole-insert chokepoint: SURVIVORS of any producer pre-filtering
#                 (and, for 'external', of host-side extraction that the library can't see). An
#                 honest partial denominator, distinguished from 'upstream' so it's never read as complete.
COVERAGE = ("upstream", "create_goal")


def enabled() -> bool:
    """True iff the K0 observatory is armed. Every entry point short-circuits on this."""
    return bool(config.settings.quest_kernel_shadow)


def new_proposal_id() -> str | None:
    """Mint a correlation id for one producer proposal, SYNCHRONOUSLY, or ``None`` when the observatory
    is off. The caller threads the id from its candidate-capture to its decision-capture; a ``None`` id
    makes every ``schedule_*`` below a no-op, so a disabled observatory costs one bool check."""
    if not enabled():
        return None
    return uuid.uuid4().hex


# ── DB seam (mirrors the goal_contract_shadow idempotent-ensure + fire-and-forget pattern) ──────────

QUEST_OBSERVATORY_SCHEMA = """
CREATE TABLE IF NOT EXISTS quest_candidate_observation (
    proposal_id      TEXT        PRIMARY KEY,
    producer         TEXT        NOT NULL,       -- one of PRODUCERS
    owner_scope      TEXT,
    coverage         TEXT        NOT NULL DEFAULT 'upstream',   -- upstream | create_goal_attempt
    raw_payload      JSONB       NOT NULL,       -- the producer's native proposal (what was proposed)
    derived_identity JSONB,                      -- {entity,predicate,scope} or NULL when unresolved
    identity_status  TEXT        NOT NULL DEFAULT 'unresolved', -- resolved | unresolved
    proposed_stakes  TEXT,                       -- reflexive | low | consequential | NULL (unknown in K0a)
    input_snapshot   JSONB,                      -- FROZEN inputs the legacy decision reads (not a mutable ref)
    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE TABLE IF NOT EXISTS quest_decision_observation (
    id             BIGSERIAL    PRIMARY KEY,
    proposal_id    TEXT         NOT NULL,         -- correlates to quest_candidate_observation (no FK:
                                                  --   the two rows are scheduled independently + may race)
    legacy_outcome TEXT         NOT NULL,         -- one of OUTCOMES
    legacy_detail  JSONB,                         -- {goal_id} | {deduped_to} | {reinforce_goal_id} | {stage}
    created_at     TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_quest_candidate_obs_producer ON quest_candidate_observation (producer, created_at);
CREATE INDEX IF NOT EXISTS idx_quest_decision_obs_proposal  ON quest_decision_observation (proposal_id);
CREATE INDEX IF NOT EXISTS idx_quest_decision_obs_outcome   ON quest_decision_observation (legacy_outcome, created_at);
"""

_schema_lock = asyncio.Lock()
_schema_ready: set[int] = set()


async def ensure_schema(pool) -> None:
    """Create the two observation tables (idempotent). Per pool, guarded so a hot producer path pays the
    lock only until the first success."""
    key = id(pool)
    if key in _schema_ready:
        return
    async with _schema_lock:
        if key in _schema_ready:
            return
        async with pool.acquire(timeout=_ACQUIRE_TIMEOUT) as conn:
            await conn.execute(QUEST_OBSERVATORY_SCHEMA)
        _schema_ready.add(key)


# fire-and-forget scheduling. A producer must NEVER await observatory I/O. The INSERT runs against a
# DEDICATED observer pool (quest_obs_pool.py), NOT the producer's pool, so a slow/locked observation can
# never hold a connection a producer needs (codex P1). A shared in-flight budget bounds the observer to at
# most _MAX_INFLIGHT concurrent tasks; each acquire has a timeout so it can't wait on a saturated observer
# pool (it drops instead). Counters keep dropped/failed/no-pool observations visible in the denominator.
_inflight: set = set()
_MAX_INFLIGHT = 2
_OBS_TIMEOUT = 15.0
_ACQUIRE_TIMEOUT = 2.0
_counters = {
    "candidates_scheduled": 0, "candidates_recorded": 0,
    "decisions_scheduled": 0, "decisions_recorded": 0,
    "dropped": 0, "timeouts": 0, "errors": 0, "no_pool": 0,
}


def counters() -> dict:
    """Observer accounting — so dropped/failed observations don't silently leave the denominator."""
    return dict(_counters)


def _reset_counters_for_test() -> None:  # pragma: no cover — test helper
    for k in _counters:
        _counters[k] = 0


def build_candidate_row(
    proposal_id: str, *, producer: str, owner_scope: str | None,
    raw_payload: dict, derived_identity: dict | None,
    identity_status: str, proposed_stakes: str | None, coverage: str,
    input_snapshot: dict | None,
) -> tuple:
    """Pure: shape one candidate observation into the positional args the INSERT binds. JSONB columns are
    json-encoded here (asyncpg binds them as ``$n::jsonb``). Unit-testable with plain dicts; never raises
    on ordinary input. Unknown ``producer``/``coverage``/``identity_status`` are passed through verbatim
    (the table does not constrain them) so a vocab drift is visible in the data, not silently dropped."""
    return (
        proposal_id, producer, owner_scope, coverage,
        json.dumps(raw_payload or {}),
        json.dumps(derived_identity) if derived_identity is not None else None,
        identity_status, proposed_stakes,
        json.dumps(input_snapshot) if input_snapshot is not None else None,
    )


def build_decision_row(proposal_id: str, *, legacy_outcome: str, legacy_detail: dict | None) -> tuple:
    """Pure: shape one decision observation into positional INSERT args."""
    return (
        proposal_id, legacy_outcome,
        json.dumps(legacy_detail) if legacy_detail is not None else None,
    )


_CANDIDATE_INSERT = (
    "INSERT INTO quest_candidate_observation "
    "(proposal_id, producer, owner_scope, coverage, raw_payload, derived_identity, "
    " identity_status, proposed_stakes, input_snapshot) "
    "VALUES ($1,$2,$3,$4,$5::jsonb,$6::jsonb,$7,$8,$9::jsonb) "
    "ON CONFLICT (proposal_id) DO NOTHING"   # idempotent per proposal (a re-schedule can't error)
)
_DECISION_INSERT = (
    "INSERT INTO quest_decision_observation (proposal_id, legacy_outcome, legacy_detail) "
    "VALUES ($1,$2,$3::jsonb)"
)


async def _apply(producer_pool, sql: str, row: tuple, *, counter: str) -> None:
    """The one DB writer: resolve the DEDICATED observer pool (from producer_pool's DSN), ensure the schema,
    then INSERT a PRE-BUILT (already json-encoded) row. Writes go to the observer pool, NEVER the producer's
    — if no observer pool is available the observation is dropped (counted). Bounded acquire so it can't
    wait on a saturated observer pool. May raise — always invoked inside ``_bounded``."""
    pool = await _obspool.get_observer_pool(producer_pool)
    if pool is None:
        _counters["no_pool"] += 1
        return
    await ensure_schema(pool)
    async with pool.acquire(timeout=_ACQUIRE_TIMEOUT) as conn:
        await conn.execute(sql, *row)
    _counters[counter] += 1


async def record_candidate(
    pool, proposal_id: str, *, producer: str, owner_scope: str | None = None,
    raw_payload: dict, derived_identity: dict | None = None,
    identity_status: str = "unresolved", proposed_stakes: str | None = None,
    coverage: str = "upstream", input_snapshot: dict | None = None,
) -> None:
    """Awaitable writer (used by the integration test). SHADOW ONLY — a no-op when disabled, so EVERY
    entry point honours flag-gating. ON CONFLICT DO NOTHING."""
    if not enabled():
        return
    row = build_candidate_row(
        proposal_id, producer=producer, owner_scope=owner_scope, raw_payload=raw_payload,
        derived_identity=derived_identity, identity_status=identity_status,
        proposed_stakes=proposed_stakes, coverage=coverage, input_snapshot=input_snapshot)
    await _apply(pool, _CANDIDATE_INSERT, row, counter="candidates_recorded")


async def record_decision(
    pool, proposal_id: str, *, legacy_outcome: str, legacy_detail: dict | None = None,
) -> None:
    """Awaitable writer (used by the integration test). SHADOW ONLY — a no-op when disabled."""
    if not enabled():
        return
    row = build_decision_row(proposal_id, legacy_outcome=legacy_outcome, legacy_detail=legacy_detail)
    await _apply(pool, _DECISION_INSERT, row, counter="decisions_recorded")


async def _bounded(make_coro, *, kind: str, proposal_id: str) -> None:
    """Run the writer with a timeout. ``make_coro`` is a FACTORY: the inner writer coroutine is created
    INSIDE this running wrapper, so a scheduling failure or a cancel-before-first-step can never leave an
    un-awaited inner coroutine (if this wrapper never runs, make_coro() was never called)."""
    try:
        await asyncio.wait_for(make_coro(), timeout=_OBS_TIMEOUT)
    except asyncio.TimeoutError:
        _counters["timeouts"] += 1
        log.debug("quest observatory %s for %s timed out (ignored)", kind, proposal_id)
    except Exception as e:  # noqa: BLE001 — a detached observer must never surface
        _counters["errors"] += 1
        log.debug("quest observatory %s for %s ended early (ignored): %s", kind, proposal_id, e)


def _schedule(make_coro, *, kind: str, proposal_id: str, counter: str) -> None:
    """Shared fire-and-forget launcher. ``make_coro`` is a FACTORY threaded all the way into ``_bounded``,
    so the inner coroutine is only instantiated once the wrapper runs — nothing can leak un-awaited on the
    no-loop / backpressure / scheduling-failure / early-cancel paths. Returns immediately, NEVER
    raises/blocks, drops under backpressure (counted)."""
    try:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return                       # no loop (sync context): never created a coroutine → nothing to leak
        if len(_inflight) >= _MAX_INFLIGHT:
            _counters["dropped"] += 1
            log.debug("quest observatory: %d in flight — dropping %s for %s",
                      len(_inflight), kind, proposal_id)
            return
        coro = _bounded(make_coro, kind=kind, proposal_id=proposal_id)   # factory in — inner coro not yet made
        try:
            task = asyncio.ensure_future(coro)
        except Exception:                # scheduling failed → close the wrapper (make_coro never ran)
            coro.close()
            raise
        _counters[counter] += 1
        _inflight.add(task)
        task.add_done_callback(_inflight.discard)
    except Exception as e:  # noqa: BLE001 — scheduling must never affect the producer
        _counters["errors"] += 1
        log.debug("quest observatory scheduling (%s) for %s failed (ignored): %s", kind, proposal_id, e)


def schedule_candidate(
    pool, proposal_id: str | None, *, producer: str, owner_scope: str | None = None,
    raw_payload: dict, derived_identity: dict | None = None,
    identity_status: str = "unresolved", proposed_stakes: str | None = None,
    coverage: str = "upstream", input_snapshot: dict | None = None,
) -> None:
    """Fire-and-forget one candidate observation. No-op when the observatory is off or ``proposal_id`` is
    ``None`` (a disabled observatory is a single bool check at the producer). The payload is FROZEN
    synchronously here (json-encoded) so a later mutation of the caller's dict can't change the record,
    and a serialization error is contained + counted rather than surfacing later. NEVER raises/blocks."""
    if proposal_id is None or not enabled():
        return
    try:
        row = build_candidate_row(
            proposal_id, producer=producer, owner_scope=owner_scope, raw_payload=raw_payload,
            derived_identity=derived_identity, identity_status=identity_status,
            proposed_stakes=proposed_stakes, coverage=coverage, input_snapshot=input_snapshot)
    except Exception as e:  # noqa: BLE001 — freezing the payload must NEVER affect the producer
        _counters["errors"] += 1
        log.debug("quest observatory: candidate freeze failed for %s (ignored): %s", proposal_id, e)
        return
    _schedule(lambda: _apply(pool, _CANDIDATE_INSERT, row, counter="candidates_recorded"),
              kind="candidate", proposal_id=proposal_id, counter="candidates_scheduled")


def schedule_decision(
    pool, proposal_id: str | None, *, legacy_outcome: str, legacy_detail: dict | None = None,
) -> None:
    """Fire-and-forget one decision observation. No-op when off or ``proposal_id`` is ``None``. Frozen
    synchronously (same discipline as schedule_candidate). NEVER raises/blocks."""
    if proposal_id is None or not enabled():
        return
    try:
        row = build_decision_row(proposal_id, legacy_outcome=legacy_outcome, legacy_detail=legacy_detail)
    except Exception as e:  # noqa: BLE001 — never affect the producer
        _counters["errors"] += 1
        log.debug("quest observatory: decision freeze failed for %s (ignored): %s", proposal_id, e)
        return
    _schedule(lambda: _apply(pool, _DECISION_INSERT, row, counter="decisions_recorded"),
              kind="decision", proposal_id=proposal_id, counter="decisions_scheduled")
