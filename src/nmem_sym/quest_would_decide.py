"""Quest commitment kernel — K0b WOULD-DECIDE GOVERNOR (SHADOW, measure-only).

The second slice of the quest commitment kernel (``_design/quest-commitment-layer-design.md`` 'K0b SPEC',
sized by the K0a first live read). PURE OBSERVATION, layered on K0a: at each legacy decision TERMINAL of a
proposal K0a already captured, run a DETERMINISTIC, STRUCTURAL governor over proposal-time features and
record ONE row saying what a governor WOULD have decided (REJECT/DEFER/OBSERVE/INVESTIGATE/PURSUE/ESCALATE),
WHY (``reason_code``), which rule fired, and the features it read. It takes NO action and changes NO
behaviour; the host still does exactly what the legacy path does.

The point is the offline CONTINGENCY TABLE ``would_state × legacy_outcome`` (join this table to K0a's
``quest_decision_observation`` on ``proposal_id``): does a cheap structural governor agree with legacy where
legacy is right (``DEFER(recurrence) × suppressed`` = earlier/cheaper), and diverge usefully where legacy is
wrong (``INVESTIGATE × reinforced`` = resolve a confabulated premise legacy reinforced; ``PURSUE ×
suppressed`` = possible legacy false-suppression, the honesty check)?

There is DELIBERATELY NO MODEL here. The K0a data showed the two dominant populations — novelty re-proposal
churn and the T132 auth-confabulation cluster — are catchable with purely structural signals available at
proposal time, so K0b stays cheap, deterministic, and auditable (no prompt in the measurement loop). The
tool-equipped critic / premise grounding (design §5A/§V2.2/§V2.3) is the later K0c slice.

SHADOW ONLY — dormant unless BOTH ``NMEM_SYM_QUEST_WOULD_DECIDE_SHADOW`` and the K0a capture flag
``NMEM_SYM_QUEST_KERNEL_SHADOW`` are set (K0b correlates on the proposal_id K0a mints; without K0a there is
no id to key on). Flag OFF (default) ⇒ ``note_proposal`` returns 0 and ``schedule_would_decide`` no-ops ⇒ no
classify, no schedule, no write ⇒ each producer byte-identical. Fire-and-forget with a bounded in-flight
budget + counters; never raises, never blocks a producer.

Known denominator caveats (documented so the data is read honestly): the recurrence ring is per-process and
resets on restart; and, like K0a, observations may drop under backpressure (counters keep both visible).
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import deque

from . import config
from . import quest_obs_pool as _obspool

log = logging.getLogger(__name__)

# ── decision vocab (the governor's output enum, design §7) + reason/rule codes ──────────────────────
WOULD_STATES = ("REJECT", "DEFER", "OBSERVE", "INVESTIGATE", "PURSUE", "ESCALATE")
REASON_CODES = ("unverified_premise", "recurrence", "duplicate", "respected_giveup", "default")
RULES = ("R1", "R2", "R2b", "R3", "R4")

# Standing give-up boundary CLASSES whose premise is confabulation-prone (T132): the agent asserting it
# "can't" do something for an auth/capability reason it never actually verified. A governor INVESTIGATEs
# these (resolve the premise once) rather than suppressing every tick OR reinforcing the confabulated wall.
# Other boundary classes (e.g. a human 'manual' give-up) are AUTHORITATIVE → respected (R2b), not probed.
UNVERIFIED_BOUNDARY_CLASSES = ("auth", "capability")

# recurrence rule tuning (NOT flags — one flag for the whole slice; re-tune offline from the stored data)
_RECURRENCE_K = 3          # ≥ this many proposals for one identity within the window ⇒ R1 DEFER
_RECURRENCE_WINDOW_S = 3600.0


def enabled() -> bool:
    """True iff K0b is armed. REQUIRES K0a too (K0b keys on K0a's proposal_id; without it there is nothing
    to correlate). Every entry point short-circuits on this."""
    return bool(config.settings.quest_would_decide_shadow and config.settings.quest_kernel_shadow)


# ── recurrence ring (per-process, bounded; the ONLY state) ──────────────────────────────────────────
# Noted SYNCHRONOUSLY at the producer's candidate point (deterministic order, never dropped), so the count
# is stable regardless of the fire-and-forget decision scheduling below. Bounded deque ⇒ cannot grow.
_RING_MAX = 2048
_recent: deque = deque(maxlen=_RING_MAX)   # (identity:str, monotonic_ts:float)


def note_proposal(
    identity: str | None, *, owner: str | None = None, window_s: float = _RECURRENCE_WINDOW_S,
) -> int:
    """Record one proposal for ``identity`` and return how many proposals for the SAME (owner, identity)
    fall within the trailing ``window_s`` (INCLUDING this one). No-op returning 0 when K0b is off or
    identity is falsy. O(ring) and never raises — safe on the producer's hot path.

    ``owner`` NAMESPACES the recurrence count (codex P2): legacy dedup is owner-scoped, so a shared-graph
    deployment serving multiple owners must NOT let agent A's re-fires inflate agent B's first identical
    proposal into a DEFER. A None owner (unscoped/legacy single-tenant) keeps its own bucket."""
    if not identity or not enabled():
        return 0
    try:
        key = identity if owner is None else f"{owner}\x1f{identity}"
        now = time.monotonic()
        _recent.append((key, now))
        cutoff = now - window_s
        return sum(1 for k, ts in _recent if k == key and ts >= cutoff)
    except Exception as e:  # noqa: BLE001 — recurrence accounting must never affect the producer
        log.debug("quest would-decide: note_proposal failed (ignored): %s", e)
        return 0


def _reset_ring_for_test() -> None:  # pragma: no cover — test helper
    _recent.clear()


# ── the governor (PURE, deterministic, ordered) ─────────────────────────────────────────────────────
def _boundary_class(boundary: str | None) -> str | None:
    """The class prefix of a give-up boundary key (``auth:github`` → ``auth``). None/blank → None."""
    if not boundary or not isinstance(boundary, str):
        return None
    return boundary.split(":", 1)[0].strip() or None


def classify(
    *, recurrence: int, legacy_outcome: str | None,
    boundary_class: str | None, dedup_hit: bool,
) -> tuple[str, str, str]:
    """Pure governor over proposal-time features → ``(would_state, reason_code, rule_fired)``.

    Ordered, first match wins (rationale in the flag description + design 'K0b SPEC'):
      R2  unverified standing boundary (auth/capability) → INVESTIGATE (resolve the confabulated premise)
      R1  identity recurrence ≥ K                        → DEFER (consolidate the fixation re-fire)
      R3  legacy deduped / dedup hit                     → DEFER (duplicate — agreement with legacy)
      R2b other standing give-up boundary (authoritative)→ DEFER (respected_giveup)
      R4  nothing fired                                  → PURSUE (= today's behaviour)
    """
    if boundary_class in UNVERIFIED_BOUNDARY_CLASSES:
        return "INVESTIGATE", "unverified_premise", "R2"
    if recurrence >= _RECURRENCE_K:
        return "DEFER", "recurrence", "R1"
    if dedup_hit or legacy_outcome == "deduped":
        return "DEFER", "duplicate", "R3"
    if boundary_class:
        return "DEFER", "respected_giveup", "R2b"
    return "PURSUE", "default", "R4"


# ── DB seam (mirrors the K0a / goal_contract_shadow idempotent-ensure + fire-and-forget pattern) ─────
QUEST_WOULD_DECIDE_SCHEMA = """
CREATE TABLE IF NOT EXISTS quest_would_decide_observation (
    id           BIGSERIAL    PRIMARY KEY,
    proposal_id  TEXT         NOT NULL,       -- correlates to quest_candidate/decision_observation (no FK:
                                              --   scheduled independently + may race, same as K0a)
    would_state  TEXT         NOT NULL,       -- one of WOULD_STATES
    reason_code  TEXT         NOT NULL,       -- one of REASON_CODES
    rule_fired   TEXT         NOT NULL,       -- one of RULES
    features     JSONB,                       -- {recurrence, boundary_class, dedup_hit, legacy_outcome, producer}
    created_at   TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_quest_would_decide_proposal ON quest_would_decide_observation (proposal_id);
CREATE INDEX IF NOT EXISTS idx_quest_would_decide_state    ON quest_would_decide_observation (would_state, created_at);
"""

_schema_lock = asyncio.Lock()
_schema_ready: set[int] = set()

# The INSERT runs against the DEDICATED observer pool (quest_obs_pool.py), shared with K0a, NOT the
# producer's pool — so an observation can never hold a connection a producer needs (codex P1, now fixed by
# a real dedicated pool rather than just a bound). _MAX_INFLIGHT=1 (K0b is less load-bearing than K0a's 2);
# the observer pool is sized to K0a's 2 + K0b's 1 = 3 so concurrent observers never wait on each other.
# _ACQUIRE_TIMEOUT bounds a wait on the (bounded) observer pool; counters keep dropped/failed/no-pool visible.
_inflight: set = set()
_MAX_INFLIGHT = 1
_OBS_TIMEOUT = 15.0
_ACQUIRE_TIMEOUT = 2.0
_counters = {"scheduled": 0, "recorded": 0, "dropped": 0, "timeouts": 0, "errors": 0, "no_pool": 0}


def counters() -> dict:
    """Observer accounting — so dropped/failed would-decisions don't silently leave the denominator."""
    return dict(_counters)


def _reset_counters_for_test() -> None:  # pragma: no cover — test helper
    for k in _counters:
        _counters[k] = 0


async def ensure_schema(pool) -> None:
    """Create the observation table (idempotent). Per pool, guarded so a hot path pays the lock only until
    the first success."""
    key = id(pool)
    if key in _schema_ready:
        return
    async with _schema_lock:
        if key in _schema_ready:
            return
        async with pool.acquire(timeout=_ACQUIRE_TIMEOUT) as conn:
            await conn.execute(QUEST_WOULD_DECIDE_SCHEMA)
        _schema_ready.add(key)


def build_row(
    proposal_id: str, *, would_state: str, reason_code: str, rule_fired: str, features: dict | None,
) -> tuple:
    """Pure: shape one would-decide observation into the positional INSERT args. The JSONB column is
    json-encoded here (asyncpg binds ``$n::jsonb``). Never raises on ordinary input."""
    return (
        proposal_id, would_state, reason_code, rule_fired,
        json.dumps(features) if features is not None else None,
    )


_INSERT = (
    "INSERT INTO quest_would_decide_observation "
    "(proposal_id, would_state, reason_code, rule_fired, features) "
    "VALUES ($1,$2,$3,$4,$5::jsonb)"
)


async def _apply(producer_pool, row: tuple) -> None:
    """The one DB writer: resolve the DEDICATED observer pool (from producer_pool's DSN), ensure schema,
    then INSERT a PRE-BUILT (already json-encoded) row. Writes go to the observer pool, NEVER the
    producer's — no observer pool → drop (counted). Bounded acquire. May raise — always inside ``_bounded``."""
    pool = await _obspool.get_observer_pool(producer_pool)
    if pool is None:
        _counters["no_pool"] += 1
        return
    await ensure_schema(pool)
    async with pool.acquire(timeout=_ACQUIRE_TIMEOUT) as conn:
        await conn.execute(_INSERT, *row)
    _counters["recorded"] += 1


async def record_would_decide(
    pool, proposal_id: str, *, would_state: str, reason_code: str, rule_fired: str,
    features: dict | None = None,
) -> None:
    """Awaitable writer (used by the integration test). SHADOW ONLY — a no-op when disabled, so EVERY
    entry point (not just the fire-and-forget schedulers) honours the flag-gating contract (codex P2)."""
    if not enabled():
        return
    row = build_row(proposal_id, would_state=would_state, reason_code=reason_code,
                    rule_fired=rule_fired, features=features)
    await _apply(pool, row)


async def _bounded(make_coro, *, proposal_id: str) -> None:
    """Run the writer with a timeout. ``make_coro`` is a FACTORY: the inner writer coroutine is created
    INSIDE this running wrapper (codex P2), so a scheduling failure or a cancel-before-first-step can never
    leave an un-awaited inner coroutine — if this wrapper never runs, make_coro() was never called."""
    try:
        await asyncio.wait_for(make_coro(), timeout=_OBS_TIMEOUT)
    except asyncio.TimeoutError:
        _counters["timeouts"] += 1
        log.debug("quest would-decide for %s timed out (ignored)", proposal_id)
    except Exception as e:  # noqa: BLE001 — a detached observer must never surface
        _counters["errors"] += 1
        log.debug("quest would-decide for %s ended early (ignored): %s", proposal_id, e)


def _schedule(make_coro, *, proposal_id: str) -> None:
    """Shared fire-and-forget launcher. ``make_coro`` is a FACTORY threaded all the way into ``_bounded``,
    so the inner writer coroutine is only instantiated once the wrapper actually runs — nothing can leak
    un-awaited on the no-loop / backpressure / scheduling-failure / early-cancel paths. Returns
    immediately, NEVER raises/blocks, drops under backpressure (counted)."""
    try:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return                       # no loop (sync context): never created a coroutine → nothing to leak
        if len(_inflight) >= _MAX_INFLIGHT:
            _counters["dropped"] += 1
            log.debug("quest would-decide: %d in flight — dropping %s", len(_inflight), proposal_id)
            return
        coro = _bounded(make_coro, proposal_id=proposal_id)   # factory passed in — inner coro not yet made
        try:
            task = asyncio.ensure_future(coro)
        except Exception:                # scheduling failed → close the wrapper (make_coro never ran)
            coro.close()
            raise
        _counters["scheduled"] += 1
        _inflight.add(task)
        task.add_done_callback(_inflight.discard)
    except Exception as e:  # noqa: BLE001 — scheduling must never affect the producer
        _counters["errors"] += 1
        log.debug("quest would-decide scheduling for %s failed (ignored): %s", proposal_id, e)


def schedule_would_decide(
    pool, proposal_id: str | None, *, producer: str, recurrence: int = 0,
    legacy_outcome: str | None = None, boundary: str | None = None, dedup_hit: bool = False,
) -> None:
    """Classify this proposal's governor would-decide from proposal-time features and fire-and-forget ONE
    observation row. No-op when K0b is off or ``proposal_id`` is ``None`` (a disabled K0b is a single bool
    check at the producer). The classification + row are FROZEN synchronously here, so a later caller
    mutation can't change the record and a serialization error is contained + counted. NEVER raises/blocks.
    """
    if proposal_id is None or not enabled():
        return
    try:
        bclass = _boundary_class(boundary)
        would_state, reason_code, rule_fired = classify(
            recurrence=recurrence, legacy_outcome=legacy_outcome,
            boundary_class=bclass, dedup_hit=dedup_hit)
        features = {
            "recurrence": recurrence, "boundary_class": bclass,
            "dedup_hit": bool(dedup_hit), "legacy_outcome": legacy_outcome, "producer": producer,
        }
        row = build_row(proposal_id, would_state=would_state, reason_code=reason_code,
                        rule_fired=rule_fired, features=features)
    except Exception as e:  # noqa: BLE001 — classify/freeze must NEVER affect the producer
        _counters["errors"] += 1
        log.debug("quest would-decide: classify/freeze failed for %s (ignored): %s", proposal_id, e)
        return
    _schedule(lambda: _apply(pool, row), proposal_id=proposal_id)
