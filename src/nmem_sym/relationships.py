"""Relationships — the companion lane's durable relational state (Companion C1).

See ``_design/design/companion-social-drive.md`` §5. A **Relationship** is the companion analog of
``recipients.Recipient`` (which models *interests* / ``can_answer`` / ``can_do``): where a recipient
is an in-memory routing target, a Relationship is *durable* relational state, keyed per person —
losing it across a restart would be a real regression (you'd forget who you know), so unlike the
business ``task_id→origin`` in-memory map this is a persisted table.

C1 lands the MODEL + persistence + the temperament snapshot; the behaviours that read it arrive in
later slices, and each field notes its consuming slice:

* ``last_contact_at`` / ``last_reciprocated_at`` — contact history (C2 discharge-on-reciprocation).
* ``reciprocation_ewma`` — the give/take credit (C3 reciprocity ledger): warm replies earn credit
  that discounts the presence cost + tightens the cadence; cold replies erode it.
* ``contact_cadence`` — RESERVED (a per-person learned interval). C3 derives the cadence rhythm from
  ``companion_baseline_cadence`` tightened by ``reciprocation_ewma`` rather than learning it from
  realised send gaps (which would ratchet monotonically — see ``relational_budget``); this column is
  kept for a future non-circular learned cadence and is not written yet.
* ``open_threads`` — the follow-up backlog ``[{id, summary, salience, due_at, status}]`` (C2
  "remember + return" producer).
* ``intimacy_level`` — grows slowly + reciprocally, gates disclosure depth (C4).
* ``contact_cost`` (+ ``contact_cost_at``) — the presence-budget level (C3 anti-clinginess).
* ``temperament`` — the resolved preset name + knob bundle (``config.companion_temperament_snapshot``),
  snapshotted at creation so the companion's manner toward this person is durable (C1).

``emotional_tone`` is deliberately ABSENT (attunement is deferred past v1 — no dead column; it lands
with the emotion subsystem). Everything here is gated on ``companion_mode`` and best-effort: the
table sits empty until the companion lane writes, and no failure here raises into a caller's path.
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field

from nmem_sym import config
from nmem_sym.viz_events import viz_emit

log = logging.getLogger(__name__)

# Set False by tests to force a re-ensure; mirrors the interaction_events / capability pattern.
_table_ready = False


RELATIONSHIPS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS symbol_relationships (
    id                   BIGSERIAL PRIMARY KEY,
    owner_agent          TEXT NOT NULL DEFAULT '',
    person_ref           TEXT NOT NULL,
    last_contact_at      TIMESTAMP WITH TIME ZONE,
    last_reciprocated_at TIMESTAMP WITH TIME ZONE,
    contact_cadence      FLOAT NOT NULL DEFAULT 0.0,
    reciprocation_ewma   FLOAT NOT NULL DEFAULT 0.0,
    open_threads         JSONB NOT NULL DEFAULT '[]'::jsonb,
    intimacy_level       FLOAT NOT NULL DEFAULT 0.0,
    contact_cost         FLOAT NOT NULL DEFAULT 0.0,
    contact_cost_at      TIMESTAMP WITH TIME ZONE,
    temperament          JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at           TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    updated_at           TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    metadata             JSONB NOT NULL DEFAULT '{}'::jsonb
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_relationships_identity
    ON symbol_relationships (owner_agent, person_ref);
"""


@dataclass(frozen=True)
class Relationship:
    """One durable per-person relational record (read side)."""
    owner_agent: str
    person_ref: str
    last_contact_at: object | None = None
    last_reciprocated_at: object | None = None
    contact_cadence: float = 0.0
    reciprocation_ewma: float = 0.0
    open_threads: list = field(default_factory=list)
    intimacy_level: float = 0.0
    contact_cost: float = 0.0
    contact_cost_at: object | None = None
    temperament: dict = field(default_factory=dict)
    created_at: object | None = None
    updated_at: object | None = None
    metadata: dict = field(default_factory=dict)


# The upsert is a module constant so its identity/conflict guarantee is structurally testable
# without a live Postgres: a test asserts the ``ON CONFLICT (owner_agent, person_ref)`` clause is
# present. On create, every field takes its column default (temperament is seeded by the caller);
# on conflict, only the columns whose param is NON-NULL are overwritten (COALESCE keeps the stored
# value when the caller passes None → "leave unchanged"), and ``updated_at`` is bumped. ``temperament``
# is CREATED-ONCE: it is set on INSERT and deliberately ABSENT from the DO UPDATE SET, so a global
# retune (or the auto-snapshot passed on every call) never rewrites an existing relationship's manner
# (design §5) — a per-relationship re-snapshot, if ever needed, is an explicit future op, not upsert.
_UPSERT_SQL = """
    INSERT INTO symbol_relationships
        (owner_agent, person_ref, last_contact_at, last_reciprocated_at, contact_cadence,
         reciprocation_ewma, open_threads, intimacy_level, contact_cost, contact_cost_at,
         temperament, metadata)
    VALUES ($1, $2, $3, $4, COALESCE($5, 0.0), COALESCE($6, 0.0),
            COALESCE($7::jsonb, '[]'::jsonb), COALESCE($8, 0.0), COALESCE($9, 0.0), $10,
            COALESCE($11::jsonb, '{}'::jsonb), COALESCE($12::jsonb, '{}'::jsonb))
    ON CONFLICT (owner_agent, person_ref) DO UPDATE SET
        last_contact_at      = COALESCE($3, symbol_relationships.last_contact_at),
        last_reciprocated_at = COALESCE($4, symbol_relationships.last_reciprocated_at),
        contact_cadence      = COALESCE($5, symbol_relationships.contact_cadence),
        reciprocation_ewma   = COALESCE($6, symbol_relationships.reciprocation_ewma),
        open_threads         = COALESCE($7::jsonb, symbol_relationships.open_threads),
        intimacy_level       = COALESCE($8, symbol_relationships.intimacy_level),
        contact_cost         = COALESCE($9, symbol_relationships.contact_cost),
        contact_cost_at      = COALESCE($10, symbol_relationships.contact_cost_at),
        metadata             = COALESCE($12::jsonb, symbol_relationships.metadata),
        updated_at           = NOW()
    RETURNING (xmax = 0) AS inserted
"""


def _enabled() -> bool:
    return bool(getattr(config.settings, "companion_mode", False))


async def _ensure_table(pool) -> bool:
    global _table_ready
    if _table_ready:
        return True
    try:
        await pool.execute(RELATIONSHIPS_TABLE_SQL)
        _table_ready = True
    except Exception as e:  # noqa: BLE001
        log.warning("symbol_relationships table ensure failed: %s", e)
        return False
    return True


async def upsert_relationship(
    pool,
    *,
    owner_agent: str,
    person_ref: str,
    last_contact_at: object | None = None,
    last_reciprocated_at: object | None = None,
    contact_cadence: float | None = None,
    reciprocation_ewma: float | None = None,
    open_threads: list | None = None,
    intimacy_level: float | None = None,
    contact_cost: float | None = None,
    contact_cost_at: object | None = None,
    temperament: dict | None = None,
    metadata: dict | None = None,
) -> bool | None:
    """Create or update a person's Relationship. Idempotent on ``(owner_agent, person_ref)``.

    Any field passed as ``None`` is LEFT UNCHANGED on an existing row (COALESCE), so callers update
    just the fields they touch. On CREATE, ``temperament`` defaults to the config snapshot when the
    caller doesn't supply one — so a new relationship is born with the companion's resolved manner
    (design §5); on update the snapshot is preserved (created-once). Returns True (row created),
    False (existing row updated), or None (disabled / missing key / error). Best-effort — never
    raises into a caller's path.
    """
    if not _enabled():
        return None
    if not person_ref:
        log.debug("upsert_relationship: missing person_ref; skipped")
        return None
    if not await _ensure_table(pool):
        return None
    if temperament is None:
        # Seed a new relationship's manner from the resolved companion temperament. Only bites at
        # creation: temperament is absent from the upsert's DO UPDATE SET (created-once), so passing
        # a snapshot on an update is ignored — the stored snapshot is preserved.
        temperament = config.companion_temperament_snapshot()
    try:
        inserted = await pool.fetchval(
            _UPSERT_SQL,
            owner_agent, person_ref, last_contact_at, last_reciprocated_at,
            _f(contact_cadence), _f(reciprocation_ewma),
            json.dumps(open_threads) if open_threads is not None else None,
            _f(intimacy_level), _f(contact_cost), contact_cost_at,
            json.dumps(temperament) if temperament is not None else None,
            json.dumps(metadata) if metadata is not None else None,
        )
        if inserted:
            await viz_emit("relationship.created", {
                "owner_agent": owner_agent, "person_ref": person_ref,
                "preset": (temperament or {}).get("preset"),
            })
        return bool(inserted)
    except Exception as e:  # noqa: BLE001
        # WARNING, not debug: this is a DURABLE write on a table whose whole point is not forgetting
        # who you know — a swallowed write (a transient serialization / constraint / connection
        # error) is real relational-state loss, so it must be visible at the default log level
        # (matching _ensure_table). Still best-effort: we return None rather than raise into the
        # caller's path, but we do NOT hide the loss.
        log.warning("upsert_relationship failed (non-fatal; relationship state may be stale): %s", e)
        return None


def _f(v: float | None) -> float | None:
    """Coerce a provided scalar to float, leaving None as None (COALESCE → unchanged)."""
    return None if v is None else float(v)


def _row_to_relationship(row) -> Relationship:
    threads = row["open_threads"]
    temper = row["temperament"]
    meta = row["metadata"]
    return Relationship(
        owner_agent=row["owner_agent"],
        person_ref=row["person_ref"],
        last_contact_at=row["last_contact_at"],
        last_reciprocated_at=row["last_reciprocated_at"],
        contact_cadence=float(row["contact_cadence"]),
        reciprocation_ewma=float(row["reciprocation_ewma"]),
        open_threads=json.loads(threads) if isinstance(threads, str) else (threads or []),
        intimacy_level=float(row["intimacy_level"]),
        contact_cost=float(row["contact_cost"]),
        contact_cost_at=row["contact_cost_at"],
        temperament=json.loads(temper) if isinstance(temper, str) else (temper or {}),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        metadata=json.loads(meta) if isinstance(meta, str) else (meta or {}),
    )


async def get_relationship(
    pool, *, owner_agent: str, person_ref: str,
) -> Relationship | None:
    """Load one person's Relationship, or None (not found / disabled / error). Best-effort."""
    if not _enabled() or not person_ref or not await _ensure_table(pool):
        return None
    try:
        row = await pool.fetchrow(
            """
            SELECT * FROM symbol_relationships
            WHERE owner_agent = $1 AND person_ref = $2
            """,
            owner_agent, person_ref,
        )
        return _row_to_relationship(row) if row is not None else None
    except Exception as e:  # noqa: BLE001
        log.debug("get_relationship failed (non-fatal): %s", e)
        return None


async def all_relationships(
    pool, *, owner_agent: str, limit: int = 500,
) -> list[Relationship]:
    """Every relationship for one owner, most-recently-contacted first (NULLs last). Returns []
    if disabled or on error — the companion lane's roster."""
    if not _enabled() or not await _ensure_table(pool):
        return []
    try:
        rows = await pool.fetch(
            """
            SELECT * FROM symbol_relationships
            WHERE owner_agent = $1
            ORDER BY last_contact_at DESC NULLS LAST, updated_at DESC
            LIMIT $2
            """,
            owner_agent, int(limit),
        )
        return [_row_to_relationship(r) for r in rows]
    except Exception as e:  # noqa: BLE001
        log.debug("all_relationships failed (non-fatal): %s", e)
        return []


# ── Open follow-up threads (the "remember" half of remember+return, companion C2) ─────────────
# An open thread is a remembered commitment / thing-that-matters ("the interview tomorrow"), stored
# on the Relationship's open_threads JSONB as {id, summary, salience, due_at, status}. The C2
# projection turns each OPEN, due thread into a standing `relational_thread` concern (pressure =
# salience, once due; a future due_at gates it out entirely — see the projection); resolving a
# thread (the person engaged, or it's stale) stops that pressure.

def _thread_id_for(person_ref: str, summary: str) -> str:
    """A stable thread id derived from (person, summary), so re-noting the same thing for the same
    person dedups instead of piling up duplicates — while two DIFFERENT people with the same thread
    summary ("the interview") get DISTINCT ids. Person-scoping matters because downstream matches
    (the concern resolve, the relate dedup) key on thread_id: a summary-only id would let one
    person's reciprocation resolve another's thread. Callers may pass an explicit id instead."""
    key = f"{person_ref}\x00{summary.strip().lower()}"
    return "t_" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]


async def note_thread(
    pool, *, owner_agent: str, person_ref: str, summary: str,
    salience: float = 0.5, due_at: float | None = None,
    thread_id: str | None = None,
) -> str | None:
    """Record (or refresh) an open follow-up thread on a person's Relationship — the "remember"
    half. Creates the Relationship (with the seeded temperament) if absent. Idempotent per thread
    id: re-noting the same summary refreshes salience/due_at and reopens it. Read-modify-write on
    open_threads (host-signalled threads are low-frequency; not concurrency-hardened — a future
    JSONB-side update can replace this if it becomes hot). Returns the thread id, or None (disabled
    / missing args / persist failed).
    """
    if not _enabled() or not person_ref or not summary:
        return None
    # Defensive coercion (fail-soft, matching the module contract): a bad salience/due_at must not
    # raise into the host, nor let a non-JSON-serializable due_at (e.g. a datetime) reach json.dumps
    # and silently lose the WHOLE relationship write. An unparseable due_at → None (treated as due now).
    try:
        salience_f = float(salience)
    except (TypeError, ValueError):
        salience_f = 0.5
    due_f: float | None = None
    if due_at is not None:
        try:
            due_f = float(due_at)
        except (TypeError, ValueError):
            due_f = None
    tid = thread_id or _thread_id_for(person_ref, summary)
    rel = await get_relationship(pool, owner_agent=owner_agent, person_ref=person_ref)
    threads = list(rel.open_threads) if rel is not None else []
    entry = {"id": tid, "summary": summary[:400], "salience": salience_f,
             "due_at": due_f, "status": "open"}
    for i, t in enumerate(threads):
        if t.get("id") == tid:
            threads[i] = entry
            break
    else:
        threads.append(entry)
    ok = await upsert_relationship(
        pool, owner_agent=owner_agent, person_ref=person_ref, open_threads=threads)
    return tid if ok is not None else None


# ── Unreciprocated streak (the C3b time-in-unaddressed-state backoff signal) ───────────────────
# The start of the current run of silence — the first outreach after the last reciprocation. Stored
# in metadata (not a typed column: no migration, and both mutations are ATOMIC single-statement
# UPDATEs — no read-modify-write race). ``relational_budget.backoff_multiplier`` reads it at the
# cadence gate to lengthen the rhythm for a chronic non-responder; any reply clears it. Gated on the
# drives_contract_social contract at the call sites; best-effort (never raises into a caller).
# INVARIANT: these two atomic key-level ops are the SOLE writers of the streak key. No caller passes
# ``metadata=`` to ``upsert_relationship`` (whose ``metadata = COALESCE($12, existing)`` would replace
# the WHOLE blob and clobber the key) — keep it that way, or a future full-metadata write must merge.

_STREAK_KEY = "unreciprocated_since"


async def start_unreciprocated_streak(
    pool, *, owner_agent: str, person_ref: str, at_epoch: float,
) -> None:
    """Mark the start of an unreciprocated streak at ``at_epoch`` (POSIX seconds) — but ONLY if one
    isn't already running (``NOT (metadata ? key)``), so the streak anchors at its FIRST outreach and
    later outreaches in the same streak don't move it. Atomic set-if-absent; no-op if the row is
    absent (the caller upserts the relationship first). Best-effort."""
    if not _enabled() or not person_ref:
        return
    try:
        await pool.execute(
            f"""
            UPDATE symbol_relationships
               SET metadata = jsonb_set(metadata, '{{{_STREAK_KEY}}}', to_jsonb($3::double precision)),
                   updated_at = NOW()
             WHERE owner_agent = $1 AND person_ref = $2
               AND NOT (metadata ? '{_STREAK_KEY}')
            """,
            owner_agent, person_ref, float(at_epoch),
        )
    except Exception as e:  # noqa: BLE001
        log.debug("start_unreciprocated_streak failed (non-fatal): %s", e)


async def clear_unreciprocated_streak(
    pool, *, owner_agent: str, person_ref: str,
) -> None:
    """End the unreciprocated streak (they replied → reachable): drop the metadata key so the next
    outreach starts a fresh streak and the cadence backoff returns to baseline. Atomic; best-effort."""
    if not _enabled() or not person_ref:
        return
    try:
        await pool.execute(
            f"UPDATE symbol_relationships SET metadata = metadata - '{_STREAK_KEY}', "
            f"updated_at = NOW() WHERE owner_agent = $1 AND person_ref = $2",
            owner_agent, person_ref,
        )
    except Exception as e:  # noqa: BLE001
        log.debug("clear_unreciprocated_streak failed (non-fatal): %s", e)


async def resolve_thread(
    pool, *, owner_agent: str, person_ref: str, thread_id: str, status: str = "addressed",
) -> bool:
    """Close an open thread (the "return" completed — the person engaged about it, or it's stale) by
    marking it ``status`` (default 'addressed') so the projection stops minting its concern. Returns
    True iff a matching thread's status changed."""
    if not _enabled() or not person_ref or not thread_id:
        return False
    rel = await get_relationship(pool, owner_agent=owner_agent, person_ref=person_ref)
    if rel is None:
        return False
    threads = list(rel.open_threads)
    changed = False
    for t in threads:
        if t.get("id") == thread_id and t.get("status") != status:
            t["status"] = status
            changed = True
    if changed:
        await upsert_relationship(
            pool, owner_agent=owner_agent, person_ref=person_ref, open_threads=threads)
    return changed
