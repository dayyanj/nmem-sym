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
    metadata             JSONB NOT NULL DEFAULT '{}'::jsonb,
    affect               JSONB NOT NULL DEFAULT '{}'::jsonb
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_relationships_identity
    ON symbol_relationships (owner_agent, person_ref);
-- Attunement (§2.5/§13): per-person affect read from voice prosody. Added after C1 (the 030 table
-- deliberately omitted emotional_tone until the emotion seam existed); idempotent so it converges
-- whether or not migration 031 ran (the package's triple-redundant-DDL convention).
ALTER TABLE symbol_relationships ADD COLUMN IF NOT EXISTS affect JSONB NOT NULL DEFAULT '{}'::jsonb;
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
    affect: dict = field(default_factory=dict)   # attunement (§2.5/§13): prosody-derived per-person affect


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
    # Key by the canonical person ref (person:<id> via alias), so a create/update under any of a
    # person's id-strings converges on the ONE row (see canonical_person_ref). No-op until an alias
    # exists → additive.
    person_ref = await canonical_person_ref(pool, owner_agent=owner_agent, ref=person_ref)
    # Lazy migration: if this person's row still sits under a stranded non-canonical key (reconcile
    # pending/failed/pre-existing alias), rename it to the canonical key BEFORE the upsert — else a
    # partial upsert (e.g. _maybe_mint_relate writing only cost/time) would create a SEPARATE empty
    # canonical row that shadows the real one, losing its open threads (codex). Best-effort.
    try:
        existing = await _existing_key_for(pool, owner_agent=owner_agent, canon=person_ref)
        if existing is not None and existing != person_ref:
            await pool.execute(
                "UPDATE symbol_relationships SET person_ref = $1, updated_at = NOW() "
                "WHERE owner_agent = $2 AND person_ref = $3", person_ref, owner_agent, existing)
    except Exception as e:  # noqa: BLE001 — migration is best-effort; the upsert still proceeds
        log.debug("upsert lazy key-migration skipped (non-fatal): %s", e)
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
        affect=_load_affect(row),
    )


def _load_affect(row) -> dict:
    """Read the ``affect`` column defensively — an old cached row read before the ALTER landed (or a
    SELECT that predates the column) simply yields ``{}`` rather than raising."""
    try:
        aff = row["affect"]
    except (KeyError, IndexError):
        return {}
    if isinstance(aff, str):
        try:
            return json.loads(aff)
        except (ValueError, TypeError):
            return {}
    return aff or {}


async def canonical_person_ref(pool, *, owner_agent: str, ref: str) -> str:
    """The canonical key for a person: their nmem-identity ``person:<id>`` when the person-alias
    substrate ties ``ref`` to one, else ``ref`` unchanged.

    The companion knows one human under several id-strings — a voice match resolves ``person:<id>``,
    a self-introduction gives a declared name, an obligation keys ``requestor:<id>`` — and a relate
    addressed under one is invisible when the person is later addressed by another. Keying the
    relationships lane by the canonical ``person:<id>`` makes those shadows converge to ONE
    Relationship AND makes the relate the voice ChannelSink delivers carry the same ``person:<id>``
    the on-call speaker resolves to — so its addressee guard actually matches (the SEAM that lets
    voice recognition feed the social drive). Reuses ``person_alias`` (the obligation gate's existing
    convergence mechanism); prefers ``person:<id>`` because identity is the stable, mergeable key.

    A ``person:<id>`` is ALREADY the canonical identity — it is returned unchanged (identity is the
    terminal key). Only a NON-identity ref (a declared name, ``requestor:<id>``, …) resolves to a
    directly-aliased ``person:<id>``. This keeps resolution CONSISTENT and terminal: a `person:` key
    never hops to another `person:` (two person-ids aliased together is a deeper identity merge, not
    a canonicalisation — resolving one to the other would make different refs pick different keys and
    orphan rows, codex). Bounded to the alias substrate's one-hop union (no transitive closure).

    ADDITIVE + fail-open: for a non-identity ref with no directly-aliased ``person:<id>`` (the case
    until the voice identity layer seeds one) this returns ``ref`` unchanged, so byte-identical to
    today; any error returns ``ref``."""
    ref = str(ref or "").strip()                     # normalise like person_alias._norm (a stored
    if not ref:                                      # alias is stripped) so " alice " ≡ "alice"
        return ref
    if ref.startswith("person:"):
        return ref                                   # an identity id is already terminal-canonical
    try:
        from nmem_sym.person_alias import aliases_of
        persons = sorted(c for c in await aliases_of(pool, owner_agent=owner_agent, ref=ref)
                         if isinstance(c, str) and c.startswith("person:"))
        return persons[0] if persons else ref
    except Exception:  # noqa: BLE001 — canonicalisation is a soft convergence, never a hard gate
        log.debug("canonical_person_ref failed (non-fatal)", exc_info=True)
        return ref


async def forget_person(pool, *, owner_agent: str, refs) -> int:
    """Forget-cascade (privacy): DELETE the Relationship rows for ``refs`` and their canonical
    ``person:<id>`` forms — so personal relational state (open-thread summaries written by the
    commitment producer, contact history, temperament) does NOT survive a person purge. Resolve the
    canonical keys FIRST (the caller must call this BEFORE dropping the person aliases, while they
    still resolve). NOT flag-gated — deletion must always work, even if companion_mode was turned off
    after state was written, so a purge never leaves personal data behind (mirrors
    ``forget_person_aliases``). Best-effort: never raises; does not CREATE the table just to delete.
    Returns the number of distinct keys targeted (0 on error / nothing to do)."""
    keys: set[str] = set()
    for r in (refs or []):
        r = str(r or "").strip()
        if not r:
            continue
        keys.add(r)
        try:
            canon = await canonical_person_ref(pool, owner_agent=owner_agent, ref=r)
            if canon:
                keys.add(canon)
        except Exception:  # noqa: BLE001 — canonicalisation is soft; delete the raw key at least
            pass
    if not keys:
        return 0
    try:
        await pool.execute(
            "DELETE FROM symbol_relationships WHERE owner_agent = $1 AND person_ref = ANY($2::text[])",
            owner_agent, sorted(keys),
        )
    except Exception as e:  # noqa: BLE001 — table may not exist / transient; a purge must never raise
        log.debug("forget_person failed (non-fatal): %s", e)
    return len(keys)


def _merge_open_threads(a, b) -> list:
    """Union two open_threads lists by thread id, keeping the FIRST seen per id (pass the row we're
    keeping first, so its thread entry wins a conflict). Parses a JSON string or a list."""
    def _parse(v):
        if isinstance(v, str):
            try:
                return json.loads(v)
            except (ValueError, TypeError):
                return []
        return list(v or [])
    out: dict = {}
    for t in list(_parse(a)) + list(_parse(b)):
        tid = t.get("id") if isinstance(t, dict) else None
        if tid and tid not in out:
            out[tid] = t
    return list(out.values())


async def reconcile_relationship_keys(pool, *, owner_agent: str, ref_a: str, ref_b: str) -> bool:
    """After an alias ties ``ref_a`` and ``ref_b`` to one person, migrate any Relationship stored
    under the NON-canonical ref onto the canonical ``person:<id>`` key — so state written BEFORE the
    alias existed (contact history, budget, temperament, open threads) isn't stranded when reads/
    writes switch to the canonical key (the canonical-at-write+read hazard: without this, a row
    written under ``alice`` becomes unreachable once ``alice↔person:7`` is known — codex). Call it
    right after recording the alias. If only the non-canonical row exists → a plain rename; if BOTH
    exist → union the open threads onto the canonical row (its thread wins an id conflict) and drop
    the other (scalar budget/temperament keep the canonical row's — merging those is ill-defined).
    Additive + fail-open: no non-canonical row → no-op; any error → False, never raises.

    Only converges onto a real ``person:<id>`` identity anchor: an alias between two NON-identity
    refs (e.g. two nicknames, no ``person:`` yet) is NOT a canonicalisation and must never move state
    destructively (codex) — it's a no-op until an identity id joins the set.

    SCOPE / bounded limitations (all unreachable until the thread-capture producer + alias-seeding
    land, and consistent with this table's existing "not concurrency-hardened" stance — the producer
    keying by the resolved ``person:<id>`` from the start avoids them entirely):
      * pre-alias thread ids: a commitment re-noted across an alias boundary keeps its name-derived
        id, so it can duplicate rather than refresh;
      * a SPLIT double-row (both canonical AND alias rows exist because a prior reconcile merge failed
        transiently) is only partially reconciled — the read path (``_existing_key_for``) prefers the
        canonical row, so the stranded alias row's threads can stay hidden until a manual re-reconcile;
      * concurrent alias registrations merging into the same canonical row are not serialised (no row
        lock) and can lose a source's threads — same low-frequency, best-effort contract as the rest
        of this module (see the ``note_thread`` read-modify-write note).
    All are follow-ups for when the producer lands; harmless until then (no production relationships)."""
    if not _enabled() or not await _ensure_table(pool):
        return False
    # Normalise like person_alias.record_alias (which stores stripped refs), so the row lookup below
    # keys the same string the alias was stored under (codex).
    ref_a, ref_b = str(ref_a or "").strip(), str(ref_b or "").strip()
    try:
        # The destination is the person:<id> identity anchor either ref resolves to.
        canon = await canonical_person_ref(pool, owner_agent=owner_agent, ref=ref_a)
        if not canon.startswith("person:"):
            canon = await canonical_person_ref(pool, owner_agent=owner_agent, ref=ref_b)
        if not canon.startswith("person:"):
            return False                             # no identity anchor → nothing to converge
        migrated = False
        for other in {ref_a, ref_b}:
            if not other or other == canon:
                continue
            # Migrate ONLY a ref that ITSELF canonicalises to this destination — else (one-hop
            # aliasing, or two distinct person-ids) the moved row would be unreachable by its own key
            # (codex). A ref that doesn't resolve here is left untouched.
            if await canonical_person_ref(pool, owner_agent=owner_agent, ref=other) != canon:
                continue
            row_other = await pool.fetchrow(
                "SELECT * FROM symbol_relationships WHERE owner_agent=$1 AND person_ref=$2",
                owner_agent, other)
            if row_other is None:
                continue
            row_canon = await pool.fetchrow(
                "SELECT * FROM symbol_relationships WHERE owner_agent=$1 AND person_ref=$2",
                owner_agent, canon)
            if row_canon is None:
                await pool.execute(
                    "UPDATE symbol_relationships SET person_ref=$1, updated_at=NOW() "
                    "WHERE owner_agent=$2 AND person_ref=$3", canon, owner_agent, other)
            else:
                merged = _merge_open_threads(row_canon["open_threads"], row_other["open_threads"])
                await pool.execute(
                    "UPDATE symbol_relationships SET open_threads=$1::jsonb, updated_at=NOW() "
                    "WHERE owner_agent=$2 AND person_ref=$3", json.dumps(merged), owner_agent, canon)
                await pool.execute(
                    "DELETE FROM symbol_relationships WHERE owner_agent=$1 AND person_ref=$2",
                    owner_agent, other)
            migrated = True
        return migrated
    except Exception as e:  # noqa: BLE001 — a durable-state migration; visible but never raises
        log.warning("reconcile_relationship_keys failed (non-fatal; state may be split): %s", e)
        return False


async def _existing_key_for(pool, *, owner_agent: str, canon: str) -> str | None:
    """The key a person's row CURRENTLY lives under: ``canon`` if a row exists there, else a stranded
    alias key that ITSELF canonicalises to ``canon`` (reconcile not yet applied / it failed / a
    pre-existing alias), else None. Only ever returns a key that resolves to ``canon`` — so it never
    mixes in a DIFFERENT terminal identity's row (e.g. a separately-aliased ``person:1`` when asked
    for ``person:7`` — codex). This is the single "where is this person's row" resolver shared by the
    read-repair and the write-path lazy migration, so both agree on the row."""
    row = await pool.fetchrow(
        "SELECT 1 FROM symbol_relationships WHERE owner_agent = $1 AND person_ref = $2",
        owner_agent, canon)
    if row is not None:
        return canon
    from nmem_sym.person_alias import aliases_of
    for alt in sorted(a for a in await aliases_of(pool, owner_agent=owner_agent, ref=canon) if a):
        if await canonical_person_ref(pool, owner_agent=owner_agent, ref=alt) != canon:
            continue                                 # a distinct identity — never its row
        r = await pool.fetchrow(
            "SELECT 1 FROM symbol_relationships WHERE owner_agent = $1 AND person_ref = $2",
            owner_agent, alt)
        if r is not None:
            return alt
    return None


async def get_relationship(
    pool, *, owner_agent: str, person_ref: str,
) -> Relationship | None:
    """Load one person's Relationship, or None (not found / disabled / error). Best-effort. Keys by
    the CANONICAL person ref (``person:<id>`` via alias); if the row still sits under a non-canonical
    key (reconcile pending / failed / pre-existing alias) it is still found via ``_existing_key_for``,
    so state is never stranded just because its key isn't canonical yet — but a DIFFERENT identity's
    row is never returned."""
    if not _enabled() or not person_ref or not await _ensure_table(pool):
        return None
    try:
        canon = await canonical_person_ref(pool, owner_agent=owner_agent, ref=person_ref)
        key = await _existing_key_for(pool, owner_agent=owner_agent, canon=canon) or canon
        row = await pool.fetchrow(
            "SELECT * FROM symbol_relationships WHERE owner_agent = $1 AND person_ref = $2",
            owner_agent, key)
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
    # Canonicalise BEFORE deriving the thread id so the thread key and the Relationship key agree
    # (both person:<id> when an alias exists) — else a thread noted under a declared name and one
    # under the resolved person:<id> would be different threads for the same commitment.
    person_ref = await canonical_person_ref(pool, owner_agent=owner_agent, ref=person_ref)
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
    entry = {"id": tid, "summary": summary[:400], "salience": salience_f,
             "due_at": due_f, "status": "open"}
    # T083: mutate open_threads with a SINGLE server-side atomic statement (no read-modify-write) so
    # two concurrent note/resolve calls can't lose each other's update. First ensure the row exists
    # (create-with-seeded-temperament if absent — open_threads left untouched: '[]' on create,
    # preserved on update; upsert also migrates any stranded non-canonical key to canonical), then
    # update-element-by-id-else-append in one UPDATE. Mirrors the atomic jsonb_set pattern already
    # used for the unreciprocated-streak key.
    if await upsert_relationship(pool, owner_agent=owner_agent, person_ref=person_ref) is None:
        return None  # disabled / missing key / row-ensure failed
    try:
        ok = await pool.fetchval(
            """
            UPDATE symbol_relationships
               SET open_threads = CASE
                     WHEN open_threads @> jsonb_build_array(jsonb_build_object('id', $3::text))
                     THEN (SELECT jsonb_agg(CASE WHEN e->>'id' = $3 THEN $4::jsonb ELSE e END)
                             FROM jsonb_array_elements(open_threads) e)
                     ELSE open_threads || $4::jsonb
                   END,
                   updated_at = NOW()
             WHERE owner_agent = $1 AND person_ref = $2
            RETURNING TRUE
            """,
            owner_agent, person_ref, tid, json.dumps(entry),
        )
    except Exception as e:  # noqa: BLE001 — durable relational write; surface the loss, never raise
        log.warning("note_thread atomic upsert failed (non-fatal; thread may be lost): %s", e)
        return None
    return tid if ok else None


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


# ── Attunement affect (§2.5/§13) — the prosody-derived per-person reading ──────────────────────────
# Written per voice utterance by the host via bridge.record_prosody → reduce_affect → here. Stored on
# the person's Relationship (the `affect` column — the slot 030 deliberately deferred). Read by the
# whether-now brake in _maybe_mint_relate (via get_relationship, TTL-checked). Callers pass a CANONICAL
# person_ref (like the streak ops); this is a pure atomic write, no canonicalisation.

async def record_affect(
    pool, *, owner_agent: str, person_ref: str, reading: dict,
    ewma_alpha: float | None = None, long_alpha: float | None = None,
) -> None:
    """Merge the latest prosody-derived affect ``reading`` into a person's Relationship affect (atomic
    single-statement ``affect = affect || $3`` — no read-modify-write race with a concurrent relationship
    write, and it PRESERVES other affect keys, e.g. the phase-2 learned ewma). UPDATE-ONLY: a no-op when
    the person has no Relationship yet — we attune only to people we actually relate to, and this avoids
    minting a temperament-less row from a passive voice reading (a real relationship is born with its
    seeded manner via upsert_relationship). Best-effort — never raises into the caller.

    Keyed by the CANONICAL person_ref the caller passes (like the streak ops). Note the write/read
    asymmetry (bounded, fail-safe): the reader (get_relationship) resolves a STRANDED non-canonical key
    via _existing_key_for, but this write targets the canonical key exactly — so a reading for a row still
    parked under a pre-alias key lands nowhere (0 rows) until the next upsert_relationship lazily migrates
    that row to the canonical key. The effect is only a missing reading (→ no brake), never a wrong one or
    a crash; the host always sends person:<id>, so in practice the row is already canonical."""
    if not _enabled() or not person_ref or not reading:
        return
    if not await _ensure_table(pool):                # cold-start correctness (siblings all ensure first)
        return
    try:
        if ewma_alpha is None:
            # Phase 1: merge the instant reading only.
            await pool.execute(
                "UPDATE symbol_relationships SET affect = affect || $3::jsonb, updated_at = NOW() "
                "WHERE owner_agent = $1 AND person_ref = $2",
                owner_agent, person_ref, json.dumps(reading),
            )
        else:
            # Phase 2: merge the instant reading AND advance the per-person BASELINE (ewma) + sample
            # count, all atomically (COALESCE reads the PRE-UPDATE affect, so no read-modify-write race).
            # The ewma formula mirrors attunement.ewma — keep them in sync. First sample (no prior ewma)
            # → COALESCE seeds the baseline at this reading's value.
            await pool.execute(
                "UPDATE symbol_relationships SET affect = affect || $3::jsonb || jsonb_build_object("
                "  'ewma_arousal', $4::double precision * $5::double precision"
                "    + (1 - $4::double precision) * COALESCE((affect->>'ewma_arousal')::double precision, $5::double precision),"
                "  'ewma_valence', $4::double precision * $6::double precision"
                "    + (1 - $4::double precision) * COALESCE((affect->>'ewma_valence')::double precision, $6::double precision),"
                # ewma_valence_prev = the baseline BEFORE this reading was folded in (the pre-update ewma,
                # or the reading itself on the first sample). The brake compares against THIS, so a dip is
                # measured against the person's PRIOR norm — not a baseline already pulled toward the dip
                # (which would attenuate every deviation by ≈(1−alpha); review F1).
                "  'ewma_valence_prev', COALESCE((affect->>'ewma_valence')::double precision, $6::double precision),"
                # Slow long-horizon valence baseline (§13.6 generative trend): the check-in trigger is
                # (ewma_valence_long − ewma_valence) — the medium baseline dropping below the slow one =
                # a sustained recent decline. $7 = long_alpha. SEED (when the slow baseline is absent) from
                # the EXISTING MEDIUM baseline ewma_valence, NOT this single reading — so enabling the
                # generative lane on a person who already has an established medium baseline starts the two
                # aligned (gap ≈ 0), instead of seeding the slow one to one noisy reading and mis-firing a
                # spurious "you've seemed down" on rollout (review). Falls back to $6 only for a brand-new
                # person with no baseline at all. (long_alpha=0 would FREEZE this at the seed — the
                # projection disables itself when long_alpha<=0; see _sync_checkin_threads_from_affect.)
                "  'ewma_valence_long', $7::double precision * $6::double precision + (1 - $7::double precision) *"
                "    COALESCE((affect->>'ewma_valence_long')::double precision, (affect->>'ewma_valence')::double precision, $6::double precision),"
                # ::numeric::int tolerates a samples value ever stored as a JSON float (defensive; today
                # it is always written as an int by this same statement).
                "  'samples', COALESCE((affect->>'samples')::numeric::int, 0) + 1"
                "), updated_at = NOW() WHERE owner_agent = $1 AND person_ref = $2",
                owner_agent, person_ref, json.dumps(reading),
                float(ewma_alpha), float(reading.get("arousal", 0.0)), float(reading.get("valence", 0.0)),
                float(long_alpha if long_alpha is not None else 0.0),
            )
    except Exception as e:  # noqa: BLE001
        log.debug("record_affect failed (non-fatal): %s", e)


async def learn_brake_efficacy(
    pool, *, owner_agent: str, person_ref: str, delta: float, floor: float = 0.4, cap: float = 1.4,
) -> None:
    """Outcome-grounded update of a person's learned brake efficacy (§13). ``delta`` is the ALREADY-SIGNED,
    already-scaled step the caller computed (lr × read_neg × ±1) — kept out of SQL so the (confounded)
    learning rule lives in one place (attunement.update_brake_efficacy, which this mirrors). Atomic
    clamp-in-place: ``brake_efficacy = clamp(COALESCE(prev,1.0) + delta, floor, cap)`` — no read-modify-
    write race with a concurrent affect/prosody write, and it stays bounded (never disables the brake).
    UPDATE-only (a no-op without a Relationship); best-effort."""
    if not _enabled() or not person_ref or not delta:
        return
    if not await _ensure_table(pool):
        return
    try:
        await pool.execute(
            "UPDATE symbol_relationships SET affect = jsonb_set(affect, '{brake_efficacy}', "
            "to_jsonb(GREATEST($4::double precision, LEAST($5::double precision, "
            "COALESCE((affect->>'brake_efficacy')::double precision, 1.0) + $3::double precision))), true), "
            "updated_at = NOW() WHERE owner_agent = $1 AND person_ref = $2",
            owner_agent, person_ref, float(delta), float(floor), float(cap),
        )
    except Exception as e:  # noqa: BLE001
        log.debug("learn_brake_efficacy failed (non-fatal): %s", e)


async def resolve_thread(
    pool, *, owner_agent: str, person_ref: str, thread_id: str, status: str = "addressed",
) -> bool:
    """Close an open thread (the "return" completed — the person engaged about it, or it's stale) by
    marking it ``status`` (default 'addressed') so the projection stops minting its concern. Returns
    True iff a matching thread's status changed."""
    if not _enabled() or not person_ref or not thread_id:
        return False
    if not await _ensure_table(pool):
        return False
    # T083: single atomic UPDATE — set the matching thread's status in place (no read-modify-write),
    # and ONLY when it actually changes (EXISTS guard on a differing status), so the return value is
    # honest and a persist failure raises (→ False) instead of being silently reported as changed.
    # Resolve the row key exactly as get_relationship does (canonical, falling back to a stranded
    # non-canonical key) so a thread noted before key-migration is still closable.
    try:
        canon = await canonical_person_ref(pool, owner_agent=owner_agent, ref=person_ref)
        key = await _existing_key_for(pool, owner_agent=owner_agent, canon=canon) or canon
        changed = await pool.fetchval(
            """
            UPDATE symbol_relationships
               SET open_threads = (SELECT jsonb_agg(
                       CASE WHEN e->>'id' = $3 THEN jsonb_set(e, '{status}', to_jsonb($4::text))
                            ELSE e END)
                     FROM jsonb_array_elements(open_threads) e),
                   updated_at = NOW()
             WHERE owner_agent = $1 AND person_ref = $2
               AND EXISTS (SELECT 1 FROM jsonb_array_elements(open_threads) e
                            WHERE e->>'id' = $3 AND e->>'status' IS DISTINCT FROM $4)
            RETURNING TRUE
            """,
            owner_agent, key, thread_id, status,
        )
    except Exception as e:  # noqa: BLE001 — durable relational write; surface the loss, never raise
        log.warning("resolve_thread atomic update failed (non-fatal): %s", e)
        return False
    return bool(changed)
