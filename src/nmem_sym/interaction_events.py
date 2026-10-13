"""Interaction events — the relational self's evidence contract (Step 0).

See ``_design/relational-self-design.md`` (§4-bis). An *interaction event* is a
bounded episode in which the self engaged a distinct entity in its world and an
outcome occurred. The counterpart is deliberately GENERAL — not just a person or
agent, but any world-entity: an object, a tool or system, a business object, an
artifact, a task-domain, a place, or a concept. This is the *ecological* self
("who I am to the things I interact with"), not merely a social self.

codex review established that none of the existing traces (``symbol_episodes``,
``symbol_surfacing_ledger``, recipients, dossiers) carry the
``(owner, counterpart, role, domain, outcome)`` tuple the future
``RelationalConsolidator`` needs. This module is the single, durable, append-only
source of that tuple, with two guarantees baked in:

* **Idempotency** — ``event_id`` is unique; re-emitting the same distinct outcome
  is a no-op (``ON CONFLICT DO NOTHING``). Execution frequency must never inflate
  belief strength (codex SF9).
* **Exactly-once consumption** — ``consumed_at`` is the consolidator's checkpoint,
  independent of the surfacing-credit marker; the unconsumed partial index is its
  scan.

Everything here is flag-gated (``NMEM_SYM_RELATIONAL_SELF_ENABLED``, default OFF)
and best-effort: the table simply sits empty until a producer writes, and no
failure here ever raises into a caller's outcome path.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass

from nmem_sym import config
from nmem_sym.viz_events import viz_emit

log = logging.getLogger(__name__)

# Set False by tests to force a re-ensure; mirrors the capability.py pattern.
_table_ready = False


INTERACTION_EVENTS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS symbol_interaction_events (
    id                  BIGSERIAL PRIMARY KEY,
    event_id            TEXT NOT NULL,
    owner_agent         TEXT NOT NULL DEFAULT '',
    counterpart_ref     TEXT NOT NULL,
    counterpart_type    TEXT NOT NULL DEFAULT 'entity',
    counterpart_node_id BIGINT,
    role                TEXT NOT NULL DEFAULT '',
    outcome             TEXT NOT NULL DEFAULT '',
    domain              TEXT NOT NULL DEFAULT '',
    valence             FLOAT NOT NULL DEFAULT 0.0,
    weight              FLOAT NOT NULL DEFAULT 1.0,
    occurred_at         TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    source_kind         TEXT NOT NULL DEFAULT '',
    source_ref          JSONB NOT NULL DEFAULT '{}'::jsonb,
    consumed_at         TIMESTAMP WITH TIME ZONE,
    metadata            JSONB NOT NULL DEFAULT '{}'::jsonb
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_interaction_events_event_id
    ON symbol_interaction_events (event_id);
CREATE INDEX IF NOT EXISTS ix_interaction_events_unconsumed
    ON symbol_interaction_events (owner_agent, occurred_at) WHERE consumed_at IS NULL;
CREATE INDEX IF NOT EXISTS ix_interaction_events_pair
    ON symbol_interaction_events (owner_agent, counterpart_ref, domain);
-- Source-monitoring (S2-pre): FTS GIN over the engagement text, matching the exact tsvector expression the
-- source_monitor engagement leg filters + ranks on, so `@@` is index-accelerated instead of a seq scan.
CREATE INDEX IF NOT EXISTS ix_interaction_events_fts ON symbol_interaction_events
    USING GIN (to_tsvector('english',
        coalesce(outcome,'') || ' ' || coalesce(counterpart_ref,'') || ' ' || coalesce(domain,'')));
"""

# Documented (open) vocabularies. Kept as plain TEXT in the schema — like
# episodes.source/status — rather than CHECK constraints, so producers can extend
# them without a migration. Listed here for reference and validation-in-review.
COUNTERPART_TYPES = frozenset({
    "agent", "person", "object", "tool", "system",
    "domain", "artifact", "place", "concept", "entity",
})
ROLES = frozenset({
    "actor", "beneficiary", "approver_of_self", "requestor",
    "peer", "steward", "operator", "observer", "obligor", "engager",
})


@dataclass(frozen=True)
class InteractionEvent:
    """A single durable relationship-evidence record (read side)."""
    event_id: str
    owner_agent: str
    counterpart_ref: str
    counterpart_type: str
    counterpart_node_id: int | None
    role: str
    outcome: str
    domain: str
    valence: float
    weight: float
    occurred_at: object | None
    source_kind: str
    source_ref: dict
    consumed_at: object | None
    metadata: dict


# The INSERT is a module constant so its idempotency guarantee is structurally
# testable without a live Postgres (codex step-1 review #5): a test asserts the
# ``ON CONFLICT (event_id) DO NOTHING`` clause is present, so silently dropping it
# can't pass. ``occurred_at`` uses COALESCE so a producer may supply the real
# transition time, else the row stamps insertion time.
_INSERT_SQL = """
    INSERT INTO symbol_interaction_events
        (event_id, owner_agent, counterpart_ref, counterpart_type,
         counterpart_node_id, role, outcome, domain, valence, weight,
         source_kind, source_ref, metadata, occurred_at)
    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12::jsonb, $13::jsonb,
            COALESCE($14, NOW()))
    ON CONFLICT (event_id) DO NOTHING
    RETURNING id
"""


def _enabled() -> bool:
    return bool(getattr(config.settings, "relational_self_enabled", False))


async def _ensure_table(pool) -> bool:
    global _table_ready
    if _table_ready:
        return True
    try:
        await pool.execute(INTERACTION_EVENTS_TABLE_SQL)
        _table_ready = True
    except Exception as e:  # noqa: BLE001
        log.warning("symbol_interaction_events table ensure failed: %s", e)
        return False
    return True


async def record_interaction_event(
    pool,
    *,
    event_id: str,
    owner_agent: str,
    counterpart_ref: str,
    counterpart_type: str = "entity",
    counterpart_node_id: int | None = None,
    role: str = "",
    outcome: str = "",
    domain: str = "",
    valence: float = 0.0,
    weight: float = 1.0,
    source_kind: str = "",
    source_ref: dict | None = None,
    metadata: dict | None = None,
    occurred_at: object | None = None,
) -> bool:
    """Append one interaction event. Idempotent on ``event_id`` (re-emitting the
    same distinct outcome is a no-op). No-op (returns False) unless
    ``NMEM_SYM_RELATIONAL_SELF_ENABLED``. Best-effort — never raises into the
    caller's outcome path.

    ``event_id`` MUST be unique per *distinct outcome*, not per goal or per call —
    this is what makes the downstream consolidator frequency-independent. A stable
    scheme is ``"{source_kind}:{producer_row_id}"`` (e.g. ``"episode:4213"``).

    ``counterpart_ref`` is the stable external identity of the other party (an
    agent id, an entity key, a tool name, a domain, an artifact path…);
    ``counterpart_node_id`` is the graph node once resolved (may be NULL and linked
    later). ``occurred_at`` is the real transition time when the producer knows it
    (else insertion time is stamped). Returns True iff a new row was inserted.
    """
    if not _enabled():
        return False
    if not event_id or not counterpart_ref:
        log.debug("record_interaction_event: missing event_id/counterpart_ref; skipped")
        return False
    if not await _ensure_table(pool):
        return False
    try:
        return await insert_event(
            pool, event_id=event_id, owner_agent=owner_agent,
            counterpart_ref=counterpart_ref, counterpart_type=counterpart_type,
            counterpart_node_id=counterpart_node_id, role=role, outcome=outcome,
            domain=domain, valence=valence, weight=weight, source_kind=source_kind,
            source_ref=source_ref, metadata=metadata, occurred_at=occurred_at,
        )
    except Exception as e:  # noqa: BLE001
        log.debug("record_interaction_event failed (non-fatal): %s", e)
        return False


async def insert_event(
    pool,
    *,
    event_id: str,
    owner_agent: str,
    counterpart_ref: str,
    counterpart_type: str = "entity",
    counterpart_node_id: int | None = None,
    role: str = "",
    outcome: str = "",
    domain: str = "",
    valence: float = 0.0,
    weight: float = 1.0,
    source_kind: str = "",
    source_ref: dict | None = None,
    metadata: dict | None = None,
    occurred_at: object | None = None,
) -> bool:
    """Core insert — the tri-state variant for batch producers that must decide
    whether to advance a completion marker. Returns True (fresh row inserted) or
    False (idempotent duplicate — the event already existed), and **RAISES** on a
    real DB error so the caller can leave its cursor un-advanced and retry. The
    caller is responsible for the flag/ensure-table checks. ``record_interaction_event``
    is the best-effort wrapper around this for fire-and-forget callers."""
    # ON CONFLICT DO NOTHING + RETURNING id → id is NULL when the row already
    # existed, so the boolean tells the caller whether this was a fresh outcome.
    inserted = await pool.fetchval(
        _INSERT_SQL,
        event_id, owner_agent, counterpart_ref, counterpart_type,
        counterpart_node_id, role, outcome, domain, float(valence), float(weight),
        source_kind, json.dumps(source_ref or {}), json.dumps(metadata or {}),
        occurred_at,
    )
    fresh = inserted is not None
    if fresh:
        # Live evidence stream for nmem-viz — one edge from the self toward a
        # counterpart, coloured by valence. No-op unless NMEM_SYM_VIZ_ENABLED.
        await viz_emit("relational.event", {
            "owner_agent": owner_agent, "counterpart_ref": counterpart_ref,
            "counterpart_node_id": counterpart_node_id, "counterpart_type": counterpart_type,
            "label": (metadata or {}).get("label") or counterpart_ref,
            "role": role, "outcome": outcome, "valence": float(valence),
            "weight": float(weight), "source_kind": source_kind, "domain": domain,
        })
    return fresh


def _row_to_event(row) -> InteractionEvent:
    src = row["source_ref"]
    meta = row["metadata"]
    return InteractionEvent(
        event_id=row["event_id"],
        owner_agent=row["owner_agent"],
        counterpart_ref=row["counterpart_ref"],
        counterpart_type=row["counterpart_type"],
        counterpart_node_id=row["counterpart_node_id"],
        role=row["role"],
        outcome=row["outcome"],
        domain=row["domain"],
        valence=float(row["valence"]),
        weight=float(row["weight"]),
        occurred_at=row["occurred_at"],
        source_kind=row["source_kind"],
        source_ref=json.loads(src) if isinstance(src, str) else (src or {}),
        consumed_at=row["consumed_at"],
        metadata=json.loads(meta) if isinstance(meta, str) else (meta or {}),
    )


async def unconsumed_events(
    pool, *, owner_agent: str, limit: int = 500,
) -> list[InteractionEvent]:
    """The consolidator's scan: unconsumed events for one owner, oldest first.
    Returns [] if disabled or on error."""
    if not _enabled() or not await _ensure_table(pool):
        return []
    try:
        rows = await pool.fetch(
            """
            SELECT * FROM symbol_interaction_events
            WHERE owner_agent = $1 AND consumed_at IS NULL
            ORDER BY occurred_at ASC
            LIMIT $2
            """,
            owner_agent, int(limit),
        )
        return [_row_to_event(r) for r in rows]
    except Exception as e:  # noqa: BLE001
        log.debug("unconsumed_events failed (non-fatal): %s", e)
        return []


async def events_for_pair(
    pool, *, owner_agent: str, counterpart_ref: str, domain: str | None = None,
    limit: int = 500,
) -> list[InteractionEvent]:
    """All events between an owner and a counterpart (optionally scoped to a
    domain), newest first — the per-relationship history. Returns [] if disabled
    or on error."""
    if not _enabled() or not await _ensure_table(pool):
        return []
    try:
        if domain is None:
            rows = await pool.fetch(
                """
                SELECT * FROM symbol_interaction_events
                WHERE owner_agent = $1 AND counterpart_ref = $2
                ORDER BY occurred_at DESC LIMIT $3
                """,
                owner_agent, counterpart_ref, int(limit),
            )
        else:
            rows = await pool.fetch(
                """
                SELECT * FROM symbol_interaction_events
                WHERE owner_agent = $1 AND counterpart_ref = $2 AND domain = $3
                ORDER BY occurred_at DESC LIMIT $4
                """,
                owner_agent, counterpart_ref, domain, int(limit),
            )
        return [_row_to_event(r) for r in rows]
    except Exception as e:  # noqa: BLE001
        log.debug("events_for_pair failed (non-fatal): %s", e)
        return []


async def mark_consumed(pool, event_ids: list[str]) -> int:
    """Mark events consumed — a CHECKPOINT primitive, idempotent on re-run (only
    still-unconsumed rows are stamped). NOTE (codex step-1 #7): this alone is NOT
    exactly-once *consumption* — it does not stop two consumers applying the same
    events, nor a crash between applying evidence and marking. The future
    consolidator must apply relationship updates and mark consumption atomically on
    one connection, or use the design's deterministic-recomputation alternative.
    Returns the number newly marked. Best-effort."""
    if not _enabled() or not event_ids:
        return 0
    if not await _ensure_table(pool):
        return 0
    try:
        marked = await pool.fetch(
            """
            UPDATE symbol_interaction_events
            SET consumed_at = NOW()
            WHERE event_id = ANY($1::text[]) AND consumed_at IS NULL
            RETURNING event_id
            """,
            list(event_ids),
        )
        return len(marked)
    except Exception as e:  # noqa: BLE001
        log.debug("mark_consumed failed (non-fatal): %s", e)
        return 0
