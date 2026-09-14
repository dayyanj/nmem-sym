"""
Extrinsic motivation — Obligations for nmem-sym.  (see .dev-notes/0.9.0)

Every other driver is intrinsic/homeostatic: pressure from the system's own
internal state, satisfied by restoring its own equilibrium. Obligation is the
first EXTRINSIC driver — an *allostatic, social* commitment to an external
requestor:

    Requestor (who, with what authority)
        │  imposes
        ▼
    Obligation (what, by when)  ── pressure = base × authority × urgency(deadline) × reliability
        │                              urgency = exp(-remaining/τ)  → low when far, →1 near
        │  deadline passes
        ▼
    missed → (grace window) → renegotiated | breached

The ledger is pure in-memory arithmetic — no DB, no LLM. A meta-arbiter (bridge,
Phase 2) weighs the ledger's top obligation against the intrinsic drives. How
reliability feeds back and how much self-maintenance is protected are governed by
Temperament (config axes), so the system's character is configurable.

Constructed only when NMEM_SYM_OBLIGATIONS_ENABLED=1 (requires DRIVES_ENABLED=1).
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from . import config

log = logging.getLogger(__name__)

# Statuses in which an obligation still exerts pressure / can transition.
_LIVE = ("active", "renegotiated", "missed")
_CLOSED = ("fulfilled", "breached", "abandoned")

# Persistence (0.9.0 Phase 2b) — commitments and track record survive restart.
# Ids are the ledger's own counters (stable across restart), not BIGSERIAL.
OBLIGATIONS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS symbol_requestors (
    id                    BIGINT PRIMARY KEY,
    name                  TEXT NOT NULL,
    authority             DOUBLE PRECISION NOT NULL DEFAULT 0.5,
    obligations_fulfilled INTEGER NOT NULL DEFAULT 0,
    obligations_missed    INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS symbol_obligations (
    id               BIGINT PRIMARY KEY,
    requester_id     BIGINT NOT NULL,
    description      TEXT NOT NULL,
    deadline         TIMESTAMPTZ NOT NULL,
    authority_weight DOUBLE PRECISION NOT NULL,
    status           TEXT NOT NULL,
    goal_id          BIGINT,
    created_at       TIMESTAMPTZ NOT NULL,
    fulfilled_at     TIMESTAMPTZ,
    missed_at        TIMESTAMPTZ,
    grace_until      TIMESTAMPTZ,
    last_acted       TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS idx_obligations_status ON symbol_obligations (status);
"""


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class Requestor:
    """An external party that imposes obligations, with an authority weight and
    the system's fulfilment track record *toward* them."""
    id: int
    name: str
    authority: float = 0.5              # weights the pressure of their obligations
    obligations_fulfilled: int = 0
    obligations_missed: int = 0

    @property
    def reliability(self) -> float:
        """Our reliability to this requestor — smoothed, optimistic prior of 1.0
        (no failures yet ⇒ perfectly reliable, so the failure-response modulation
        stays neutral until there's an actual miss)."""
        return (self.obligations_fulfilled + 2) / (
            self.obligations_fulfilled + self.obligations_missed + 2
        )

    def to_dict(self) -> dict:
        return {
            "id": self.id, "name": self.name,
            "authority": round(self.authority, 3),
            "reliability": round(self.reliability, 3),
            "fulfilled": self.obligations_fulfilled,
            "missed": self.obligations_missed,
        }

    def to_row(self) -> dict:
        return {
            "id": self.id, "name": self.name, "authority": self.authority,
            "obligations_fulfilled": self.obligations_fulfilled,
            "obligations_missed": self.obligations_missed,
        }

    @classmethod
    def from_row(cls, row: dict) -> "Requestor":
        return cls(
            id=row["id"], name=row["name"], authority=row["authority"],
            obligations_fulfilled=row["obligations_fulfilled"],
            obligations_missed=row["obligations_missed"],
        )


@dataclass
class Obligation:
    """A commitment to a requestor, due by a deadline."""
    id: int
    requester_id: int
    description: str
    deadline: datetime
    authority_weight: float             # requester.authority × stated importance (snapshot)
    status: str = "active"              # active|renegotiated|missed|fulfilled|breached|abandoned
    goal_id: int | None = None
    created_at: datetime = field(default_factory=_utcnow)
    fulfilled_at: datetime | None = None
    missed_at: datetime | None = None
    grace_until: datetime | None = None
    last_acted: datetime | None = None   # last time the meta-arbiter acted on it
    impasse: bool = False                # linked goal is stuck (raises pressure)

    def to_dict(self) -> dict:
        return {
            "id": self.id, "requester_id": self.requester_id,
            "description": self.description,
            "deadline": self.deadline.isoformat() if self.deadline else None,
            "authority_weight": round(self.authority_weight, 3),
            "status": self.status, "goal_id": self.goal_id,
        }

    def to_row(self) -> dict:
        return {
            "id": self.id, "requester_id": self.requester_id,
            "description": self.description, "deadline": self.deadline,
            "authority_weight": self.authority_weight, "status": self.status,
            "goal_id": self.goal_id, "created_at": self.created_at,
            "fulfilled_at": self.fulfilled_at, "missed_at": self.missed_at,
            "grace_until": self.grace_until, "last_acted": self.last_acted,
        }

    @classmethod
    def from_row(cls, row: dict) -> "Obligation":
        return cls(
            id=row["id"], requester_id=row["requester_id"],
            description=row["description"], deadline=row["deadline"],
            authority_weight=row["authority_weight"], status=row["status"],
            goal_id=row.get("goal_id"), created_at=row["created_at"],
            fulfilled_at=row.get("fulfilled_at"), missed_at=row.get("missed_at"),
            grace_until=row.get("grace_until"), last_acted=row.get("last_acted"),
        )


@dataclass
class ObligationEvent:
    """A lifecycle transition, consumed by the bridge/emotional layer."""
    kind: str                            # 'missed' | 'breached' | 'fulfilled'
    obligation: Obligation
    meta: dict = field(default_factory=dict)


@dataclass
class ObligationIntent:
    """The meta-arbiter's decision to act on an obligation this cycle."""
    obligation: Obligation
    pressure: float
    context: dict = field(default_factory=dict)


class ObligationLedger:
    """Holds requestors + obligations, computes deadline-driven pressure, and
    advances the missed→grace→breach lifecycle."""

    def __init__(
        self,
        *,
        base_pressure: float | None = None,
        max_pressure: float | None = None,
        tau_hours: float | None = None,
        grace_hours: float | None = None,
        conscientiousness: float | None = None,
        failure_drive: float | None = None,
        action_cooldown_s: float | None = None,
        impasse_boost: float | None = None,
    ):
        self._base = config.settings.obligation_base_pressure if base_pressure is None else base_pressure
        self._max = config.settings.obligation_max_pressure if max_pressure is None else max_pressure
        tau_h = config.settings.obligation_tau_hours if tau_hours is None else tau_hours
        self._tau_s = max(1.0, tau_h * 3600.0)
        grace_h = config.settings.obligation_grace_hours if grace_hours is None else grace_hours
        self._grace = timedelta(hours=grace_h)
        self._cooldown_s = (
            config.settings.obligation_action_cooldown_s if action_cooldown_s is None else action_cooldown_s)
        self._impasse_boost = (
            config.settings.obligation_impasse_boost if impasse_boost is None else impasse_boost)
        self._conscientiousness = (
            config.settings.conscientiousness if conscientiousness is None else conscientiousness)
        self._failure_drive = (
            config.settings.failure_drive if failure_drive is None else failure_drive)

        self._requestors: dict[int, Requestor] = {}
        self._obligations: dict[int, Obligation] = {}
        self._next_req_id = 1
        self._next_obl_id = 1

    # ── requestors ────────────────────────────────────────────

    def register_requestor(self, name: str, authority: float = 0.5) -> Requestor:
        # Dedup by name: repeated commitments from the same requestor share one
        # reliability track record, and nmem's name→id cache stays valid across
        # restarts (nmem-sym reloads requestors by id; re-registering by name
        # returns the loaded one rather than creating a duplicate). Pick the
        # lowest id so the choice is deterministic even if legacy persisted data
        # already contains duplicate names (load order isn't guaranteed).
        matches = [r for r in self._requestors.values() if r.name == name]
        if matches:
            r = min(matches, key=lambda r: r.id)
            # Authority is the requestor's STANDING weight and can change over time — e.g. as the
            # agent's learned deference toward them re-grounds (nmem chat-style Phase 6-B). Update
            # it in place on re-registration so a subsequent impose() snapshots the CURRENT
            # standing; the reliability track record (fulfilled/missed) is preserved. Idempotent
            # when unchanged (the pre-Phase-6 flat 0.5 → 0.5 no-op).
            r.authority = max(0.0, min(1.0, authority))
            return r
        r = Requestor(id=self._next_req_id, name=name,
                      authority=max(0.0, min(1.0, authority)))
        self._requestors[r.id] = r
        self._next_req_id += 1
        return r

    def reliability_of(self, requester_id: int) -> float:
        r = self._requestors.get(requester_id)
        return r.reliability if r is not None else 1.0

    def get_requestor(self, requester_id: int) -> Requestor | None:
        """The requestor behind an obligation — used to resolve a stable
        counterpart identity (their name) for relational interaction-events."""
        return self._requestors.get(requester_id)

    # ── obligations ───────────────────────────────────────────

    def impose(
        self,
        requester_id: int,
        description: str,
        deadline: datetime,
        *,
        importance: float = 1.0,
        now: datetime | None = None,
    ) -> Obligation:
        """Create an obligation. authority_weight snapshots the requestor's
        authority × the stated importance at impose time."""
        now = now or _utcnow()
        req = self._requestors.get(requester_id)
        if req is None:
            # Safety (§11): only registered requestors can impose, so an
            # unregistered id can't silently create a competing obligation.
            raise ValueError(
                f"unknown requestor id {requester_id} — register_requestor first")
        weight = max(0.0, req.authority * max(0.0, importance))
        obl = Obligation(
            id=self._next_obl_id, requester_id=requester_id,
            description=description, deadline=deadline,
            authority_weight=weight, created_at=now,
        )
        self._obligations[obl.id] = obl
        self._next_obl_id += 1
        log.info("Obligation #%d imposed by requestor %s: '%s' due %s",
                 obl.id, requester_id, description[:60], deadline.isoformat())
        return obl

    def pressure(self, obl: Obligation, now: datetime) -> float:
        """Deadline-driven pressure, weighted by authority and modulated by our
        reliability to the requestor (per temperament)."""
        if obl.status in _CLOSED:
            return 0.0
        if obl.status == "missed":
            urgency = 1.0                          # spiked, held through grace
        else:                                      # active | renegotiated
            remaining = (obl.deadline - now).total_seconds()
            urgency = math.exp(-max(remaining, 0.0) / self._tau_s)
        # Reliability modulation (temperament): overcompensate(+) or withdraw(-).
        r = self.reliability_of(obl.requester_id)
        mod = max(0.0, 1.0 + self._conscientiousness * self._failure_drive * (1.0 - r))
        # Impasse stress: can't make progress on something owed → extra pressure.
        if obl.impasse:
            mod *= (1.0 + self._impasse_boost)
        return min(self._max, self._base * obl.authority_weight * urgency * mod)

    def _in_cooldown(self, obl: Obligation, now: datetime) -> bool:
        if obl.last_acted is None:
            return False
        return (now - obl.last_acted).total_seconds() < self._cooldown_s

    def top(self, now: datetime) -> tuple[Obligation, float] | None:
        """Highest-pressure live obligation that is off action-cooldown, or None.

        Cooldown mirrors drive cooldown: after the meta-arbiter acts on an
        obligation, it steps aside for a while so it doesn't re-fire every tick
        while its goal is still being worked.
        """
        best: Obligation | None = None
        best_p = 0.0
        for obl in self._obligations.values():
            if self._in_cooldown(obl, now):
                continue
            p = self.pressure(obl, now)
            if p > best_p:
                best, best_p = obl, p
        return (best, best_p) if best is not None else None

    def mark_acted(self, obl_id: int, now: datetime) -> None:
        """Record that the meta-arbiter acted on this obligation (starts cooldown)."""
        obl = self._obligations.get(obl_id)
        if obl is not None:
            obl.last_acted = now

    # ── lifecycle ─────────────────────────────────────────────

    def tick(self, now: datetime) -> list[ObligationEvent]:
        """Advance the missed→grace→breach lifecycle. Returns transitions."""
        events: list[ObligationEvent] = []
        for obl in list(self._obligations.values()):
            if obl.status in ("active", "renegotiated") and now >= obl.deadline:
                obl.status = "missed"
                obl.missed_at = now
                # Anchor grace to the DEADLINE, not when we happened to notice —
                # otherwise a late/sparse tick restarts the grace clock and
                # delays the breach by another full window.
                obl.grace_until = obl.deadline + self._grace
                log.info("Obligation #%d MISSED (due %s)", obl.id, obl.deadline.isoformat())
                events.append(ObligationEvent("missed", obl))
            # `if`, not `elif`: an obligation noticed long after deadline+grace
            # (e.g. after downtime) breaches in the same tick it's marked missed.
            if (obl.status == "missed" and obl.grace_until is not None
                    and now >= obl.grace_until):
                obl.status = "breached"
                req = self._requestors.get(obl.requester_id)
                if req is not None:
                    req.obligations_missed += 1
                log.info("Obligation #%d BREACHED — reliability hit for requestor %s",
                         obl.id, obl.requester_id)
                events.append(ObligationEvent("breached", obl))
        return events

    def fulfill(self, obl_id: int, now: datetime | None = None) -> ObligationEvent | None:
        """Mark an obligation fulfilled (goal completed / requestor confirmed)."""
        now = now or _utcnow()
        obl = self._obligations.get(obl_id)
        if obl is None or obl.status in _CLOSED:
            return None
        late = obl.status == "missed"
        obl.status = "fulfilled"
        obl.fulfilled_at = now
        req = self._requestors.get(obl.requester_id)
        if req is not None:
            req.obligations_fulfilled += 1
        log.info("Obligation #%d FULFILLED%s", obl_id, " (late)" if late else "")
        return ObligationEvent("fulfilled", obl, {"late": late})

    def renegotiate(self, obl_id: int, new_deadline: datetime) -> Obligation | None:
        """Extend a (possibly missed) obligation onto a fresh deadline curve."""
        obl = self._obligations.get(obl_id)
        if obl is None or obl.status in _CLOSED:
            return None
        obl.deadline = new_deadline
        obl.status = "renegotiated"
        obl.missed_at = None
        obl.grace_until = None
        return obl

    def abandon(self, obl_id: int) -> Obligation | None:
        """Deliberately drop an obligation (mutual cancellation — no reliability hit)."""
        obl = self._obligations.get(obl_id)
        if obl is None or obl.status in _CLOSED:
            return None
        obl.status = "abandoned"
        return obl

    # ── inspection ────────────────────────────────────────────

    def get(self, obl_id: int) -> Obligation | None:
        return self._obligations.get(obl_id)

    def live_obligations(self) -> list[Obligation]:
        return [o for o in self._obligations.values() if o.status in _LIVE]

    def set_impasse(self, obl_id: int, impasse: bool) -> None:
        obl = self._obligations.get(obl_id)
        if obl is not None:
            obl.impasse = impasse

    def emotional_summary(self, now: datetime | None = None) -> dict:
        """Aggregate obligation state for the emotional stack: how much is
        pressing (→ arousal) and how reliable we've been (→ guilt when low).

        Emotional load is cooldown-agnostic — an obligation still weighs on you
        while you're acting on it — so this uses the max over *all* live
        obligations, not top() (which skips those in action-cooldown).
        """
        now = now or _utcnow()
        live = self.live_obligations()
        pressures = [self.pressure(o, now) for o in live]
        reliabilities = [r.reliability for r in self._requestors.values()]
        return {
            "obligation_pressure": round(max(pressures), 4) if pressures else 0.0,
            "live_count": len(live),
            "reliability": (round(sum(reliabilities) / len(reliabilities), 4)
                            if reliabilities else 1.0),
        }

    def live_count(self) -> int:
        return sum(1 for o in self._obligations.values() if o.status in _LIVE)

    def state(self, now: datetime | None = None) -> dict:
        now = now or _utcnow()
        top = self.top(now)
        return {
            "requestors": [r.to_dict() for r in self._requestors.values()],
            "obligations": [
                {**o.to_dict(), "pressure": round(self.pressure(o, now), 4)}
                for o in self._obligations.values()
            ],
            "top": {"id": top[0].id, "pressure": round(top[1], 4)} if top else None,
        }

    # ── persistence (Phase 2b) ────────────────────────────────

    def serialize(self) -> tuple[list[dict], list[dict]]:
        """Rows for (requestors, obligations) — the whole ledger, closed
        obligations included (they're the commitment record)."""
        return (
            [r.to_row() for r in self._requestors.values()],
            [o.to_row() for o in self._obligations.values()],
        )

    def load(self, requestor_rows: list[dict], obligation_rows: list[dict]) -> None:
        """Rehydrate from persistence and restore the id counters so freshly
        imposed ids never collide with loaded ones."""
        for row in requestor_rows:
            r = Requestor.from_row(row)
            self._requestors[r.id] = r
        for row in obligation_rows:
            o = Obligation.from_row(row)
            self._obligations[o.id] = o
        if self._requestors:
            self._next_req_id = max(self._requestors) + 1
        if self._obligations:
            self._next_obl_id = max(self._obligations) + 1
