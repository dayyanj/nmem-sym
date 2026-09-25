"""Chronos — the endogenous temporal state of an agent (Phase 1: the clocks).

The founder's thesis: time should be *causal*, not metadata. An agent should not merely be able to
read the clock — elapsed time should have physically changed its internal state. This module is the
persistent, LLM-independent substrate for that: a small dynamical state that lives in the DB, advances
with real wall-clock time, and survives a vLLM restart / model swap / context eviction. The LLM reads
this state (a "TEMPORAL SELF" block in the boot snapshot); it never maintains it.

It is a SIBLING of ``temporal.py`` (``TemporalAwareness``), which owns time-*as-pressure* (silence,
staleness, overdue predictions). Chronos owns the *clocks* and — in later phases — oscillators,
circadian entrainment, and learned temporal expectations. See the design doc
``docs/temporal-organism-design.md``.

Phase 1 scope (this file): the multiple clocks that a human doesn't collapse into one —
  * age      = now − identity_began_at   (time since the persistent identity began; set ONCE)
  * awake    = now − activation_at        (time since THIS process activated; resets each boot)
  * since_consolidation = now − last_consolidation_at  (time since the last dream/consolidation)
The wall clock, circadian phase, and interaction clock (time-since-user) are derived host-side where
``now`` + the local timezone + the continuity checkpoint already live — Chronos owns only the durable,
DB-backed anchors. Oscillator phase + circadian entrainment columns are reserved here for Phase 2/3.

Persistence follows the maturity-store pattern (``bridge._maybe_load/flush_maturity``): a lazily
created, owner-scoped table with a once-load / debounced-flush cadence. ``identity_began_at`` is
write-once (never overwritten), so a mature agent's age keeps growing across restarts.
"""
from __future__ import annotations

import json
import logging
import time

log = logging.getLogger(__name__)

# Lazily created (no migration strictly required, mirroring symbol_drive_maturity), but a numbered
# migration is also added for schema-tracking. owner_agent PK = one temporal organism per agent.
TEMPORAL_STATE_TABLE_SQL = (
    "CREATE TABLE IF NOT EXISTS symbol_temporal_state ("
    " owner_agent text PRIMARY KEY,"
    " identity_began_at double precision,"       # wall epoch seconds; write-once (the age anchor)
    " activation_at double precision,"           # wall epoch; this process's boot (the awake anchor)
    " last_consolidation_at double precision,"   # wall epoch of the last dream/consolidation
    " oscillator_phases jsonb NOT NULL DEFAULT '{}'::jsonb,"   # reserved: Phase 2 oscillators
    " circadian_offset double precision NOT NULL DEFAULT 0,"   # reserved: Phase 3 entrainment
    " saved_at double precision NOT NULL DEFAULT 0)")          # wall epoch of last flush (downtime advance)

_FLUSH_INTERVAL_S = 60.0     # debounce persistence — the anchors barely change tick-to-tick


class Chronos:
    """One agent's persistent temporal anchors. Owner-scoped; fail-open; the in-memory copy is the
    source of truth between a once-load and the debounced flushes."""

    def __init__(self, owner_agent: str) -> None:
        self.owner = owner_agent
        self.identity_began_at: float | None = None      # set once, ever
        self.activation_at: float | None = None          # set each process boot
        self.last_consolidation_at: float | None = None
        self.oscillator_phases: dict = {}                # reserved (Phase 2)
        self.circadian_offset: float = 0.0               # reserved (Phase 3)
        self._loaded = False
        self._last_flush_mono = 0.0

    async def ensure_loaded(self, pool) -> None:
        """Rehydrate the anchors once. Stamps THIS process's activation (awake resets per boot), and
        on a brand-new agent seeds ``identity_began_at`` from the earliest durable trace so an
        already-living agent gets a real age rather than age 0. Persists immediately so the activation
        + inception are durable even before the first debounced flush. Fail-open."""
        if self._loaded:
            return
        self._loaded = True
        now = time.time()
        self.activation_at = now
        row = None
        try:
            await pool.execute(TEMPORAL_STATE_TABLE_SQL)
            row = await pool.fetchrow(
                "SELECT identity_began_at, last_consolidation_at, oscillator_phases, circadian_offset "
                "FROM symbol_temporal_state WHERE owner_agent = $1", self.owner)
        except Exception as e:  # noqa: BLE001 — a no-DB / setup failure just yields a fresh organism
            log.debug("chronos load failed: %s", e)
            return
        if row is not None and row["identity_began_at"] is not None:
            self.identity_began_at = float(row["identity_began_at"])
            lc = row["last_consolidation_at"]
            self.last_consolidation_at = float(lc) if lc is not None else None
            ph = row["oscillator_phases"]
            self.oscillator_phases = (json.loads(ph) if isinstance(ph, str) else ph) or {}
            co = row["circadian_offset"]
            self.circadian_offset = float(co) if co is not None else 0.0
        else:
            self.identity_began_at = await self._seed_inception(pool, now)
        await self.flush(pool, force=True)

    async def _seed_inception(self, pool, now: float) -> float:
        """The best available 'when did this identity begin' anchor for an agent that predates Chronos:
        the earliest durable owner-scoped trace. Falls back to ``now`` for a genuinely new agent."""
        candidates: list[float] = []
        for sql in (
            "SELECT MIN(created_at) AS m FROM symbol_goals WHERE owner_agent = $1",
            "SELECT MIN(created_at) AS m FROM symbol_concerns WHERE owner_agent = $1",
        ):
            try:
                r = await pool.fetchrow(sql, self.owner)
                if r is not None and r["m"] is not None:
                    candidates.append(r["m"].timestamp())
            except Exception:  # noqa: BLE001 — a missing table / older schema just contributes nothing
                continue
        return min(candidates) if candidates else now

    async def flush(self, pool, *, force: bool = False) -> None:
        """Debounced upsert of the anchors. ``identity_began_at`` is set on INSERT only (write-once) —
        never in the ON CONFLICT update — so age can never be reset by a later flush. Fail-open."""
        mono = time.monotonic()
        if not force and (mono - self._last_flush_mono) < _FLUSH_INTERVAL_S:
            return
        self._last_flush_mono = mono
        now = time.time()
        try:
            await pool.execute(TEMPORAL_STATE_TABLE_SQL)
            await pool.execute(
                "INSERT INTO symbol_temporal_state"
                " (owner_agent, identity_began_at, activation_at, last_consolidation_at,"
                "  oscillator_phases, circadian_offset, saved_at)"
                " VALUES ($1,$2,$3,$4,$5::jsonb,$6,$7)"
                " ON CONFLICT (owner_agent) DO UPDATE SET"
                "  activation_at = EXCLUDED.activation_at,"
                "  last_consolidation_at = EXCLUDED.last_consolidation_at,"
                "  oscillator_phases = EXCLUDED.oscillator_phases,"
                "  circadian_offset = EXCLUDED.circadian_offset,"
                "  saved_at = EXCLUDED.saved_at",
                self.owner, self.identity_began_at, self.activation_at,
                self.last_consolidation_at, json.dumps(self.oscillator_phases),
                self.circadian_offset, now)
        except Exception as e:  # noqa: BLE001
            log.debug("chronos flush failed: %s", e)

    def note_consolidation(self, when: float | None = None) -> None:
        """Record that a dream/consolidation just ran (the next flush persists it). Phase 2 reads this
        to drive a consolidation_pressure that decays on consolidation and accumulates with time."""
        self.last_consolidation_at = when if when is not None else time.time()

    def temporal_self_inputs(self, now: float | None = None) -> dict:
        """The durable clock readout for the boot snapshot's TEMPORAL SELF block — elapsed spans only
        (never raw epochs), each omitted when its anchor is unknown. The host adds wall/local time,
        circadian phase, and the interaction clock from its own ``now`` + checkpoint."""
        now = now if now is not None else time.time()
        out: dict = {}
        if self.identity_began_at is not None:
            out["age_seconds"] = max(0.0, now - self.identity_began_at)
        if self.activation_at is not None:
            out["awake_seconds"] = max(0.0, now - self.activation_at)
        if self.last_consolidation_at is not None:
            out["since_consolidation_seconds"] = max(0.0, now - self.last_consolidation_at)
        return out
