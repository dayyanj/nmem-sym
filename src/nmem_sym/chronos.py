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
import math
import time

log = logging.getLogger(__name__)

# Oscillators (Phase 2): persistent periodic signals C_i = sin(2π·φ_i). Only the SLOW behavioural-
# tendency rhythms are surfaced in the readout — the fast/wall-locked ones (ultradian, circadian,
# weekly) add little the wall clock + circadian band don't already show. Phase is wall-clock-anchored
# with a persisted per-oscillator offset (0 for now; Phase 3 entrainment nudges it), so the rhythm
# advances across a restart by real elapsed time, never resetting.
OSCILLATORS = {  # period in seconds
    "ultradian": 90 * 60,
    "circadian": 24.2 * 3600,
    "weekly": 7 * 86400,
    "exploration": 3.7 * 86400,
    "reflection": 11 * 86400,
}
_SURFACED_OSCILLATORS = ("exploration", "reflection")


def _oscillator(name: str, now: float, offset: float = 0.0) -> tuple[float, float]:
    """(value, slope) of oscillator ``name`` at wall time ``now``. value=sin(2π·φ) in [-1,1];
    slope=cos(2π·φ) gives rising(+)/waning(−). ``offset`` (turns) is the entrainment phase shift."""
    period = OSCILLATORS[name]
    phase = ((now / period) + offset) % 1.0
    return math.sin(2 * math.pi * phase), math.cos(2 * math.pi * phase)


def _phase_word(value: float, slope: float) -> str:
    if value >= 0.7:
        return "peak"
    if value <= -0.7:
        return "low"
    return "rising" if slope >= 0 else "waning"

# Lazily created (no migration strictly required, mirroring symbol_drive_maturity), but a numbered
# migration is also added for schema-tracking. owner_agent PK = one temporal organism per agent.
TEMPORAL_STATE_TABLE_SQL = (
    "CREATE TABLE IF NOT EXISTS symbol_temporal_state ("
    " owner_agent text PRIMARY KEY,"
    " identity_began_at double precision,"       # wall epoch seconds; write-once (the age anchor)
    " activation_at double precision,"           # wall epoch; this process's boot (the awake anchor)
    " last_consolidation_at double precision,"   # wall epoch of the last dream/consolidation
    " last_reflection_at double precision,"      # wall epoch of the last self-reflection (Active Reflection)
    " oscillator_phases jsonb NOT NULL DEFAULT '{}'::jsonb,"   # reserved: Phase 2 oscillators
    " circadian_offset double precision NOT NULL DEFAULT 0,"   # reserved: Phase 3 entrainment
    " saved_at double precision NOT NULL DEFAULT 0)")          # wall epoch of last flush (downtime advance)

_FLUSH_INTERVAL_S = 60.0     # debounce persistence — the anchors barely change tick-to-tick


async def _ensure_temporal_state(pool) -> None:
    """Lazily ensure the table AND its columns. CREATE IF NOT EXISTS can't add a column to a table an
    earlier version created, so also run the idempotent ALTER for last_reflection_at (the lazy-CREATE +
    belt-and-braces ALTER idiom; migration schema-tracks it too)."""
    await pool.execute(TEMPORAL_STATE_TABLE_SQL)
    await pool.execute("ALTER TABLE IF EXISTS symbol_temporal_state "
                       "ADD COLUMN IF NOT EXISTS last_reflection_at DOUBLE PRECISION")


class Chronos:
    """One agent's persistent temporal anchors. Owner-scoped; fail-open; the in-memory copy is the
    source of truth between a once-load and the debounced flushes."""

    def __init__(self, owner_agent: str) -> None:
        self.owner = owner_agent
        self.identity_began_at: float | None = None      # set once, ever
        self.activation_at: float | None = None          # set each process boot
        self.last_consolidation_at: float | None = None
        self.last_reflection_at: float | None = None     # Active Reflection anchor
        self.oscillator_phases: dict = {}                # reserved (Phase 2)
        self.circadian_offset: float = 0.0               # reserved (Phase 3)
        self._loaded = False
        self._last_flush_mono = 0.0
        self._schema_ensured = False      # run CREATE/ALTER at most once per process (avoid a 60s ALTER lock)

    async def _ensure_schema(self, pool) -> None:
        """Ensure the table + columns ONCE per process. The ALTER (self-heal) takes an ACCESS EXCLUSIVE
        lock, so running it every flush (60s) would serialize readers/writers — guard it."""
        if self._schema_ensured:
            return
        await _ensure_temporal_state(pool)
        self._schema_ensured = True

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
            await self._ensure_schema(pool)
            row = await pool.fetchrow(
                "SELECT identity_began_at, last_consolidation_at, last_reflection_at, "
                "oscillator_phases, circadian_offset "
                "FROM symbol_temporal_state WHERE owner_agent = $1", self.owner)
        except Exception as e:  # noqa: BLE001 — a no-DB / setup failure just yields a fresh organism
            log.debug("chronos load failed: %s", e)
            return
        if row is not None and row["identity_began_at"] is not None:
            self.identity_began_at = float(row["identity_began_at"])
            lc = row["last_consolidation_at"]
            self.last_consolidation_at = float(lc) if lc is not None else None
            lr = row["last_reflection_at"]
            self.last_reflection_at = float(lr) if lr is not None else None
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
            await self._ensure_schema(pool)
            await pool.execute(
                "INSERT INTO symbol_temporal_state"
                " (owner_agent, identity_began_at, activation_at, last_consolidation_at,"
                "  last_reflection_at, oscillator_phases, circadian_offset, saved_at)"
                " VALUES ($1,$2,$3,$4,$5,$6::jsonb,$7,$8)"
                " ON CONFLICT (owner_agent) DO UPDATE SET"
                "  activation_at = EXCLUDED.activation_at,"
                "  last_consolidation_at = EXCLUDED.last_consolidation_at,"
                "  last_reflection_at = EXCLUDED.last_reflection_at,"
                "  oscillator_phases = EXCLUDED.oscillator_phases,"
                "  circadian_offset = EXCLUDED.circadian_offset,"
                "  saved_at = EXCLUDED.saved_at",
                self.owner, self.identity_began_at, self.activation_at,
                self.last_consolidation_at, self.last_reflection_at,
                json.dumps(self.oscillator_phases), self.circadian_offset, now)
        except Exception as e:  # noqa: BLE001
            log.debug("chronos flush failed: %s", e)

    def note_consolidation(self, when: float | None = None) -> None:
        """Record that a dream/consolidation just ran (the next flush persists it). Phase 2 reads this
        to drive a consolidation_pressure that decays on consolidation and accumulates with time."""
        self.last_consolidation_at = when if when is not None else time.time()

    # ── Phase 2: consolidation pressure (a homeostatic time-variable) + oscillators ──────────────
    def _consolidation_baseline(self) -> float | None:
        """The moment consolidation pressure last reset. The last real consolidation if there was one;
        otherwise this process's activation (so a freshly-booted agent waits an interval before its
        first pressure-triggered dream, rather than dreaming immediately on every restart)."""
        return self.last_consolidation_at if self.last_consolidation_at is not None else self.activation_at

    def consolidation_pressure(self, now: float, interval_s: float) -> float:
        """A homeostatic pressure in [0,1] that RISES with time since the last consolidation and is
        discharged (→0) when one runs (``note_consolidation``). 1.0 = an interval has elapsed → due.
        This is the founder's model: "hasn't reorganized memories for a while → pressure builds → dream"
        — not a schedule. Reads the persisted anchor, so it advances correctly across restarts."""
        base = self._consolidation_baseline()
        if base is None or interval_s <= 0:
            return 0.0
        return max(0.0, min(1.0, (now - base) / interval_s))

    def consolidation_due(self, now: float, interval_s: float) -> bool:
        return self.consolidation_pressure(now, interval_s) >= 1.0

    # ── Integrated Agency Phase 1: reflection pressure (time-since-last self-reflection) ─────────────
    def note_reflection(self, when: float | None = None) -> None:
        """Record that a self-reflection just ran (the next flush persists it) — discharges the
        reflection pressure so the producer fires once per accumulated interval, not every tick."""
        self.last_reflection_at = when if when is not None else time.time()

    def _reflection_baseline(self) -> float | None:
        """The moment reflection pressure last reset — the last real reflection, else this process's
        activation (so a fresh boot waits an interval before its first reflection)."""
        return self.last_reflection_at if self.last_reflection_at is not None else self.activation_at

    def reflection_pressure(self, now: float, interval_s: float) -> float:
        """A homeostatic pressure in [0,1] that RISES with time since the last self-reflection and is
        discharged (→0) when one runs. 1.0 = due. Mirrors consolidation_pressure; persisted across
        restarts. Paced by the temporal organism, not a schedule (design: Active Reflection)."""
        base = self._reflection_baseline()
        if base is None or interval_s <= 0:
            return 0.0
        return max(0.0, min(1.0, (now - base) / interval_s))

    def reflection_due(self, now: float, interval_s: float) -> bool:
        return self.reflection_pressure(now, interval_s) >= 1.0

    def oscillators(self, now: float | None = None) -> dict:
        """The surfaced slow rhythms as {name: {value, phase}} — the agent's endogenous exploration /
        reflection cycles. Sensing only in Phase 2 (they bias behaviour in Phase 4)."""
        now = now if now is not None else time.time()
        phases = self.oscillator_phases if isinstance(self.oscillator_phases, dict) else {}
        out: dict = {}
        for name in _SURFACED_OSCILLATORS:
            try:
                offset = float(phases.get(name, 0.0) or 0.0)
            except (TypeError, ValueError):
                offset = 0.0
            v, s = _oscillator(name, now, offset)
            out[name] = {"value": round(v, 3), "phase": _phase_word(v, s)}
        return out

    # ── Phase 4b: gentle behaviour coupling (oscillators → what the agent does) ──────────────────
    def oscillator_value(self, name: str, now: float | None = None) -> float:
        """Raw value of oscillator ``name`` at ``now`` (sin, [-1,1]), with its persisted phase offset.
        0.0 for an unknown oscillator. The behaviour couplings read this to bias autonomous tendency."""
        now = now if now is not None else time.time()
        if name not in OSCILLATORS:
            return 0.0
        phases = self.oscillator_phases if isinstance(self.oscillator_phases, dict) else {}
        try:
            offset = float(phases.get(name, 0.0) or 0.0)
        except (TypeError, ValueError):
            offset = 0.0
        v, _ = _oscillator(name, now, offset)
        return v

    def effective_consolidation_interval(self, base_interval: float, now: float | None = None,
                                         *, k_reflection: float = 0.3) -> float:
        """Reflection oscillator modulates the consolidation interval: at reflection-peak the interval
        SHORTENS (pressure builds faster → she consolidates/reflects more on that phase of the cycle),
        and lengthens at the reflection trough. Bounded to ±k so it can never runaway or stall."""
        now = now if now is not None else time.time()
        refl = self.oscillator_value("reflection", now)           # [-1, 1]
        factor = max(1.0 - k_reflection, min(1.0 + k_reflection, 1.0 - k_reflection * refl))
        return base_interval * factor

    def novelty_passive_factor(self, base_rate: float, now: float | None = None,
                               *, household_active: float | None = None,
                               k_explore: float = 0.4, k_household: float = 0.3) -> float:
        """The bounded multiplier for the NOVELTY drive's passive accumulation: MORE exploratory at the
        exploration oscillator's peak (endogenous rhythm) and when the household is active (entrained to
        the human's real rhythm via the learned arrival distribution); more CONSERVATIVE in their quiet
        hours. ``household_active`` is p(now-hour) in [0,1] or None. Factor clamped to [0.5, 1.6] so the
        rate can never explode or fall to zero. Returns ``base_rate * factor``."""
        now = now if now is not None else time.time()
        expl = self.oscillator_value("exploration", now)          # [-1, 1]
        ha_term = ((household_active - 0.5) * 2.0) if household_active is not None else 0.0   # [-1, 1]
        factor = max(0.5, min(1.6, 1.0 + k_explore * expl + k_household * ha_term))
        return base_rate * factor

    def temporal_self_inputs(self, now: float | None = None, *,
                             consolidation_interval_s: float | None = None) -> dict:
        """The durable clock readout for the boot snapshot's TEMPORAL SELF block — elapsed spans only
        (never raw epochs), each omitted when its anchor is unknown. The host adds wall/local time,
        circadian phase, and the interaction clock from its own ``now`` + checkpoint. When
        ``consolidation_interval_s`` is given (Phase 2), also carries the consolidation pressure + the
        surfaced oscillator rhythms."""
        now = now if now is not None else time.time()
        out: dict = {}
        if self.identity_began_at is not None:
            out["age_seconds"] = max(0.0, now - self.identity_began_at)
        if self.activation_at is not None:
            out["awake_seconds"] = max(0.0, now - self.activation_at)
        if self.last_consolidation_at is not None:
            out["since_consolidation_seconds"] = max(0.0, now - self.last_consolidation_at)
        if consolidation_interval_s:
            out["consolidation_pressure"] = round(
                self.consolidation_pressure(now, consolidation_interval_s), 3)
            out["oscillators"] = self.oscillators(now)
        return out
