"""Integration drive — the in-repo sensory-grounding reconciler (the WIRE).

The `integration` drive is about binding the *external* sensory system's grounded clusters
(nmem-sym-sensor's `sensory_clusters` table) to nmem-sym's symbolic graph. Its five feeds
(`sensory.promoted/grounded`, `bridge.sensory_grounded/grounding_revoked/grounding_confirmed`)
had **no in-repo emitter** — they arrived only if an out-of-repo process called `feed_event()`,
so `_design/drives-feed-discharge-map.md` §5 marked the drive "🔴 open at both ends".

This module WIRES the intake side without manufacturing work (the §7.2 gap-#4 anti-pattern).
nmem-sym already *reads* the sensory DB read-only (`sensory_context.py`); the sensor's grounding
state and the symbolic graph drift apart independently. `SensoryGroundingReconciler` periodically
re-reads that DB and emits an integration event **only on a genuine grounding-state transition**
(a cluster crossing a confidence tier up or down) — so a steady, already-integrated store emits
nothing (zero pressure = no unmet need). This is the same source-derived, fail-open, flag-gated
shape as the §6.4 competence projection and the §10/R4 recall-backoff refresh in `tick_drives`.

The reconciler is a *feed* (Law 6: generation/observation feeds; it never discharges). The
discharge stays host-actuated: `ground_sensory` is a 0.0 stub and the real grounding is the host's
job (`bridge.discharge_drive`). Until a host actuator is wired the drive is capped just above
threshold (its DriveSpec `setpoint`) so it can signal but never dominate arbitration on pressure it
can't in-repo relieve (Law 3). The pure `(drive, target_kind)` discharge predicates live on the
spec (`drive_registry`), not here — the seam is for pure re-gating, and "did the grounding actually
happen" is DB state, which this module (I/O) observes on the feed side.

Zero-coupling, opt-in (mirrors `sensory_context`): no sensory DB / `sensory_context_enabled` off ⇒
every method is a silent no-op, so agents that don't embody are byte-identical.
"""
from __future__ import annotations

import logging
from typing import Awaitable, Callable, Optional

from nmem_sym import config, sensory_context

log = logging.getLogger(__name__)


# ── Grounding-confidence tiers (the transition state machine) ─────────────────
# A cluster's `grounding_confidence` ∈ [0,1] is the sensor's own signal of how solidly a symbol is
# grounded. We reconcile it into symbolic-integration pressure via three tiers, emitting only when a
# cluster CROSSES one (steady state is silent):
#   absent → promoted   (>= PROMOTE): a grounded cluster appeared → needs symbolic integration
#                                     → `sensory.promoted` (mints the `sensory_cluster` concern)
#   promoted → confirmed(>= CONFIRM): the grounding solidified → `sensory.grounded`
#                                     (resolves the `sensory_cluster` concern)
#   confirmed → revoked (<  REVOKE) : a solid grounding was lost → `bridge.grounding_revoked`
#                                     (mints the `link` concern)
#   revoked → confirmed (>= CONFIRM): the lost grounding was re-established
#                                     → `bridge.grounding_confirmed` (resolves the `link` concern)
# Hysteresis (PROMOTE < CONFIRM, REVOKE < PROMOTE) stops a cluster hovering on a boundary from
# emitting every scan. A cluster is only "grounded" when `cluster_type == 'grounded'` and a symbol
# is attached — a type change away from 'grounded' reads as confidence 0.0 (revoked).
PROMOTE_CONFIDENCE = 0.5
CONFIRM_CONFIDENCE = 0.85
REVOKE_CONFIDENCE = 0.4

# Bound a single scan so a huge sensor store can't stall a drive tick. Ordered by confidence so the
# most-grounded clusters (the actionable ones) are always covered; a truncated scan is logged (no
# silent cap).
MAX_SCAN = 512

FeedFn = Callable[[dict], None]


def _effective_confidence(row: dict) -> float:
    """The sensor's grounding confidence, treating any non-'grounded' cluster (or a grounded one
    with no attached symbol) as 0.0 — i.e. not a live grounding, regardless of the stored score."""
    if row.get("cluster_type") != "grounded" or row.get("grounded_symbol_id") is None:
        return 0.0
    try:
        return float(row.get("grounding_confidence") or 0.0)
    except (TypeError, ValueError):
        return 0.0


class SensoryGroundingReconciler:
    """Reads the sensory DB and feeds integration events on genuine grounding transitions.

    Keeps an in-memory phase projection (`cluster_id → phase`) so it emits on TRANSITIONS only —
    the feed-side analogue of Law 5's "don't re-fire every tick": an orphan is announced once, not
    re-announced every scan. State is per-process (rebuilt on restart); the first scan seeds the
    projection and announces whatever is already grounded/lost (a cold start is a legitimate
    "integrate what's here" pass, not a storm — each cluster still emits at most one event).
    """

    def __init__(self, pool_getter: Callable[[], Awaitable[Optional[object]]] | None = None):
        # Injectable for tests; defaults to the shared read-only sensory pool.
        self._pool_getter = pool_getter or sensory_context._get_pool
        self._phase: dict[int, str] = {}      # cluster_id → 'confirmed' | 'promoted' | 'revoked'
        self._rescan_cursor: int = 0          # T090: fair-rotation offset for the tracked re-scan

    async def _fetch_rows(self) -> list[dict]:
        pool = await self._pool_getter()
        if not pool:
            return []
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT c.id, c.grounded_symbol_id, c.cluster_type,
                       c.grounding_confidence, c.grounded_label
                FROM sensory_clusters c
                ORDER BY c.grounding_confidence DESC NULLS LAST
                LIMIT $1
                """,
                MAX_SCAN + 1,
            )
            scanned = [dict(r) for r in rows[:MAX_SCAN]]
            if len(rows) <= MAX_SCAN:
                return scanned
            # T090: the top-N-by-confidence window covers new promotions/confirmations, but a
            # cluster LOSING its grounding drops to LOW confidence — which is exactly what this
            # window truncates. So on a >MAX_SCAN store a confirmed→revoked loss (integration
            # emits `bridge.grounding_revoked` only when a previously-CONFIRMED cluster falls
            # below REVOKE) would never be observed. Additionally re-scan (by id) the clusters we
            # are TRACKING in the phase projection so a tracked grounding's drop is seen wherever
            # it now sorts.
            seen_ids = {r["id"] for r in scanned}
            tracked_missing = [cid for cid in self._phase if cid not in seen_ids]
            if not tracked_missing:
                self._rescan_cursor = 0
                log.warning("Sensory reconcile: %d+ clusters, scanning the top %d by confidence "
                            "(no tracked cluster fell outside the window)", len(rows), MAX_SCAN)
                return scanned
            # Bound the re-scan to MAX_SCAN ids per tick with fair rotation. `_phase` is a
            # per-process accumulator that is NEVER shrunk by steady state (revoked entries linger
            # to catch re-establishment), so on a large, long-lived, churning store the tracked set
            # can itself exceed MAX_SCAN — an unbounded `ANY($1)` re-fetch would reintroduce the
            # very tick-stall MAX_SCAN exists to prevent. A rotating cursor re-checks every tracked
            # cluster within ~ceil(len/MAX_SCAN) ticks under stable membership (finite/bounded even
            # under churn) — bounded revoke latency, same fair-rotation idea as migration 029's
            # last_grounding_check_at.
            if len(tracked_missing) <= MAX_SCAN:
                window = tracked_missing
                self._rescan_cursor = 0
            else:
                cur = self._rescan_cursor % len(tracked_missing)
                window = tracked_missing[cur:cur + MAX_SCAN]
                if len(window) < MAX_SCAN:                      # wrap the tail around to the head
                    window = window + tracked_missing[:MAX_SCAN - len(window)]
                self._rescan_cursor = cur + len(window)
            extra = await conn.fetch(
                """
                SELECT c.id, c.grounded_symbol_id, c.cluster_type,
                       c.grounding_confidence, c.grounded_label
                FROM sensory_clusters c
                WHERE c.id = ANY($1::bigint[])
                """,
                window,
            )
            # Prune tracked clusters that no longer exist (id in the re-scan window returned no
            # row = deleted): otherwise a deleted cluster lingers in `_phase` forever and is
            # marshaled into every subsequent re-fetch for no benefit.
            returned_ids = {r["id"] for r in extra}
            for cid in window:
                if cid not in returned_ids:
                    self._phase.pop(cid, None)
            scanned.extend(dict(r) for r in extra)
            log.info("Sensory reconcile: %d+ clusters, scanned top %d + %d/%d tracked outside the "
                     "window (revocation coverage)", len(rows), MAX_SCAN, len(window),
                     len(tracked_missing))
        return scanned

    def _transition(self, row: dict) -> Optional[dict]:
        """Compute the ONE integration event a cluster's current confidence warrants vs. its last
        seen phase, updating the projection. Returns the `{'type','data'}` event or None (no change).
        """
        cid = row.get("id")
        if cid is None:
            return None
        conf = _effective_confidence(row)
        prev = self._phase.get(cid)
        data = {"cluster_id": cid}
        if row.get("grounded_symbol_id") is not None:
            data["symbol_id"] = row["grounded_symbol_id"]
        if row.get("grounded_label"):
            data["label"] = row["grounded_label"]

        if conf >= CONFIRM_CONFIDENCE:
            if prev == "confirmed":
                return None
            # Re-establishing a previously-lost link resolves the `link` concern; a fresh grounding
            # solidifying resolves the `sensory_cluster` concern it was minted under.
            event_type = "bridge.grounding_confirmed" if prev == "revoked" else "sensory.grounded"
            self._phase[cid] = "confirmed"
            return {"type": event_type, "data": data}

        if conf >= PROMOTE_CONFIDENCE:
            # In the promoted band: only the first appearance (absent → promoted) is news. Coming
            # DOWN from 'confirmed' into this band is not a loss (still above REVOKE) — stay quiet.
            if prev is None:
                self._phase[cid] = "promoted"
                return {"type": "sensory.promoted", "data": data}
            if prev == "promoted":
                return None
            # prev in {confirmed, revoked}: HOLD the last phase without re-announcing. Critically, a
            # cluster coming DOWN from 'confirmed' into this band stays 'confirmed' — do NOT downgrade
            # it to 'promoted'. Staying quiet is right (still above REVOKE = not yet a loss), but if we
            # forgot it was confirmed, a subsequent GRADUAL drop below REVOKE would see prev='promoted'
            # and the grounding_revoked branch (which only fires on prev=='confirmed') would never fire
            # — so a slowly-decaying belief is never noticed as lost (T089). Preserve the memory.
            return None

        if conf < REVOKE_CONFIDENCE:
            # Only a cluster we last saw as a solid grounding raises a lost-link concern; a
            # never-grounded low-confidence cluster is not an orphan (no manufactured pressure).
            if prev == "confirmed":
                self._phase[cid] = "revoked"
                return {"type": "bridge.grounding_revoked", "data": data}
            # prev is None (never grounded) or already 'revoked'/'promoted' below the band: a
            # never-solid cluster is not an orphan — leave the projection untouched, emit nothing.
            return None

        # In the hysteresis dead-band [REVOKE, PROMOTE): hold the last phase, emit nothing.
        return None

    async def reconcile(self, feed: FeedFn) -> int:
        """Scan the sensory DB and `feed()` an integration event per genuine grounding transition.

        `feed` is any callable taking an event dict (the bridge passes `SymbolBridge.feed_event`,
        which routes to `DriveAccumulator.on_event` + the temporal tracker; tests pass
        `acc.on_event`). Returns the number of events emitted. Fail-open: a DB error logs and returns
        0 (an embodiment hiccup must never crash the drive tick)."""
        if not config.settings.sensory_context_enabled:
            return 0
        try:
            rows = await self._fetch_rows()
        except Exception as e:                       # pragma: no cover - defensive
            log.debug("Sensory reconcile: scan failed (%s)", e)
            return 0
        emitted = 0
        for row in rows:
            event = self._transition(row)
            if event is not None:
                feed(event)
                emitted += 1
        if emitted:
            log.info("Sensory reconcile: emitted %d grounding transition event(s)", emitted)
        return emitted
