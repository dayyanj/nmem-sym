"""
Drive accumulator — intrinsic motivation for nmem-sym.

Replaces scheduled triggers (cron-style timers) with homeostatic pressure
that accumulates from real events and decays when satisfied. The system
acts because it *needs* to, not because a timer fired.

Architecture:
    Events (from nmem + nmem-sym) → pressure adjustments on drives
    Drives accumulate continuously → arbiter selects highest-pressure intent
    Intent emitted → system acts → action reduces the drive pressure
    Pressure drops → system naturally stops

Design principles:
    - State-driven, not time-driven: no schedules, no polling intervals
    - Competing drives: multiple pressures vie for attention, highest wins
    - Self-regulating: action satisfies drives, preventing infinite loops
    - Observable: drive state emitted as viz events for the brain display
    - Opt-in: disabled by default (NMEM_SYM_DRIVES_ENABLED=1 to activate)
    - External pressure: callers can inject pressure (human-directed goals)

Drives:
    coherence   — wants internal consistency (contradictions → pressure)
    novelty     — wants new information (staleness → pressure)
    uncertainty — wants to reduce speculation (ungrounded hypotheses → pressure)
    competence  — wants successful recall (failed searches → pressure)
    integration — wants cross-system connectivity (orphan nodes → pressure)
"""
import asyncio
import logging
import math
import random
import time
from dataclasses import dataclass, field, replace
from typing import Callable, Awaitable, Optional, Any

from nmem_sym import config
from nmem_sym import drive_registry
from nmem_sym.viz_events import viz_emit

log = logging.getLogger(__name__)


# ── Configuration ────────────────────────────────────────────

DRIVES_ENABLED = config.settings.drives_enabled


@dataclass
class DriveParams:
    """Tunable parameters for a single drive."""
    threshold: float = 1.0       # pressure level that triggers intent
    decay_rate: float = 0.005    # pressure decay per second (toward 0)
    satisfaction: float = 0.6    # how much pressure drops after action completes
    cooldown: float = 30.0       # minimum seconds between intents from same drive
    max_pressure: float = 3.0    # cap to prevent runaway accumulation


# ── Core data structures ─────────────────────────────────────

@dataclass
class Drive:
    """A single homeostatic drive with accumulating pressure."""
    name: str
    pressure: float = 0.0
    params: DriveParams = field(default_factory=DriveParams)
    last_triggered: float = 0.0  # timestamp of last intent emission
    times_triggered: int = 0
    # Event-mode (pressure-driven heartbeat) lazy-decay bookkeeping. Untouched in the
    # default timer mode, so that path stays byte-identical.
    last_updated: float = 0.0    # monotonic stamp of the last settle(); 0 = unset
    passive_rate: float = 0.0    # passive pressure drift per second (from PASSIVE_PRESSURES)

    def accumulate(self, amount: float):
        """Add pressure. Positive = more urgent, negative = relief."""
        self.pressure = max(0.0, min(
            self.params.max_pressure,
            self.pressure + amount,
        ))

    def decay(self, dt: float):
        """Natural pressure decay over time."""
        if self.pressure > 0:
            self.pressure = max(0.0, self.pressure - self.params.decay_rate * dt)

    def effective_pressure(self, now: float) -> float:
        """Pressure as of ``now`` — folds passive drift + decay since ``last_updated``
        WITHOUT mutating. This is the continuous closed form of the per-tick
        accumulate(passive·dt)+decay(dt) loop: in the unsaturated range it equals the
        summed fixed-tick value (a monotonic constant-rate trajectory hits a clamp at
        most once, so clamp-once == clamp-each-step). Returns the stored pressure
        unchanged when never settled (``last_updated == 0``, e.g. timer mode)."""
        if self.last_updated <= 0.0:
            return self.pressure
        dt = now - self.last_updated
        if dt <= 0.0:
            return self.pressure
        drifted = self.pressure + (self.passive_rate - self.params.decay_rate) * dt
        return max(0.0, min(self.params.max_pressure, drifted))

    def settle(self, now: float) -> None:
        """Fold elapsed drift + decay into the stored pressure and stamp ``last_updated``
        — the lazy (event-mode) equivalent of the tick loop's per-step drift."""
        self.pressure = self.effective_pressure(now)
        self.last_updated = now

    def mark_fired(self):
        """Record that this drive fired an intent.

        Starts the cooldown and bumps the trigger counter *immediately* — this
        must happen at fire time so the drive does not re-fire every tick while
        its action is still running. Pressure is untouched here; relief is
        deferred to relieve() so a failed or no-op action does not discharge
        pressure it never addressed (see .dev-notes/0.8.0, Bug 1).
        """
        self.last_triggered = time.monotonic()
        self.times_triggered += 1

    def relieve(self, amount: float | None = None, outcome_strength: float = 1.0):
        """Drop pressure after an action has actually completed.

        Called only once the intent handler(s) finished without raising, so
        relief reflects real work. `amount` defaults to the drive's satisfaction
        constant; callers (e.g. targeted concern relief) may pass a specific
        amount.

        `outcome_strength` in [0, 1] scales the drop by how much the action
        actually achieved (A1 — honest, outcome-gated discharge). It defaults to
        1.0, so a handler that reports nothing relieves exactly as before; a
        partial strength discharges proportionally, and 0.0 discharges nothing
        (the need was fired at but not met).
        """
        base = self.params.satisfaction if amount is None else amount
        drop = base * max(0.0, min(1.0, outcome_strength))
        self.pressure = max(0.0, self.pressure - drop)

    def satisfy(self):
        """Fire + relieve in one step. Retained for backwards compatibility.

        The tick loop no longer uses this — it calls mark_fired() at fire time
        and relieve() only after the action succeeds.
        """
        self.mark_fired()
        self.relieve()

    @property
    def ready(self) -> bool:
        """True if pressure exceeds threshold and cooldown has elapsed."""
        if self.pressure < self.params.threshold:
            return False
        elapsed = time.monotonic() - self.last_triggered
        return elapsed >= self.params.cooldown

    def to_dict(self) -> dict:
        return {
            'name': self.name,
            'pressure': round(self.pressure, 4),
            'threshold': self.params.threshold,
            'ready': self.ready,
            'times_triggered': self.times_triggered,
        }


@dataclass
class Intent:
    """An action the system wants to perform, driven by accumulated pressure."""
    drive_name: str
    action: str          # what to do: 'dreamstate', 'explore', 'consolidate', etc.
    pressure: float      # how urgent
    context: dict = field(default_factory=dict)  # action-specific metadata


# ── Event → pressure mappings ────────────────────────────────

# Each event type maps to a list of (drive_name, pressure_delta) adjustments.
# Positive delta increases pressure (need grows).
# Negative delta decreases pressure (need satisfied).

# Generated by inverting each drive's EventFeed rows in drive_registry (Stage B). The
# event→(drive,delta) data now lives per-drive in the registry, not in this shared dict.
EVENT_PRESSURE_MAP: dict[str, list[tuple[str, float]]] = drive_registry.build_event_pressure_map()

# Passive pressure accumulators — these grow over TIME not events.
# Applied every tick to simulate natural drives.
PASSIVE_PRESSURES: dict[str, float] = drive_registry.build_passive_pressures()


# ── Drive → action mapping ───────────────────────────────────

# When a drive's pressure exceeds its threshold, what action should the system take?
DRIVE_ACTIONS: dict[str, str] = drive_registry.build_drive_actions()

# A6: actions whose REAL work is done asynchronously by the host (the bridge's built-in handler is
# only a stub that reports 0.0 and defers to a host handler / discharge()). These are host-actuated
# regardless of drives_outward_actions, so — like configured outward actions — they take no start
# payment and KEEP their in-flight guard across ticks (released by discharge() or the acting
# timeout), never cleared as if they completed synchronously in the loop.
HOST_ACTUATED_ACTIONS: frozenset[str] = drive_registry.build_host_actuated_actions()


# ── Event → concern routing (0.8.0) ──────────────────────────
#
# A curated subset of events carry provenance identifying a *specific* problem.
# For those, the positive pressure is routed to an object-bound Concern instead
# of the drive's diffuse scalar; everything else stays diffuse (0.7.0 behaviour).
# Only meaningful when the concern store is constructed (CONCERNS_ENABLED).

# ConcernSpec now lives in drive_registry (the leaf, so it can build EVENT_CONCERN_MAP
# without importing drives). Re-exported here so `from nmem_sym.drives import ConcernSpec`
# keeps working.
ConcernSpec = drive_registry.ConcernSpec

EVENT_CONCERN_MAP: dict[str, "ConcernSpec"] = drive_registry.build_event_concern_map()

# Loop 2e/2f — omission guilt. Perceptions of contradiction that can be motivatedly DAMPED (gain
# turned down) at intake instead of faced. A damped signal matures into guilt two ways: RECURRENCE
# (Loop 2e — the same signal knocking again while the stamp is alive; reachable only for
# extraction.contradiction, since one existing_edge can be contradicted repeatedly) and BELIEF-FALL
# (Loop 2f — the damped-against belief actually falls: a disputed hypothesis superseded/archived, a
# contradicted edge LTD-weakened; detected by bridge._audit_damped_stamps). Belief-fall gives
# 'hypothesis.disputed' a maturation path (it is emitted once per hypothesis and can't recur), so
# both signals are dampable.
DAMPABLE_EVENTS: frozenset[str] = drive_registry.build_dampable_events()

# The inert drive the damped-signal stamp is parked under. NOT a real drive (never in self.drives),
# so the arbiter never aggregates/selects/relieves it; it only persists + decays (slow, evictable).
DAMPED_DRIVE = '_damped'

# Events that resolve a concern for a specific target: (drive, target_kind, ref_keys)
EVENT_CONCERN_RESOLVE: dict[str, tuple[str, str, tuple[str, ...]]] = drive_registry.build_event_concern_resolve()


def _extract_ref(ref_keys: tuple[str, ...], data: dict) -> dict | None:
    """Build a target_ref from data; None if any required key is missing/None."""
    ref = {}
    for k in ref_keys:
        v = data.get(k)
        if v is None:
            return None
        ref[k] = v
    return ref


def _concern_description(event_type: str, spec: ConcernSpec, data: dict) -> str:
    """Human-readable phrasing for a concern, used by the targeted action + viz."""
    labels = [str(data[k]) for k in spec.label_keys if data.get(k) is not None]
    if labels:
        return f"{spec.target_kind}: {' / '.join(labels)}"
    ref = _extract_ref(spec.ref_keys, data) or {}
    return f"{spec.target_kind} {ref}" if ref else event_type


def _coerce_outcome_strength(result: Any) -> float | None:
    """Coerce an intent handler's return into an outcome_strength in [0, 1].

    A *finite* number is clamped to [0, 1]. Anything else — a non-numeric type,
    or a non-finite float (NaN / ±inf, which slip through `max(0, min(1, x))`
    because NaN comparisons are all False) — returns None, signalling an invalid
    / unmeasurable outcome that the caller treats as 0.0 (ran, but achieved
    nothing) rather than a silent full discharge. A `None` handler return means
    "fully handled" and is the caller's responsibility, so it must not reach here.
    """
    try:
        value = float(result)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return max(0.0, min(1.0, value))


# ── The accumulator ──────────────────────────────────────────

def _is_starved_simmer_drive(spec: "drive_registry.DriveSpec", decay_rate: float) -> bool:
    """RC2 qualification: a genuinely STARVED closed-loop intrinsic drive — one whose weak/infrequent
    event pressure drains before it can build. Qualifies when it is (a) NOT host-actuated/open-loop
    (integration/communication/social — Law 3, they can't relieve themselves in-repo, so building
    unrelievable pressure is wrong); (b) has at least one POSITIVE-delta event feed (excludes
    recall/guilt, which are event-free by design); (c) net-NEGATIVE passive drift
    (``passive_rate < decay_rate`` — the reason it drains); and (d) has no autonomous pump — novelty
    is pumped by regulation's boredom ``approach`` strategy, so it is not starved. Shared by BOTH the
    diffuse-decay softener (``_apply_starved_simmer``) and the concern-decay softener (the
    ``slow_decay_overrides`` wiring in ``__init__``) so the two agree on the target set."""
    return (
        not spec.host_actuated
        and spec.name != "novelty"
        and spec.passive_rate < decay_rate
        and any((f.delta or 0.0) > 0.0 for f in spec.feeds)
    )


def _apply_starved_simmer(spec: "drive_registry.DriveSpec", params: DriveParams) -> DriveParams:
    """RC2: soften the DIFFUSE decay for a starved drive (``_is_starved_simmer_drive``) so weak/
    infrequent event pressure LINGERS long enough to accumulate toward threshold instead of draining
    between events (Michelle's 'simmer' — boredom → purposeful investigation without a sudden event).

    Softening scales the net-drain MARGIN above passive input, NOT the raw decay:
    ``new_decay = passive_rate + (decay_rate - passive_rate) * factor``. This keeps net drift STRICTLY
    negative for any ``factor`` in (0, 1] (the margin stays positive), so there is NO artificial upward
    drift — pressure still comes only from real events and still returns to 0 with no input (codex P2:
    a plain ``decay_rate * factor`` could fall BELOW passive_rate at e.g. factor 0.25 and make the drive
    accumulate from nothing). ``max_pressure`` still caps runaway and firing+discharge still relaxes.
    Byte-identical when ``drives_starved_simmer`` is off, and a no-op at factor 1.0.

    NB the diffuse channel is only half the story: for concern-backed drives (coherence contradictions,
    uncertainty predictions) the event pressure lives in the CONCERN aggregate, whose decay is softened
    separately via ``slow_decay_overrides`` in ``__init__`` (codex P2 #2) — using the same target set
    and factor."""
    if not config.settings.drives_starved_simmer:
        return params
    if not _is_starved_simmer_drive(spec, params.decay_rate):
        return params
    factor = config.settings.drives_starved_simmer_factor
    softened = spec.passive_rate + (params.decay_rate - spec.passive_rate) * factor
    return replace(params, decay_rate=softened)


class DriveAccumulator:
    """Central drive system. Listens to events, accumulates pressure, emits intents.

    Usage:
        acc = DriveAccumulator()
        acc.on_intent(async_handler)  # register intent handler

        # Feed events (from WS bridge, nmem hooks, etc.)
        acc.on_event({'type': 'journal.added', 'data': {...}})

        # Call tick() periodically (from render loop or asyncio task)
        await acc.tick(dt=1.0)  # returns list of intents
    """

    def __init__(self, params: dict[str, DriveParams] | None = None):
        defaults = params or {}
        from nmem_sym import config as _sym_cfg

        # Drives are constructed FROM `drive_registry.DRIVE_REGISTRY` — the single source of drive
        # definition since Phase-0 Stage B, which already generates EVENT_PRESSURE_MAP /
        # PASSIVE_PRESSURES / DRIVE_ACTIONS / CONCERN_KIND_RELIEF / HOST_ACTUATED_ACTIONS. This
        # constructor previously re-declared every drive's DriveParams and optional_flag as
        # literals; a guard test asserted the two agreed, so they never drifted, but adding a drive
        # meant a three-place edit — exactly the collision surface Phase 0 set out to remove. The
        # spec is now the only place a drive is declared.
        #
        # ORDER IS LOAD-BEARING. Registry insertion order is preserved here because dict order is
        # the arbiter's final stable-sort tiebreak when BOTH `_arbitration_rank` and the genuine
        # `_fire_pressure` tie (see tick() / peek_ready()). Registry order already matched this
        # constructor's previous order, so arbitration is unchanged; reordering the registry would
        # be a behaviour change, not a cosmetic one.
        #
        # `params` still overrides per drive (tests and hosts inject their own), and a spec with an
        # `optional_flag` is constructed only when that config flag is truthy — byte-identical to
        # the per-drive `if` blocks this replaces. A drive whose per-drive rationale used to live in
        # a comment here now carries it in its spec.
        self.drives: dict[str, Drive] = {}
        for _name, _spec in drive_registry.DRIVE_REGISTRY.items():
            if _spec.optional_flag and not getattr(_sym_cfg.settings, _spec.optional_flag, False):
                continue
            # Explicit per-drive overrides (tests/hosts) win verbatim; a registry-built params passes
            # through the RC2 starved-simmer softener (no-op unless drives_starved_simmer is on).
            _params = defaults.get(_name)
            if _params is None:
                _params = _apply_starved_simmer(_spec, DriveParams(**_spec.params_kwargs))
            self.drives[_name] = Drive(_name, params=_params)

        # Per-problem pressure (0.8.0). Only constructed when enabled — when
        # None, every code path below collapses to the 0.7.0 diffuse behaviour.
        self.concerns = None
        if _sym_cfg.settings.concerns_enabled:
            from nmem_sym.concerns import ConcernStore
            # A7: guilt concerns ('papered_over') decay at the GUILT drive's near-zero rate so guilt
            # lingers and accumulates toward a reckoning, instead of evaporating at the global rate.
            overrides = {}
            ferment_rate = ferment_ceiling = 0.0
            if 'guilt' in self.drives:
                overrides['guilt'] = self.drives['guilt'].params.decay_rate
                ferment_rate = _sym_cfg.settings.guilt_ferment_rate
                ferment_ceiling = _sym_cfg.settings.guilt_ferment_ceiling
                # §15.4 liveness: festering only forces a reckoning if an outstanding guilt can rise
                # ABOVE its own firing threshold. A non-positive rate (never rises) or a ceiling at/
                # below the threshold (rises but never crosses) makes guilt an immortal debt that can
                # never be selected/reckoned — defeating the whole conscience. Fail fast.
                gthr = self.drives['guilt'].params.threshold
                if ferment_rate <= 0.0 or ferment_ceiling <= gthr:
                    raise ValueError(
                        f"guilt ferment liveness: require guilt_ferment_rate > 0 (got {ferment_rate}) "
                        f"and guilt_ferment_ceiling > guilt threshold {gthr} (got {ferment_ceiling}); "
                        "otherwise an outstanding guilt can never reach firing and is never repaid")
            # Loop 2e: damped-signal stamps decay SLOWLY (the naivety window) but stay evictable —
            # a decay-rate-only override, NOT the durable guilt override (see ConcernStore).
            slow_overrides = {}
            if _sym_cfg.settings.drives_omission_guilt:
                slow_overrides[DAMPED_DRIVE] = _sym_cfg.settings.damped_stamp_decay
            # RC2 (codex P2 #2): a starved drive's real event stream is often CONCERN-backed
            # (coherence contradictions, uncertainty predictions), so softening only its diffuse decay
            # barely helps — the concern aggregate drains at concern_decay. Soften that too, for the
            # SAME starved target set (`_is_starved_simmer_drive`), at `concern_decay * factor`. A
            # concern is event-minted, so slowing its decay only makes REAL pressure linger (no
            # accumulation from nothing); eviction floor, max_per_drive, resolution/discharge AND
            # emotional suppression still relieve/dampen it. This uses the RETAIN override tier, NOT
            # slow_decay_overrides — the latter also exempts its drives from scale_all (right for the
            # '_damped' evidence stamp, wrong here: simmer must not disable regulation — codex P2 #3).
            retain_overrides = {}
            if _sym_cfg.settings.drives_starved_simmer:
                _sf = _sym_cfg.settings.drives_starved_simmer_factor
                for _n, _s in drive_registry.DRIVE_REGISTRY.items():
                    if _n in self.drives and _is_starved_simmer_drive(
                            _s, DriveParams(**_s.params_kwargs).decay_rate):
                        retain_overrides[_n] = _sym_cfg.settings.concern_decay * _sf
            self.concerns = ConcernStore(
                floor=_sym_cfg.settings.concern_floor,
                max_per_drive=_sym_cfg.settings.concern_max_per_drive,
                decay_rate=_sym_cfg.settings.concern_decay,
                drive_decay_overrides=overrides,
                durable_ferment_rate=ferment_rate,
                durable_ferment_ceiling=ferment_ceiling,
                slow_decay_overrides=slow_overrides,
                retain_decay_overrides=retain_overrides,
            )

        self._intent_handlers: list[Callable[[Intent], Awaitable[float | None]]] = []
        self._tick_handlers: list[Callable[[dict[str, dict]], None]] = []
        self._concern_resolved_handlers: list[Callable[[dict], Awaitable[None]]] = []
        # Loop 2e: the bridge injects its emotion-adjusted conscience here so the damping gate and
        # the commission self-deception gate share ONE brake (A7b: a shamed/guilty agent damps
        # less). None → fall back to the raw config conscience (behaviour-preserving).
        self._conscience_hook: Optional[Callable[[], float]] = None
        # Loop 2e: set when an omission guilt matures (sync on_event), drained by the bridge's async
        # tick to run the same thresholded SHAME assessment commission guilt gets via _self_deceive.
        self._omission_matured_pending: bool = False
        self._tick_count: int = 0
        # §7.3c bounded arbitration aging: consecutive ticks each drive was READY-but-LOST. Reset to
        # 0 when a drive wins, and whenever it isn't eligible this tick (starvation only accrues
        # while a drive is genuinely competing). Read by _aging_boost to give a chronically
        # out-competed CLOSED-LOOP drive a bounded arbitration-rank boost — never open-loop, never
        # eligibility-creating (no pressure floor). All-zero here ⇒ no boost until real starvation.
        self._starved_ticks: dict[str, int] = {name: 0 for name in self.drives}
        # §7.3b situational-maturity schedule inputs. `_genuine_discharges` is the cumulative count of
        # discharges that actually achieved something (outcome_strength > 0) — the "learning done"
        # half of the developmental stage; `_discharge_ewma` is each drive's recent discharge-success
        # EWMA (seeded neutral at the config baseline so an undischarged drive starts neutral). Graph
        # size — the other half of the stage — arrives via `_graph_size_hook` (set by the bridge,
        # mirroring `on_conscience`), so the accumulator needs no DB access. All inert unless
        # `drives_maturity_schedule` is on.
        self._genuine_discharges: int = 0
        self._discharge_ewma: dict[str, float] = {
            name: config.settings.drives_maturity_success_baseline for name in self.drives}
        self._graph_size_hook: Optional[Callable[[], int]] = None
        self._last_viz_emit: float = 0.0
        self._running = False

        # Event-mode (pressure-driven heartbeat) bookkeeping. Seed each drive's passive
        # drift so effective_pressure()/next_deadline() are self-contained; _last_settle
        # is the concern lazy-decay baseline. All inert in the default timer mode.
        for _name, _drive in self.drives.items():
            _drive.passive_rate = PASSIVE_PRESSURES.get(_name, 0.0)
        self._last_settle: float = 0.0
        # T040: monotonic stamp of the moment concern pressure was last decayed to current (in tick()
        # or settle_all()). Persistence converts it to a wall-clock "pressure as of" instant so a
        # restart reload decays only the true elapsed span — NOT the flush moment, which can be a
        # whole inline-handler later than the tick's decay (concern pressure stops decaying while a
        # handler runs and only catches up on the next tick). 0 = never decayed.
        self._last_concern_decay: float = 0.0
        self._wake_mode: str = _sym_cfg.settings.drives_wake_mode
        self._clock = time.monotonic     # injectable (tests / host clock control)
        self._pressure_event = asyncio.Event()   # event-mode: set to wake the loop early

    # ── Event ingestion ───────────────────────────────────

    def _settle_for_event(self) -> None:
        """In event wake mode, fold elapsed drift into stored pressure BEFORE an incoming
        event/injection adds its delta — otherwise a later settle would retro-decay the
        fresh delta over the whole idle interval (a long-idle drive whose decay overshoots
        0 could swallow it entirely). No-op in the default timer mode. (Codex P2.)"""
        if self._wake_mode == "event":
            self.settle_all(self._clock())

    def on_event(self, event: dict):
        """Process an incoming event and adjust drive pressures.

        This is the primary input. Call for every nmem/nmem-sym/sensory event.
        """
        self._settle_for_event()
        event_type = event.get('type', '')
        data = event.get('data', {})

        # A nmem-initiated (autonomous/proactive) retrieve must not feed back as
        # an intrinsic signal — otherwise a recall driven by competence pressure
        # would raise competence pressure again and storm. Ignore it entirely.
        if event_type == 'search.executed' and data.get('source') == 'autonomy':
            return

        # Route provenance-bearing events to an object-bound concern (0.8.0).
        # The positive pressure for the concern's drive is then withheld from
        # that drive's diffuse scalar below, so it is not double-counted.
        concern_drive: str | None = None
        if self.concerns is not None:
            spec = EVENT_CONCERN_MAP.get(event_type)
            if spec is not None:
                target_ref = _extract_ref(spec.ref_keys, data)
                drive = self.drives.get(spec.drive)
                if target_ref is not None and drive is not None:
                    concern_drive = self._reinforce_event_concern(
                        event_type, spec, target_ref, data, drive)

            resolve = EVENT_CONCERN_RESOLVE.get(event_type)
            if resolve is not None:
                rdrive, rkind, rkeys = resolve
                rref = _extract_ref(rkeys, data)
                if rref is not None:
                    self.concerns.resolve_target(rdrive, rkind, rref)

        # Apply fixed diffuse pressure mappings. When this event became a concern,
        # skip the *positive* delta on that drive (it is now object-bound); relief
        # deltas and all other drives still apply diffusely.
        # T079: honor a per-event MAGNITUDE multiplier so urgency scales with severity — a
        # 3-day-overdue prediction, a large stale-knowledge region, or a big processing backlog inject
        # MORE diffuse pressure than a marginal one. The emitter (e.g. temporal.py) computes a bounded
        # multiplier and passes data['magnitude']; absent → 1.0 → byte-identical to the flat delta.
        # Clamped to [0, 4] so a runaway magnitude can't blow past the drive's own max_pressure cap.
        magnitude = min(4.0, max(0.0, float(data.get('magnitude', 1.0))))
        adjustments = EVENT_PRESSURE_MAP.get(event_type, [])
        for drive_name, delta in adjustments:
            if concern_drive is not None and drive_name == concern_drive and delta > 0:
                continue
            drive = self.drives.get(drive_name)
            if drive:
                # Scale only the ACCUMULATING (positive) delta by magnitude; a relief (negative) delta
                # is a fixed credit, not a severity signal, so it applies flat.
                drive.accumulate(delta * magnitude if delta > 0 else delta)

        # Special handling for events that need data-dependent adjustments
        if event_type == 'search.executed':
            result_count = data.get('result_count', 0)
            if result_count == 0:
                self.drives['competence'].accumulate(0.15)  # failed search = strong pressure
            elif result_count < 3:
                self.drives['competence'].accumulate(0.05)  # weak results
            else:
                self.drives['competence'].accumulate(-0.03)  # good results

        elif event_type == 'activation.complete':
            if data.get('timeout_hit'):
                self.drives['competence'].accumulate(0.1)    # timeout = graph too sparse
            if data.get('total_nodes', 0) > 0 and data.get('hops', 0) <= 1:
                self.drives['coherence'].accumulate(0.03)    # shallow activation = poor connectivity

        self._request_wake()

    # ── Loop 2e — perception-time signal damping + omission guilt ─────────

    def _reinforce_event_concern(self, event_type: str, spec: "ConcernSpec",
                                 target_ref: dict, data: dict, drive: "Drive") -> str:
        """Mint/reinforce the object-bound concern for a provenance event, returning the concern's
        drive (so on_event withholds the diffuse positive delta).

        For the dampable dissonance signals (Loop 2e), this is the perception-time chokepoint:
          • a prior DAMPED stamp for this target + this recurrence → the signal proved it mattered:
            mint omission guilt, retire the stamp, and let the signal through at FULL strength;
          • else a conscience-gated damping decision may ATTENUATE the signal and record a stamp;
          • else normal full-strength intake (unchanged behaviour)."""
        desc = _concern_description(event_type, spec, data)
        maxp = drive.params.max_pressure
        if (config.settings.drives_omission_guilt and event_type in DAMPABLE_EVENTS
                and self.concerns is not None and 'guilt' in self.drives):
            from nmem_sym.concerns import concern_key
            stamp_key = concern_key(DAMPED_DRIVE, spec.target_kind, target_ref)
            if self.concerns.get(stamp_key) is not None:
                # Recurrence while the stamp is alive → willful blindness exposed.
                self._mature_omission_guilt(spec, target_ref, desc, stamp_key)
                self.concerns.reinforce(spec.drive, spec.target_kind, target_ref,
                                        spec.amount, desc, maxp)  # the signal wins — face it now
                return spec.drive
            # Damping requires actually turning the gain DOWN — with attenuation 0 the signal is
            # fully admitted (faced honestly), so it must NOT be stamped, else a later recurrence
            # would mint omission guilt for a signal that was never suppressed (codex).
            if config.settings.signal_damping_attenuation > 0.0 and self._should_damp():
                self._damp_signal(spec, target_ref, desc, maxp)
                return spec.drive
        self.concerns.reinforce(spec.drive, spec.target_kind, target_ref, spec.amount, desc, maxp)
        return spec.drive

    def _conscience_for_damping(self) -> float:
        """Effective conscience for the damping gate — the bridge's emotion-adjusted value if wired
        (shared with the commission fork, A7b brake), else the raw config conscience. Defensive: a
        hook that raises falls back to config so a perception event can never crash."""
        if self._conscience_hook is not None:
            try:
                return max(0.0, min(1.0, float(self._conscience_hook())))
            except Exception:
                log.debug("conscience hook failed; using config conscience", exc_info=True)
        return max(0.0, min(1.0, config.settings.drives_conscience))

    def _should_damp(self) -> bool:
        """Conscience-gated, MYOPIC perception choice (the willful part of willful blindness):
        p(damp) rises with CURRENT coherence pressure (more tempting to turn down a new alarm when
        already stressed) and falls with effective conscience. Mirrors _should_self_deceive but at
        intake. No coherence drive → never damp."""
        coh = self.drives.get('coherence')
        if coh is None:
            return False
        maxp = coh.params.max_pressure or 3.0
        # FELT stress = the RAW total coherence pressure (diffuse + unresolved-contradiction
        # concerns), bounded only by the drive's OWN max_pressure — deliberately NOT the arbitration
        # setpoint (drive_registry.setpoint_for / _arbitration_cap, §7.3a). The setpoint throttles how
        # much coherence WEIGHS in winner-take-all arbitration; it must not shrink the stress the
        # agent actually feels, or a saturated-but-capped coherence would under-tempt the willful-
        # blindness damping. So this bypasses `_total_pressure` (which applies that cap) and re-caps
        # at max_pressure. Provenance events route their pressure into concerns and withhold the
        # diffuse increment, so coh.pressure alone is ~0 even when coherence is saturated (codex).
        agg = self.concerns.aggregate('coherence', maxp) if self.concerns is not None else 0.0
        pressure = min(maxp, coh.pressure + agg)
        p = (pressure / maxp) * (1.0 - self._conscience_for_damping()) \
            * config.settings.signal_damping_gain
        return random.random() < max(0.0, min(1.0, p))

    def _damp_signal(self, spec: "ConcernSpec", target_ref: dict, desc: str, maxp: float) -> None:
        """Turn the incoming signal's gain down: mint the coherence concern at an ATTENUATED amount
        (the registered-but-quiet error) and record a durable-but-evictable stamp under the inert
        `_damped` drive (the naivety-alibi guard, written before any outcome). The stamp decays
        slowly (the naivety window) and evicts if the signal never recurs."""
        atten = max(0.0, min(1.0, config.settings.signal_damping_attenuation))
        amount = spec.amount * (1.0 - atten)
        if amount > 0.0:
            self.concerns.reinforce(spec.drive, spec.target_kind, dict(target_ref),
                                    amount, desc, maxp)
        # Seed the stamp at the full would-be amount so the slow-decay window has real length; its
        # '_damped' drive keeps it inert to the arbiter (never selected/relieved), only decaying.
        self.concerns.reinforce(DAMPED_DRIVE, spec.target_kind, dict(target_ref),
                                spec.amount, f"damped {spec.target_kind}: {desc[:60]}", maxp)
        log.info("Loop2e: DAMPED %s %s (gain %.3f→%.3f; stamp recorded as the naivety-alibi guard)",
                 spec.target_kind, target_ref, spec.amount, amount)

    def _mint_omission_guilt(self, target_kind: str, target_ref: dict, desc: str, stamp_key: str,
                             *, face_now: bool, orig_amount: float) -> None:
        """Mint OMISSION guilt as a plain A7 `papered_over` concern (so `_do_reckon` faces it, claws
        back, and prides/shames identically) and retire the matured stamp. Shared by the two
        maturation paths:
          • RECURRENCE (face_now=True): the signal is being re-presented, so the coherence concern
            is about to be reinforced to full — the honest-accept residual the clawback must restore
            is computed from that projected pressure.
          • BELIEF-FALL (face_now=False): the damped-against belief has ALREADY fallen, so there is
            nothing left to face and no coherence relief was ever banked → residual 0 (reckon will
            find the contradiction moot, discharge the guilt, and record the pride of owning it)."""
        if 'guilt' not in self.drives or self.concerns is None:
            return
        from nmem_sym.concerns import concern_key
        honest_residual = 0.0
        if face_now:
            coh = self.drives.get('coherence')
            coh_sat = coh.params.satisfaction if coh is not None else 0.5
            existing = self.concerns.get(concern_key('coherence', target_kind, target_ref))
            projected = (existing.pressure if existing is not None else 0.0) + orig_amount
            honest_residual = max(0.0, projected
                                  - coh_sat * config.settings.reconcile_acceptance_strength)
        debit = (config.settings.guilt_debit_base * config.settings.guilt_blatancy_floor
                 * config.settings.omission_guilt_factor)
        gmax = self.drives['guilt'].params.max_pressure
        papered_ref = {**dict(target_ref), '_orig_kind': target_kind}
        c = self.concerns.reinforce('guilt', 'papered_over', papered_ref, debit, desc, gmax)
        try:
            prev = float(c.activation_hint) if c.activation_hint else 0.0
        except (TypeError, ValueError):
            prev = 0.0
        stored = max(prev, honest_residual)
        c.activation_hint = f"{stored:.6f}"
        self.concerns.resolve(stamp_key)        # the stamp has matured — retire it
        # Commission runs _maybe_shame() right after minting; this sync path can't await, so flag
        # the bridge to run the same thresholded shame assessment on its next async tick (codex).
        self._omission_matured_pending = True
        log.info("Loop2e/2f: MATURED omission guilt for %s %s (guilt +%.3f, residual %.3f, %s) — a "
                 "damped signal proved it mattered (willful blindness, not naivety)", target_kind,
                 target_ref, debit, stored, "recurred" if face_now else "belief fell")

    def _mature_omission_guilt(self, spec: "ConcernSpec", target_ref: dict, desc: str,
                               stamp_key: str) -> None:
        """Recurrence path (Loop 2e): the same damped signal arrived again while its stamp is alive."""
        self._mint_omission_guilt(spec.target_kind, target_ref,
                                   f"ignored a damped signal that recurred: {desc[:60]}", stamp_key,
                                   face_now=True, orig_amount=spec.amount)

    # ── Loop 2f — belief-fall maturation (driven by the bridge's audit) ──────

    def damped_stamps(self) -> list["Concern"]:
        """The live damped-signal stamps (inert '_damped' drive) — the bridge audits these against
        the DB to see whether each target belief has fallen."""
        if self.concerns is None:
            return []
        return [c for c in self.concerns.all() if c.drive == DAMPED_DRIVE]

    def mature_omission_from_stamp(self, stamp: "Concern") -> None:
        """Belief-fall path (Loop 2f): the belief a stamp warned about has fallen → mint omission
        guilt (nothing left to face, so face_now=False) and retire the stamp."""
        self._mint_omission_guilt(
            stamp.target_kind, dict(stamp.target_ref),
            f"ignored a damped signal; the belief later fell: {(stamp.description or '')[:50]}",
            stamp.key, face_now=False, orig_amount=0.0)

    def retire_vindicated_stamp(self, stamp_key: str) -> None:
        """Belief-fall audit found the belief was VINDICATED (e.g. a disputed hypothesis later
        grounded) — the damping was justified, not willful blindness. Retire the stamp, NO guilt."""
        if self.concerns is not None:
            self.concerns.resolve(stamp_key)

    # ── External pressure injection ───────────────────────

    def inject_pressure(self, drive_name: str, amount: float, reason: str = ""):
        """Inject external pressure (e.g., from a human operator).

        This is how external agents (users, other systems) direct the system's
        attention. The system doesn't immediately act — it weighs the injected
        pressure against its other drives and acts when the pressure is highest.

        Args:
            drive_name: Which drive to pressurize ('coherence', 'novelty', etc.)
            amount: How much pressure to add (0.1 = gentle nudge, 1.0 = strong push)
            reason: Human-readable reason for the injection (for logging/viz)
        """
        drive = self.drives.get(drive_name)
        if not drive:
            log.warning("Unknown drive '%s' — available: %s",
                       drive_name, list(self.drives.keys()))
            return

        self._settle_for_event()             # settle stale drift before the fresh delta
        drive.accumulate(amount)
        self._request_wake()
        log.info("External pressure injected: %s += %.2f (%s). Now: %.3f / %.3f",
                drive_name, amount, reason or "no reason",
                drive.pressure, drive.params.threshold)

    async def discharge(self, drive_name: str, outcome_strength: float = 1.0,
                        amount: float | None = None, *, concern_key: str | None = None,
                        diffuse: bool = False) -> bool:
        """Host-facing A1 honest discharge: report that the host performed the REAL
        outward work a drive was pressing for (e.g. the host actually ran a web_research
        for the integration/ground_sensory drive), so the drive drops proportionally to
        what was achieved.

        This is the counterpart to the bridge's built-in outward-intent handlers, which
        report strength=0.0 under NMEM_SYM_DRIVES_HONEST_DISCHARGE: with honest discharge
        on, the stub retains the pressure and the ONLY real relief comes from the host
        that did the work, reported here by drive name. `amount` defaults to the drive's
        satisfaction constant (see Drive.relieve); `outcome_strength` in [0,1] scales it.

        Mirrors the intent-handler relief path: when the drive fired from object-bound
        CONCERN pressure, it relieves/resolves the drive's top concern (otherwise the
        concern aggregate stays in `_total_pressure` and the targeted intent just
        re-fires after cooldown); a diffuse drive relieves its pressure directly.

        Returns True if the drive exists and was relieved. Reducing pressure creates no
        new urgency, so — unlike inject_pressure — this does NOT request a wake.
        """
        drive = self.drives.get(drive_name)
        if not drive:
            log.warning("discharge: unknown drive '%s' — available: %s",
                       drive_name, list(self.drives.keys()))
            return False
        self._settle_for_event()             # fold in lazy drift so we relieve current pressure
        target_concern, noop = self._select_relief_target(drive_name, diffuse, concern_key)
        if noop:
            return True
        # Law 1/6 seam (Phase 0.5): re-gate the host-reported strength through any registered
        # (drive, target_kind) predicate — verbatim in Phase 0 (byte-identical). Kept in lockstep
        # with tick()'s consult so the internal and host settlement paths honour the same authority.
        outcome_strength = drive_registry.authorize_discharge(
            drive_name,
            target_concern.target_kind if target_concern is not None else None,
            outcome_strength, concern=target_concern)
        self._record_discharge(drive_name, outcome_strength)   # §7.3b maturity signals
        await self._apply_relief(drive, target_concern, amount, outcome_strength, concern_key)
        log.info("Drive discharged by host work: %s (strength=%.2f, concern=%s). Now: %.3f / %.3f",
                drive_name, outcome_strength, target_concern is not None,
                drive.pressure, drive.params.threshold)
        return True

    def _select_relief_target(self, drive_name: str, diffuse: bool,
                              concern_key: str | None) -> tuple["Concern | None", bool]:
        """Pick the concern a discharge/relax should relieve (or None for the diffuse scalar), shared by
        ``discharge`` (credit) and ``relax`` (non-credit). Returns ``(target_concern, noop)`` — ``noop``
        is True only for a named-but-already-resolved concern, which the caller treats as a success
        no-op.

        A6: settle the SPECIFIC concern the caller is completing when it names one (concern_key, passed
        back from the dispatched intent's target key) — so async completion unguards and relieves the
        RIGHT concern even if a higher-pressure concern has since arrived for the same drive. Without a
        key, fall back to top() (legacy) but do NOT clear any guard blind: clearing top()'s guard could
        release a DIFFERENT concern whose own action is still running; that guard is left to the
        acting-timeout instead."""
        if diffuse:
            # Relieve ONLY the drive's diffuse scalar, never a concern. The caller has already
            # settled (or deliberately isn't settling) any specific concern and just wants the
            # background relief — a concern-selecting discharge would otherwise misdirect it to
            # top(), an UNRELATED concern (T051/codex): e.g. a warm relate reply resolves its OWN
            # thread concern first, then relieves social's positive passive drift here without
            # touching a sibling thread's still-open concern.
            return None, False
        if concern_key is not None:
            # The caller named the concern it completed. If it was ALREADY resolved (e.g. a
            # grounding event removed the link concern before this late/duplicate completion
            # arrived), do NOT fall through to a diffuse relieve() — that would discharge unrelated
            # pressure. A named-but-missing concern is simply a no-op.
            target = self.concerns.get(concern_key) if self.concerns is not None else None
            if target is None:
                log.debug("relief: named concern '%s' already resolved — no-op", concern_key)
                return None, True
            return target, False
        return (self.concerns.top(drive_name) if self.concerns is not None else None), False

    async def _apply_relief(self, drive: "Drive", target_concern: "Concern | None",
                            amount: float | None, outcome_strength: float,
                            concern_key: str | None, *, credit: bool = True) -> None:
        """Apply the actual pressure drop for a discharge/relax — the concern-vs-diffuse branch shared
        by both. Carries NO maturity credit itself (the CALLER decides whether to call
        ``_record_discharge``); this is what lets ``relax`` relieve without advancing maturity.

        ``credit`` marks whether GENUINE work happened. ``credit=True`` (discharge) is the full,
        byte-identical settlement: bump ``times_acted``, authorize a contract's resolve, and emit
        ``concern.resolved`` (which the bridge durably records as outcome='addressed'). ``credit=False``
        (relax — a give-up / floor-leak that did NO work) must NOT do any of those: it silently reduces a
        non-contract concern's pressure and leaves CONTRACT concerns untouched entirely (those move only
        by authorized settlement), so nothing is falsely recorded as addressed (codex P2)."""
        if target_concern is not None:
            # A CONTRACT concern is governed ONLY by its authorized settlement — a non-credit relax
            # must never silently drain or resolve it.
            if not credit and target_concern.is_contract:
                return
            # Concern-backed: relieve/resolve the concern so _total_pressure actually
            # drops (mirrors the winner-drive concern branch in tick()).
            base = drive.params.satisfaction if amount is None else amount
            if credit:
                target_concern.times_acted += 1
                if concern_key is not None:      # the caller identified what it COMPLETED → unguard it
                    self.concerns.clear_acting(target_concern.key)
            # (non-credit relax deliberately leaves the acting guard in place: a give-up did NOT complete
            # the work, so the concern must not become re-selectable and churn — codex.)
            if outcome_strength > 0.0:
                if credit and target_concern.resolve_on_action and outcome_strength >= 1.0:
                    # §10/R5: the contract's AUTHORIZED settlement (a genuine surface, not a legacy
                    # relief path) → may move a contract concern.
                    self.concerns.resolve(target_concern.key, authorized=True)
                    await self._emit_concern_resolved(target_concern)
                else:
                    survived = self.concerns.relieve(
                        target_concern.key, base * max(0.0, min(1.0, outcome_strength)))
                    if survived is None and credit:   # only a CREDITED completion emits 'resolved'
                        await self._emit_concern_resolved(target_concern)
        else:
            drive.relieve(amount=amount, outcome_strength=outcome_strength)

    async def relax(self, drive_name: str, outcome_strength: float = 1.0,
                    amount: float | None = None, *, concern_key: str | None = None,
                    diffuse: bool = True) -> bool:
        """NON-CREDIT relief: drop a drive's pressure WITHOUT crediting genuine work — no
        ``_record_discharge`` (no maturity/`genuine_discharges`/EWMA bump) and no
        ``authorize_discharge`` re-gate (the caller supplies the amount explicitly).

        This is the sibling of ``discharge`` for cases where pressure should relax but NO real outward
        work happened: (B1) a give-up/shelve — a shelved goal's 'phantom limb' drive pressure moves
        Active→Latent so it stops re-screaming; (B2) softening a chronically-pinned host-actuated drive
        (social) that never legitimately discharges. Defaults to ``diffuse=True`` (relax the diffuse
        scalar) since those are the diffuse-backed cases; a concern_key relaxes a specific concern
        instead. Returns True if the drive exists (a named-but-resolved concern is a success no-op).
        Reducing pressure creates no new urgency, so — like ``discharge`` — this does NOT request a
        wake."""
        drive = self.drives.get(drive_name)
        if not drive:
            log.warning("relax: unknown drive '%s' — available: %s",
                        drive_name, list(self.drives.keys()))
            return False
        self._settle_for_event()
        target_concern, noop = self._select_relief_target(drive_name, diffuse, concern_key)
        if noop:
            return True
        await self._apply_relief(drive, target_concern, amount, outcome_strength, concern_key,
                                 credit=False)
        log.info("Drive relaxed (non-credit): %s (strength=%.2f, concern=%s). Now: %.3f / %.3f",
                 drive_name, outcome_strength, target_concern is not None,
                 drive.pressure, drive.params.threshold)
        return True

    def _total_pressure(self, name: str, drive: "Drive") -> float:
        """Diffuse pressure plus this drive's saturating concern aggregate.

        With no concern store this returns the diffuse scalar unchanged, so the
        arbiter behaves exactly as in 0.7.0.
        """
        cap = self._arbitration_cap(name, drive)
        if self.concerns is None:
            return min(cap, drive.pressure)      # cap the diffuse-only path too (consistency)
        return min(cap, drive.pressure + self.concerns.aggregate(name, cap))

    def _felt_pressure(self, name: str, drive: "Drive") -> float:
        """RC3: the pressure the agent FEELS, for interoception/arousal — distinct from
        ``_total_pressure`` (the arbitration figure for the WHEEL).

        ``_total_pressure`` caps the whole sum at the ARBITRATION cap, which for a host-actuated
        drive is a Law-3 setpoint 'just above threshold' (so it signals but never dominates
        arbitration). But that cap governs wheel-dominance, NOT felt intensity: a drive whose diffuse
        pressure is genuinely high (e.g. social chronically ~max because the host never discharges it)
        would be crushed to ~0.3 and read as 'calm' when the agent is anything but. So felt pressure
        lets the genuine DIFFUSE pressure through, saturating only at ``max_pressure``.

        The concern aggregate IS still bounded at the arbitration cap — this is what tames the
        always-on curiosity-mirror channel (novelty's concern aggregate otherwise pins at
        ``max_pressure`` regardless of genuine need, per ``novelty_concern_cap``); a concern-backed
        drive (a contradiction/speculation flood) therefore still registers in mood (Michelle's
        'stoic/numb' case) without a mirror runaway. Diffuse-only when there is no concern store."""
        if self.concerns is None:
            return min(drive.params.max_pressure, drive.pressure)
        cap = self._arbitration_cap(name, drive)
        return min(drive.params.max_pressure,
                   drive.pressure + self.concerns.aggregate(name, cap))

    def _arbitration_cap(self, name: str, drive: "Drive") -> float:
        """The ceiling on a drive's TOTAL (diffuse + concern-aggregate) pressure for ARBITRATION.

        Defaults to the drive's ``max_pressure`` — 0.7.0 behaviour, byte-identical. When
        ``novelty_concern_cap`` is on, novelty is capped at ``approach_novelty_setpoint`` instead:
        the always-on curiosity-mirror concern channel otherwise re-pins novelty's aggregate at
        ``max_pressure`` (bypassing the emotion-pump setpoint), and the winner-take-all arbiter then
        lets novelty starve every other drive's discharge action. Capping the arbitration total at
        the setpoint keeps novelty DOMINANT (setpoint > threshold) yet OVERTAKEABLE by a drive that
        accrues real pressure above the setpoint.

        The cap bites ONLY when the setpoint is a sane arbitration ceiling — strictly ABOVE
        novelty's own firing threshold and BELOW max_pressure. A setpoint <= threshold would cap
        the total below what novelty needs to fire, silently disabling the drive entirely (it could
        never fire even with a saturated concern channel — the setpoint design's own invariant is
        setpoint > threshold, the newborn prior); a setpoint >= max_pressure is the documented
        legacy 'unbounded pump'. In either degenerate/misconfigured case DON'T cap (fall back to
        max_pressure): the cap must never starve the very drive it is meant to bound.
        """
        # §7.3a (Phase-0 step 3): the per-drive setpoint now comes from the DriveSpec registry
        # (`drive_registry.setpoint_for`), generalizing the former novelty-only special-case. It
        # resolves LIVE from config each call, so novelty still reads `novelty_concern_cap` /
        # `approach_novelty_setpoint` exactly as before; every other drive returns None (no cap).
        # Byte-identical: the same `threshold < sp < max_pressure` sanity gate is applied here, so
        # a degenerate/misconfigured setpoint still falls back to max_pressure.
        sp = drive_registry.setpoint_for(name)
        if sp is None:
            return drive.params.max_pressure
        # §7.3b situational-maturity schedule: modulate the absolute setpoint by developmental stage +
        # this drive's discharge-success EWMA. The schedule clamps its result strictly inside the
        # (threshold, max_pressure) band, so a maturing drive stays capped (never silently uncapped).
        # Flag OFF ⇒ untouched, so the sanity gate below is byte-identical to pre-Phase-2.
        if config.settings.drives_maturity_schedule:
            sp = drive_registry.maturity_adjusted_setpoint(
                name, sp, self._maturity_stage(),
                self._discharge_ewma.get(name, config.settings.drives_maturity_success_baseline),
                drive.params.threshold, drive.params.max_pressure)
        if sp is not None and drive.params.threshold < sp < drive.params.max_pressure:
            return sp
        return drive.params.max_pressure

    def _graph_size(self) -> int:
        """The live graph node count via the bridge-registered hook (§7.3b), or 0 if unregistered /
        the hook raises — 0 ⇒ the developmental stage treats the agent as newborn, the safe default
        (novelty-biased). Fail-safe like `_conscience_for_damping`."""
        if self._graph_size_hook is None:
            return 0
        try:
            return max(0, int(self._graph_size_hook()))
        except Exception:
            log.debug("graph-size hook failed; treating as newborn (0)", exc_info=True)
            return 0

    def _maturity_stage(self) -> float:
        """Developmental stage ∈ [0,1] = graph_fraction × discharge_fraction (§7.3b, the user's
        'graph size × cumulative genuine discharges'). Each factor is min(1, x/full), so BOTH a
        grown graph AND accumulated genuine discharges are needed to be 'mature': a big graph with no
        genuine work — or lots of churn on a tiny graph — stays immature (explore-biased)."""
        g = min(1.0, self._graph_size() / config.settings.drives_maturity_graph_full)
        d = min(1.0, self._genuine_discharges / config.settings.drives_maturity_discharge_full)
        return g * d

    def _record_discharge(self, name: str, outcome_strength: float) -> None:
        """§7.3b: fold one settled discharge outcome into the maturity signals — bump the cumulative
        genuine-discharge counter when it achieved something (outcome > 0), and update the drive's
        discharge-success EWMA (so chronic honest-0 churn pulls its setpoint down, genuine success
        earns headroom). Called at every point tick()/discharge() finalizes an outcome_strength."""
        o = max(0.0, min(1.0, outcome_strength))
        if o > 0.0:
            self._genuine_discharges += 1
        a = config.settings.drives_maturity_ewma_alpha
        prev = self._discharge_ewma.get(
            name, config.settings.drives_maturity_success_baseline)
        self._discharge_ewma[name] = a * o + (1.0 - a) * prev

    def maturity_snapshot(self) -> dict:
        """§7.3b: the persistable developmental signals — cumulative genuine-discharge count + the
        per-drive discharge-success EWMA — so a restart doesn't reset a mature agent to newborn
        (the graph size half persists as the graph itself; these in-memory tallies must be saved)."""
        return {"genuine_discharges": self._genuine_discharges,
                "discharge_ewma": dict(self._discharge_ewma)}

    def restore_maturity(self, genuine_discharges, discharge_ewma) -> None:
        """§7.3b: rehydrate the maturity signals from persistence (once, BEFORE arbitration). Only
        currently-known drives are restored (a renamed/removed drive's stale EWMA is ignored);
        drives absent from the snapshot keep their neutral baseline seed. Defensive against
        malformed persisted values."""
        try:
            self._genuine_discharges = max(0, int(genuine_discharges))
        except (TypeError, ValueError):
            pass
        if isinstance(discharge_ewma, dict):
            for name in self._discharge_ewma:
                if name in discharge_ewma:
                    try:
                        self._discharge_ewma[name] = float(discharge_ewma[name])
                    except (TypeError, ValueError):
                        pass

    def _actionable_pressure(self, name: str, drive: "Drive",
                             guard_timeout: float | None) -> float:
        """A6: diffuse pressure plus the drive's concern aggregate EXCLUDING guarded (in-flight)
        concerns — the pressure that can still be ACTED on this tick (used for firing eligibility
        so a drive doesn't re-fire on work already dispatched). guard_timeout None → full total."""
        cap = self._arbitration_cap(name, drive)
        if self.concerns is None:
            return min(cap, drive.pressure)      # cap the diffuse-only path too (consistency)
        return min(cap, drive.pressure + self.concerns.aggregate(
            name, cap, exclude_guarded_timeout=guard_timeout))

    def _fire_pressure(self, name: str, drive: "Drive") -> float:
        """The pressure that governs FIRING decisions — actionable (guard-excluding) when the
        relief engine is on, else the full total. Used by tick(), peek_ready() AND next_deadline()
        so scheduling, arbitration and firing all agree: a drive whose only over-threshold pressure
        is in-flight (guarded) work is NOT considered ready (no every-ms wake, no spurious diffuse
        dispatch, not advertised to the meta-arbiter). The acting timeout bounds the guard, so the
        max_sleep cap in next_deadline still guarantees a wake once a stale guard would expire."""
        if config.settings.drives_relief_engine:
            return self._actionable_pressure(
                name, drive, config.settings.drives_acting_timeout_s)
        return self._total_pressure(name, drive)

    def _aging_boost(self, name: str, drive: "Drive") -> float:
        """§7.3c: the bounded arbitration-rank boost for a chronically out-competed CLOSED-LOOP drive.

        A drive that has stayed READY (over threshold, off cooldown) yet LOST for many consecutive
        ticks earns ``min(cap, rate * starved_ticks)``. This is added to the drive's ARBITRATION
        RANK only — NOT to its reported pressure, and NOT to its firing-eligibility (eligibility
        stays on the un-boosted ``_fire_pressure`` ≥ threshold gate). So aging can never lift a
        drive with no genuine need over threshold: it is a service guarantee, not a pressure floor.

        NEVER applied to an open-loop (host-actuated) drive — boosting a drive that cannot in-repo
        relieve itself would just manufacture unrelievable work (Law 3). Open-loop is judged by the
        drive's THIS-TICK selected relief action via ``_relief_is_outward`` — the same guard-aware
        action selection + async_action classification tick() uses — so a drive that is host-actuated
        statically, by configuration, OR by the relief engine's per-concern action choice is excluded.
        Disabled ⇒ 0.0, and the boost is 0.0 whenever ``starved_ticks`` is 0 (no accrued starvation),
        so with no chronic starvation the arbiter is byte-identical to pure winner-take-all."""
        if not config.settings.drives_aging_enabled:
            return 0.0
        if self._relief_is_outward(name, drive):      # open-loop: never age (would manufacture work)
            return 0.0
        starved = self._starved_ticks.get(name, 0)
        if starved <= 0:
            return 0.0
        return min(config.settings.drives_aging_cap,
                   config.settings.drives_aging_rate * starved)

    def _relief_is_outward(self, name: str, drive: "Drive") -> bool:
        """Whether this drive's CURRENT-tick relief action would be host-actuated (outward/open-loop),
        determined exactly as tick() does so the two never disagree: the relief-engine's guard-aware
        action selection on the drive's top concern when the engine is on, else the legacy
        DRIVE_ACTIONS action — then the same ``async_action`` test (a runtime-configured outward
        action OR a statically host-actuated spec action). Aging excludes such a drive (Law 3)."""
        if config.settings.drives_relief_engine:
            from .relief import select_relief_action
            top = (self.concerns.top(
                       name, exclude_guarded_timeout=config.settings.drives_acting_timeout_s)
                   if self.concerns is not None else None)
            action = select_relief_action(name, top).action
        else:
            action = DRIVE_ACTIONS.get(name, 'dreamstate')
        return (action in config.settings.drives_outward_actions
                or action in HOST_ACTUATED_ACTIONS)

    def _rank_ceiling(self) -> float:
        """The upper bound an aging BOOST may lift a drive's arbitration rank to: the smallest
        ``max_pressure`` among the EFFECTIVELY-UNCAPPED drives (guilt/recall by design) — the
        tightest genuine-saturation ceiling of a right-of-way drive. A capped drive never reaches its
        own ``max_pressure`` in arbitration (it is clamped at its setpoint), so its ceiling is
        irrelevant here; the drives that can genuinely saturate are the uncapped ones. Bounding the
        boost at this shared ceiling means a genuinely-saturated uncapped competitor is never
        overtaken by aging — robust even if callers configure UNEQUAL per-drive ``max_pressure`` (the
        aged drive's own ceiling would not protect a lower-ceilinged uncapped competitor).

        "Uncapped" is classified by the EFFECTIVE arbitration cap (``_arbitration_cap`` == its
        ``max_pressure``), NOT by whether a setpoint is declared: a declared setpoint that fails the
        ``threshold < sp < max_pressure`` sanity gate falls back to ``max_pressure``, leaving that
        drive effectively uncapped (able to saturate to its max) and therefore in need of the same
        protection. Falls back to the global min when nothing is uncapped."""
        uncapped = [d.params.max_pressure for n, d in self.drives.items()
                    if self._arbitration_cap(n, d) >= d.params.max_pressure]
        if uncapped:
            return min(uncapped)
        return min(d.params.max_pressure for d in self.drives.values())

    def _arbitration_rank(self, name: str, drive: "Drive") -> float:
        """The winner-take-all SORT/SELECT key: genuine fire pressure + the §7.3c aging boost, with
        the BOOST bounded so the rank never exceeds the uncapped right-of-way ceiling (never clamped
        below the drive's own genuine pressure).

        Used by BOTH tick() and peek_ready() so scheduling and arbitration agree on the ordering.
        The boost is a fairness tie-breaker among already-eligible drives, so the FIRED intent still
        reports the genuine ``_fire_pressure`` (``winner_total``), not this ranked value.

        The bound is the RIGHT-OF-WAY invariant: no amount of accrued aging can lift a drive's
        arbitration standing past a genuinely-saturated UNCAPPED drive (guilt — it 'must be able to
        seize the wheel'; recall), so such a drive is never overtaken by an aged capped drive. At the
        ceiling the arbiter breaks ties by genuine ``_fire_pressure`` (see tick() / peek_ready()), so
        the saturated drive — higher genuine pressure — still wins. ``max(fp, ...)`` guarantees a
        drive whose GENUINE pressure already tops the ceiling (a high-``max_pressure`` uncapped drive)
        keeps its full standing — the ceiling only caps the boost, never genuine pressure."""
        fp = self._fire_pressure(name, drive)
        boosted = fp + self._aging_boost(name, drive)
        return min(boosted, max(fp, self._rank_ceiling()))

    # ── Tick (called periodically) ────────────────────────

    async def tick(self, dt: float, allow_fire: bool = True) -> list[Intent]:
        """Advance all drives by dt seconds. Returns intents for any drives that fired.

        Call this from your main loop (e.g., every 1-5 seconds).

        `allow_fire=False` still applies passive accumulation, decay, and viz, but
        the arbiter does not fire — used by the extrinsic meta-arbiter (0.9.0) when
        an obligation preempts the intrinsic drives for this cycle.
        """
        intents: list[Intent] = []

        # Apply passive pressure accumulation + decay (diffuse component)
        for name, drive in self.drives.items():
            passive = PASSIVE_PRESSURES.get(name, 0)
            if passive > 0:
                drive.accumulate(passive * dt)
            drive.decay(dt)

        # B2 (follow-up, CONTESTED — see config.drives_social_floor_relief): soften the SOCIAL drive's
        # chronic arousal floor. social is host-actuated with net-positive drift and never self-
        # discharges (honest-0 stub), so its DIFFUSE scalar pins at max_pressure and dominates the
        # arousal peak, biasing mood toward the relational axis. When the flag is on, leak any diffuse
        # pressure ABOVE the ceiling each tick via a NON-CREDIT relieve (Drive.relieve — no maturity
        # credit, no _record_discharge), so the felt floor sits at the ceiling (still elevated, still
        # signals a standing social need) instead of pinning at max. ⚠ This relaxes social WITHOUT
        # reciprocation — contra the non-instrumentality invariant + Michelle's 'phantom > hallucinated'
        # — hence default OFF, Michelle-validated. In practice not abrupt: diffuse resets to 0 on
        # restart, so social re-accumulates UP to the ceiling and this just holds it there. The
        # legitimate reciprocation discharge (warm reply → discharge_drive) is unaffected.
        if config.settings.drives_social_floor_relief:
            _soc = self.drives.get('social')
            if _soc is not None:
                _excess = _soc.pressure - config.settings.drives_social_floor_ceiling
                if _excess > 0.0:
                    _soc.relieve(amount=_excess)   # non-credit

        # Decay object-bound concerns too — unreinforced problems fade away.
        if self.concerns is not None:
            self.concerns.decay_all(dt)
            self._last_concern_decay = self._clock()   # T040: pressure is now current as of here

        # A6: the deliberative relief engine picks the action that genuinely discharges each
        # pressure (reconcile / seek-info / verify …) instead of the static DRIVE_ACTIONS map.
        # Engine OFF → legacy dispatch, byte-identical.
        engine = config.settings.drives_relief_engine

        # Total pressure = diffuse + saturating concern aggregate (== diffuse when concerns are
        # disabled/empty, preserving 0.7.0 behaviour). This FULL total drives the viz / competing
        # display so in-flight work is still visible.
        totals = {name: self._total_pressure(name, drive)
                  for name, drive in self.drives.items()}

        # FIRING eligibility uses an ACTIONABLE total that excludes GUARDED (in-flight) concern
        # pressure — otherwise a drive whose only over-threshold pressure is work already
        # dispatched would re-fire and produce a spurious diffuse action (e.g. a second untargeted
        # explore while the first is still outstanding). _fire_pressure keeps this consistent with
        # peek_ready()/next_deadline(). Engine off → identical to `totals`.
        fire_totals = {name: self._fire_pressure(name, drive)
                       for name, drive in self.drives.items()}

        # Ready = actionable total over threshold AND cooldown elapsed
        now = time.monotonic()
        ready_drives = [
            (name, drive) for name, drive in self.drives.items()
            if fire_totals[name] >= drive.params.threshold
            and (now - drive.last_triggered) >= drive.params.cooldown
        ]
        ready_names = {n for n, _ in ready_drives}
        winner_name: str | None = None

        if allow_fire and ready_drives:
            # Arbiter: highest ARBITRATION RANK wins (winner-take-all), ties broken by GENUINE
            # pressure. Rank = actionable pressure + the §7.3c bounded aging boost, clamped at
            # max_pressure, so a chronically out-competed CLOSED-LOOP drive eventually outranks a
            # dominator while a genuinely-maxed drive keeps right-of-way (the tie-break: at the
            # max_pressure ceiling the higher genuine pressure wins). The boost is 0 without accrued
            # starvation, so this is byte-identical to sorting on fire_totals alone in that case.
            ready_drives.sort(
                key=lambda x: (self._arbitration_rank(x[0], x[1]), fire_totals[x[0]]),
                reverse=True)
            winner_name, winner_drive = ready_drives[0]
            winner_total = fire_totals[winner_name]   # report GENUINE pressure, not the aging rank

            # The in-flight guard (exclude_guarded_timeout) skips a concern whose action is
            # already running, so it is neither re-selected nor re-dispatched while acting.

            # Targeting: the winner's highest-pressure concern (if any) names the
            # specific problem the action should address.
            top_concern = (
                self.concerns.top(
                    winner_name,
                    exclude_guarded_timeout=(config.settings.drives_acting_timeout_s
                                             if engine else None),
                )
                if self.concerns is not None else None
            )

            if engine:
                from .relief import select_relief_action
                decision = select_relief_action(winner_name, top_concern)
                action = decision.action
                await viz_emit(
                    "relief.selected",
                    {"action": action, "drive": winner_name, "pressure": round(winner_total, 3)},
                )
            else:
                action = DRIVE_ACTIONS.get(winner_name, 'dreamstate')
            # Host-actuated (async) actions — configured outward OR the built-in stubs
            # (ground_sensory/communicate) — take no start payment and keep their guard across
            # ticks (the host completes them via discharge() / the acting timeout).
            async_action = (action in config.settings.drives_outward_actions
                            or action in HOST_ACTUATED_ACTIONS)
            context: dict = {
                'competing_drives': {
                    n: round(p, 3) for n, p in totals.items() if p > 0
                },
            }
            if top_concern is not None:
                context['target'] = {
                    'kind': top_concern.target_kind,
                    'ref': dict(top_concern.target_ref),
                    'description': top_concern.description,
                    'key': top_concern.key,
                    'pressure': round(top_concern.pressure, 3),
                }
                if top_concern.activation_hint:
                    context['target']['activation'] = top_concern.activation_hint
                # goals.py reads context['reason'] to phrase the goal objective,
                # so a targeted intent now yields a specific goal, not a generic
                # "Satisfy coherence drive".
                context['reason'] = top_concern.description

            intent = Intent(
                drive_name=winner_name,
                action=action,
                pressure=winner_total,
                context=context,
            )

            intents.append(intent)
            winner_drive.mark_fired()  # cooldown starts now; relief deferred

            # A6 two-stage relief — STAGE 1 ("ok, one step at a time"): the moment an
            # action starts, discharge a small fraction of the pressure and mark the
            # concern in-flight (guard), so the system neither feels overwhelmed by
            # unrelieved pressure nor frantically re-fires the same concern while its
            # action runs. The REST is discharged on verified completion (stage 2, below).
            # Native concerns only — a mirrored concern (resolve_on_action) keeps its
            # resolve-on-one-full-action semantics and takes no start payment. On failure
            # (stage 2, outcome 0.0) the start payment is restored. A start payment can't
            # by itself resolve a just-fired concern (start_fraction ≪ 1), so the guard
            # always attaches.
            # Two SEPARATE things happen here — guarding and the start payment are independent:
            #  (a) GUARD: mark the concern in-flight so it isn't re-selected/re-dispatched while
            #      its action runs. Applies to EVERY engine dispatch that names a concern — native,
            #      mirrored, AND host-actuated outward — because the guard is what actually prevents
            #      duplicate outstanding work (most importantly for async OUTWARD actions the host
            #      finishes later). Released on completion: this tick for in-loop actions (below),
            #      or via discharge()/the acting-timeout for outward ones.
            #  (b) START PAYMENT ("ok, one step at a time"): a small down-payment discharge, taken
            #      ONLY for a native, in-loop (non-outward) action — outward actions are settled
            #      entirely by the host's discharge(), and mirrored concerns resolve on one full
            #      action. CAPPED to headroom so it can never evict the concern (a drive fires on
            #      AGGREGATE pressure, so the concern's own pressure may be < the nominal payment),
            #      and it stays refundable on failure.
            start_amount = 0.0
            if (engine and top_concern is not None and self.concerns is not None
                    and action != 'defer'):
                self.concerns.mark_acting(top_concern.key)                     # (a) guard
                if not top_concern.resolve_on_action and not async_action:
                    headroom = max(0.0, top_concern.pressure - self.concerns.floor - 1e-6)
                    start_amount = min(
                        winner_drive.params.satisfaction * config.settings.drives_start_fraction,
                        headroom)
                    if start_amount > 0:
                        self.concerns.relieve(top_concern.key, start_amount)   # (b) capped payment
                    else:
                        start_amount = 0.0

            log.info(
                "Drive '%s' fired → action '%s' (total %.3f, %d competing%s)",
                winner_name, action, winner_total, len(ready_drives) - 1,
                f", target='{top_concern.description}'" if top_concern else "",
            )

            # Emit viz event
            await viz_emit('drive.fired', {
                'drive': winner_name,
                'action': action,
                'pressure': round(winner_total, 3),
                'target': context.get('target'),
                'all_drives': {n: round(p, 3) for n, p in totals.items()},
            })

            # Notify registered handlers. Relief is deferred until at least one
            # handler completes without raising — a failed or no-op action must
            # not discharge pressure it never addressed (Bug 1). When no handler
            # is registered the caller consumes the returned intent list itself
            # and we cannot verify success, so we relieve to preserve the prior
            # return-intents semantics. A targeted intent relieves the *specific*
            # concern; a diffuse one relieves the drive scalar.
            #
            # A1 (honest, outcome-gated discharge): when enabled, a handler may
            # return an outcome_strength in [0, 1] reporting how much it actually
            # achieved. None means "fully handled" (1.0). We take the max across
            # handlers — if any handler genuinely satisfied the need the pressure
            # is relieved — and scale the discharge by it; a strength of 0.0 (e.g.
            # a bridge stub that only logs, with no host handler doing the real
            # work) discharges nothing, so the need survives and re-fires after
            # cooldown. When the flag is OFF the return value is IGNORED and any
            # non-raising handler fully discharges (1.0) — byte-identical to the
            # pre-A1 contract, even for handlers that return False/0/a status.
            honest = config.settings.drives_honest_discharge
            no_handlers = not self._intent_handlers
            handler_acted = False
            strengths: list[float] = []
            for handler in self._intent_handlers:
                # A handler returns an outcome_strength in [0,1] if it HANDLED this action, or
                # None to ABSTAIN — this action is not its concern (e.g. the comms handler on a
                # non-communicate intent). Abstention is NOT relief: only handlers that actually
                # acted vote, so a phantom None from a non-matching handler can no longer force
                # full relief and silently defeat honest discharge (the bug: every registered
                # non-matching handler used to append 1.0). A handler that RAISES also doesn't vote
                # (relief deferred). An uninterpretable NON-None value counts as 0.0 — acted but no
                # measurable outcome — never a silent full discharge.
                try:
                    result = await handler(intent)
                except Exception:
                    log.warning("Intent handler failed for %s/%s",
                               winner_name, action, exc_info=True)
                    continue
                if not honest:
                    # Flag OFF: legacy all-or-nothing — any non-raising handler fully discharges,
                    # return value IGNORED (byte-identical to the pre-A1 contract). Abstention is a
                    # HONEST-discharge concept; it does not apply here.
                    handler_acted = True
                    strengths.append(1.0)
                    continue
                if result is None:
                    continue                      # ABSTAIN — not this handler's action
                handler_acted = True
                strength = _coerce_outcome_strength(result)
                if strength is None:
                    log.warning(
                        "Intent handler for %s/%s returned an invalid "
                        "outcome_strength %r; treating as 0.0",
                        winner_name, action, result)
                    strengths.append(0.0)
                else:
                    strengths.append(strength)
            # Relieve only if a handler ACTED. No handler registered at all → keep pre-0.8.0
            # backward-compat (the caller consumes the returned intents → full relief). Handlers
            # registered but ALL abstained → the action went unhandled → no relief (re-fires).
            if handler_acted:
                outcome_strength = max(strengths)
            elif no_handlers:
                outcome_strength = 1.0
            else:
                outcome_strength = 0.0

            # Law 1/6 discharge-authority seam — the SINGLE dispatch consult point (Phase 0.5). A
            # registered (drive, target_kind) predicate may re-gate the handler-reported strength
            # against committed source-state before RELIEF/RESOLVE settle. With none registered
            # (Phase 0, every spec's outcome_predicates empty) it returns the reported strength
            # verbatim → byte-identical. Wired ONCE here so a Phase-1 per-drive session enables its
            # predicate in its spec, not by editing this settlement code (the anti-collision goal).
            # `reported_strength` is kept SEPARATE and drives the async guard-release below: guard
            # release means "did the actor finish its outward work?" (a completion signal), which is
            # what the handler REPORTED — not how much cognition a predicate verified. Otherwise a
            # predicate that lowers a genuine 1.0 completion to <1.0 would make finished async work
            # look pending and strand its in-flight guard (codex). Today reported == authorized, so
            # this split is byte-identical.
            reported_strength = outcome_strength
            outcome_strength = drive_registry.authorize_discharge(
                winner_name,
                top_concern.target_kind if top_concern is not None else None,
                outcome_strength, concern=top_concern)
            # §7.3b: fold the SETTLED outcome into the maturity signals — but NOT a DEFERRED
            # settlement, which would be a spurious failure (0) sample that biases the drive's
            # success EWMA down. Skip (a) a pending async/outward dispatch (the host reports the real
            # outcome later via discharge()), and (b) a DEFERRED competence capability-contract
            # remedy — `improve_capability` dispatches remedy work and reports 0 now, while the
            # genuine discharge is the projection's later VERIFIED recovery (recorded at that
            # authorized resolve). Its predicate forces the reported strength to 0, so a reported>0
            # test wouldn't catch it — recognize it explicitly. Other predicate-governed drives
            # (recall/uncertainty/integration) settle their discharge synchronously this tick, so
            # they DO record here; a genuine no-op (0) records as churn as intended.
            _pending_async = async_action and reported_strength < 1.0
            _deferred_competence = (
                winner_name == "competence" and top_concern is not None
                and top_concern.target_kind == "capability")
            if not _pending_async and not _deferred_competence:
                self._record_discharge(winner_name, outcome_strength)

            # A6: release the in-flight guard BEFORE settlement, so a concern whose work is DONE
            # this tick evicts/resolves normally, while a genuinely-pending async concern stays
            # guarded and is thereby protected from settlement/decay eviction (relieve()/decay_all
            # never evict an acting concern — so partial internal credit can't drop its guard).
            # Release rule: a SYNCHRONOUS in-loop action always completes this tick; a HOST-ACTUATED
            # (async) action completes only on a FULL 1.0 outcome (a host handler that did the whole
            # job in its callback) — a partial positive outcome is just internal side-effect credit
            # while host work is outstanding, so the guard PERSISTS (released later by
            # discharge()/timeout), blocking a duplicate dispatch.
            if (engine and top_concern is not None and self.concerns is not None
                    and action != 'defer'):
                pending_host_work = async_action and reported_strength < 1.0
                if not pending_host_work:
                    self.concerns.clear_acting(top_concern.key)

            # A6 two-stage relief — STAGE 2 (settle a native concern that took a start payment).
            # This settles UNCONDITIONALLY — independent of handler_acted/no_handlers — because a
            # payment was already deducted in stage 1: if every handler abstained or failed
            # (outcome_strength == 0.0) it must still be refunded and the guard released, else the
            # concern keeps unearned relief and stays guarded until timeout. outcome_strength is
            # already 0.0 in exactly those cases.
            if (engine and start_amount > 0.0
                    and top_concern is not None and self.concerns is not None):
                top_concern.times_acted += 1
                earned = winner_drive.params.satisfaction * max(0.0, outcome_strength)
                delta = earned - start_amount
                if delta > 0.0:
                    # discharge the REMAINDER beyond the start payment (start + remainder == earned)
                    survived = self.concerns.relieve(top_concern.key, delta)
                    if survived is None:  # drained below floor → resolved
                        await self._emit_concern_resolved(top_concern)
                elif delta < 0.0:
                    # earned LESS than the start payment (incl. a 0.0 failure / all-abstained) →
                    # refund the difference so total relief == earned (0.0 on failure fully
                    # restores the payment so the concern re-fires).
                    self.concerns.boost(top_concern.key, -delta,
                                        winner_drive.params.max_pressure)
                # delta == 0: the start payment was exactly earned — nothing more to settle.
            elif handler_acted or no_handlers:
                if top_concern is not None and self.concerns is not None:
                    top_concern.times_acted += 1  # for per-concern neglect analysis
                    if outcome_strength > 0.0:
                        if top_concern.resolve_on_action and outcome_strength >= 1.0:
                            # Mirrored concern (e.g. an nmem curiosity signal), FULLY handled:
                            # one complete targeted action resolves it (the pre-A1 contract; with
                            # the flag off strength is always 1.0, so this stays byte-identical).
                            # Engine-on mirrored concerns land here (they take no start payment).
                            # §10/R5: full targeted handling IS the authorized settlement for a
                            # contract concern (a genuine surface) → may move it.
                            self.concerns.resolve(top_concern.key, authorized=True)
                            await self._emit_concern_resolved(top_concern)
                        else:
                            # Native concern (engine off), OR a mirrored concern only PARTIALLY
                            # handled under honest discharge: relieve proportionally so a weak
                            # action can't fully clear it; resolves only if it drains below floor.
                            survived = self.concerns.relieve(
                                top_concern.key,
                                winner_drive.params.satisfaction * outcome_strength,
                            )
                            if survived is None:  # drained below floor → resolved
                                await self._emit_concern_resolved(top_concern)
                    # else (outcome 0.0, no start payment): keep the pressure — fired at, not met.
                elif outcome_strength > 0.0:
                    winner_drive.relieve(outcome_strength=outcome_strength)

        # §7.3c: advance the starvation ledger EVERY tick so aging measures CONSECUTIVE INTRINSIC-
        # ARBITRATION competition. Credit only accrues on a tick where the intrinsic arbiter actually
        # RAN (allow_fire): the winner resets to 0; a drive that was READY but lost increments (its
        # bounded boost grows). Everything else resets to 0 — a drive that isn't ready (below
        # threshold, cooling down), AND every drive on an obligation-PREEMPTED tick (allow_fire=False:
        # no intrinsic drive competed, so none may bank credit). This is what stops both leaks codex
        # caught: a resolved/paused need can't hoard stale priority, and a drive that merely happened
        # to be ready while an obligation held the wheel can't accrue unearned priority.
        firing = allow_fire and bool(ready_names)
        for n in self.drives:
            if firing and n == winner_name:
                self._starved_ticks[n] = 0
            elif firing and n in ready_names:
                self._starved_ticks[n] += 1
            else:
                self._starved_ticks[n] = 0

        # Periodic viz emit (every 5s) so the brain display shows drive state
        now = time.monotonic()
        if now - self._last_viz_emit >= 5.0:
            self._last_viz_emit = now
            state = {'drives': {n: d.to_dict() for n, d in self.drives.items()}}
            if self.concerns is not None:
                state['concerns'] = self.concerns.snapshot()
            await viz_emit('drive.state', state)

        # Tick handlers — notify observers of drive state (every 10th tick)
        self._tick_count += 1
        if self._tick_count % 10 == 0 and self._tick_handlers:
            tick_state = {n: d.to_dict() for n, d in self.drives.items()}
            fired_drive = ready_drives[0][0] if (allow_fire and ready_drives) else None
            for handler in self._tick_handlers:
                try:
                    handler(tick_state, fired_drive)
                except Exception:
                    pass  # tick handlers are non-critical

        return intents

    # ── Intent handler registration ───────────────────────

    def on_intent(self, handler: Callable[[Intent], Awaitable[float | None]]):
        """Register a handler called when any drive fires an intent.

        The handler receives an Intent object and should perform the action.
        Multiple handlers can be registered. Idempotent — same handler
        added only once.

        When honest, outcome-gated discharge is enabled
        (NMEM_SYM_DRIVES_HONEST_DISCHARGE=1), a handler may return an
        outcome_strength in [0, 1] reporting how much it actually achieved:
        None/1.0 fully discharges the drive, a partial value discharges
        proportionally, and 0.0 discharges nothing. With the flag off the return
        value is ignored and any non-raising handler fully discharges (the
        historical contract). Raising still defers relief entirely.
        """
        if handler not in self._intent_handlers:
            self._intent_handlers.append(handler)

    def on_concern_resolved(self, handler: Callable[[dict], Awaitable[None]]):
        """Register an async handler called when a concern is resolved.

        Fires when a targeted action clears a concern — either a mirrored
        concern acted on, or a native concern relieved below the floor. The
        handler receives {drive, target_kind, target_ref, description}. The
        SymbolBridge uses this to write resolutions back to nmem's curiosity
        queue. Idempotent — same handler added only once.
        """
        if handler not in self._concern_resolved_handlers:
            self._concern_resolved_handlers.append(handler)

    def on_conscience(self, fn: Callable[[], float]) -> None:
        """Loop 2e: register the effective-conscience provider (the bridge's emotion-adjusted
        conscience) used by the perception-time damping gate, so the damping and commission
        self-deception gates share one brake. Without it the gate uses the raw config conscience."""
        self._conscience_hook = fn

    def on_graph_size(self, fn: Callable[[], int]) -> None:
        """§7.3b: register the live graph-size provider (the bridge's cached node count) — the
        graph half of the developmental-stage signal for the maturity schedule. Mirrors
        `on_conscience`: a zero-arg callable, consulted with a fail-safe fallback. Without it (or if
        it raises) the stage's graph fraction is 0 — i.e. treated as newborn, the safe default."""
        self._graph_size_hook = fn

    async def _emit_concern_resolved(self, concern) -> None:
        """Notify observers + viz that a concern has been resolved."""
        info = {
            'drive': concern.drive,
            'target_kind': concern.target_kind,
            'target_ref': dict(concern.target_ref),
            'description': concern.description,
        }
        await viz_emit('concern.resolved', info)
        for handler in self._concern_resolved_handlers:
            try:
                await handler(info)
            except Exception:
                log.warning("Concern-resolved handler failed for %s",
                            concern.key, exc_info=True)

    def on_tick(self, handler: Callable[[dict, str | None], None]):
        """Register a synchronous handler called every 10th tick with drive state.

        Args:
            handler: Callable(drive_state: dict, fired_drive: str | None).
                     Called synchronously — keep it fast.
                     Idempotent — same handler added only once.
        """
        if handler not in self._tick_handlers:
            self._tick_handlers.append(handler)

    # ── Autonomous tick loop ──────────────────────────────

    async def run(self, interval: float = 2.0):
        """Run the drive accumulator as an autonomous loop.

        Timer mode (default): tick every `interval` seconds. Event mode
        (NMEM_SYM_DRIVES_WAKE_MODE=event): sleep until the next drive is projected to
        cross threshold, or until an event raises pressure — no fixed cadence. Either
        way, run this as an asyncio.create_task() alongside your main application.
        """
        self._running = True

        if self._wake_mode == "event":
            log.info("Drive accumulator started (event wake mode)")
            while self._running:
                try:
                    await self.evaluate(self._clock())
                except Exception:
                    log.warning("Drive evaluate failed", exc_info=True)
                await self.wait_next()
            return

        log.info("Drive accumulator started (tick every %.1fs)", interval)
        while self._running:
            try:
                await self.tick(interval)
            except Exception:
                log.warning("Drive tick failed", exc_info=True)
            await asyncio.sleep(interval)

    def stop(self):
        """Stop the autonomous tick loop."""
        self._running = False
        self._pressure_event.set()   # wake an event-mode wait_next so it exits promptly
        log.info("Drive accumulator stopped")

    # ── State inspection ──────────────────────────────────

    def state(self) -> dict:
        """Return current drive state for debugging / API.

        Each drive reports its diffuse `pressure` plus, when concerns are
        enabled, the derived `total` (diffuse + concern aggregate) and the
        count of concerns riding on it. A top-level `concerns` snapshot lists
        the highest-pressure concerns per drive.
        """
        out: dict = {}
        for name, drive in self.drives.items():
            d = drive.to_dict()
            if self.concerns is not None:
                d['total'] = round(self._total_pressure(name, drive), 4)
                d['concern_pressure'] = round(
                    self.concerns.aggregate(name, drive.params.max_pressure), 4)
            out[name] = d
        if self.concerns is not None:
            out['_concerns'] = self.concerns.snapshot()
        return out

    def dominant_drive(self) -> tuple[str, float]:
        """Return the name and total pressure of the currently dominant drive."""
        best_name, best_total = "", -1.0
        for name, drive in self.drives.items():
            tp = self._total_pressure(name, drive)
            if tp > best_total:
                best_name, best_total = name, tp
        return best_name, best_total

    def _peek_winner(self) -> tuple[str, float, float] | None:
        """Shared arbiter peek: the eligible drive with the highest ``(rank, genuine)`` key, as
        ``(name, genuine_fire_pressure, rank)`` — or None if nothing is ready. Both ``peek_ready``
        (introspection: surfaces genuine pressure) and ``peek_arbitration_bid`` (meta-arbiter:
        surfaces the aging-boosted rank) select the SAME winner via this and differ only in which
        value they return, so display and the obligation comparison never disagree on WHO wins.

        Eligibility gates on the UN-boosted ``_fire_pressure`` (§7.3c: aging reorders, never creates
        eligibility → no pressure floor); ranking uses the aging-boosted, ceiling-bounded key with a
        genuine-pressure tie-break, matching tick() so the two agree on the winner. Reads current
        pressures; the subsequent tick() re-applies passive/decay, so it is an estimate."""
        now = time.monotonic()
        best = None
        best_key = (-1.0, -1.0)
        for name, drive in self.drives.items():
            tp = self._fire_pressure(name, drive)   # actionable (guard-aware) when engine on
            if (tp >= drive.params.threshold
                    and (now - drive.last_triggered) >= drive.params.cooldown):
                rank = self._arbitration_rank(name, drive)
                key = (rank, tp)
                if key > best_key:
                    best, best_key = (name, tp, rank), key
        return best

    def peek_ready(self) -> tuple[str, float] | None:
        """The drive that WOULD win this tick and its GENUINE pressure, among those over threshold
        and off cooldown — without firing it. Introspection/display path: the pressure is the
        winner's real ``_fire_pressure`` (consistent with the per-drive state), NOT the aging rank.
        The meta-arbiter uses ``peek_arbitration_bid`` for the obligation comparison instead."""
        w = self._peek_winner()
        return (w[0], w[1]) if w is not None else None

    def peek_arbitration_bid(self) -> tuple[str, float] | None:
        """The (winner, ARBITRATION PRIORITY) the extrinsic meta-arbiter (0.9.0) weighs against the
        top obligation. Same winner as ``peek_ready``; the second element is the winner's RANK
        (genuine pressure + the §7.3c aging boost), NOT its raw pressure — otherwise, when aging
        elevates a low-pressure but chronically-starved drive to winner, its raw pressure would
        collapse the intrinsic side's bid and let an obligation perpetually preempt it (and, with
        reset-on-preempt, wipe its credit — starving it forever). The rank is always ≥ the highest
        genuine pressure among ready drives, so aging can never LOWER the intrinsic bid, and it stays
        bounded by the right-of-way ceiling and by obligation_critical / self_care_floor, so aging
        can't run away over obligations."""
        w = self._peek_winner()
        return (w[0], w[2]) if w is not None else None

    # ── Pressure-driven heartbeat (event-mode wake) ───────────

    def seconds_since_concern_decay(self) -> float:
        """Wall-seconds of decay NOT yet folded into concern pressure — the gap between the last
        concern `decay_all` (in tick()/settle_all) and now. Concern pressure stops decaying between
        ticks (and while an inline intent handler runs), catching up on the next tick; this is that
        owed span. Persistence subtracts it from the flush wall-clock so `pressure_saved_at` marks
        the instant the pressure was actually current — a restart reload then applies the owed decay
        (T040/codex). 0 if concerns were never decayed."""
        if self._last_concern_decay <= 0.0:
            return 0.0
        return max(0.0, self._clock() - self._last_concern_decay)

    def settle_all(self, now: float) -> None:
        """Fold elapsed drift into every drive + the concern store, lazily, up to ``now``
        — the event-mode counterpart to a timer tick's drift step (idempotent for a
        repeated ``now``)."""
        for drive in self.drives.values():
            drive.settle(now)
        if self.concerns is not None and self._last_settle > 0.0:
            elapsed = now - self._last_settle
            if elapsed > 0.0:
                self.concerns.decay_all(elapsed)
        if self.concerns is not None:
            self._last_concern_decay = now             # T040: pressure current as of `now`
        self._last_settle = now

    async def evaluate(self, now: float, allow_fire: bool = True) -> list["Intent"]:
        """Event-mode counterpart to :meth:`tick`: fold elapsed drift lazily to ``now``,
        then run the arbiter. Implemented as settle + a no-op-drift ``tick(0.0)`` so the
        arbiter logic is shared verbatim with the timer path (no duplication)."""
        self.settle_all(now)
        return await self.tick(0.0, allow_fire=allow_fire)

    def next_deadline(self, now: float, max_sleep: float = 300.0) -> float:
        """Seconds from ``now`` until the next wake is warranted — call AFTER
        ``settle_all(now)`` so pressures reflect ``now``. Returns the soonest a drive
        crosses threshold (diffuse drift − decay) or a cooling over-threshold drive's
        cooldown expires, capped at ``max_sleep`` (so a scheduling error degrades to slow,
        never never-wakes; the cap also covers concern-driven readiness, which crosses up
        only via events and otherwise decays down)."""
        deadlines = [max(1e-3, max_sleep)]
        for name, drive in self.drives.items():
            # Use ACTIONABLE (guard-aware) pressure so a drive that is over threshold only because
            # of in-flight (guarded) work isn't treated as instantly-ready — that would return
            # cd_left≈0 and spin the event loop every ms until the guard expires. With guarded
            # pressure excluded such a drive falls to the rising/flat branch and the max_sleep cap
            # (≥ how long until the acting timeout releases the guard) bounds the wait.
            total = self._fire_pressure(name, drive)
            thr = drive.params.threshold
            cd_left = max(0.0, drive.params.cooldown - (now - drive.last_triggered))
            if total >= thr:
                deadlines.append(cd_left)             # ready once cooldown clears
            else:
                net = drive.passive_rate - drive.params.decay_rate
                if net > 0.0:                          # diffuse rising toward threshold
                    # Cross against TOTAL (diffuse + concern aggregate), not diffuse alone,
                    # so concern pressure doesn't make us oversleep. Concerns only decay
                    # down, so using current total under-estimates the time (safe: an early
                    # wake just re-evaluates), never over-estimates it.
                    t_cross = (thr - total) / net
                    deadlines.append(max(t_cross, cd_left))
                # else decaying/flat below threshold → won't self-cross → skip
        return max(0.0, min(deadlines))

    def _request_wake(self) -> None:
        """Wake the event-mode loop after a pressure mutation so it re-evaluates and
        reschedules — the design's 'never miss a wake'. No-op in timer mode."""
        if self._wake_mode == "event":
            self._pressure_event.set()

    async def wait_next(self, max_sleep: float = 300.0) -> None:
        """Event-mode: sleep until the next projected deadline (call after a settle /
        evaluate) or until a pressure event wakes us early; then clear the wake flag."""
        timeout = self.next_deadline(self._clock(), max_sleep=max_sleep)
        try:
            await asyncio.wait_for(self._pressure_event.wait(), timeout=max(1e-3, timeout))
        except asyncio.TimeoutError:
            pass
        self._pressure_event.clear()
