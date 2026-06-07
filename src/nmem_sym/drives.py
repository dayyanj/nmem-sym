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
import time
from dataclasses import dataclass, field
from typing import Callable, Awaitable, Optional, Any

from nmem_sym import config
from nmem_sym.viz_events import viz_emit

log = logging.getLogger(__name__)


# ── Configuration ────────────────────────────────────────────

DRIVES_ENABLED = config.DRIVES_ENABLED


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

    def satisfy(self):
        """Reduce pressure after successful action."""
        self.pressure = max(0.0, self.pressure - self.params.satisfaction)
        self.last_triggered = time.monotonic()
        self.times_triggered += 1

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

EVENT_PRESSURE_MAP: dict[str, list[tuple[str, float]]] = {
    # --- nmem-sym events ---

    # New knowledge reduces novelty hunger, slightly increases coherence need
    'extraction.triple': [
        ('novelty', -0.05),      # new info arrived
        ('coherence', 0.02),     # more nodes = more potential inconsistency
    ],

    # Activation success reduces competence pressure
    'activation.complete': [
        ('competence', -0.03),   # search worked
    ],

    # Plasticity events signal healthy adaptation
    'plasticity.ltp': [
        ('coherence', -0.02),    # edges strengthened = more consistent
    ],
    'plasticity.ltd': [
        ('coherence', 0.01),     # edges weakened = some cleanup needed
    ],
    'plasticity.hebbian': [
        ('novelty', -0.03),      # new shortcut = structural learning
        ('coherence', -0.01),
    ],

    # Dreamstate completion strongly satisfies coherence + novelty
    'dreamstate.complete': [
        ('coherence', -0.4),     # major consolidation done
        ('novelty', -0.2),       # explored during dreamstate
        ('uncertainty', -0.15),  # hypotheses generated/tested
    ],

    # Hypothesis events increase uncertainty pressure
    'dreamstate.hypothesis': [
        ('uncertainty', 0.08),   # new speculation to verify
    ],

    # 0.6.0 Stage B — closed-loop transitions
    'hypothesis.confirmed': [
        ('uncertainty', -0.15),  # belief solidified — one less open question
        ('competence',  -0.1),   # successful inference is a competence signal
        ('coherence',   -0.05),  # graph state now consistent with the claim
    ],
    'hypothesis.disputed': [
        ('uncertainty', 0.1),    # the refutation generates fresh questions
        ('coherence',   0.15),   # the graph was wrong — needs reconciliation
        ('novelty',     -0.05),  # learning happened, even if disconfirming
    ],

    # Curiosity signals partially satisfy novelty
    'bridge.curiosity': [
        ('novelty', -0.05),
        ('uncertainty', 0.03),   # curiosity creates new questions
    ],

    # --- nmem events ---

    # Journal entries = new experience, reduces novelty hunger
    'journal.added': [
        ('novelty', -0.02),
    ],

    # LTM saves = knowledge consolidated
    'ltm.saved': [
        ('novelty', -0.03),
        ('competence', -0.01),
    ],

    # Promotion = memory maturation
    'consolidation.promoted': [
        ('coherence', -0.02),
        ('novelty', -0.01),
    ],

    # Search with results = competence maintained
    'search.executed': [
        # Note: pressure adjustment depends on result_count (handled in on_event)
    ],

    # --- Self-model events ---

    'self_model.capability_discovered': [
        ('competence', -0.1),    # satisfied: I know what I'm good at
    ],
    'self_model.limitation_discovered': [
        ('competence', 0.2),     # pressured: I found a weakness
    ],
    'self_model.capability_degraded': [
        ('competence', 0.15),    # pressured: I'm getting worse at something
        ('coherence', 0.1),      # inconsistency between old and new self-knowledge
    ],
    'self_model.coverage_gap': [
        ('novelty', 0.1),        # explore: I have sparse knowledge here
    ],

    # --- Schema induction events ---

    'schema.promoted': [
        ('coherence', -0.1),     # structural pattern discovered
        ('novelty', -0.05),      # new abstract knowledge
    ],
    'schema.gap_found': [
        ('uncertainty', 0.05),   # incomplete pattern needs investigation
        ('coherence', 0.03),     # structural hole
    ],

    # --- Analogy events ---

    'analogy.found': [
        ('novelty', -0.1),       # cross-domain insight
        ('coherence', -0.05),    # structural consistency across regions
    ],

    # --- Sensory bridge events ---

    'bridge.sensory_grounded': [
        ('integration', -0.15),  # cross-system link established
        ('uncertainty', -0.05),
    ],
    'bridge.grounding_revoked': [
        ('integration', 0.1),    # link broken, need to re-establish
        ('uncertainty', 0.08),
    ],
    'bridge.grounding_confirmed': [
        ('uncertainty', -0.05),
    ],

    # --- Sensory events ---
    'sensory.observation': [
        ('novelty', -0.01),
    ],
    'sensory.promoted': [
        ('integration', 0.02),   # new sensory concept needs grounding
    ],
    'sensory.grounded': [
        ('integration', -0.1),
    ],

    # --- Procedural memory events ---

    'procedure.compiled': [
        ('competence', -0.15),   # learned a new skill
        ('coherence', -0.05),    # reasoning pattern formalized
    ],
    'procedure.applied': [
        ('competence', -0.1),    # successfully used a procedure
    ],
    'procedure.failed': [
        ('competence', 0.1),     # procedure didn't work
        ('uncertainty', 0.05),
    ],
    'procedure.myelinated': [
        ('competence', -0.2),    # highly reliable procedure
    ],
    'procedure.coverage_gap': [
        ('novelty', 0.15),       # explore: causal-rich area with no procedures
        ('competence', 0.1),     # pressured: should know how to act here
    ],

    # --- Temporal awareness events ---

    'temporal.silence': [
        ('novelty', 0.2),        # unusual quiet — something may have changed
        ('uncertainty', 0.1),    # lack of information flow
    ],
    'temporal.silence_ended': [
        ('novelty', -0.1),       # events resumed — relief
    ],
    'temporal.prediction_overdue': [
        ('uncertainty', 0.15),   # expected outcome hasn't materialized
        ('coherence', 0.05),     # prediction/reality mismatch
    ],
    'temporal.knowledge_stale': [
        ('coherence', 0.1),      # well-grounded knowledge not verified recently
        ('novelty', 0.05),       # should re-explore these regions
    ],
    'temporal.processing_backlog': [
        ('competence', 0.1),     # falling behind on integration
    ],

    # --- Goal-directed reasoning events ---

    'goal.created': [
        ('uncertainty', -0.05),  # direction established
    ],
    'goal.achieved': [
        ('competence', -0.2),    # major accomplishment
        ('coherence', -0.1),
    ],
    'goal.impasse': [
        ('competence', 0.15),    # stuck — need capability improvement
        ('novelty', 0.1),        # explore to find solution
    ],
    'goal.abandoned': [
        ('uncertainty', -0.05),  # accepted limitation, reduced pressure
    ],

    # ── Communication events (from nmem-sym-sensor, when enabled) ──
    'recognition.known_object': [
        ('communication', 0.1),     # "I know what this is, I want to say it"
    ],
    'communication.success': [
        ('communication', -0.3),    # satisfaction from being understood
    ],
    'communication.failure': [
        ('communication', 0.1),     # frustration, need to improve
        ('competence', 0.1),        # competence pressure from failure
    ],
    'grounding.new': [
        ('communication', 0.05),    # new word learned, want to use it
    ],
}

# Passive pressure accumulators — these grow over TIME not events.
# Applied every tick to simulate natural drives.
PASSIVE_PRESSURES: dict[str, float] = {
    'novelty': 0.002,       # always slightly hungry for new info
    'coherence': 0.001,     # entropy slowly increases
    'uncertainty': 0.001,   # speculations accumulate
    'integration': 0.0005,  # cross-system gaps slowly noticed
    'competence': 0.0005,   # slight anxiety about readiness
    'communication': 0.001, # natural desire to communicate (only active if drive exists)
}


# ── Drive → action mapping ───────────────────────────────────

# When a drive's pressure exceeds its threshold, what action should the system take?
DRIVE_ACTIONS: dict[str, str] = {
    'coherence': 'dreamstate',       # consolidate, resolve contradictions
    'novelty': 'explore',            # seek new information, activate unexplored regions
    'uncertainty': 'verify',         # ground speculative hypotheses, rechallenge
    'competence': 'extract',         # extract more triples from unprocessed LTM
    'integration': 'ground_sensory', # ground sensory clusters to symbol nodes
    'communication': 'communicate',  # produce speech about known concepts
}


# ── The accumulator ──────────────────────────────────────────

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
        self.drives: dict[str, Drive] = {
            'coherence': Drive('coherence', params=defaults.get('coherence', DriveParams(
                threshold=0.8, decay_rate=0.003, satisfaction=0.5, cooldown=60,
            ))),
            'novelty': Drive('novelty', params=defaults.get('novelty', DriveParams(
                threshold=0.7, decay_rate=0.004, satisfaction=0.4, cooldown=45,
            ))),
            'uncertainty': Drive('uncertainty', params=defaults.get('uncertainty', DriveParams(
                threshold=0.9, decay_rate=0.003, satisfaction=0.5, cooldown=90,
            ))),
            'competence': Drive('competence', params=defaults.get('competence', DriveParams(
                threshold=1.0, decay_rate=0.002, satisfaction=0.4, cooldown=60,
            ))),
            'integration': Drive('integration', params=defaults.get('integration', DriveParams(
                threshold=0.8, decay_rate=0.002, satisfaction=0.5, cooldown=120,
            ))),
        }

        # Communication drive: only added when nmem-sym-sensor is connected
        # and has a vocal tract. Disabled by default — the drive is inert
        # without a handler, but we avoid polluting the drive system when
        # the sensory system isn't present.
        from nmem_sym import config as _sym_cfg
        if _sym_cfg.COMMUNICATION_DRIVE_ENABLED:
            self.drives['communication'] = Drive('communication', params=defaults.get(
                'communication', DriveParams(
                    threshold=0.8, decay_rate=0.002, satisfaction=0.4, cooldown=30,
                ),
            ))

        self._intent_handlers: list[Callable[[Intent], Awaitable[None]]] = []
        self._tick_handlers: list[Callable[[dict[str, dict]], None]] = []
        self._tick_count: int = 0
        self._last_viz_emit: float = 0.0
        self._running = False

    # ── Event ingestion ───────────────────────────────────

    def on_event(self, event: dict):
        """Process an incoming event and adjust drive pressures.

        This is the primary input. Call for every nmem/nmem-sym/sensory event.
        """
        event_type = event.get('type', '')
        data = event.get('data', {})

        # Apply fixed pressure mappings
        adjustments = EVENT_PRESSURE_MAP.get(event_type, [])
        for drive_name, delta in adjustments:
            drive = self.drives.get(drive_name)
            if drive:
                drive.accumulate(delta)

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

        drive.accumulate(amount)
        log.info("External pressure injected: %s += %.2f (%s). Now: %.3f / %.3f",
                drive_name, amount, reason or "no reason",
                drive.pressure, drive.params.threshold)

    # ── Tick (called periodically) ────────────────────────

    async def tick(self, dt: float) -> list[Intent]:
        """Advance all drives by dt seconds. Returns intents for any drives that fired.

        Call this from your main loop (e.g., every 1-5 seconds).
        """
        intents: list[Intent] = []

        # Apply passive pressure accumulation + decay
        for name, drive in self.drives.items():
            passive = PASSIVE_PRESSURES.get(name, 0)
            if passive > 0:
                drive.accumulate(passive * dt)
            drive.decay(dt)

        # Check which drives are ready to fire
        ready_drives = [(name, drive) for name, drive in self.drives.items() if drive.ready]

        if ready_drives:
            # Arbiter: highest pressure wins (winner-take-all)
            ready_drives.sort(key=lambda x: x[1].pressure, reverse=True)
            winner_name, winner_drive = ready_drives[0]

            action = DRIVE_ACTIONS.get(winner_name, 'dreamstate')
            intent = Intent(
                drive_name=winner_name,
                action=action,
                pressure=winner_drive.pressure,
                context={
                    'competing_drives': {
                        n: round(d.pressure, 3) for n, d in self.drives.items()
                        if d.pressure > 0
                    },
                },
            )

            intents.append(intent)
            winner_drive.satisfy()

            log.info(
                "Drive '%s' fired → action '%s' (pressure was %.3f, %d competing)",
                winner_name, action, intent.pressure,
                len(ready_drives) - 1,
            )

            # Emit viz event
            await viz_emit('drive.fired', {
                'drive': winner_name,
                'action': action,
                'pressure': round(intent.pressure, 3),
                'all_drives': {n: round(d.pressure, 3) for n, d in self.drives.items()},
            })

            # Notify registered handlers
            for handler in self._intent_handlers:
                try:
                    await handler(intent)
                except Exception:
                    log.warning("Intent handler failed for %s/%s",
                               winner_name, action, exc_info=True)

        # Periodic viz emit (every 5s) so the brain display shows drive state
        now = time.monotonic()
        if now - self._last_viz_emit >= 5.0:
            self._last_viz_emit = now
            await viz_emit('drive.state', {
                'drives': {n: d.to_dict() for n, d in self.drives.items()},
            })

        # Tick handlers — notify observers of drive state (every 10th tick)
        self._tick_count += 1
        if self._tick_count % 10 == 0 and self._tick_handlers:
            tick_state = {n: d.to_dict() for n, d in self.drives.items()}
            fired_drive = ready_drives[0][0] if ready_drives else None
            for handler in self._tick_handlers:
                try:
                    handler(tick_state, fired_drive)
                except Exception:
                    pass  # tick handlers are non-critical

        return intents

    # ── Intent handler registration ───────────────────────

    def on_intent(self, handler: Callable[[Intent], Awaitable[None]]):
        """Register a handler called when any drive fires an intent.

        The handler receives an Intent object and should perform the action.
        Multiple handlers can be registered. Idempotent — same handler
        added only once.
        """
        if handler not in self._intent_handlers:
            self._intent_handlers.append(handler)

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

        This replaces all scheduled triggers. The loop ticks every `interval`
        seconds, checking drive pressures and emitting intents.

        Call this as an asyncio.create_task() alongside your main application.
        """
        self._running = True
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
        log.info("Drive accumulator stopped")

    # ── State inspection ──────────────────────────────────

    def state(self) -> dict:
        """Return current drive state for debugging / API."""
        return {
            name: drive.to_dict()
            for name, drive in self.drives.items()
        }

    def dominant_drive(self) -> tuple[str, float]:
        """Return the name and pressure of the currently dominant drive."""
        best = max(self.drives.items(), key=lambda x: x[1].pressure)
        return best[0], best[1].pressure
