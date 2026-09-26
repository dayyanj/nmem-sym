"""Drive registry — the single self-contained declaration of each drive's loop.

Phase 0 (Foundational, see `_design/drives-phase0-plan.md`) converts the scattered
"collision surface" (§9.0: `EVENT_PRESSURE_MAP`, `DRIVE_ACTIONS`, `PASSIVE_PRESSURES`,
`HOST_ACTUATED_ACTIONS`, `CONCERN_KIND_RELIEF`, `DRIVE_DEFAULT_RELIEF`, … edited by *every*
drive) into one `DriveSpec` per drive, so a Phase-1 per-drive session touches its spec, not
five shared dicts.

**Adoption is two-stage to keep the refactor byte-identical:**

* **Stage A (this module today):** the registry declares each drive's *scalar/routing* metadata
  (relief + legacy action, host-actuation, whether the action reaches the LLM generation seam,
  its setpoint resolver, the config flag that gates its construction, its per-concern-kind relief
  routing, and its `DriveParams` kwargs). It is a **leaf** — it imports nothing from `drives.py`
  or `relief.py`, so there is no import cycle. The generator functions here rebuild the *simple*
  shared maps *from* the specs; a test (`tests/test_drive_registry.py`) asserts those rebuilt maps
  equal today's hand-written literals, and cross-checks the declared params against the live
  `DriveAccumulator`. As of step 3, `drives._arbitration_cap` consumes `setpoint_for` (the only
  downstream consumer so far — a byte-identical re-expression of the old novelty special-case);
  the event/concern maps are still the literals in `drives.py` until Stage B.

* **Stage B (Phase-0 step 5):** the event→pressure / concern data moves *into* the specs, the
  maps are generated from the registry, and `drives.py`/`relief.py` flip to the generated names
  (with `drive_registry` as the leaf they import). The equivalence + behavioural tests are the
  gate for that flip.

Keeping this module a leaf in Stage A is deliberate: Stage B needs `drives.py` to import *from*
here, so nothing here may import *from* `drives.py`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

from nmem_sym import config


# ── Setpoint resolver (§7.3a / Phase-0 step 3) ───────────────────────────────
# A drive's arbitration setpoint is resolved LIVE (each call), not frozen at registry build,
# so novelty keeps reading `config.settings` on every `_arbitration_cap` call exactly as today
# (tests flip `novelty_concern_cap` at runtime). `None` (no resolver, or resolver returns None)
# means "no cap" — the drive is bounded only by its `max_pressure`.

@dataclass(frozen=True)
class SetpointResolver:
    """Resolves a drive's arbitration setpoint live from config. `resolve(name) -> float | None`."""
    fn: Callable[[str], Optional[float]]

    def resolve(self, name: str) -> Optional[float]:
        return self.fn(name)


def _novelty_setpoint(_name: str) -> Optional[float]:
    """Novelty's live setpoint: the approach setpoint when `novelty_concern_cap` is on, else no
    cap — a verbatim re-expression of today's `_arbitration_cap` novelty special-case."""
    if config.settings.novelty_concern_cap:
        return config.settings.approach_novelty_setpoint
    return None


NOVELTY_SETPOINT = SetpointResolver(_novelty_setpoint)


def _communication_setpoint(_name: str) -> Optional[float]:
    """Communication's live arbitration setpoint (Phase-1 Communication, §7.3a / Law 3). Read from
    config on every call. communication is a HOST-ACTUATED open loop — its `communicate` handler is
    a viz-only stub (reports 0.0) and the ONLY genuine relief is the host reporting a real response
    via discharge_drive()/record_comms_response() (desire-to-communicate decision #2). With no
    in-repo discharge, an uncapped communication drive fed by external sensor events could dominate
    the arbiter on pressure it can't relieve itself; the cap (just above threshold) lets it signal
    but never dominate. Returns the raw config value; `_arbitration_cap`'s `threshold < sp <
    max_pressure` sanity gate treats a misconfigured setpoint ≥ max_pressure as uncapped."""
    return config.settings.communication_setpoint


COMMUNICATION_SETPOINT = SetpointResolver(_communication_setpoint)


def _social_setpoint(_name: str) -> Optional[float]:
    """The `social` drive's live arbitration setpoint (Companion C1, §7.3a / Law 3). Read from
    config on every call. social is the companion lane's relational drive — HOST-ACTUATED (its
    `socialize` handler is a viz-only stub reporting 0.0; genuine relief comes ONLY when the host
    reports a reciprocated response via discharge_drive, the non-instrumentality invariant) and
    constructed only when companion_mode is on. With no in-repo discharge, an uncapped social drive
    fed by the diffuse cadence clock could accumulate to max_pressure and let a loneliness spiral
    dominate the arbiter on pressure it can't relieve; the cap (just above threshold, like
    communication) lets it SIGNAL but never DOMINATE the business drives. Returns the raw config
    value; `_arbitration_cap`'s `threshold < sp < max_pressure` sanity gate treats a misconfigured
    setpoint >= max_pressure as uncapped."""
    return config.settings.social_setpoint


SOCIAL_SETPOINT = SetpointResolver(_social_setpoint)


def _competence_setpoint(_name: str) -> Optional[float]:
    """Competence's ABSOLUTE arbitration setpoint (§7.3a / Phase-1 Competence). Read live from
    config so Phase-2 balance work can tune it without a code change. Unconditional (not flag-
    gated): a weak-capability agent can mint MANY standing `capability` concerns via the §6.4
    projection, whose aggregate would otherwise pin competence's arbitration total at max_pressure
    (3.0) and let it monopolize the winner-take-all arbiter — the §7.2 gap-#1 pathology for a
    non-novelty drive. Capping the TOTAL at the setpoint keeps competence able to win when a
    capability genuinely needs work (setpoint ≫ threshold 1.0) yet OVERTAKEABLE by any drive with
    real pressure above the setpoint. Absolute, per this drive's own semantics — cross-drive
    relative tuning is Phase 2. `_arbitration_cap`'s `threshold < sp < max_pressure` sanity gate
    still applies (a misconfigured setpoint falls back to no cap)."""
    return config.settings.competence_setpoint


COMPETENCE_SETPOINT = SetpointResolver(_competence_setpoint)


def _coherence_setpoint(_name: str) -> Optional[float]:
    """Coherence's live arbitration setpoint (Phase-1 Coherence, §7.3a). Read from config on every
    call so a Phase-2 maturity schedule can retune it at runtime like novelty's. Generalises the
    former novelty-only cap to coherence — the second drive that can saturate once
    `drive_event_envelope` feeds it named-contradiction concerns (§5). `_arbitration_cap` still
    applies the `threshold < sp < max_pressure` sanity gate, so a degenerate value falls back to
    no cap."""
    return config.settings.coherence_setpoint


COHERENCE_SETPOINT = SetpointResolver(_coherence_setpoint)


def _integration_setpoint(_name: str) -> Optional[float]:
    """Integration's live arbitration cap (§7.3a / Law 3): just above its firing threshold so the
    host-actuated drive can SIGNAL (cross threshold, fire `ground_sensory`, be seen by the host)
    yet never DOMINATE arbitration on external grounding pressure it cannot in-repo relieve. Read
    live from config; the `threshold < sp < max_pressure` sanity gate in `_arbitration_cap` still
    applies, so setting `integration_setpoint >= max_pressure` restores the legacy uncapped drive
    (mirrors novelty's `approach_novelty_setpoint >= max` disable)."""
    return config.settings.integration_setpoint


INTEGRATION_SETPOINT = SetpointResolver(_integration_setpoint)


def _uncertainty_setpoint(_name: str) -> Optional[float]:
    """Uncertainty's live arbitration setpoint (Phase-1 Uncertainty, §7.3a). Read from config on
    every call so a Phase-2 maturity schedule can retune it like novelty. Caps uncertainty once the
    speculation-backlog intake converts the standing hypothesis reservoir into many targeted
    concerns — otherwise a backlog flood could re-pin its aggregate at max_pressure (§7.2 gap #1).
    `_arbitration_cap` still applies the `threshold < sp < max_pressure` sanity gate, so a degenerate
    value falls back to no cap."""
    return config.settings.uncertainty_setpoint


UNCERTAINTY_SETPOINT = SetpointResolver(_uncertainty_setpoint)


def _maintain_setpoint(_name: str) -> Optional[float]:
    """A8 maintain's live arbitration setpoint (§7.3a). Read from config on every call. maintain's
    intake is the §A8 projection over `capability_registry.availability`, which mints ONE standing
    concern per unavailable actuator — so a single host event (a deploy, an expired credential, a
    degraded upstream) can mint many at once and pin its aggregate at max_pressure, starving every
    other drive. The cap keeps it able to WIN when the agent's option set has genuinely shrunk, yet
    always overtakeable by a drive with real pressure above the setpoint. `_arbitration_cap`'s
    `threshold < sp < max_pressure` sanity gate still applies."""
    return config.settings.maintain_setpoint


MAINTAIN_SETPOINT = SetpointResolver(_maintain_setpoint)



# ── Outcome-predicate seam (Law 1/6 / Phase-0 step 4) ────────────────────────
# The single, typed place a drive declares WHAT observable source-state transition authorizes its
# discharge — "the selector proposes; reality discharges" (Law 1), and specifically the Law-6
# split: an LLM step FEEDS (mints/updates the target), and a deterministic predicate over the
# COMMITTED state re-earns the relief. A predicate is keyed per `(drive, target_kind)` because the
# discharge condition differs by target (hypothesis→grounded/refuted, prediction→resolved,
# capability→success-rate-up, …).
#
# PHASE-0/0.5 CONTRACT: the seam is WIRED into dispatch — the accumulator consults
# `authorize_discharge` at the single point it finalizes outcome_strength (drives.py tick() and
# discharge()) — but every spec's `outcome_predicates` is EMPTY, so `authorize_discharge` returns
# the handler-reported strength verbatim and runtime is byte-identical. A Phase-1 per-drive session
# enables its predicate by adding an entry to ITS OWN spec's `outcome_predicates`; it never edits
# the dispatch/settlement code, so the sessions can't collide there (the reason Phase 0.5 wired the
# consult point once, up front). The identity predicate below documents the meaning of "no
# predicate registered": authorize exactly the strength the handler reported.
#
# Two de-facto predicates exist in the codebase. As Phase-1 per-drive sessions land, each is homed
# in its spec's `outcome_predicates` (the pure re-gate) while the LIVE-state verdict stays in the
# handler/bridge projection (Law-6 live-state rule):
#   • competence/capability — the §6.4 contract PROJECTION discharges (authorized resolve) only
#     when self_capability_stats.mean_task_success recovers above threshold (a verified source
#     transition, not a handler boolean). See config.drives_contract_competence. NOT yet homed
#     (Competence Phase-1 session).
#   • recall/recall_query   — HOMED (Recall Phase-1, the reference loop): the pure seam predicate
#     `RECALL_SURFACE_PREDICATE` re-gates to full-discharge-only-on-a-complete-surface; the live
#     ≥1-memory verdict is verified in bridge._do_recall (request_surface_receipt.result_count) and
#     a no-match is honest-0 + R4 backoff. resolve_on_action → resolve(authorized=True) settles it.

@dataclass(frozen=True)
class OutcomePredicate:
    """Deterministic discharge authority for a `(drive, target_kind)`.

    `fn(reported, **ctx) -> float`: given the handler-`reported` strength and any committed-state
    context a Phase-1 session chooses to pass (before/after source snapshot, concern, …), return
    the AUTHORIZED outcome_strength. `evaluate` clamps to [0,1]. Frozen/pure — no I/O in the seam
    itself; a predicate that needs to read committed state is handed that state via `ctx`.
    """
    fn: Callable[..., float]
    description: str = ""

    def evaluate(self, *, reported: float, **ctx) -> float:
        """Authorized outcome_strength in [0,1]. A non-finite predicate result (NaN/±inf — which
        `max(0,min(1,x))` would silently pass through as 1.0, a false FULL discharge) is treated as
        0.0 (ran, authorized nothing) — matching `drives._coerce_outcome_strength` (codex)."""
        try:
            value = float(self.fn(reported=reported, **ctx))
        except (TypeError, ValueError):
            return 0.0
        if not math.isfinite(value):
            return 0.0
        return max(0.0, min(1.0, value))


# The documented meaning of "no predicate registered": authorize exactly what the handler
# reported (today's behaviour). Phase-0 dispatch never calls this — it is the semantic default the
# seam falls back to and the reference a Phase-1 predicate is compared against.
IDENTITY_PREDICATE = OutcomePredicate(
    fn=lambda *, reported, **_ctx: reported,
    description="identity — authorize the handler-reported strength unchanged (Phase-0 default)",
)


# ── Integration: a grounding discharge needs a concrete groundable target (Law 1/2) ──
# `integration` is host-actuated on the discharge side: `ground_sensory` is a 0.0 stub (bridge
# does no grounding), and the ONLY real relief is the host reporting genuine grounding work via
# `bridge.discharge_drive()` (or the resolving events `bridge.grounding_confirmed` / `sensory.
# grounded` clearing the concern directly). The genuine source-state transition — "is the cluster
# actually grounded now?" — lives in the sensory DB (I/O), so per the task it is observed on the
# FEED side by `integration.SensoryGroundingReconciler`, NOT re-checked in this pure seam.
#
# What the seam DOES enforce, purely, is Law 2's eligible-target contract: a grounding discharge is
# authorized only when the settling concern names a concrete groundable object (a truthy
# `cluster_id` in its `target_ref`). A `link` / `sensory_cluster` concern minted from a real event
# always carries that ref (its ConcernSpec ref_keys are `("cluster_id",)`), so this is byte-
# identical for every genuine discharge; it structurally forbids a phantom full-discharge of a
# malformed / target-less integration pressure (an open-loop defect, Law 3) even if a future host
# over-reports. Pure (no I/O) — it reads only the already-available `concern`.
def _authorize_grounding(*, reported, concern=None, **_ctx) -> float:
    if concern is None:
        return 0.0
    ref = getattr(concern, "target_ref", None) or {}
    return reported if ref.get("cluster_id") else 0.0


GROUNDING_TARGET_PREDICATE = OutcomePredicate(
    fn=_authorize_grounding,
    description="integration grounding discharge is authorized only for a concern naming a concrete "
                "groundable cluster (truthy target_ref['cluster_id']); else 0.0 (Law 1/2). The "
                "verified 'is it grounded now' transition is observed on the feed side by the "
                "sensory reconciler, not in this pure seam.",
)


def _grounding_verdict(*, reported: float, **_ctx) -> float:
    """Phase-1 Uncertainty (Law 1/6) — discharge is authorized ONLY by a committed grounding verdict.

    The `verify` handler is a bridge PROJECTION (competence §6.4 pattern): it reads committed DB
    state and reports 1.0 iff its target reached a deterministic terminal transition — a prediction
    resolved (confirmed/refuted/expired), or a speculative hypothesis grounded/disputed — and 0.0
    otherwise (grounding ran, nothing committed). It may also FEED via LLM abduction (generate
    candidate explanations); that generation is never itself a source-state change (Law 6).

    This pure seam RE-GATES that already-available signal into a BINARY verdict: a genuine terminal
    transition (`reported ≥ 1.0`) authorizes full discharge; ANYTHING less — a partial float, or a
    stray non-verdict completion that some future handler edit might report — is floored to 0.0.
    Uncertainty has no legitimate partial discharge (a single target either grounded or it did not),
    so this structurally forbids a generation-driven partial phantom from ever quieting the drive."""
    return 1.0 if reported >= 1.0 else 0.0


GROUNDING_VERDICT_PREDICATE = OutcomePredicate(
    fn=_grounding_verdict,
    description="uncertainty — authorize discharge only on a committed grounding verdict "
                "(prediction resolved / hypothesis grounded|disputed); generation never discharges (Law 6)",
)


# ── Recall: discharge only on a genuine COMPLETE surface (Law 1, the reference loop) ──
# Recall is the reference closed loop (§5): its genuine discharge condition — did nmem surface ≥1
# relevant MEMORY row? — requires LIVE nmem state (the typed `request_surface_receipt.result_count`),
# so per the Law-6/live-state rule that verdict is computed in the HANDLER (`bridge._do_recall`, the
# bridge-projection pattern), NOT in this pure seam: the handler reports 1.0 on a genuine surface and
# 0.0 on a no_match / no-op (which then accrues the R4 backoff ledger + suspends the query). This
# seam predicate is the pure re-gate the per-drive template asks for — the single declarative
# statement, homed in the registry, of recall's discharge invariant: recall is BINARY, so only a
# full surface (reported ≥ 1.0) authorizes discharge and anything less authorizes 0.0 (the concern
# persists; R4 decides when to retry). No partial/proxy credit can ever slip through, even if a
# future path reports a fractional strength for recall. Pure (no I/O); byte-identical today because
# recall's reported strength is already exactly {0.0, 1.0}. This is the template other drives copy
# for "the pure re-gate lives in the seam; the live-state verification lives in the handler."
def _recall_surface_authority(*, reported, **_ctx) -> float:
    return 1.0 if reported >= 1.0 else 0.0


RECALL_SURFACE_PREDICATE = OutcomePredicate(
    fn=_recall_surface_authority,
    description="recall/recall_query — full discharge ONLY on a genuine complete surface "
                "(reported≥1.0); no partial/proxy credit. The live ≥1-memory verdict is verified in "
                "bridge._do_recall (request_surface_receipt.result_count); a no_match is honest-0 + "
                "R4 backoff.",
)


# ── Competence: capability discharge is a FEED, never earned by the action (Law 6) ──
# The competence loop's relief actions BOTH reach a generation/remedy seam: `extract` runs the vLLM
# triple extractor (always), `improve_capability` delegates to the LLM-backed remedy arm. Per Law 6
# an LLM completion is never an observable source-state change, so NEITHER may discharge on its own
# strength — they FEED. A `capability` concern discharges ONLY when the §6.4 bridge PROJECTION
# verifies mean_task_success recovered above threshold and issues an authorized resolve (a VERIFIED
# source transition, I1) — that path lives in the bridge (it needs live DB state) and bypasses this
# seam entirely. So the seam's job here is the pure re-gate the task calls for: clamp ANY
# action-reported capability strength to 0.0, structurally guaranteeing the feed can never phantom-
# discharge even if a future handler/host reports non-zero. Pure (no I/O); the live-state verdict
# stays in the projection, not here (competence §6.4). Redundant-by-design with the handlers'
# hardcoded 0.0 — defense in depth, and the single declarative statement of the invariant.
def _competence_capability_feed_only(*, reported, **_ctx) -> float:
    return 0.0


def _maintain_availability_feed_only(*, reported, **_ctx) -> float:
    return 0.0


MAINTAIN_AVAILABILITY_PREDICATE = OutcomePredicate(
    fn=_maintain_availability_feed_only,
    description="A8: availability discharge is re-earned ONLY by the maintain projection's verified "
                "return to availability='available'; `restore_capability` is deferred-outward (it "
                "asks remedy for a workaround) and never discharges on its own strength (Law 6). "
                "Mirrors the competence feed-only belt — the pure seam structurally forbids a "
                "phantom discharge even if a future handler reported non-zero.",
)


COMPETENCE_CAPABILITY_PREDICATE = OutcomePredicate(
    fn=_competence_capability_feed_only,
    description="capability discharge is re-earned only by the §6.4 projection's verified-recovery "
                "authorized-resolve; the feed actions (extract / improve_capability) never "
                "discharge on their own strength (Law 6)",
)


# ── Backoff policy handle (Law 5 / Phase-0 step 6) ───────────────────────────
# The negative-result ledger (`drive_backoff.py`) is ALREADY generalized to any
# `(owner, drive, action, target_kind, target_fingerprint)` and is used today by recall (§10/R4)
# and competence (§6.4). This is a thin, declarative HANDLE that lets a spec name its Law-5 policy
# (the config knobs its existing bridge calls use) so the policy is visible in one place. Phase 0
# only DECLARES it — recall/competence keep their exact current `drive_backoff` calls; nothing
# reads this handle yet (a Phase-1 session may route its calls through it).

@dataclass(frozen=True)
class BackoffPolicy:
    """Names a drive's backoff config over the shared `drive_backoff` ledger (Law 5)."""
    action: str                     # the relief action whose no-match accrues backoff
    base_seconds_setting: str       # config attr → base delay seconds
    cap_seconds_setting: str        # config attr → cap seconds
    flag: str                       # config attr → the contract flag gating it

    def base_seconds(self) -> int:
        return int(getattr(config.settings, self.base_seconds_setting))

    def cap_seconds(self) -> int:
        return int(getattr(config.settings, self.cap_seconds_setting))

    def enabled(self) -> bool:
        return bool(getattr(config.settings, self.flag))


# ── Intake schema: ConcernSpec (relocated leaf) + EventFeed (Stage B) ─────────
# `ConcernSpec` lives here (the leaf) rather than in drives.py so the registry can BUILD
# `EVENT_CONCERN_MAP` without importing drives (which would be a cycle once drives imports the
# generated maps). `drives.py` re-exports it, so `from nmem_sym.drives import ConcernSpec` still
# works. Fields identical to the former drives.py definition.

@dataclass(frozen=True)
class ConcernSpec:
    drive: str
    target_kind: str
    amount: float
    ref_keys: tuple[str, ...]           # data keys required to identify the target
    label_keys: tuple[str, ...] = ()    # data keys used to phrase the description


@dataclass(frozen=True)
class EventFeed:
    """One drive's contribution from one event — its slice of the scattered event maps (§9.0).

    A single event may feed several drives (each declares its own EventFeed), which is how the
    per-drive spec replaces the shared `EVENT_PRESSURE_MAP`/`EVENT_CONCERN_MAP`/… dicts. The maps
    are regenerated by inverting all specs' feeds (see the build_* functions).
    """
    event: str
    delta: Optional[float] = None       # diffuse EVENT_PRESSURE_MAP contribution; None ⇒ no diffuse
                                        # row (a concern-only or resolve-only feed)
    concern: Optional[ConcernSpec] = None            # → EVENT_CONCERN_MAP (this event mints it)
    resolves: Optional[tuple[str, tuple[str, ...]]] = None  # (target_kind, ref_keys) →
                                        # EVENT_CONCERN_RESOLVE (this event resolves it for s.name)
    dampable: bool = False              # → DAMPABLE_EVENTS (Loop 2e/2f perception-time damping)


# ── Spec schema ──────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class DriveSpec:
    name: str
    params_kwargs: dict          # DriveParams(**this) — kept as kwargs so this module imports no
                                 # drives.py symbol (leaf invariant); the test builds DriveParams.
    passive_rate: float = 0.0    # → PASSIVE_PRESSURES (omitted from the map when 0.0)
    relief_action: str = "defer"   # → DRIVE_DEFAULT_RELIEF (the live relief-engine diffuse action)
    legacy_action: str = "dreamstate"  # → DRIVE_ACTIONS (engine-off legacy map)
    host_actuated: bool = False  # → HOST_ACTUATED_ACTIONS (via relief_action)
    llm_feed_action: bool = False  # the relief_action reaches the vLLM generation seam (Law-6
                                 # metadata; the guard VALIDATES this behaviourally, never trusts
                                 # it alone — codex P1).
    has_outcome_predicate: bool = False  # a deterministic predicate re-earns discharge after the
                                 # LLM feed (Law 6). Stage-A documentation of the two existing
                                 # de-facto predicates; the seam itself lands in step 4.
    setpoint: Optional[SetpointResolver] = None  # None ⇒ no cap (§2.4)
    optional_flag: Optional[str] = None  # config attr gating construction; None ⇒ always built
    kind_relief: dict[str, str] = field(default_factory=dict)  # concern target_kind → action
                                 # (this drive's slice of the global CONCERN_KIND_RELIEF)
    outcome_predicates: dict[str, "OutcomePredicate"] = field(default_factory=dict)  # (Law 1/6)
                                 # target_kind → deterministic discharge authority. EMPTY in
                                 # Phase 0 (seam not wired); each Phase-1 session fills its own.
    feeds: tuple[EventFeed, ...] = ()  # this drive's event→delta / concern-mint / resolve rows —
                                 # its slice of the shared event maps, inverted by the build_*
                                 # generators (Stage B). Recall/guilt have none (event-free intake).
    backoff: Optional["BackoffPolicy"] = None  # Law-5 negative-result policy over drive_backoff;
                                 # declarative in Phase 0 (recall/competence keep their bridge calls).


# ── Per-drive feeds (Stage B) ─────────────────────────────────────────────────
# Each drive's slice of the former EVENT_PRESSURE_MAP / EVENT_CONCERN_MAP / EVENT_CONCERN_RESOLVE
# / DAMPABLE_EVENTS. Transcribed from those literals; the build_* generators invert them back and
# the equivalence tests assert the round-trip is exact. A concern-only event (extraction.
# contradiction) has delta=None; an event that both diffuses AND mints (hypothesis.disputed) has
# both. `dampable` attaches to the concern-minting (coherence) feed.

_COHERENCE_FEEDS = (
    EventFeed("extraction.triple", delta=0.02),
    EventFeed("plasticity.ltp", delta=-0.02),
    EventFeed("plasticity.ltd", delta=0.01),
    EventFeed("plasticity.hebbian", delta=-0.01),
    EventFeed("dreamstate.complete", delta=-0.4),
    EventFeed("hypothesis.confirmed", delta=-0.05,
              resolves=("hypothesis", ("hypothesis_id",))),
    EventFeed("hypothesis.disputed", delta=0.15, dampable=True,
              concern=ConcernSpec("coherence", "hypothesis", 0.15, ("hypothesis_id",), ("description",))),
    EventFeed("extraction.contradiction", dampable=True,
              concern=ConcernSpec("coherence", "edge_pair", 0.15, ("existing_edge_id",),
                                  ("subject_label", "object_label"))),
    EventFeed("consolidation.promoted", delta=-0.02),
    EventFeed("self_model.capability_degraded", delta=0.1),
    EventFeed("schema.promoted", delta=-0.1),
    EventFeed("schema.gap_found", delta=0.03),
    EventFeed("analogy.found", delta=-0.05),
    EventFeed("procedure.compiled", delta=-0.05),
    EventFeed("temporal.prediction_overdue", delta=0.05),
    EventFeed("temporal.knowledge_stale", delta=0.1),
    EventFeed("goal.achieved", delta=-0.1),
)

_NOVELTY_FEEDS = (
    EventFeed("extraction.triple", delta=-0.05),
    EventFeed("plasticity.hebbian", delta=-0.03),
    EventFeed("dreamstate.complete", delta=-0.2),
    EventFeed("hypothesis.disputed", delta=-0.05),
    EventFeed("bridge.curiosity", delta=-0.05),
    EventFeed("journal.added", delta=-0.02),
    EventFeed("ltm.saved", delta=-0.03),
    EventFeed("consolidation.promoted", delta=-0.01),
    EventFeed("self_model.coverage_gap", delta=0.1,
              concern=ConcernSpec("novelty", "region", 0.1, ("region",), ("region",))),
    EventFeed("schema.promoted", delta=-0.05),
    EventFeed("analogy.found", delta=-0.1),
    EventFeed("sensory.observation", delta=-0.01),
    EventFeed("procedure.coverage_gap", delta=0.15,
              concern=ConcernSpec("novelty", "region", 0.15, ("region",), ("region",))),
    EventFeed("temporal.silence", delta=0.2),
    EventFeed("temporal.silence_ended", delta=-0.1),
    # T080: knowledge_stale carries the stalest `node_type`, so mint an object-bound novelty region
    # concern (keyed on node_type) that routes to the `explore` actuator — which re-activates the
    # actual stalest NODES of that type (bridge._do_exploration) — instead of leaving the pressure
    # diffuse with nothing to act on. The positive novelty diffuse delta is withheld once it's a
    # concern (on_event double-count guard); the other drive's diffuse staleness feed is unaffected.
    EventFeed("temporal.knowledge_stale", delta=0.05,
              concern=ConcernSpec("novelty", "region", 0.1, ("node_type",), ("node_type",))),
    EventFeed("goal.impasse", delta=0.1),
)

_UNCERTAINTY_FEEDS = (
    EventFeed("dreamstate.complete", delta=-0.15),
    EventFeed("dreamstate.hypothesis", delta=0.08),
    EventFeed("hypothesis.confirmed", delta=-0.15),
    EventFeed("hypothesis.disputed", delta=0.1),
    EventFeed("bridge.curiosity", delta=0.03),
    EventFeed("schema.gap_found", delta=0.05),
    EventFeed("bridge.sensory_grounded", delta=-0.05),
    EventFeed("bridge.grounding_revoked", delta=0.08),
    EventFeed("bridge.grounding_confirmed", delta=-0.05),
    EventFeed("procedure.failed", delta=0.05),
    EventFeed("temporal.silence", delta=0.1),
    EventFeed("temporal.prediction_overdue", delta=0.15,
              concern=ConcernSpec("uncertainty", "prediction", 0.15, ("prediction_id",), ())),
    # Phase-1 intake (§8.4): the temporal speculation-backlog sweep converts the standing
    # low-confidence hypothesis reservoir into TARGETED `speculation` concerns (keyed on
    # hypothesis_id) so diffuse verify becomes targeted verify. Concern-only (delta=None) — the
    # reservoir must NOT also add un-dischargeable diffuse pressure. Minted only when
    # uncertainty_speculation_backlog is on (the sweep is the sole emitter of this event).
    EventFeed("temporal.speculation_backlog",
              concern=ConcernSpec("uncertainty", "speculation", 0.15,
                                  ("hypothesis_id",), ("description",))),
    EventFeed("goal.created", delta=-0.05),
    EventFeed("goal.abandoned", delta=-0.05),
)

_COMPETENCE_FEEDS = (
    EventFeed("activation.complete", delta=-0.03),
    EventFeed("hypothesis.confirmed", delta=-0.1),
    EventFeed("ltm.saved", delta=-0.01),
    EventFeed("self_model.capability_discovered", delta=-0.1),
    # DIFFUSE-ONLY (Phase-1 Competence D7 cleanup): these two events carry a NUDGE, not a named
    # concern. Their former `concern=ConcernSpec(..., ("capability",), ...)` declarations could
    # NEVER mint — the emitter sends a `capabilities` LIST + a `count` scalar (one event/cycle for
    # all weak capabilities), not the scalar `capability` ref-key the spec required, so
    # `_extract_ref` always returned None (drives-feed-discharge-map.md §5; config.
    # drive_event_envelope docstring). The verified, target-bound `capability` concern intake is the
    # envelope-free §6.4 bridge PROJECTION (reads self_capability_stats directly, per weak
    # capability, is_contract), which also owns the recovery discharge — so an event-minted concern
    # would be a redundant, unverifiable duplicate that false-discharges on `extract`. Removing the
    # dead declarations makes the registry honest; the diffuse deltas still fire once per cycle.
    EventFeed("self_model.limitation_discovered", delta=0.2),
    EventFeed("self_model.capability_degraded", delta=0.15),
    EventFeed("procedure.compiled", delta=-0.15),
    EventFeed("procedure.applied", delta=-0.1),
    EventFeed("procedure.failed", delta=0.1),
    EventFeed("procedure.myelinated", delta=-0.2),
    EventFeed("procedure.coverage_gap", delta=0.1),
    EventFeed("temporal.processing_backlog", delta=0.1),
    EventFeed("goal.achieved", delta=-0.2),
    EventFeed("goal.impasse", delta=0.15),
    EventFeed("communication.failure", delta=0.1),
)

_INTEGRATION_FEEDS = (
    EventFeed("bridge.sensory_grounded", delta=-0.15),
    EventFeed("bridge.grounding_revoked", delta=0.1,
              concern=ConcernSpec("integration", "link", 0.1, ("cluster_id",), ())),
    EventFeed("bridge.grounding_confirmed", resolves=("link", ("cluster_id",))),
    EventFeed("sensory.promoted", delta=0.02,
              concern=ConcernSpec("integration", "sensory_cluster", 0.02, ("cluster_id",), ())),
    EventFeed("sensory.grounded", delta=-0.1, resolves=("sensory_cluster", ("cluster_id",))),
)

_COMMUNICATION_FEEDS = (
    EventFeed("recognition.known_object", delta=0.1),
    EventFeed("communication.success", delta=-0.3),
    EventFeed("communication.failure", delta=0.1),
    EventFeed("grounding.new", delta=0.05),
)


# ── The registry ─────────────────────────────────────────────────────────────
# One spec per drive. Values mirror today's scattered literals EXACTLY (proven by the equivalence
# test). Order matches `DriveAccumulator.__init__` construction order for the always-on drives,
# then the optional drives in their construction order.

DRIVE_REGISTRY: dict[str, DriveSpec] = {
    "coherence": DriveSpec(
        name="coherence",
        params_kwargs=dict(threshold=0.8, decay_rate=0.003, satisfaction=0.5, cooldown=60),
        passive_rate=0.001,
        relief_action="reconcile",
        legacy_action="dreamstate",
        setpoint=COHERENCE_SETPOINT,      # Phase-1: cap the contradiction-concern flood (§7.2 gap #1)
        # NO outcome_predicate (deliberate — Law 6 is already satisfied): `reconcile` is
        # LLM-FREE and NON-GENERATIVE (bridge._do_reconcile), operating only on EXISTING rows. It
        # already returns an honest float — 1.0 for a decisive supersede/LTD-weaken (a verified
        # committed source-state transition), reconcile_acceptance_strength for honest acceptance,
        # 0.0 when there is nothing to reconcile — so the handler-reported strength IS the authorized
        # discharge. The seam default (identity) is correct here; adding a predicate would be a
        # redundant re-gate of an already-deterministic signal. (Contrast competence's `extract`,
        # whose LLM feed must be re-earned by a predicate.) `outcome_predicates` stays EMPTY.
        kind_relief={"hypothesis": "reconcile", "edge_pair": "reconcile"},
        feeds=_COHERENCE_FEEDS,
    ),
    "novelty": DriveSpec(
        name="novelty",
        params_kwargs=dict(threshold=0.7, decay_rate=0.004, satisfaction=0.4, cooldown=45),
        passive_rate=0.002,
        relief_action="explore",          # deterministic graph activation — no LLM generation,
        legacy_action="explore",          # so llm_feed_action stays False (Law-6 clean).
        # ABSOLUTE setpoint (§7.3a): novelty's newborn-prior cap — dominant early
        # (setpoint > threshold) but overtakeable by a drive with real pressure above it.
        # This is the ONLY drive with a cap today. Its value is the newborn prior; the
        # RELATIVE balance against the other drives (and a maturity schedule) is Phase 2,
        # deliberately NOT tuned here.
        setpoint=NOVELTY_SETPOINT,
        kind_relief={"region": "explore", "curiosity_signal": "explore"},
        # No outcome_predicates: explore's honest-0-on-no-op needs LIVE graph state
        # ("did any node actually activate?"), so it is computed in the handler
        # (bridge._do_exploration, the projection pattern) and passed through the seam
        # unchanged (identity) — the pure seam is the wrong home for a graph read.
        feeds=_NOVELTY_FEEDS,
    ),
    "uncertainty": DriveSpec(
        name="uncertainty",
        params_kwargs=dict(threshold=0.9, decay_rate=0.003, satisfaction=0.5, cooldown=90),
        passive_rate=0.001,
        relief_action="verify",
        legacy_action="verify",
        setpoint=UNCERTAINTY_SETPOINT,    # Phase-1: cap the speculation-backlog flood (§7.2 gap #1)
        llm_feed_action=True,             # abductive rechallenge can generate; BUT discharge is
        has_outcome_predicate=True,       # gated on the deterministic grounding verdict (Law-6 OK)
        # `speculation`: a low-confidence speculative hypothesis surfaced from the reservoir by the
        # backlog sweep → verify (deterministic grounding). `prediction`: an overdue prediction →
        # verify (ground it). Both route to the same handler; the target_kind selects the branch.
        kind_relief={"prediction": "verify", "speculation": "verify"},
        # Law 1/6: discharge for BOTH verify targets is authorized only by a committed grounding
        # verdict the handler surfaces (a prediction resolved / a hypothesis grounded|disputed),
        # never by the LLM abductive FEED. The pure seam re-gates the handler's already-computed
        # signal into a binary verdict (see GROUNDING_VERDICT_PREDICATE).
        outcome_predicates={
            "prediction": GROUNDING_VERDICT_PREDICATE,
            "speculation": GROUNDING_VERDICT_PREDICATE,
        },
        # Law 5: a verify that grounds nothing for its target (prediction still pending / no evidence
        # to transition a speculative hypothesis) accrues exponential backoff and suspends that
        # target's firing; a genuine verdict clears the ledger. Gated by drives_contract_uncertainty.
        backoff=BackoffPolicy("verify", "uncertainty_backoff_base_seconds",
                              "uncertainty_backoff_cap_seconds", "drives_contract_uncertainty"),
        feeds=_UNCERTAINTY_FEEDS,
    ),
    "competence": DriveSpec(
        name="competence",
        params_kwargs=dict(threshold=1.0, decay_rate=0.002, satisfaction=0.4, cooldown=60),
        passive_rate=0.0005,
        relief_action="extract",
        legacy_action="extract",
        setpoint=COMPETENCE_SETPOINT,     # Phase-1: cap the standing-capability-concern flood (§5)
        llm_feed_action=True,             # extract / improve_capability BOTH reach the LLM seam …
        has_outcome_predicate=True,       # … so they FEED; discharge is re-earned by the §6.4
                                          # projection's verified mean_task_success recovery (Law-6
                                          # split landed — extract no longer full-discharges).
        kind_relief={"capability": "extract"},   # inert: projection concerns are is_contract →
                                          # IMPROVE_CAPABILITY (relief.select_relief_action), which
                                          # short-circuits before this table; no non-contract
                                          # capability concern is minted anywhere.
        outcome_predicates={"capability": COMPETENCE_CAPABILITY_PREDICATE},  # Law-6 pure re-gate
        feeds=_COMPETENCE_FEEDS,
        backoff=BackoffPolicy("improve_capability", "competence_backoff_base_seconds",
                              "competence_backoff_cap_seconds", "drives_contract_competence"),
    ),
    "integration": DriveSpec(
        name="integration",
        params_kwargs=dict(threshold=0.8, decay_rate=0.002, satisfaction=0.5, cooldown=120),
        passive_rate=0.0005,
        relief_action="ground_sensory",
        legacy_action="ground_sensory",
        host_actuated=True,               # stub logs only; host must discharge (§5). Intake is WIRED
                                          # in-repo by integration.SensoryGroundingReconciler
                                          # (cross-system orphan detection); discharge stays host-
                                          # actuated, so the setpoint caps it (Law 3) until an
                                          # actuator lands — "awaiting actuator".
        setpoint=INTEGRATION_SETPOINT,    # Phase-1: cap just above threshold (§7.3a / Law 3) so
                                          # external grounding pressure can't dominate arbitration.
        has_outcome_predicate=True,       # link/sensory_cluster grounding predicates (Law 1/2)
        kind_relief={"link": "ground_sensory", "sensory_cluster": "ground_sensory"},
        outcome_predicates={
            "link": GROUNDING_TARGET_PREDICATE,
            "sensory_cluster": GROUNDING_TARGET_PREDICATE,
        },
        feeds=_INTEGRATION_FEEDS,
    ),
    "communication": DriveSpec(
        name="communication",
        params_kwargs=dict(threshold=0.8, decay_rate=0.002, satisfaction=0.4, cooldown=30),
        passive_rate=0.001,
        relief_action="communicate",
        legacy_action="communicate",
        host_actuated=True,               # viz only; host produces speech (open loop by design, §5)
        setpoint=COMMUNICATION_SETPOINT,  # Phase-1 Law 3: cap the host-actuated open loop just above
                                          # threshold so it can signal but never dominate (§7.3a)
        # Constructed only when the host has a vocal tract (nmem-sym-sensor connected). Disabled
        # by default: the drive is INERT without a handler, and constructing it anyway would
        # pollute the arbiter with a drive that can never act. (Migrated from the
        # DriveAccumulator.__init__ literal when construction moved to this registry.)
        optional_flag="communication_drive_enabled",
        feeds=_COMMUNICATION_FEEDS,
    ),
    "social": DriveSpec(
        name="social",
        params_kwargs=dict(threshold=0.8, decay_rate=0.002, satisfaction=0.4, cooldown=120),
        passive_rate=0.004,               # C1 diffuse cadence clock: a gentle baseline social drift
                                          # (companion "time-since-contact"). Deliberately EXCEEDS
                                          # decay_rate (0.002) so it is NET-POSITIVE and genuinely
                                          # accrues toward the setpoint cap (unlike communication,
                                          # whose passive < decay and which relies on event feeds) —
                                          # social has no event feeds in C1, so the clock IS the
                                          # passive drift. The per-relationship learned cadence
                                          # (scaled to last_contact / baseline_cadence) is C3; C1
                                          # proves the mechanism + setpoint cap. Only applied when the
                                          # drive is constructed (companion_mode on) — byte-identical off.
        relief_action="socialize",
        legacy_action="socialize",
        host_actuated=True,               # viz-only stub (bridge._do_social reports 0.0); real
                                          # outreach is the host's ChannelSink (C2). Open loop by
                                          # design — the setpoint caps it (Law 3) until reciprocation
                                          # discharges it (non-instrumentality invariant).
        setpoint=SOCIAL_SETPOINT,         # Phase-1 Law 3: cap the host-actuated open loop just above
                                          # threshold so a loneliness spiral can signal but never
                                          # dominate the business drives (§7.3a / design §8).
        optional_flag="companion_mode",   # constructed ONLY when the companion lane is on
        kind_relief={"relational_thread": "socialize"},  # C2: a due open-thread concern routes the
                                          # social drive's relief to `socialize` → _do_social mints a
                                          # `relate` about THAT thread (the curiosity→ASK analogue).
                                          # Only minted when companion_outreach_enabled, so byte-
                                          # identical off; a diffuse cadence firing (no thread concern)
                                          # produces no outreach (substance-over-pinging, §2.3).
        # NO BackoffPolicy: social's graceful backoff (§4c) is NOT a drive_backoff-ledger contract like
        # recall/competence — it's a TIME-based cadence multiplier (relational_budget.backoff_multiplier,
        # gated by drives_contract_social) keyed off the per-person unreciprocated-streak timestamp, since
        # a send-counted ledger backoff is defeated by the per-thread relate dedup. Declaring a
        # BackoffPolicy here would falsely advertise a drive_backoff mechanism social does not use.
    ),
    "recall": DriveSpec(
        name="recall",
        params_kwargs=dict(threshold=0.9, decay_rate=0.004, satisfaction=0.3, cooldown=60),
        # Amplifies nmem's autonomous retrieve. CONSERVATIVE params (high threshold 0.9, low
        # satisfaction 0.3) so it never dominates the intrinsic drives — it just occasionally asks
        # nmem to surface relevant memory.
        passive_rate=0.0,                 # no passive drift — recall needs a target
        # It fires ONLY on recall pressure carrying a TARGET (a concern/description to surface
        # for), injected by the host via inject_pressure() or a recall-routed concern. It is
        # deliberately NOT wired to diffuse, target-less pressure: with no query there is nothing
        # to surface, and the deferred relief would keep re-firing it (see bridge._do_recall).
        relief_action="recall",
        legacy_action="recall",
        # Off by default; inert without a connected nmem exposing request_surface. (This and the
        # two notes above migrated from the DriveAccumulator.__init__ literal.)
        optional_flag="recall_drive_enabled",
        has_outcome_predicate=True,        # homed below: the pure re-gate; live verdict in _do_recall
        kind_relief={"recall_query": "recall"},
        outcome_predicates={"recall_query": RECALL_SURFACE_PREDICATE},  # Law-1 pure re-gate: full
                                          # discharge only on a genuine complete surface (§5 template)
        backoff=BackoffPolicy("recall", "recall_backoff_base_seconds",
                              "recall_backoff_cap_seconds", "drives_contract_recall"),
    ),
    # A7 guilt — the conscience. Phase-1 (Reference): an ALREADY-CLOSED accumulate-until-reckon
    # loop, standardized + regression-locked (tests/test_drive_guilt.py). Its whole loop is
    # deliberately event-free and lives outside the shared event maps:
    #   • INTAKE (Law 2): NO `feeds` — guilt is never minted by an event/on_event delta. It accrues
    #     ONLY from self-deception, as a `papered_over` concern: COMMISSION (bridge `_self_deceive`,
    #     inside the live `_do_reconcile` dispatch) and OMISSION (drives `_mature_omission_guilt` /
    #     `mature_omission_from_stamp`, inside the live `on_event` damping path). Both are live
    #     channels; there is intentionally no `EVENT_CONCERN_MAP`/`EVENT_PRESSURE_MAP` row for guilt.
    #   • DISCHARGE (Laws 1/4/6): `reckon` → bridge `_do_reckon` FACES the original contradiction by
    #     evidence-gated re-reconcile on EXISTING rows + the clawback restore — deterministic and
    #     LLM-FREE (never reaches the vLLM seam), so Law 6 is trivially met (nothing to re-earn).
    #   • OUTCOME PREDICATE: intentionally EMPTY. The genuine discharge authority is DB-dependent
    #     (did the re-reconcile resolve/accept, was the clawback residual RETAINED) and therefore
    #     lives IN `_do_reckon` — which honestly reports 0.0 on a no-op (nothing to face) or a
    #     non-retained clawback, and 1.0 only on genuine facing. Per §9.2 that DB judgment must NOT
    #     be pushed into the pure seam; the seam correctly passes the handler-reported strength
    #     through verbatim (every reachable consult here is target_kind='papered_over' with a real
    #     concern, so a seam predicate could only be identity). `_do_reckon` IS the predicate.
    #   • SETPOINT: intentionally None (uncapped). This is the deliberate ABSOLUTE decision, not a
    #     deferral: the conscience must be able to seize the wheel in proportion to accumulated debt
    #     (the §15.4 ferment-liveness invariant guarantees a lone guilt eventually crosses threshold
    #     and is reckoned). Capping guilt's arbitration total would let the agent out-compete its own
    #     guilt and permanently escape the clawback — defeating A7. Cross-drive balance is Phase 2.
    #   • BACKOFF: None. Guilt has no external target that can be "not now"; a failed reckon (clawback
    #     unretained) simply RETAINS the durable, festering concern and re-fires after cooldown — the
    #     Law-5 persistence is the durable ferment ledger itself, not a target-keyed no-match ledger.
    "guilt": DriveSpec(
        name="guilt",
        # Params encode the conscience's character: a LOW threshold (0.6) and a near-zero decay
        # (0.0002) so accumulated guilt LINGERS and eventually out-competes the intrinsic drives to
        # seize the wheel and force a reckoning. Its pressure is the aggregate of 'papered_over'
        # concerns, which are native and persist to symbol_concerns — so guilt survives restart.
        # (Migrated from the DriveAccumulator.__init__ literal.)
        params_kwargs=dict(threshold=0.6, decay_rate=0.0002, satisfaction=0.5, cooldown=90),
        passive_rate=0.0,                 # no passive drift — guilt accrues only from self-deception
        relief_action="reckon",
        legacy_action="reckon",
        optional_flag="drives_affective_integrity",
        kind_relief={"papered_over": "reckon"},
        # setpoint=None, outcome_predicates={}, backoff=None — all deliberate (see the block above).
    ),
    # A8 maintain — "keep the systems required for effective operation within acceptable bounds"
    # (charter #2), and the home for PRESERVE AGENCY's HOMEOSTATIC half (#7, drives design §7.4):
    # an actuator that has gone unavailable is foreclosed agency, and it is MEASURABLE. The
    # prospective half of #7 — don't take irreversible actions under uncertainty — is deliberately
    # NOT here; it is the nmem_act reversibility axis + autonomy gate, because agency loss is a
    # property of a candidate action, not a pressure that accrues.
    #
    # APPENDED, NOT INSERTED. Registry insertion order is the arbiter's final stable-sort tiebreak
    # (drives.DriveAccumulator.__init__ preserves it); appending leaves every existing drive's
    # relative order untouched, so with the flag off this whole spec is inert and arbitration is
    # byte-identical.
    #
    # FIRST SLICE = actuator availability ONLY. The charter's other MAINTAIN intakes (interoception
    # stability, error rates, resource limits) are later slices that add CONCERN KINDS to this same
    # drive — they are not built, and this spec does not pretend they are.
    #
    #   • INTAKE (Law 2): NO `feeds` — envelope-free by design, exactly like the §6.4 competence
    #     contract. The source is a PROJECTION over `capability_registry` re-derived each tick
    #     (bridge._refresh_maintain_projection), so it is idempotent and never stale. An event-minted
    #     concern would be a second, unverifiable opinion about state the projection reads directly.
    #   • DISCHARGE (Law 1): authorized resolve when the actuator's availability returns to
    #     'available' — a verified source-state transition, never a handler boolean. An actuator that
    #     merely STOPS being registered is NOT discharged (no false "restored" credit); its concern
    #     persists.
    #   • DISJOINT FROM COMPETENCE (the §5 double-mint trap, written down so it cannot drift):
    #     competence owns "a capability I HAVE performs badly", keyed by capability name, sourced
    #     from self_capability_stats.mean_task_success. maintain owns "a capability I NEED is gone",
    #     keyed by actuator name, sourced from capability_registry.availability. Different keys,
    #     different sources, different concern kinds. They share the remedy ARM but not the ledger:
    #     `restore_capability` records its discharge/backoff under 'maintain', never 'competence'.
    #   • NO BackoffPolicy: this slice wires no `drive_backoff` calls, and declaring a handle for a
    #     mechanism the drive does not use would falsely advertise it (the same reason social
    #     declares none). Re-attempt spacing rides the drive cooldown for now; a later slice that
    #     wires the ledger adds the policy then.
    "maintain": DriveSpec(
        name="maintain",
        params_kwargs=dict(threshold=0.8, decay_rate=0.002, satisfaction=0.4, cooldown=300),
        passive_rate=0.0,                 # no passive drift — maintain needs a named degradation
        relief_action="restore_capability",
        legacy_action="restore_capability",
        setpoint=MAINTAIN_SETPOINT,       # cap the many-actuators-at-once flood (§7.3a / §7.2 gap 1)
        optional_flag="maintain_drive_enabled",
        llm_feed_action=True,             # remedy's acquisition arm can reach the LLM seam …
        has_outcome_predicate=True,       # … so discharge is re-earned by the projection (Law 6)
        kind_relief={"actuator_availability": "restore_capability"},
        outcome_predicates={"actuator_availability": MAINTAIN_AVAILABILITY_PREDICATE},
    ),
}


# ── Accessors (used by later Phase-0 steps: guards, setpoint) ─────────────────

def spec(name: str) -> Optional[DriveSpec]:
    return DRIVE_REGISTRY.get(name)


def setpoint_for(name: str) -> Optional[float]:
    """Live arbitration setpoint for a drive, or None (no cap). Reads config on every call."""
    s = DRIVE_REGISTRY.get(name)
    if s is None or s.setpoint is None:
        return None
    return s.setpoint.resolve(name)


# ── §7.3b situational-maturity schedule (Phase-2 balance) ─────────────────────
# The single, pure source of the maturity setpoint modulation, called by both
# DriveAccumulator._arbitration_cap (live) and the test oracle (so the oracle reproduces the
# dynamic formula rather than bypassing it). Reads the gain knobs live from config, exactly like the
# resolvers above. Given a drive's BASE (absolute) setpoint, the developmental `stage` ∈ [0,1]
# (graph size × cumulative genuine discharges, normalized) and its recent discharge-success EWMA,
# return the modulated setpoint CLAMPED to the (threshold, max_pressure) arbitration band so the cap
# still bites — a maturing drive is capped HIGH, never silently uncapped.

def maturity_adjusted_setpoint(name: str, base_sp: float, stage: float, success_ewma: float,
                               threshold: float, max_pressure: float) -> float:
    """Modulate a drive's base setpoint by developmental stage (§7.3b) + per-drive discharge success.

    - novelty: setpoint high early, relaxing to base as the agent matures — scaled by
      ``1 + explore_gain·(1 − stage)`` (newborn "everything is novel" → consolidate).
    - coherence / competence: setpoint rises with maturity — scaled by ``1 + consolidate_gain·stage``.
    - all drives: a per-drive success term ``1 + success_gain·(success_ewma − baseline)`` — genuine
      dischargers earn headroom; chronic honest-0 churn is throttled (Law 5's arbiter-level analogue).

    The result is clamped strictly inside ``(threshold, max_pressure)`` so ``_arbitration_cap``'s
    sanity gate always passes (never falls back to uncapped for a maturing drive). Pure: the caller
    supplies the live stage/EWMA; gains are read live from config, matching the resolvers."""
    stage = max(0.0, min(1.0, stage))
    factor = 1.0
    if name == "novelty":
        factor *= 1.0 + config.settings.drives_maturity_explore_gain * (1.0 - stage)
    elif name in ("coherence", "competence"):
        factor *= 1.0 + config.settings.drives_maturity_consolidate_gain * stage
    # Per-drive discharge-success feedback (all drives).
    factor *= 1.0 + config.settings.drives_maturity_success_gain * (
        success_ewma - config.settings.drives_maturity_success_baseline)
    sp = base_sp * factor
    # Clamp strictly inside the arbitration band so the cap still bites (never uncap a maturing drive).
    lo = threshold + 1e-6
    hi = max_pressure - 1e-6
    if lo >= hi:                 # degenerate band (threshold ≥ max) — nothing sane to cap at
        return base_sp
    return max(lo, min(sp, hi))


def outcome_predicate_for(name: str, target_kind: str) -> Optional[OutcomePredicate]:
    """The registered discharge predicate for a `(drive, target_kind)`, or None.

    None means "no predicate registered" ⇒ callers use the handler-reported strength verbatim
    (semantically `IDENTITY_PREDICATE`). In Phase 0 this returns None for every pair (the seam is
    unwired); Phase-1 sessions register real predicates in their spec's `outcome_predicates`.
    """
    s = DRIVE_REGISTRY.get(name)
    if s is None:
        return None
    return s.outcome_predicates.get(target_kind)


def authorize_discharge(drive: str, target_kind: Optional[str], reported: float, **ctx) -> float:
    """The SINGLE dispatch consult point for the Law-1/6 seam.

    Apply the registered `(drive, target_kind)` predicate to a handler-`reported` strength →
    the AUTHORIZED outcome_strength. When no predicate is registered — Phase 0: always, since every
    spec's `outcome_predicates` is empty; and any diffuse firing, where `target_kind is None` — the
    reported strength is returned VERBATIM (byte-identical).

    The accumulator calls this once, at the point it finalizes `outcome_strength`, so a Phase-1
    per-drive session enables its deterministic predicate by adding an entry to *its own spec's*
    `outcome_predicates` — it never edits the dispatch/settlement code, which is what stops the
    sessions from colliding on drives.py. A predicate needing committed DB state receives whatever
    the caller passes in `ctx` (today: the `concern`); a predicate that must read the graph/DB
    belongs in the bridge projection pattern (see competence §6.4), not here.
    """
    pred = outcome_predicate_for(drive, target_kind) if target_kind is not None else None
    if pred is None:
        return reported
    return pred.evaluate(reported=reported, drive=drive, target_kind=target_kind, **ctx)


def discharge_actions() -> set[str]:
    """The distinct relief actions across all drives (the discharge vocabulary the guards scan)."""
    return {s.relief_action for s in DRIVE_REGISTRY.values()}


# ── Map generators (Stage A: rebuild the SIMPLE literals from specs) ──────────
# The equivalence test asserts each of these deep-equals today's hand-written literal. Stage B
# adds the harder `EVENT_PRESSURE_MAP`/`EVENT_CONCERN_MAP` generators (order-sensitive) behind the
# same test. Building these now proves the scalar data was transcribed correctly.

def build_drive_actions() -> dict[str, str]:
    """→ drives.DRIVE_ACTIONS (engine-off legacy map)."""
    return {s.name: s.legacy_action for s in DRIVE_REGISTRY.values()}


def build_drive_default_relief() -> dict[str, str]:
    """→ relief.DRIVE_DEFAULT_RELIEF (relief-engine diffuse action)."""
    return {s.name: s.relief_action for s in DRIVE_REGISTRY.values()}


def build_passive_pressures() -> dict[str, float]:
    """→ drives.PASSIVE_PRESSURES (drives with a non-zero passive drift only)."""
    return {s.name: s.passive_rate for s in DRIVE_REGISTRY.values() if s.passive_rate > 0.0}


def build_host_actuated_actions() -> frozenset[str]:
    """→ drives.HOST_ACTUATED_ACTIONS (relief actions whose real work is host-actuated)."""
    return frozenset(s.relief_action for s in DRIVE_REGISTRY.values() if s.host_actuated)


def build_concern_kind_relief() -> dict[str, str]:
    """→ relief.CONCERN_KIND_RELIEF (union of every drive's per-kind routing).

    Raises if two drives claim the same concern kind with *different* actions — that would be an
    ambiguous global routing table and a registry authoring bug.
    """
    out: dict[str, str] = {}
    for s in DRIVE_REGISTRY.values():
        for kind, action in s.kind_relief.items():
            if kind in out and out[kind] != action:
                raise ValueError(
                    f"concern kind '{kind}' routed to both '{out[kind]}' and '{action}'")
            out[kind] = action
    return out


# ── Event-map generators (Stage B: invert per-drive feeds) ────────────────────
# These reconstruct the former drives.py literals from the specs' feeds. The equivalence tests
# assert the round-trip is exact (order-insensitively for EVENT_PRESSURE_MAP — no event feeds the
# same drive twice, so within-event `(drive, delta)` order is runtime-irrelevant).

def build_event_pressure_map() -> dict[str, list[tuple[str, float]]]:
    """→ drives.EVENT_PRESSURE_MAP. A feed with `delta is None` (concern-only / resolve-only)
    contributes no diffuse row, so a purely concern-only event (extraction.contradiction) is
    absent here exactly as in the literal."""
    out: dict[str, list[tuple[str, float]]] = {}
    for s in DRIVE_REGISTRY.values():
        for f in s.feeds:
            if f.delta is not None:
                out.setdefault(f.event, []).append((s.name, f.delta))
    return out


def build_event_concern_map() -> dict[str, ConcernSpec]:
    """→ drives.EVENT_CONCERN_MAP (each concern-minting event → its ConcernSpec)."""
    out: dict[str, ConcernSpec] = {}
    for s in DRIVE_REGISTRY.values():
        for f in s.feeds:
            if f.concern is not None:
                if f.concern.drive != s.name:
                    raise ValueError(
                        f"{s.name} feed for {f.event!r} mints a concern for {f.concern.drive}")
                if f.event in out:
                    raise ValueError(f"two drives mint a concern for event {f.event!r}")
                out[f.event] = f.concern
    return out


def build_event_concern_resolve() -> dict[str, tuple[str, str, tuple[str, ...]]]:
    """→ drives.EVENT_CONCERN_RESOLVE (event → (drive, target_kind, ref_keys))."""
    out: dict[str, tuple[str, str, tuple[str, ...]]] = {}
    for s in DRIVE_REGISTRY.values():
        for f in s.feeds:
            if f.resolves is not None:
                kind, ref_keys = f.resolves
                if f.event in out:
                    raise ValueError(f"two drives resolve a concern for event {f.event!r}")
                out[f.event] = (s.name, kind, ref_keys)
    return out


def build_dampable_events() -> frozenset[str]:
    """→ drives.DAMPABLE_EVENTS (Loop 2e/2f perception-time damping)."""
    return frozenset(f.event for s in DRIVE_REGISTRY.values() for f in s.feeds if f.dampable)
