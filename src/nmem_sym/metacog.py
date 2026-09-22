"""Metacognitive control (Level 4) — self-state as a *bounded* causal controller.

The rest of the stack already lets internal state gate the graph's own cognition
(drive arbiter, relief routing, adaptive prediction depth). This module adds the
missing piece: a structured ``ControlDirective`` derived from self-state that gates
cognition **without any value ever entering a prompt**. The prompt path (continuity)
and this control path are deliberately separate — a signal that is also narrated is
uninterpretable in evaluation (the info-gain confound).

Three surfaces, each independently testable:

  1. ``compute_directive(signals, ctx)`` — a **pure** function of already-computed
     self-state → a directive. No I/O; the unit-test surface.
  2. ``gather_signals(pool, ctx, ...)`` — a **fail-open** async read that populates
     ``SelfSignals`` from existing tables (capability, …). Missing/errored inputs
     stay ``None`` (a neutral contribution), never a fabricated zero.
  3. ``activation_params_for(directive, ...)`` — maps a directive to a **bounded,
     frozen, per-call** ``ActivationParams``. No shared mutable state and no
     accumulation across calls (contrast the emotion-regulation dict, which
     multiplies the *previous* value with no reset — codex review B1).

Flag-gated and fail-open. ``NMEM_SYM_METACOG_ENABLED`` (master) plus
``NMEM_SYM_METACOG_ACTIVATION_MODE`` (``off`` | ``canary`` | ``active``) for the
activation actuator. Everything defaults OFF, and every path degrades to a neutral
directive / the un-gated params, so *disabled is byte-identical to today*.

Three quantities the code keeps DISTINCT and this module must never fuse
(codex review B3):
  - ``evidence_sufficiency`` — how much we've *observed* (capability sample
    confidence). ``unfamiliar`` means *<5 samples* = **missing** evidence, NOT
    demonstrated weakness.
  - ``predicted_success``    — a weak prior (graph reliability), may be ``None``.
  - ``decision_confidence``  — the controller's confidence in THIS directive.
``input_state`` records ``ok | missing | disabled | error`` so a fail-open input is
never silently read as "zero competence → maximum intervention".
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from enum import Enum

from nmem_sym import config
from nmem_sym.activation import ActivationParams, QUERY_PARAMS

log = logging.getLogger(__name__)


# ── Bounds for the activation actuator ───────────────────────
# All derived params are hard-clamped to these; they are the safety envelope that
# makes "connect the wire" safe (codex B1). Ceilings match EXPLORATION_* so
# deliberation can never push retrieval deeper/broader than dreamstate exploration.
_MAX_EXTRA_HOPS = 2                       # deliberation adds at most this many hops
_HOPS_CEILING = config.EXPLORATION_MAX_HOPS           # never exceed exploration depth (5)
_MIN_THRESHOLD_SCALE = config.EXPLORATION_THRESHOLD_SCALE  # never more permissive than exploration (0.5)
_MAX_THRESHOLD_REDUCTION = 0.5            # d=1 → threshold_scale * (1 - 0.5)
_TIMEOUT_MULT_MAX = 3.0                   # broader search needs more time…
_TIMEOUT_CEILING_MS = 500                 # …but never more than this (codex SF10: bound end-to-end)


class InputState(str, Enum):
    OK = "ok"
    MISSING = "missing"     # gate enabled but no self-state was available
    DISABLED = "disabled"   # metacog flag off
    ERROR = "error"         # an upstream read raised (fail-open)


class DeferAction(str, Enum):
    """The defer/obligation vocabulary (design §5-bis). Step 1 emits only NONE and
    CLARIFY; the full contract (slot/cooldown/obligation effects, meta-arbiter
    precedence) lands with step 3, so DELEGATE/RENEGOTIATE/ABSTAIN are declared for
    forward-compatibility but never produced here yet."""
    NONE = "none"
    CLARIFY = "clarify"
    DELEGATE = "delegate"
    RENEGOTIATE = "renegotiate"
    ABSTAIN = "abstain"


@dataclass(frozen=True)
class ControlContext:
    """The decision-point context a host supplies (design §4.3). All fields optional
    so the in-stack path can build a minimal context."""
    agent_id: str = ""
    scope_node_id: int | None = None   # §12.x: the LEARNED node the decision is about (organic scope)
    task: str = ""
    stakes: float = 0.5              # task stakes — NOT requester authority (codex B5)
    deadline: float | None = None
    actuators: frozenset[str] = frozenset()


@dataclass(frozen=True)
class SelfSignals:
    """Already-computed self-state, read fail-open. Every field is optional; a
    ``None`` contributes nothing to the mapping (neutral), which is how a missing or
    disabled subsystem stays byte-identical to today."""
    # competence (from capability.assess_capability)
    stance: str | None = None                # unfamiliar | strong | weak | mixed
    success_rate: float | None = None
    evidence: float | None = None            # capability .confidence = min(1, n/CONFIDENT_N)
    known: bool | None = None
    # uncertainty / conflict (drive pressures, 0..1-ish; None until wired in step 2+)
    uncertainty_pressure: float | None = None
    coherence_pressure: float | None = None
    named_contradiction: bool = False
    # prediction (None until wired)
    ambiguity_ratio: float | None = None
    predicted_success: float | None = None
    recent_surprise: float | None = None
    # novelty (§21 — per-decision novelty of the concern being explored; drives
    # exploration_breadth, NOT deliberation, so it never touches reasoning_effort).
    # NOTE (§21.6 P1-2): for structural-hole curiosity this equals the endpoint pair's
    # cosine SIMILARITY — a HYPOTHESIS input, not an established "search deeper" signal.
    novelty_pressure: float | None = None

    def is_empty(self) -> bool:
        """True when no signal at all was available — the mapping should abstain.

        Every independently-optional field counts, including ``evidence``,
        ``predicted_success`` (codex step-1 P2) and ``novelty_pressure`` (§21.6 P2-7 —
        else a novelty-only signal is wrongly read as empty → neutral): a caller
        supplying only one of those still carries real self-state."""
        return all(
            v is None for v in (
                self.stance, self.success_rate, self.evidence, self.known,
                self.uncertainty_pressure, self.coherence_pressure,
                self.ambiguity_ratio, self.predicted_success, self.recent_surprise,
                self.novelty_pressure,
            )
        ) and not self.named_contradiction


@dataclass(frozen=True)
class ControlDirective:
    """Structured control output. Consumed by *actuators*, never rendered to prose."""
    deliberation: float = 0.0                # 0..1 "think harder" pressure (→ reasoning_effort)
    exploration_breadth: float = 0.0         # 0..1 novelty-driven retrieval expansion (§21) — activation
                                             # gate ONLY; deliberately NOT a reasoning_effort input (P2-6)
    seek_corroboration: bool = False         # gather counter-evidence before committing
    action: DeferAction = DeferAction.NONE
    invoke_specialist: bool = False          # DEMONSTRATED weakness (not unfamiliarity)
    evidence_sufficiency: float = 0.0
    predicted_success: float | None = None
    decision_confidence: float = 0.0
    input_state: InputState = InputState.OK
    provenance: dict = field(default_factory=dict)  # which signal drove each field — eval/audit ONLY

    @classmethod
    def neutral(cls, state: InputState = InputState.MISSING) -> "ControlDirective":
        """A directive that reproduces current, un-gated behaviour. Defaults to a
        NON-OK state so ``bind_directive`` returns ``{}`` for it — a neutral directive
        must never recommend a lever (a bare ``neutral()`` binding to 'low' effort would
        silently downgrade the host below its baseline; codex 2a should-fix)."""
        return cls(input_state=state, decision_confidence=0.0)


# Mapping weights — illustrative, tuned later against the eval harness (§8), NOT final.
_W_UNCERTAINTY = 0.5
_W_AMBIGUITY = 0.3
_W_SURPRISE = 0.2
_W_COMPETENCE = 0.4      # how much demonstrated competence pulls deliberation up/down
_W_NOVELTY = 1.0         # novelty_pressure → exploration_breadth (§21; tuned against the eval)
_HIGH_STAKES = 0.7

# Provenance keys that mean a DELIBERATION-bearing signal was actually read. reasoning_effort
# is bound ONLY when one is present (§21.6 P2-6): a novelty-only directive is input_state=OK
# but must NOT recommend reasoning_effort='low' (a silent host downgrade). novelty is NOT here.
_DELIBERATION_PROV_KEYS = frozenset(
    {"uncertainty_pressure", "ambiguity_ratio", "recent_surprise", "competence"})


def _has_deliberation_signal(d: "ControlDirective") -> bool:
    return any(k in d.provenance for k in _DELIBERATION_PROV_KEYS)


def _reasoning_effort_eligible(d: "ControlDirective") -> bool:
    """reasoning_effort binding eligibility (§21.6 P2-6, scoped per codex P2-3). LEGACY
    behaviour is preserved for every non-novelty directive (they still bind on deliberation,
    including 'low') — the ONLY new restriction is that a NOVELTY-ONLY directive (novelty in
    provenance, no deliberation-bearing signal) must NOT bind reasoning_effort, else it would
    silently downgrade the host to 'low'. So the confinement touches novelty alone; nothing
    else changes → byte-identical for the pre-§21 cases."""
    novelty_only = ("novelty_pressure" in d.provenance) and not _has_deliberation_signal(d)
    return not novelty_only


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if x < lo else hi if x > hi else x


def compute_directive(signals: SelfSignals, ctx: ControlContext) -> ControlDirective:
    """Pure map from self-state → directive. Never raises; never does I/O.

    Deliberation rises with uncertainty / ambiguity / recent surprise, and is pulled
    down by *demonstrated* strength / up by *demonstrated* weakness — always weighted
    by evidence sufficiency, so a 1-sample 100% rate barely moves it. ``unfamiliar``
    (missing evidence) does NOT imply weakness: it routes to gathering evidence
    (``seek_corroboration`` / ``clarify``), not to a specialist.
    """
    if signals.is_empty():
        return ControlDirective.neutral(InputState.MISSING)

    prov: dict = {}
    evidence = signals.evidence if signals.evidence is not None else 0.0

    delib = 0.0
    if signals.uncertainty_pressure is not None:
        delib += _W_UNCERTAINTY * _clamp(signals.uncertainty_pressure)
        prov["uncertainty_pressure"] = signals.uncertainty_pressure
    if signals.ambiguity_ratio is not None:
        delib += _W_AMBIGUITY * _clamp(signals.ambiguity_ratio)
        prov["ambiguity_ratio"] = signals.ambiguity_ratio
    if signals.recent_surprise is not None:
        delib += _W_SURPRISE * _clamp(signals.recent_surprise)
        prov["recent_surprise"] = signals.recent_surprise

    # Competence adjusts deliberation only when there is DEMONSTRATED evidence
    # (known == True). Unfamiliar contributes nothing here — it is handled below.
    if signals.known and signals.stance in ("strong", "weak"):
        if signals.stance == "strong":
            delib -= _W_COMPETENCE * evidence
        else:  # weak
            delib += _W_COMPETENCE * evidence
        prov["competence"] = {"stance": signals.stance, "evidence": evidence,
                              "success_rate": signals.success_rate}

    delib = _clamp(delib)

    # exploration_breadth (§21): per-decision novelty → retrieval expansion. Separate from
    # deliberation so it drives ONLY the activation gate (never reasoning_effort — P2-6).
    # HYPOTHESIS input, not an established law: for structural-hole curiosity novelty == the
    # endpoint pair's cosine similarity (§21.6 P1-2), so "more similar ⇒ broader" is exactly
    # what the falsification eval tests (positive vs inverse arm), not an assumption.
    breadth = 0.0
    if signals.novelty_pressure is not None:
        breadth = _clamp(_W_NOVELTY * _clamp(signals.novelty_pressure))
        prov["novelty_pressure"] = signals.novelty_pressure

    # seek_corroboration: a named contradiction under coherence pressure, OR
    # unfamiliarity on a high-stakes task (gather evidence before committing).
    seek = False
    if signals.named_contradiction and (signals.coherence_pressure or 0.0) > 0.0:
        seek = True
        prov["seek_corroboration"] = "named_contradiction"
    elif signals.stance == "unfamiliar" and ctx.stakes >= _HIGH_STAKES:
        seek = True
        prov["seek_corroboration"] = "unfamiliar_high_stakes"

    # invoke_specialist: DEMONSTRATED weakness on a high-stakes task — never mere
    # unfamiliarity (codex B3).
    specialist = bool(
        signals.known and signals.stance == "weak" and ctx.stakes >= _HIGH_STAKES
    )
    if specialist:
        prov["invoke_specialist"] = "demonstrated_weak_high_stakes"

    # action: step-1 conservative. Unfamiliar + high-stakes + thin evidence → CLARIFY
    # (ask/gather) rather than committing. Fuller vocabulary is step 3.
    action = DeferAction.NONE
    if signals.stance == "unfamiliar" and ctx.stakes >= _HIGH_STAKES and evidence < 0.25:
        action = DeferAction.CLARIFY
        prov["action"] = "unfamiliar_high_stakes_thin_evidence"

    # decision_confidence: how much signal we actually had. Grows with evidence and
    # with the number of pressure signals present.
    n_pressures = sum(
        1 for v in (signals.uncertainty_pressure, signals.ambiguity_ratio,
                    signals.recent_surprise) if v is not None
    )
    decision_conf = _clamp(0.5 * evidence + 0.5 * min(1.0, n_pressures / 3.0))

    return ControlDirective(
        deliberation=delib,
        exploration_breadth=breadth,
        seek_corroboration=seek,
        action=action,
        invoke_specialist=specialist,
        evidence_sufficiency=evidence,
        predicted_success=signals.predicted_success,
        decision_confidence=decision_conf,
        input_state=InputState.OK,
        provenance=prov,
    )


async def _read_concern_signals(pool, agent_id: str):
    """Read live uncertainty/coherence pressure + a named-contradiction flag from the
    persisted ``symbol_concerns`` table. Fail-open: returns ``(None, None, False)`` on
    any error (table absent, no ``owner_agent`` column on a pre-017 DB, etc.).

    Owner scoping: an empty ``agent_id`` reads all rows; otherwise rows owned by the
    agent OR unowned (``owner_agent IS NULL`` — the isolated-agent convention, e.g.
    an isolated agent). NOTE: the concern-persist path writes ``owner_agent`` as NULL today, so
    on a SHARED multi-agent DB this can read cross-agent pressure until owner_agent is
    populated — enable the activation gate only on an isolated agent until then.

    Pressures are returned RAW (not normalised to [0,1]); ``compute_directive`` clamps
    them. Canary mode will reveal the real pressure scale so normalisation can be
    calibrated before the gate goes ``active``.

    Gated on the PRODUCER settings (drives + concerns + persistence). If any is off the
    ``symbol_concerns`` rows are no longer maintained, so a stale read would let old
    pressure drive deliberation forever; we return neutral instead (mirrors the
    ``self_capability_enabled`` gate on the competence read).
    """
    s = config.settings
    if not (getattr(s, "drives_enabled", False)
            and getattr(s, "concerns_enabled", False)
            and getattr(s, "concern_persistence_enabled", False)):
        return None, None, False
    try:
        rows = await pool.fetch(
            """
            SELECT drive, target_kind, pressure
            FROM symbol_concerns
            WHERE ($1 = '' OR owner_agent = $1 OR owner_agent IS NULL)
            """,
            agent_id,
        )
    except Exception as e:  # noqa: BLE001
        log.debug("_read_concern_signals failed (fail-open): %s", e)
        return None, None, False

    unc = coh = None
    named = False
    for r in rows:
        drive = r["drive"]
        p = float(r["pressure"]) if r["pressure"] is not None else 0.0
        if drive == "uncertainty":
            unc = p if unc is None else max(unc, p)
        elif drive == "coherence":
            coh = p if coh is None else max(coh, p)
            if r["target_kind"] in ("edge_pair", "hypothesis"):
                named = True   # a coherence concern bound to a NAMED contradiction
    return unc, coh, named


async def gather_signals(pool, ctx: ControlContext, *, live_concerns=None,
                         novelty_pressure=None) -> SelfSignals:
    """Populate SelfSignals from existing tables, fail-open. Never raises.

    Reads node-scoped competence (capability.assess_scoped_capability) for the LEARNED node the
    decision is about, plus live drive pressure (uncertainty/coherence + named-contradiction, from
    symbol_concerns). Prediction signals (ambiguity_ratio, predicted_success, recent_surprise) are
    wired in a later step and stay ``None`` (neutral) until then.

    Competence is scoped-only (§12.x): it needs ``ctx.scope_node_id`` (the learned node). The
    activation gate, which has none, gets None here and runs on drive pressure alone; a host-task
    path supplies the scope node. NOTE: no live consumer supplies scope_node_id yet — the
    reader→controller wiring (Piece 3) is deferred; this read path is dormant until then."""
    stance = success_rate = evidence = None
    known = None
    if ctx.scope_node_id:
        try:
            from nmem_sym.capability import assess_scoped_capability
            stat = await assess_scoped_capability(
                pool, scope_node_id=ctx.scope_node_id, agent_id=ctx.agent_id)
            if stat is not None:
                stance = stat.stance
                success_rate = stat.success_rate
                evidence = stat.confidence
                known = stat.known
        except Exception as e:  # noqa: BLE001
            log.debug("gather_signals: scoped competence read failed (fail-open): %s", e)

    # uncertainty/coherence: read the agent's LIVE concern store when wired + enabled
    # (§18.8 fix A — the persisted symbol_concerns slice is empty for a novelty-dominated
    # agent while live pressure exists), else the persisted table (default; byte-identical).
    if (getattr(config.settings, "metacog_live_concern_signals", False)
            and live_concerns is not None):
        unc, coh, named = live_concerns.concern_signals()
    else:
        unc, coh, named = await _read_concern_signals(pool, ctx.agent_id)

    return SelfSignals(
        stance=stance, success_rate=success_rate, evidence=evidence, known=known,
        uncertainty_pressure=unc, coherence_pressure=coh, named_contradiction=named,
        novelty_pressure=novelty_pressure,   # §21 — per-decision, supplied by the explore site
    )


def activation_params_for(
    directive: ControlDirective,
    *,
    base: ActivationParams = QUERY_PARAMS,
) -> ActivationParams:
    """Derive a **bounded, frozen, per-call** ActivationParams from a directive.

    Higher deliberation ⇒ more hops (up to ``_MAX_EXTRA_HOPS``, capped at
    ``_HOPS_CEILING``), a lower firing threshold (down to ``_MIN_THRESHOLD_SCALE``),
    and a larger — but ceilinged — time budget. Every output is clamped, so no input
    can produce an unbounded search. Returns a fresh object each call: there is no
    accumulation and no shared state to leak across concurrent requests (codex B1).

    Affect composition (T004): the affect broaden is applied SEPARATELY, on top of this
    directive-derived base, by :func:`emotion_activation_params` at the retrieval site — so a
    single bounded broaden-on-top step replaces the previously-dead ``emotion`` parameter here.
    """
    # "Either signal requests expansion" policy (§21.6 P2-6): the activation gate deepens on
    # whichever ambient signal is higher — deliberation (uncertainty/difficulty) OR
    # exploration_breadth (novelty). Union by max; breadth defaults 0 so this is byte-identical
    # to the pre-§21 deliberation-only mapping when no novelty is present. The decision record
    # (bridge) captures BOTH inputs so attribution isn't lost to the max.
    d = _clamp(max(directive.deliberation, directive.exploration_breadth))

    extra_hops = round(d * _MAX_EXTRA_HOPS)
    max_hops = min(base.max_hops + extra_hops, _HOPS_CEILING)

    threshold_scale = base.threshold_scale * (1.0 - d * _MAX_THRESHOLD_REDUCTION)
    threshold_scale = max(threshold_scale, _MIN_THRESHOLD_SCALE)

    timeout_ms = min(int(base.timeout_ms * (1.0 + d * (_TIMEOUT_MULT_MAX - 1.0))),
                     _TIMEOUT_CEILING_MS)

    return replace(base, max_hops=max_hops, threshold_scale=threshold_scale,
                   timeout_ms=timeout_ms)


# T003/T004/T086: which action tendencies request BROADER retrieval, and the (threshold_mult,
# hops_delta) they map to — mirrors regulation._apply_strategy's approach/reappraise arms
# (approach → lower threshold; reappraise → more hops + lower threshold). These are the affect
# states that should WIDEN the activation gate; narrowing/neutral tendencies request nothing (the
# gate never hides information on affect alone). Fed into activation_params_for's emotion arg, which
# takes the broader-of and hard-clamps — so this can only ever widen within the safety envelope.
_EXPLORATORY_RETRIEVAL: dict[str, tuple[float, int]] = {
    "approach": (0.8, 0),        # DEFAULT_STRATEGIES: approach → 'approach'
    "persist": (0.7, 1),         # → 'reappraise'
    "make_amends": (0.7, 1),     # → 'reappraise'
}


def emotion_activation_params(emotion, *, base: ActivationParams = QUERY_PARAMS) -> ActivationParams | None:
    """Build the BOUNDED broaden request an exploratory emotion makes of the activation gate, or
    ``None`` when the current affect asks for nothing (neutral/narrowing tendency, or zero
    intensity). Stateless + fresh per call + clamped (T086 "bound/reset"): no accumulation, unlike
    the old regulation ``_activation_params`` dict. The magnitude scales toward the neutral base as
    intensity → 0, so a mild feeling nudges retrieval only slightly."""
    delta = _EXPLORATORY_RETRIEVAL.get(getattr(emotion, "action_tendency", "") or "")
    intensity = _clamp(getattr(emotion, "intensity", 0.0) or 0.0)
    if delta is None or intensity <= 0.0:
        return None
    threshold_mult, hops_delta = delta
    # Scale toward neutral (mult→1.0, delta→0) by intensity.
    threshold_mult = 1.0 - (1.0 - threshold_mult) * intensity
    max_hops = min(base.max_hops + round(hops_delta * intensity), _HOPS_CEILING)
    threshold_scale = max(base.threshold_scale * threshold_mult, _MIN_THRESHOLD_SCALE)
    return replace(base, max_hops=max_hops, threshold_scale=threshold_scale)


def emotion_activation_mode() -> str:
    """Resolved emotion→activation actuator mode: 'off' | 'canary' | 'active'. Gated by
    emotion_enabled (affect must exist before it can steer)."""
    if not getattr(config.settings, "emotion_enabled", False):
        return "off"
    mode = getattr(config.settings, "emotion_activation_mode", "off")
    return mode if mode in ("off", "canary", "active") else "off"


def activation_mode() -> str:
    """Resolved activation-actuator mode: 'off' | 'canary' | 'active'.
    Master flag off forces 'off'."""
    if not getattr(config.settings, "metacog_enabled", False):
        return "off"
    mode = getattr(config.settings, "metacog_activation_mode", "off")
    return mode if mode in ("off", "canary", "active") else "off"


def recommend_mode() -> str:
    """Resolved host-actuator recommendation mode: 'off' | 'canary' | 'active'.
    Governs whether control_recommendations returns applicable recs (active), just
    observes them (canary → logs, returns {}), or is silent (off). Master flag off
    forces 'off'."""
    if not getattr(config.settings, "metacog_enabled", False):
        return "off"
    mode = getattr(config.settings, "metacog_recommend_mode", "off")
    return mode if mode in ("off", "canary", "active") else "off"


# ── Host seam: composition + reference binding (step 2a) ─────
# The stack-side of the host seam (design §4.3). `directive_for` is the single entry
# point a control provider / host calls at a decision point; `bind_directive`
# translates the abstract directive into concrete lever RECOMMENDATIONS for whatever
# levers the host declared it honours. The host contains NO decision logic — it applies
# whatever bind_directive returns to its own knobs. Deliberation bands:
_EFFORT_HIGH = 0.67
_EFFORT_MEDIUM = 0.34


async def directive_for(pool, ctx: ControlContext, *, live_concerns=None,
                        novelty_pressure=None) -> ControlDirective:
    """Read self-state and compute the directive for a decision point:
    ``gather_signals`` ∘ ``compute_directive``. Fail-open to a neutral directive so a
    provider can call this unconditionally.

    Honours the master switch: with ``NMEM_SYM_METACOG_ENABLED`` off this returns a
    neutral DISABLED directive WITHOUT reading self-state — otherwise a host with live
    concern producers (e.g. a host's affective-integrity drives) would get
    recommendations while metacog is nominally off, violating the config guarantee that
    off means no directive is applied. `bind_directive` then returns ``{}`` for it."""
    if not getattr(config.settings, "metacog_enabled", False):
        return ControlDirective.neutral(InputState.DISABLED)
    try:
        signals = await gather_signals(pool, ctx, live_concerns=live_concerns,
                                       novelty_pressure=novelty_pressure)
        return compute_directive(signals, ctx)
    except Exception as e:  # noqa: BLE001
        log.debug("directive_for failed (fail-open to neutral): %s", e)
        return ControlDirective.neutral(InputState.ERROR)


def bind_directive(directive: ControlDirective, actuators: frozenset[str]) -> dict:
    """Translate a directive into concrete lever recommendations, INCLUDING ONLY the
    levers the host declared it honours (``ControlContext.actuators``). Pure. A host
    applies the returned dict to its own mechanisms verbatim — the "when to think
    harder" intelligence stays here, the "how" stays in the host.

    Reference lever vocabulary (host maps each name to its own knob):
      - ``reasoning_effort``: 'low' | 'medium' | 'high'  — from deliberation bands
      - ``model_tier``: 'escalate'                       — demonstrated weakness in-domain
      - ``pre_answer_retrieval``: True                   — gather counter-evidence first
      - ``defer_action``: DeferAction value              — clarify / delegate / …

    Returns ``{}`` when the directive carries no usable signal (``input_state`` not OK)
    or the host declared no actuators — i.e. a strict no-op, byte-identical to un-gated.

    Master-switch boundary: the ``NMEM_SYM_METACOG_ENABLED`` guarantee is enforced at
    the entry point ``directive_for`` (which returns a DISABLED directive when off, so
    binding yields ``{}``). ``compute_directive`` + ``bind_directive`` are intentionally
    pure and do NOT re-check the flag — calling them directly (tests/advanced hosts)
    bypasses the switch by design; production hosts go through ``directive_for``.
    """
    rec: dict = {}
    if directive.input_state is not InputState.OK or not actuators:
        return rec
    # reasoning_effort requires an actual DELIBERATION-bearing signal (§21.6 P2-6). A
    # novelty-only directive is input_state=OK with deliberation 0 — binding it here would
    # recommend 'low', silently DOWNGRADING the host below baseline. Novelty is confined to
    # the activation gate; it must not reach reasoning_effort.
    if "reasoning_effort" in actuators and _reasoning_effort_eligible(directive):
        d = directive.deliberation
        rec["reasoning_effort"] = (
            "high" if d >= _EFFORT_HIGH else "medium" if d >= _EFFORT_MEDIUM else "low"
        )
    if "model_tier" in actuators and directive.invoke_specialist:
        rec["model_tier"] = "escalate"
    if "retrieval" in actuators and directive.seek_corroboration:
        rec["pre_answer_retrieval"] = True
    if "defer" in actuators and directive.action is not DeferAction.NONE:
        rec["defer_action"] = directive.action.value
    return rec


# ── EVAL-ONLY: per-request RCT arm control (design §16.7) ─────
# These support the actuator-validation / C14 rig. NONE of this runs in production:
# the entry gate `eval_enabled()` requires BOTH the master switch AND the eval flag,
# and the bridge only consults an `arm` when eval_enabled() is true — otherwise the
# arm is ignored and behaviour is byte-identical to the env-gated path. Arms drive the
# REAL `compute_directive`∘`bind_directive` (never a copy), so the RCT exercises the
# actual controller; only the INPUT SIGNALS are ablated per arm.

# Allowlists — an unknown arm/level is REJECTED to {} (codex P2-9), never fallen
# through to the production path.
_VALID_ARMS = frozenset({"off", "on", "uncertainty_only", "competence_shuffled"})
_VALID_EFFORT_LEVELS = frozenset({"low", "medium", "high", "xhigh"})
_VALID_STANCES = frozenset({"unfamiliar", "strong", "weak", "mixed"})


def eval_enabled() -> bool:
    """True iff the per-request arm override is authorised. Requires BOTH the master
    switch and the eval flag (codex P1-4: eval never supersedes the master, only
    ``recommend_mode``). Default off → arms are ignored, production untouched."""
    return bool(getattr(config.settings, "metacog_enabled", False)
                and getattr(config.settings, "metacog_eval_enabled", False))


def _only_uncertainty(s: SelfSignals) -> SelfSignals:
    """The controller's INPUT ABLATION to uncertainty alone (NOT "the strongest scalar
    baseline" — codex P2-5). Positive whitelist so no field can leak in (codex P3-10:
    a field-by-field ``replace(..., None)`` silently kept ``predicted_success``)."""
    return SelfSignals(uncertainty_pressure=s.uncertainty_pressure)


def _validate_competence_override(ov) -> dict | None:
    """Validate a rig-supplied competence tuple for the ``competence_shuffled`` arm.
    Returns the coerced dict, or None if malformed (→ the arm is REJECTED, codex P2-9):
    a raw ``try/except`` around construction would let ``known="false"`` or a non-finite
    ``evidence`` survive and skew the directive. Requires all four fields with correct
    types and finite, bounded numerics."""
    if not isinstance(ov, dict):
        return None
    stance = ov.get("stance")
    known = ov.get("known")
    if stance not in _VALID_STANCES or not isinstance(known, bool):
        return None
    out = {"stance": stance, "known": known}
    for k in ("success_rate", "evidence"):
        v = ov.get(k)
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            return None
        v = float(v)
        if v != v or v < 0.0 or v > 1.0:      # NaN / out of [0,1]
            return None
        out[k] = v
    return out


def _with_competence(s: SelfSignals, comp: dict) -> SelfSignals:
    """Replace ONLY the competence fields with a validated override (Phase-3 arm; the
    rig permutes competence across the suite while uncertainty/conflict stay real).
    Tests correct-alignment vs shuffled-alignment — NOT presence-vs-absence."""
    return replace(s, stance=comp["stance"], success_rate=comp["success_rate"],
                   evidence=comp["evidence"], known=comp["known"])


def _parse_fixed_level(arm: str) -> str | None:
    """``"fixed:medium"`` → ``"medium"`` if in the allowlist, else None (→ rejected)."""
    if not arm.startswith("fixed:"):
        return None
    level = arm.split(":", 1)[1]
    return level if level in _VALID_EFFORT_LEVELS else None


def _signals_snapshot(s: SelfSignals | None) -> dict | None:
    """JSON-safe snapshot of the UNTRANSFORMED baseline signals — the arm-independent
    covariate the rig regresses on (codex P1-3). Captured per request; NOT the versioned
    combined snapshot §4.3 aspires to — it is the actual inputs read this call."""
    if s is None:
        return None
    return {
        "stance": s.stance, "success_rate": s.success_rate, "evidence": s.evidence,
        "known": s.known, "uncertainty_pressure": s.uncertainty_pressure,
        "coherence_pressure": s.coherence_pressure, "named_contradiction": s.named_contradiction,
        "ambiguity_ratio": s.ambiguity_ratio, "predicted_success": s.predicted_success,
        "recent_surprise": s.recent_surprise,
    }


def _directive_snapshot(d: ControlDirective | None) -> dict | None:
    """JSON-safe snapshot of the (arm-transformed) directive — for verifying the APPLIED
    treatment. Treatment-dependent, so the rig must NOT use this as a baseline covariate
    (that is ``baseline_signals``)."""
    if d is None:
        return None
    return {
        "deliberation": d.deliberation, "exploration_breadth": d.exploration_breadth,
        "seek_corroboration": d.seek_corroboration,
        "action": d.action.value, "invoke_specialist": d.invoke_specialist,
        "evidence_sufficiency": d.evidence_sufficiency,
        "predicted_success": d.predicted_success,
        "decision_confidence": d.decision_confidence, "input_state": d.input_state.value,
        "provenance": d.provenance,
    }


@dataclass
class ArmOutcome:
    """Result of an eval arm: the lever recs the host applies + a request-linked audit
    record (kept OUT of prompts/judge). ``status``: ``applied`` (recs computed, may be
    empty if the directive carried no signal) | ``off`` (deliberate null arm) |
    ``rejected`` (unknown/malformed arm — distinct from ``off`` so the rig never counts
    it as a valid treatment) | ``error`` (fail-open)."""
    recs: dict
    status: str
    audit: dict


async def arm_recommendations(pool, ctx: ControlContext, arm: str,
                              competence_override=None, live_concerns=None) -> ArmOutcome:
    """EVAL-ONLY. Compute lever recs for one RCT arm, driving the REAL controller with
    per-arm-ablated input signals. The caller (bridge) MUST have already checked
    ``eval_enabled()`` — so the master switch is guaranteed on and computing the
    directive directly here is faithful to ``directive_for``'s live path.

    Baseline (untransformed) signals are gathered ONCE and recorded in the audit for
    EVERY arm (incl. ``off``/``fixed``) so the covariate is arm-independent (codex P1-3).
    Fail-open to a rejected/empty outcome; never raises."""
    def _mk(recs: dict, status: str, signals: SelfSignals | None,
            directive: ControlDirective | None) -> ArmOutcome:
        return ArmOutcome(recs=recs, status=status, audit={
            "arm": arm,
            "status": status,
            "baseline_signals": _signals_snapshot(signals),
            "directive": _directive_snapshot(directive),
        })

    try:
        # fixed:<level> is a constant — but still gather baseline signals for the covariate.
        fixed_level = _parse_fixed_level(arm) if isinstance(arm, str) else None
        signals = await gather_signals(pool, ctx, live_concerns=live_concerns)

        if arm == "off":
            return _mk({}, "off", signals, None)
        if fixed_level is not None:
            recs = ({"reasoning_effort": fixed_level}
                    if "reasoning_effort" in ctx.actuators else {})
            return _mk(recs, "applied" if recs else "off", signals, None)
        if arm == "on":
            directive = compute_directive(signals, ctx)
            return _mk(bind_directive(directive, ctx.actuators), "applied", signals, directive)
        if arm == "uncertainty_only":
            directive = compute_directive(_only_uncertainty(signals), ctx)
            return _mk(bind_directive(directive, ctx.actuators), "applied", signals, directive)
        if arm == "competence_shuffled":
            comp = _validate_competence_override(competence_override)
            if comp is None:
                return _mk({}, "rejected", signals, None)
            directive = compute_directive(_with_competence(signals, comp), ctx)
            return _mk(bind_directive(directive, ctx.actuators), "applied", signals, directive)
        # Unknown arm — REJECT to {} (never fall through to the production path).
        return _mk({}, "rejected", signals, None)
    except Exception as e:  # noqa: BLE001
        log.debug("arm_recommendations failed (fail-open): %s", e)
        return ArmOutcome(recs={}, status="error", audit={"arm": arm, "status": "error"})
