"""A6 — the deliberative relief-action selector.

Replaces the static ``DRIVE_ACTIONS`` 1:1 map (drives.py) with a decision function that,
given the drive that fired and the specific problem it named (its top concern), chooses the
**action that genuinely relieves the pressure** — reconcile a contradiction, seek information,
verify a prediction, ground a link — *never sleep*. This is the fix for the core defect:
coherence pressure used to route to ``dreamstate``, so the system relieved a pressure to act by
going back to sleep, which generated speculative hypotheses, which raised more pressure. There
is no ``dreamstate`` in this vocabulary; dreamstate is periodic-only (nightly consolidation).

**Structural routing (this module, no LLM).** The concern's ``target_kind`` almost always
determines the right action — the taxonomy is small and known (see ``CONCERN_KIND_RELIEF``).
When a drive fires *diffuse* (no concern names a specific object) the drive's own character
picks the action (``DRIVE_DEFAULT_RELIEF``). Structural routing is a *complete* decision
function: every case yields a concrete, real action. ``ambiguous`` is advisory — it flags the
cases a later LLM pass (A6b) could refine (an unknown concern kind, or diffuse coherence with
no single obvious contradiction) — but even then a concrete fallback action is returned, never
a stub.

The bridge dispatches the chosen action string through its existing handlers
(``_handle_drive_intent``); the only genuinely new actions are ``reconcile`` (coherence's real
relief) and ``defer`` (nothing worth doing now — the pressure honestly persists).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from nmem_sym import drive_registry

if TYPE_CHECKING:  # avoid a circular import at runtime — only the type is needed
    from .concerns import Concern


# ── Relief-action vocabulary ─────────────────────────────────────────────
# The typed actions the selector may choose. Each maps to a bridge handler in
# _handle_drive_intent. NOTE the deliberate absence of 'dreamstate'.
RECONCILE = "reconcile"          # NEW — resolve a named contradiction (evidence-gated belief revision)
SEEK_EXPLORE = "explore"         # activate/seek info in an underexplored region (existing handler)
VERIFY = "verify"               # ground an overdue prediction / low-confidence item (existing, no dreamstate)
EXTRACT = "extract"             # close a competence/knowledge gap by extracting from LTM (existing)
GROUND_SENSORY = "ground_sensory"  # (re)ground a link / sensory cluster (existing, host-actuated)
COMMUNICATE = "communicate"      # produce speech / reach a peer (existing, host-actuated)
SOCIALIZE = "socialize"          # companion lane — relational outreach (host-actuated stub in C1)
RECALL = "recall"               # ask nmem to surface memory/skills for a query (existing)
DEFER = "defer"                 # NEW — no good action now; the pressure honestly persists
RECKON = "reckon"               # A7 — face a papered-over contradiction (guilt's only honest relief)
IMPROVE_CAPABILITY = "improve_capability"  # §6.4 competence contract — improve a weak capability via
                                # remedy (workaround → acquisition); deferred-outward, discharges only
                                # on VERIFIED recovery (the competence projection), not on the action.
RESTORE_CAPABILITY = "restore_capability"  # A8 maintain — an actuator the agent NEEDS has gone
                                # unavailable: ask remedy for an owned workaround. Deliberately a
                                # SEPARATE action from improve_capability even though both delegate to
                                # remedy: the handler records discharge + backoff under its OWN drive,
                                # and sharing the action would credit maintain's attempts to
                                # competence's success EWMA and backoff ledger. Deferred-outward —
                                # discharges only when the maintain projection verifies availability
                                # returned, never on the action.

RELIEF_ACTIONS: frozenset[str] = frozenset({
    RECONCILE, SEEK_EXPLORE, VERIFY, EXTRACT, GROUND_SENSORY, COMMUNICATE, SOCIALIZE, RECALL, DEFER,
    RECKON, IMPROVE_CAPABILITY, RESTORE_CAPABILITY,
})


# ── Structural routing tables ────────────────────────────────────────────
# Concern target_kind → relief action. This is the primary, most-specific route: the concern
# names the exact object, so its kind determines what would actually discharge it. Taxonomy
# from the ConcernSpec registry (drives.py) + mirrored concerns (bridge.py):
#   coherence:   hypothesis (disputed), edge_pair (contradiction)  → reconcile
#   uncertainty: prediction (overdue)                              → verify
#   competence:  capability (limitation/degraded)                  → extract (close the gap)
#   novelty:     region (coverage gap)                             → explore
#   integration: link (grounding revoked), sensory_cluster         → ground_sensory
#   recall:      recall_query                                      → recall
#   curiosity:   curiosity_signal (mirrored)                       → explore (seek information)
# Generated from each drive's `kind_relief` slice in drive_registry (Stage B); the per-drive
# routing (coherence: hypothesis/edge_pair→reconcile, competence: capability→extract, …) now lives
# in the specs. curiosity_signal (mirrored, not a spec concern kind) is contributed by novelty.
CONCERN_KIND_RELIEF: dict[str, str] = drive_registry.build_concern_kind_relief()

# Drive → relief action for the DIFFUSE case (the drive fired with no object-bound concern).
# Character of the drive picks the action. Coherence's diffuse relief is RECONCILE (work the
# single most-pressing existing contradiction, if any) — explicitly NOT dreamstate. A drive
# with no sensible diffuse action defers.
DRIVE_DEFAULT_RELIEF: dict[str, str] = drive_registry.build_drive_default_relief()


@dataclass(frozen=True)
class ReliefDecision:
    """The selector's verdict: which action, why, and whether an LLM pass could refine it."""
    action: str
    rationale: str
    ambiguous: bool = False       # advisory: a later LLM pass (A6b) could improve this choice


def select_relief_action(drive_name: str, concern: "Concern | None") -> ReliefDecision:
    """Choose the action that best relieves this fired drive's pressure.

    Pure, deterministic, no I/O. `concern` is the drive's top (non-guarded) concern, or None
    for a diffuse firing. Always returns a concrete, real action — never a stub, never
    dreamstate.
    """
    # 0) §6.4 competence contract: a CONTRACT competence/capability concern routes to the convergent
    # remedy action (workaround→acquisition), NOT the legacy EXTRACT. is_contract is only set by the
    # competence projection (flag-gated), so this is implicitly gated — byte-identical when off.
    if (concern is not None and getattr(concern, "is_contract", False)
            and drive_name == "competence" and concern.target_kind == "capability"):
        return ReliefDecision(
            IMPROVE_CAPABILITY,
            rationale="competence contract: weak capability → improve via remedy (workaround/acquisition)",
        )
    # 0b) Part II slice 3a (ASK-human): a concern the agent can't resolve alone → seek the answer
    # OUTWARD (communicate/ask a person), overriding its kind's internal relief (e.g. a curiosity
    # signal's default `explore`). `needs_outward` is set only by the curiosity mirror when
    # ask_human_enabled AND the uncertainty gate passes, so this is implicitly flag-gated —
    # byte-identical when off. Checked before the kind table so it wins over the internal route.
    if concern is not None and getattr(concern, "needs_outward", False):
        return ReliefDecision(
            COMMUNICATE,
            rationale=f"{drive_name} concern can't resolve alone → ask a person (communicate)",
        )
    # 1) Object-bound: the concern's kind is the strongest signal.
    if concern is not None:
        kind = concern.target_kind
        action = CONCERN_KIND_RELIEF.get(kind)
        if action is not None:
            return ReliefDecision(
                action,
                rationale=f"{drive_name} concern kind '{kind}' → {action}",
            )
        # Unknown concern kind: fall back to the drive default, but flag it — this is exactly
        # the tail an LLM pass (A6b) should reason about ("given THIS concern, which action?").
        fallback = DRIVE_DEFAULT_RELIEF.get(drive_name, DEFER)
        return ReliefDecision(
            fallback,
            rationale=f"{drive_name} concern kind '{kind}' unmapped → default {fallback}",
            ambiguous=True,
        )

    # 2) Diffuse: no concern names a specific object → the drive's default action.
    action = DRIVE_DEFAULT_RELIEF.get(drive_name)
    if action is None:
        return ReliefDecision(
            DEFER, rationale=f"{drive_name} has no diffuse relief action → defer",
            ambiguous=True,
        )
    # Diffuse coherence has no single named contradiction; reconcile will pick the most-pressing
    # existing one (or no-op → little discharge). Flag it as a candidate for LLM refinement.
    ambiguous = (drive_name == "coherence")
    return ReliefDecision(
        action, rationale=f"{drive_name} diffuse → {action}", ambiguous=ambiguous,
    )
