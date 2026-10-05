"""Bucket 2 — Phase 3: the sym-side operational competence estimator.

A SEPARATE policy from ``nmem_act.outcomes.competence_effect`` (the strict evidentiary one). That
policy is POSITIVE only on a verified deliverable — far too sparse to drive the live EWMA (the 2b
shadow shows most real successes are ``success_no_deliverable``, so the strict policy would FREEZE
the mean). This estimator reads the RUN wire envelope and decides one EWMA sample:

    competence_sample(run_wire) -> float | None        # None = record NO sample

The fix for **T006**: misclassified outcomes pinned ``self_capability_stats`` low → "I'm
incompetent" → premature give-up. Here a clean completed run lets the mean RECOVER, while the only
dent is a genuinely agent-attributed error. A wall, a provider fault, an ambiguous error, a budget
stop, an interruption — none are incompetence.

Decoupled from nmem_act (sym does not import the taxonomy): the enum STRINGS are mirrored below and
validated on every call, so a producer-side drift surfaces loudly as a coverage gap rather than a
silent misread. The validation mirrors ``OutcomeEvidence.__post_init__``/``from_wire`` — strict
``schema_version`` (no bool/float coercion), the error↔subtype invariant, and a well-formed child
histogram — so an envelope this policy would MISREAD is flagged, never sampled. Pure, synchronous,
no I/O, and it NEVER raises: the whole decision is unit-testable with a dict.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# ── mirrored nmem_act.outcomes enum strings (drift → coverage_gap, never a silent misread) ──────────
_WIRE_SCHEMA_VERSION = 1
_OUTCOME_CLASSES = frozenset({
    "success_with_deliverable", "success_no_deliverable", "empty_result", "constraint_blocked",
    "budget_exhausted", "error", "interrupted", "indeterminate",
})
_SUCCESS_CLASSES = frozenset({"success_with_deliverable", "success_no_deliverable"})
_FAILED_CHILD_CLASSES = frozenset({"error", "constraint_blocked"})
_ATTRIBUTIONS = frozenset({"agent", "environment", "unknown"})
_ERROR_SUBTYPES = frozenset({
    "invalid_arguments", "not_found", "verification_rejected", "execution_fault", "provider_fault",
    "timeout", "rate_limited",
})


@dataclass(frozen=True, slots=True)
class SampleDecision:
    """A decision-stable verdict. ``value`` is the EWMA sample to record (or None = record nothing);
    ``reason`` is a stable code for the coverage counters; ``coverage_gap`` is True only when the
    envelope could not be USED (malformed / non-run / wrong-owner / producer drift) — a hole in the
    projection, which must be distinguished from a legitimate policy neutral so a shadow rollout can
    see how much competence evidence it is MISSING vs. correctly declining to sample. A fresh
    instance is built per call (no shared singletons) so a caller cannot poison a later decision."""

    value: float | None
    reason: str
    coverage_gap: bool = False

    @property
    def recorded(self) -> bool:
        return self.value is not None


def _gap(reason: str) -> SampleDecision:
    return SampleDecision(None, reason, coverage_gap=True)


def decide_competence_sample(run_wire: Any, *, expected_owner: str | None = None) -> SampleDecision:
    """Decide the competence EWMA sample for ONE run envelope. Never raises: a malformed, drifted, or
    off-policy envelope yields ``value=None`` with a stable reason (``coverage_gap=True`` when the
    envelope was unusable). The ONLY dent is an agent-attributed ERROR; the ONLY credit is a clean
    completed success (≥1 child, no failed child). See the policy table in the Phase-3 design doc."""
    if not isinstance(run_wire, dict):
        return _gap("malformed")

    # strict schema gate — mirror OutcomeEvidence.from_wire (bool/float are NOT a valid version)
    sv = run_wire.get("schema_version")
    if isinstance(sv, bool) or not isinstance(sv, int) or sv != _WIRE_SCHEMA_VERSION:
        return _gap("bad_schema_version")
    if run_wire.get("subject_kind") != "run":
        return _gap("not_a_run")

    owner = run_wire.get("owner_scope")
    if type(owner) is not str or not owner.strip():
        return _gap("malformed")
    if expected_owner is not None and owner != expected_owner:
        return _gap("wrong_owner")

    # exact `type() is str` (not isinstance) on every mirrored enum: a str subclass with a disabled
    # __hash__ would make the `in frozenset` membership test RAISE — the type gate short-circuits
    # before it, keeping "never raises" absolute for any JSON-decoded value.
    oc = run_wire.get("outcome_class")
    if type(oc) is not str or oc not in _OUTCOME_CLASSES:
        return _gap("unknown_class")

    attribution = run_wire.get("attribution", "unknown")          # from_wire defaults a missing one to unknown
    if type(attribution) is not str or attribution not in _ATTRIBUTIONS:
        return _gap("unknown_attribution")

    # error↔subtype invariant (mirror OutcomeEvidence.__post_init__): an ERROR must carry a known
    # subtype; a non-ERROR must not carry one. A drift here would misread which errors we trust.
    subtype = run_wire.get("error_subtype")
    if oc == "error":
        if type(subtype) is not str or subtype not in _ERROR_SUBTYPES:
            return _gap("unknown_subtype")
    elif subtype is not None:
        return _gap("unexpected_subtype")

    # the child histogram must be PRESENT and well-formed — to_wire always emits it, so a missing or
    # malformed one is drift (and must not collapse to a legitimate zero-children neutral). `type() is`
    # (not isinstance) rejects bool counts (bool ⊂ int) and any subclass with overridden dunders.
    children = run_wire.get("child_class_counts")
    if not isinstance(children, dict):
        return _gap("malformed_children")
    failed = 0
    total = 0
    for k, n in children.items():
        if type(k) is not str or k not in _OUTCOME_CLASSES or type(n) is not int or n < 0:
            return _gap("malformed_children")
        total += n
        if k in _FAILED_CHILD_CLASSES:
            failed += n

    # ── the policy ──────────────────────────────────────────────────────────────────────────────
    # decided from the SAME `.items()` scan used to validate (no second accessor to disagree with it).
    if oc in _SUCCESS_CLASSES:
        if total == 0:
            return SampleDecision(None, "success_zero_children")      # zero-work self-certification
        if failed > 0:
            return SampleDecision(None, "success_with_failed_child")  # don't credit a masked rejection/wall
        return SampleDecision(1.0, "clean_success")                   # a clean completed run → EWMA recovers

    if oc == "error":
        # the ONE legitimate dent — mirrors competence_effect(ERROR, AGENT) == NEGATIVE. A provider
        # fault / timeout / ambiguous (unknown) error is NEVER incompetence (T006); a verifier
        # rejection defaults to unknown → error_not_agent, consistent with that policy.
        if attribution == "agent":
            return SampleDecision(0.0, "agent_error")
        return SampleDecision(None, "error_not_agent")

    if oc == "constraint_blocked":
        return SampleDecision(None, "constraint_blocked")             # a wall is not incompetence (T132/T133)

    # budget_exhausted / interrupted / empty_result / indeterminate → missing achievement / external
    # stop, never incompetence.
    return SampleDecision(None, "non_competence_class")


def competence_sample(run_wire: Any, *, expected_owner: str | None = None) -> float | None:
    """The named policy from the design doc: the EWMA sample for a run, or None to record nothing.
    Thin convenience over :func:`decide_competence_sample` (which also carries the coverage reason the
    seam's counters key on)."""
    return decide_competence_sample(run_wire, expected_owner=expected_owner).value
