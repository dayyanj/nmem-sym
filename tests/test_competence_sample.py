"""Phase-3 competence estimator policy (nmem_sym/competence_sample.py). Pure, no Postgres.

The operational EWMA sample for an ACTION-RUN envelope. The contract that the live T006 fix depends
on: a clean completed run lets the mean RECOVER (1.0), the ONLY dent is an agent_attributed error
(0.0), and every ambiguous / environment / wall / stop case records NOTHING (None) so a false
failure can never pin competence low again. Decision-stable: every verdict carries a reason code,
and an unusable envelope is a flagged coverage_gap, distinct from a policy neutral."""
from __future__ import annotations

from nmem_sym.competence_sample import competence_sample, decide_competence_sample


def _run(outcome_class, *, attribution="unknown", children=None, owner="agent:agent_m", **extra):
    wire = {
        "schema_version": 1,
        "subject_kind": "run",
        "owner_scope": owner,
        "outcome_class": outcome_class,
        "attribution": attribution,
        "child_class_counts": {} if children is None else children,
    }
    if outcome_class == "error":          # the producer's error↔subtype invariant: an ERROR must carry one
        wire["error_subtype"] = "execution_fault"
    wire.update(extra)                    # explicit extras (incl. error_subtype) win
    return wire


# ── the two RECORDED verdicts ───────────────────────────────────────────────────────────────────

def test_clean_completed_success_records_full_credit():
    for cls in ("success_with_deliverable", "success_no_deliverable"):
        d = decide_competence_sample(_run(cls, children={"success_no_deliverable": 3}))
        assert d.value == 1.0 and d.reason == "clean_success" and d.recorded and not d.coverage_gap


def test_agent_attributed_error_is_the_one_dent():
    d = decide_competence_sample(_run("error", attribution="agent",
                                      children={"error": 1}, error_subtype="invalid_arguments"))
    assert d.value == 0.0 and d.reason == "agent_error" and d.recorded


# ── the T006 guards: these must NEVER dent (value is None) ─────────────────────────────────────────

def test_environment_and_unknown_errors_never_dent():
    for attr in ("environment", "unknown"):
        d = decide_competence_sample(_run("error", attribution=attr, children={"error": 1}))
        assert d.value is None and d.reason == "error_not_agent" and not d.coverage_gap


def test_verifier_rejection_defaults_unknown_and_does_not_dent():
    # VERIFICATION_REJECTED → ERROR/unknown by the producer → error_not_agent (no proven agent fault)
    d = decide_competence_sample(_run("error", attribution="unknown",
                                      children={"error": 1}, error_subtype="verification_rejected"))
    assert d.value is None and d.reason == "error_not_agent"


def test_wall_is_not_incompetence():
    d = decide_competence_sample(_run("constraint_blocked", children={"constraint_blocked": 1}))
    assert d.value is None and d.reason == "constraint_blocked" and not d.coverage_gap


def test_budget_interrupt_empty_indeterminate_record_nothing():
    for cls in ("budget_exhausted", "interrupted", "empty_result", "indeterminate"):
        d = decide_competence_sample(_run(cls, children={"success_no_deliverable": 1}))
        assert d.value is None and d.reason == "non_competence_class"


# ── the success-children anti-mask nuances ──────────────────────────────────────────────────────

def test_zero_work_self_certification_is_not_credited():
    d = decide_competence_sample(_run("success_with_deliverable", children={}))
    assert d.value is None and d.reason == "success_zero_children"


def test_success_masking_a_failed_child_is_not_credited():
    # a plain success whose child histogram exposes a rejected verifier / blocked child
    for bad in ("error", "constraint_blocked"):
        d = decide_competence_sample(
            _run("success_no_deliverable", children={bad: 1, "success_no_deliverable": 2}))
        assert d.value is None and d.reason == "success_with_failed_child"


# ── coverage gaps: unusable envelopes are flagged, never a silent neutral ──────────────────────────

def test_non_run_subject_is_a_coverage_gap():
    d = decide_competence_sample(_run("error", attribution="agent") | {"subject_kind": "call"})
    assert d.value is None and d.coverage_gap and d.reason == "not_a_run"


def test_bad_schema_version_is_a_coverage_gap():
    d = decide_competence_sample(_run("success_no_deliverable") | {"schema_version": 2})
    assert d.coverage_gap and d.reason == "bad_schema_version"


def test_unknown_class_and_attribution_are_coverage_gaps():
    assert decide_competence_sample(_run("teleported", children={"error": 1})).reason == "unknown_class"
    bad_attr = decide_competence_sample(_run("error", attribution="the_weather"))
    assert bad_attr.coverage_gap and bad_attr.reason == "unknown_attribution"


def test_malformed_children_is_a_coverage_gap():
    assert decide_competence_sample(_run("success_no_deliverable", children=["error"])).reason == "malformed_children"
    assert decide_competence_sample(_run("success_no_deliverable", children={"error": -1})).reason == "malformed_children"
    assert decide_competence_sample(_run("success_no_deliverable", children={"phantom": 1})).reason == "malformed_children"
    # a bool count is not a valid integer count
    assert decide_competence_sample(_run("success_no_deliverable", children={"error": True})).reason == "malformed_children"


def test_non_dict_envelope_is_a_coverage_gap():
    for junk in (None, "run", 42, ["run"]):
        d = decide_competence_sample(junk)
        assert d.value is None and d.coverage_gap and d.reason == "malformed"


def test_wrong_owner_is_a_coverage_gap_only_when_expected_supplied():
    w = _run("success_no_deliverable", children={"success_no_deliverable": 1}, owner="agent:agent_t")
    assert decide_competence_sample(w, expected_owner="agent:agent_m").reason == "wrong_owner"
    # no expectation supplied → owner is not checked, policy proceeds
    assert decide_competence_sample(w).value == 1.0


# ── producer-drift hardening: these must be coverage gaps, and NEVER raise ─────────────────────────

def test_error_without_a_valid_subtype_is_a_coverage_gap():
    # the producer invariant: an ERROR must carry a known subtype. Missing / None / unknown = drift.
    base = {"schema_version": 1, "subject_kind": "run", "owner_scope": "agent:agent_m",
            "outcome_class": "error", "attribution": "agent", "child_class_counts": {"error": 1}}
    assert decide_competence_sample(base).reason == "unknown_subtype"                      # missing
    assert decide_competence_sample(base | {"error_subtype": None}).reason == "unknown_subtype"
    assert decide_competence_sample(base | {"error_subtype": "future_err"}).reason == "unknown_subtype"
    for d in (decide_competence_sample(base),
              decide_competence_sample(base | {"error_subtype": "future_err"})):
        assert d.value is None and d.coverage_gap                                          # never a false dent


def test_non_error_carrying_a_subtype_is_a_coverage_gap():
    d = decide_competence_sample(_run("success_no_deliverable", children={"success_no_deliverable": 1},
                                      error_subtype="timeout"))
    assert d.value is None and d.coverage_gap and d.reason == "unexpected_subtype"


def test_unhashable_enums_do_not_raise():
    # `[] in frozenset` would TypeError — the function must survive it as a coverage gap
    assert decide_competence_sample(_run("success_no_deliverable") | {"outcome_class": []}).reason == "unknown_class"
    assert decide_competence_sample(_run("error", attribution="agent") | {"attribution": {}}).reason == "unknown_attribution"


def test_schema_version_bool_or_float_is_a_coverage_gap():
    # True == 1 and 1.0 == 1 in Python — the strict gate must still reject them (mirrors from_wire)
    for bad in (True, 1.0, "1", None):
        d = decide_competence_sample(_run("success_no_deliverable", children={"success_no_deliverable": 1})
                                     | {"schema_version": bad})
        assert d.coverage_gap and d.reason == "bad_schema_version"


def test_missing_or_null_child_histogram_is_a_coverage_gap_not_zero_children():
    w = _run("success_no_deliverable")
    del w["child_class_counts"]
    assert decide_competence_sample(w).reason == "malformed_children"                      # missing ≠ {}
    assert decide_competence_sample(_run("success_no_deliverable") | {"child_class_counts": None}).reason \
        == "malformed_children"


def test_blank_or_nonstring_owner_is_a_coverage_gap():
    for bad in ("", "   ", None, []):
        d = decide_competence_sample(_run("success_no_deliverable", children={"success_no_deliverable": 1})
                                     | {"owner_scope": bad})
        assert d.coverage_gap and d.reason == "malformed"


def test_decision_is_stable_and_not_shared_across_calls():
    w = _run("constraint_blocked", children={"constraint_blocked": 1})
    a, b = decide_competence_sample(w), decide_competence_sample(w)
    assert a == b and a is not b                                                           # equal value, distinct instance


# ── the named convenience returns just the float|None ──────────────────────────────────────────────

def test_competence_sample_convenience_returns_value():
    assert competence_sample(_run("success_no_deliverable", children={"success_no_deliverable": 1})) == 1.0
    assert competence_sample(_run("error", attribution="agent", children={"error": 1})) == 0.0
    assert competence_sample(_run("error", attribution="environment")) is None
    assert competence_sample(_run("constraint_blocked", children={"constraint_blocked": 1})) is None
