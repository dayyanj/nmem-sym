"""Phase-0 step 4 — the OutcomePredicate seam (Law 1/6).

The seam is the single typed place a drive declares WHAT committed-state transition authorizes
its discharge. In Phase 0 it is CREATED but not wired into dispatch, and every spec's
`outcome_predicates` is empty — so runtime is byte-identical. These tests pin: the identity
default's meaning, clamping, the empty-in-Phase-0 invariant (no dispatch change), and the
accessor's "None ⇒ handler-reported strength" contract.
"""
import pytest

from nmem_sym import drive_registry as reg
from nmem_sym.drive_registry import OutcomePredicate, IDENTITY_PREDICATE


# ── Identity default: authorize exactly what the handler reported ─────────────

@pytest.mark.parametrize("reported", [0.0, 0.3, 0.6, 1.0])
def test_identity_predicate_returns_reported(reported):
    assert IDENTITY_PREDICATE.evaluate(reported=reported) == pytest.approx(reported)


def test_identity_predicate_ignores_extra_context():
    assert IDENTITY_PREDICATE.evaluate(reported=0.4, before=1, after=2, concern=object()) == \
        pytest.approx(0.4)


# ── evaluate() clamps to [0, 1] regardless of the fn ──────────────────────────

def test_evaluate_clamps_out_of_range():
    hot = OutcomePredicate(fn=lambda *, reported, **_: 5.0)
    cold = OutcomePredicate(fn=lambda *, reported, **_: -2.0)
    assert hot.evaluate(reported=0.5) == 1.0
    assert cold.evaluate(reported=0.5) == 0.0


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), "oops"])
def test_evaluate_rejects_non_finite_as_zero(bad):
    """A non-finite/uninterpretable predicate result must NOT authorize a full discharge — NaN
    would slip through `max(0,min(1,x))` as 1.0 (codex). Treated as 0.0 (authorized nothing)."""
    p = OutcomePredicate(fn=lambda *, reported, **_: bad)
    assert p.evaluate(reported=1.0) == 0.0


def test_predicate_can_gate_on_committed_state():
    """A predicate may DISCHARGE only on a verified transition (Law 1) — here, only if
    `improved` is True in the committed-state context, else 0.0 regardless of what was reported."""
    p = OutcomePredicate(fn=lambda *, reported, improved, **_: reported if improved else 0.0)
    assert p.evaluate(reported=1.0, improved=True) == 1.0
    assert p.evaluate(reported=1.0, improved=False) == 0.0


# ── Phase-0 invariant: the seam is UNWIRED (empty) for every drive ────────────

def test_no_predicate_registered_in_phase0():
    """Byte-identity: no spec registers a predicate yet, so dispatch uses the handler-reported
    strength verbatim. A Phase-1 session that homes a real predicate will (intentionally) fail
    this — a signal to update the seam's wiring + this guard together."""
    for name, spec in reg.DRIVE_REGISTRY.items():
        assert spec.outcome_predicates == {}, f"{name} registered a predicate before dispatch wiring"


def test_accessor_returns_none_when_unregistered():
    assert reg.outcome_predicate_for("competence", "capability") is None
    assert reg.outcome_predicate_for("recall", "recall_query") is None
    assert reg.outcome_predicate_for("no_such_drive", "whatever") is None
