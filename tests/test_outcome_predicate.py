"""Phase-0 step 4 — the OutcomePredicate seam (Law 1/6).

The seam is the single typed place a drive declares WHAT committed-state transition authorizes
its discharge. It was CREATED in Phase 0 (empty ⇒ byte-identical) and wired into dispatch in
Phase 0.5; Phase-1 per-drive sessions now home real predicates (see DRIVES_WITH_PREDICATES). These
tests pin: the identity default's meaning, clamping, which drives register a predicate, and the
accessor's "None ⇒ handler-reported strength" contract.
"""
import pytest

from nmem_sym import config as sym_config
from nmem_sym import drive_registry as reg
from nmem_sym.drive_registry import OutcomePredicate, IDENTITY_PREDICATE
from nmem_sym.drives import DriveAccumulator
from nmem_sym.concerns import concern_key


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


# ── Phase-1 invariant: only HOMED (drive, target_kind) pairs register a predicate ─────
# The seam was empty in Phase 0 (byte-identical). Each Phase-1 per-drive session homes ITS OWN
# predicate — so this allow-list grows append-only (one line per session), mirroring the LLM-guard's
# `KNOWN_LLM_FEED_VIOLATIONS`. A predicate registered for a pair NOT in the set fails (an unhomed
# drive slipped a predicate in without updating this guard); a pair in the set with NO predicate
# fails (a home was reverted). Both directions keep the seam's wiring and this guard in lockstep.
PHASE1_HOMED_PREDICATES = {
    ("integration", "link"),             # Integration Phase-1: grounding-target predicate (Law 1/2)
    ("integration", "sensory_cluster"),  #   "
    ("uncertainty", "prediction"),       # Uncertainty Phase-1: grounding-verdict predicate (Law 1/6)
    ("uncertainty", "speculation"),      #   "
    ("recall", "recall_query"),          # Recall Phase-1 (the reference loop): pure surface re-gate
    ("competence", "capability"),        # Competence Phase-1: Law-6 capability feed-not-discharge belt
    ("maintain", "actuator_availability"),  # A8 maintain: Law-6 availability feed-not-discharge belt
}


def test_registered_predicates_are_exactly_the_homed_set():
    registered = {(name, kind)
                  for name, spec in reg.DRIVE_REGISTRY.items()
                  for kind in spec.outcome_predicates}
    assert registered == PHASE1_HOMED_PREDICATES


def test_accessor_returns_none_when_unregistered():
    assert reg.outcome_predicate_for("competence", "not_a_kind") is None   # homed drive, wrong kind
    assert reg.outcome_predicate_for("no_such_drive", "whatever") is None
    assert reg.outcome_predicate_for("recall", "nonexistent_kind") is None


def test_accessor_returns_the_homed_predicate():
    """A homed pair resolves to its registered predicate."""
    assert reg.outcome_predicate_for("recall", "recall_query") is reg.RECALL_SURFACE_PREDICATE
    assert reg.outcome_predicate_for("competence", "capability") is reg.COMPETENCE_CAPABILITY_PREDICATE


# ── authorize_discharge: the single dispatch consult point (Phase 0.5) ────────

def test_authorize_discharge_verbatim_without_predicate():
    """Phase-0/diffuse: no predicate (or target_kind=None) ⇒ the reported strength verbatim."""
    assert reg.authorize_discharge("coherence", "hypothesis", 0.6) == 0.6
    assert reg.authorize_discharge("coherence", None, 0.6) == 0.6
    assert reg.authorize_discharge("no_such_drive", "x", 0.6) == 0.6


def test_authorize_discharge_applies_registered_predicate(monkeypatch):
    veto = OutcomePredicate(fn=lambda *, reported, **_: 0.0)
    monkeypatch.setitem(reg.DRIVE_REGISTRY["coherence"].outcome_predicates, "hypothesis", veto)
    assert reg.authorize_discharge("coherence", "hypothesis", 1.0) == 0.0
    # a DIFFERENT kind on the same drive is unaffected
    assert reg.authorize_discharge("coherence", "edge_pair", 1.0) == 1.0


@pytest.mark.asyncio
async def test_registered_predicate_regates_real_dispatch(monkeypatch):
    """The payoff: registering a predicate in a spec's `outcome_predicates` re-gates ACTUAL
    settlement in tick() — no edit to drives.py. Here a veto predicate for coherence/hypothesis
    turns a handler's full 1.0 into 0.0, so the start payment is refunded and the concern returns
    to its original pressure (re-fires), instead of the byte-identical 0.5 relief a full outcome
    would give (cf. test_relief_engine.test_start_payment_on_success_totals_full_satisfaction)."""
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    monkeypatch.setattr(sym_config.settings, "drives_relief_engine", True)
    veto = OutcomePredicate(fn=lambda *, reported, **_: 0.0)
    monkeypatch.setitem(reg.DRIVE_REGISTRY["coherence"].outcome_predicates, "hypothesis", veto)

    acc = DriveAccumulator()
    acc.concerns.reinforce("coherence", "hypothesis", {"hypothesis_id": 1}, 1.0, "h1", 3.0)
    key = concern_key("coherence", "hypothesis", {"hypothesis_id": 1})

    async def full(_intent):
        return 1.0                       # handler claims full success …

    acc.on_intent(full)
    await acc.tick(dt=0.0)

    c = acc.concerns.get(key)
    assert c is not None
    assert c.pressure == pytest.approx(1.0)   # … but the predicate vetoed → nothing discharged


@pytest.mark.asyncio
async def test_predicate_lowering_completion_does_not_strand_async_guard(monkeypatch):
    """A predicate that lowers a genuine async COMPLETION (handler reported 1.0) to a partial
    authorized strength must still RELEASE the in-flight guard — guard release keys on the reported
    completion, not the authorized amount (codex). Otherwise finished outward work looks pending
    forever. Relief still reflects the authorized (partial) value."""
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    monkeypatch.setattr(sym_config.settings, "drives_relief_engine", True)
    monkeypatch.setattr(sym_config.settings, "drives_outward_actions", ["explore"])  # async
    partial = OutcomePredicate(fn=lambda *, reported, **_: 0.3)
    monkeypatch.setitem(reg.DRIVE_REGISTRY["novelty"].outcome_predicates, "region", partial)

    acc = DriveAccumulator()
    acc.concerns.reinforce("novelty", "region", {"region": "x"}, 1.0, "gap", 3.0)
    key = concern_key("novelty", "region", {"region": "x"})

    async def completed(_intent):
        return 1.0                        # the outward action genuinely completed

    acc.on_intent(completed)
    await acc.tick(dt=0.0)

    c = acc.concerns.get(key)
    assert c is not None
    assert c.acting is False                        # guard RELEASED (completion reported), not stranded
    assert c.pressure == pytest.approx(1.0 - 0.4 * 0.3)   # relief uses the authorized 0.3
