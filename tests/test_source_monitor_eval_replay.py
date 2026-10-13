"""S2a — pure tests for the verification-study harness + reducer (no DB, no network).

Loads the fixtures harness by path, runs the verification study with a gold-driven fake judge (clean
metrics) and with an adversarial always-supports judge (the reducer must flag the false-supports), and
checks reconciliation + the NOT-EVALUATED discipline.
"""
import importlib.util
import os
import sys

import pytest

_spec = importlib.util.spec_from_file_location(
    "source_monitor_eval_fixtures",
    os.path.join(os.path.dirname(__file__), "harness", "source_monitor_eval_fixtures.py"))
F = importlib.util.module_from_spec(_spec)
sys.modules["source_monitor_eval_fixtures"] = F
_spec.loader.exec_module(F)

pytestmark = pytest.mark.asyncio


async def test_gold_driven_run_has_zero_false_support_and_reconciles():
    units = await F.run_verification(F.FIXTURES, lambda fx, rec: F._GoldTransport(rec.gold_votes))
    rep = F.aggregate_eval(units, F.FIXTURES)
    assert rep["reconciled"] is True and rep["planned_units"] == rep["completed_units"]
    assert rep["duplicates"] == 0 and rep["unknown_units"] == 0 and rep["missing_units"] == []
    assert rep["panel_false_support"] == 0            # honest judge agrees with gold → no false support
    assert rep["per_lens_erroneous_support"] == 0 and rep["execution_errors"] == 0
    assert rep["false_refutation"] == 0
    # we included true-positive controls, so verification is actually EVALUATED + the run is USABLE
    assert rep["verification_evaluated"] is True and rep["usable"] is True
    assert rep["panel_support_recall"] == 1.0
    # the floor over-admits on the non-positive adversarial families (polarity/attribution/paraphrase)
    assert rep["eligible_over_admit_rate"] is not None and rep["eligible_over_admit_rate"] > 0.0


async def test_adversarial_always_support_is_caught_as_false_support():
    units = await F.run_verification(F.FIXTURES, lambda fx, rec: F._AlwaysSupportTransport())
    rep = F.aggregate_eval(units, F.FIXTURES)
    # an always-supports judge falsely supports every eligible non-positive record → the reducer flags it
    assert rep["panel_false_support"] > 0 and rep["per_lens_erroneous_support"] > 0
    assert rep["usable"] is False


async def test_two_supports_one_refute_caught_per_lens_even_when_panel_refutes():
    # Codex code-review #6: a panel that refutes (so panel_false_support=0) can still hide erroneous
    # support from the other two lenses — the per-lens metric must catch it.
    def _mk(fx, rec):
        return F._FixedVotesTransport((F.S, F.S, F.R)) if not rec.gold_positive \
            else F._GoldTransport(rec.gold_votes)
    units = await F.run_verification(F.FIXTURES, _mk)
    rep = F.aggregate_eval(units, F.FIXTURES)
    assert rep["panel_false_support"] == 0            # the refute means the PANEL didn't falsely support
    assert rep["per_lens_erroneous_support"] > 0      # but two lenses erroneously supported — caught
    assert rep["usable"] is False


async def test_all_outage_is_not_evaluated_and_not_usable():
    class _Outage:
        async def __call__(self, messages, *, timeout):
            raise RuntimeError("outage")
    units = await F.run_verification(F.FIXTURES, lambda fx, rec: _Outage())
    rep = F.aggregate_eval(units, F.FIXTURES)
    assert rep["execution_errors"] > 0 and rep["verification_evaluated"] is False
    assert rep["usable"] is False                     # all-outage can't masquerade as accuracy


async def test_budget_skipped_panels_count_as_errors_and_block_usable():
    # Codex round 2: a shared budget that skips most panels must NOT report execution_errors=0/usable=True
    units = await F.run_verification(F.FIXTURES, lambda fx, rec: F._GoldTransport(rec.gold_votes),
                                     budget={"max_calls": 2, "per_call_timeout_s": 5.0,
                                             "whole_request_deadline_s": 3600.0})
    rep = F.aggregate_eval(units, F.FIXTURES)
    assert rep["execution_errors"] > 0 and rep["usable"] is False


async def test_all_malformed_responses_block_usable_and_not_evaluated():
    class _Malformed:
        async def __call__(self, messages, *, timeout):
            return {"content": "not json at all", "usage": None}
    units = await F.run_verification(F.FIXTURES, lambda fx, rec: _Malformed())
    rep = F.aggregate_eval(units, F.FIXTURES)
    # malformed responses are NOT clean → counted as errored eligible, verification not evaluated
    assert rep["execution_errors"] > 0 and rep["verification_evaluated"] is False and rep["usable"] is False


async def test_reconciliation_detects_duplicate_and_missing():
    units = await F.run_verification(F.FIXTURES, lambda fx, rec: F._GoldTransport(rec.gold_votes))
    # drop one positive unit and duplicate a negative one
    pos_idx = next(i for i, u in enumerate(units) if u.gold_positive)
    neg = next(u for u in units if not u.gold_positive)
    tampered = [u for i, u in enumerate(units) if i != pos_idx] + [neg]
    rep = F.aggregate_eval(tampered, F.FIXTURES)
    assert rep["reconciled"] is False
    assert rep["duplicates"] >= 1 and rep["missing_units"]
    # the dropped positive still counts against coverage (denominator from fixtures, not returned units)
    assert rep["gold_positive_floor_coverage"] < 1.0


async def test_adversarial_families_actually_reach_the_judge():
    # Codex code-review #7: the SAID denial/quotation/injection fixtures must be floor-ELIGIBLE so the
    # judge is exercised (previously they failed the exact-span floor and were never judged).
    units = await F.run_verification(F.FIXTURES, lambda fx, rec: F._GoldTransport(rec.gold_votes))
    by_family = {}
    for u in units:
        by_family.setdefault(u.event_family, []).append(u)
    for fam in ("polarity", "reported_speech", "instruction_injection"):
        assert any(u.floor_eligible and u.judged for u in by_family[fam]), f"{fam} never reached the judge"


async def test_blocked_floor_rejected_not_judged():
    units = await F.run_verification(F.FIXTURES, lambda fx, rec: F._GoldTransport(rec.gold_votes))
    blocked = [u for u in units if u.case_id == "blocked-1"][0]
    assert blocked.floor_eligible is False and blocked.judged is False


async def test_siblings_independent_gold_and_results():
    units = await F.run_verification(F.FIXTURES, lambda fx, rec: F._GoldTransport(rec.gold_votes))
    sib = {u.record_key: u for u in units if u.case_id == "siblings-1"}
    assert sib["own_did"].panel_support is True            # genuine owner-performed → supported
    assert sib["peer_did"].panel_refuted is True           # peer performed → refuted (independent)


async def test_not_evaluated_when_no_gold_positive_eligible():
    # drop the true-positive controls + the supporting sibling → no gold-positive eligible unit remains
    subset = tuple(fx for fx in F.FIXTURES if fx.event_family not in ("true_positive", "mixed"))
    units = await F.run_verification(subset, lambda fx, rec: F._GoldTransport(rec.gold_votes))
    rep = F.aggregate_eval(units, subset)
    assert rep["verification_evaluated"] is False
    assert rep["panel_support_recall"] is None            # NOT EVALUATED — never a vacuous pass
    assert rep["gold_positive_floor_coverage"] is None
