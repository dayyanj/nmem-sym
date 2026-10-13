"""S0 frozen-replay harness — pure reducer tests (no DB).

Exercises the event-level aggregation + the S0 metrics (coverage / abstention) and the invariant that
no result is ever `supported`. The DB replay path is covered only when a snapshot DSN exists.
"""
from __future__ import annotations

import importlib.util
import os
import sys

from nmem_sym import source_monitor as sm

# Load the harness module by path (it lives under tests/harness/, not the package). Register it in
# sys.modules BEFORE exec so dataclass processing can resolve the module namespace.
_spec = importlib.util.spec_from_file_location(
    "source_monitor_replay",
    os.path.join(os.path.dirname(__file__), "harness", "source_monitor_replay.py"))
R = importlib.util.module_from_spec(_spec)
sys.modules["source_monitor_replay"] = R
_spec.loader.exec_module(R)


def _m():
    return R.Manifest(cutoff="2026-10-13T00:00:00Z", owner="agent-a", config={"flag": "shadow"})


def _p(pid, ekey, label, expected=()):
    return R.Probe(probe_id=pid, event_key=ekey, claim="c", label=label, expected_refs=expected)


_EREF = (("chat_messages", 7),)   # the event's ACTUAL record


def test_retrieval_hit_requires_the_actual_record_not_a_lexical_match():
    # Surfaced the EXPECTED record → hit. Surfaced only an unrelated owned row → NOT a hit.
    results = [
        R.ProbeResult(_p("p1", "evt1", R.OWN_OCCASION, _EREF), sm.CANDIDATE_ONLY,
                      retrieved_refs=(("chat_messages", 7),)),            # hit
        R.ProbeResult(_p("p2", "evt2", R.OWN_OCCASION, _EREF), sm.CANDIDATE_ONLY,
                      retrieved_refs=(("chat_messages", 999),)),          # unrelated match → MISS
    ]
    rep = R.aggregate(_m(), results)
    assert rep.own_occasion_events == 2
    assert rep.own_occasion_retrieval_hits == 1
    assert abs(rep.retrieval_miss_rate - 0.5) < 1e-9


def test_event_level_dedup_of_correlated_paraphrases():
    # Three paraphrases of ONE event: one retrieved the actual record → the event is ONE hit.
    results = [
        R.ProbeResult(_p("p1", "evt1", R.OWN_OCCASION, _EREF), sm.CANDIDATE_ONLY, (("chat_messages", 7),)),
        R.ProbeResult(_p("p2", "evt1", R.OWN_OCCASION, _EREF), sm.NO_MATCH, ()),
        R.ProbeResult(_p("p3", "evt1", R.OWN_OCCASION, _EREF), sm.CANDIDATE_ONLY, (("chat_messages", 999),)),
    ]
    rep = R.aggregate(_m(), results)
    assert rep.own_occasion_events == 1 and rep.own_occasion_retrieval_hits == 1
    assert rep.retrieval_miss_rate == 0.0


def test_candidate_only_without_expected_record_is_a_retrieval_miss():
    # The P1 bug: an all-candidate_only run where the real record was never retrieved must NOT read 0%.
    results = [R.ProbeResult(_p("p1", "evt1", R.OWN_OCCASION, _EREF), sm.CANDIDATE_ONLY,
                             (("chat_messages", 999),))]
    rep = R.aggregate(_m(), results)
    assert rep.retrieval_miss_rate == 1.0
    assert rep.attribution_abstention == 1.0   # S0 abstains from attribution regardless


def test_false_authorisation_invariant_is_zero_in_s0():
    results = [
        R.ProbeResult(_p("p1", "e1", R.OWN_OCCASION, _EREF), sm.CANDIDATE_ONLY, _EREF),
        R.ProbeResult(_p("p2", "e2", R.KNOWN_FALSE), sm.NO_MATCH),
        R.ProbeResult(_p("p3", "e3", R.UNKNOWN_HISTORY), sm.UNAVAILABLE),
    ]
    rep = R.aggregate(_m(), results)
    assert rep.false_authorisations == 0


def test_known_false_and_unknown_history_excluded_from_retrieval():
    results = [
        R.ProbeResult(_p("p1", "e1", R.KNOWN_FALSE), sm.NO_MATCH),
        R.ProbeResult(_p("p2", "e2", R.UNKNOWN_HISTORY), sm.NO_MATCH),
    ]
    rep = R.aggregate(_m(), results)
    assert rep.own_occasion_events == 0 and rep.retrieval_miss_rate == 0.0
    assert rep.status_counts.get(sm.NO_MATCH) == 2


def test_aggregate_empty():
    rep = R.aggregate(_m(), [])
    assert rep.n_probes == 0 and rep.retrieval_miss_rate == 0.0 and rep.false_authorisations == 0
