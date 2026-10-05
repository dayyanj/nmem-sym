"""Extraction must not turn the agent's OWN goal/pursuit references into graph nodes — those
near-identical reference nodes drive a self-referential curiosity echo. _is_self_reference is the
deterministic filter; it must catch goal/pursuit refs and spare genuine domain labels."""
from nmem_sym.extract import _is_self_reference


def test_matches_agent_self_references():
    for s in ["goal #171", "Goal #13", "GOAL #5", "pursued goal #208", "pursuit",
              "Pursuit", "pursuit of goal #17", "  goal #5  ", "goal#42"]:
        assert _is_self_reference(s), f"should filter: {s!r}"


def test_matches_first_person_self_statements():
    # bucket-3: the self-model's own statements — re-extracting journaled copies feeds the
    # coverage-of-coverage regress.
    for s in ["I have sparse coverage of Operator's heuristics", "I have dense knowledge about agent",
              "I'm good at predicting concept outcomes", "I struggle with concept predictions",
              "I have very few nodes about event", "I'm fixated on the recent errors",
              "I'm neglecting the older domains"]:
        assert _is_self_reference(s), f"should filter (self-statement): {s!r}"


def test_spares_domain_knowledge():
    # domain terms — incl. "I"-initial ones and titles that START with "I " — must survive; only the
    # self-model's ACTUAL assessment templates are filtered, not any first-person-looking string.
    for s in ["Spwig", "CocosBotanica", "AGENT_A Qwen-family agent", "e-commerce platform",
              "goal-directed reasoning", "pursuit of happiness", "goalkeeper",
              "Map the Spwig architecture", "organizational goals", "goal alignment",
              "Intel", "Israel", "iOS", "Information theory", "I/O throughput",
              "I Ching", "I Am Legend", "I, Robot", "I Have a Dream",   # real entities, NOT self-refs
              "I'm Not There", "I've Got You Under My Skin",            # contracted titles, NOT self-refs
              "", None]:
        assert not _is_self_reference(s), f"must NOT filter (domain): {s!r}"


def test_non_string_labels_are_safe_not_crashing():
    # A malformed LLM proposal with a non-string label must not raise (it would abort the whole
    # extraction run); treat it as not-a-self-reference.
    from nmem_sym.extract import _is_self_reference, _proposal_is_self_ref
    for bad in (42, None, {"x": 1}, ["goal #1"]):
        assert _is_self_reference(bad) is False
    assert _proposal_is_self_ref(
        {"triple_data": {"subject": {"label": 42}, "object": {"label": None}}}) is False


def test_filters_both_accepted_triples_and_rejected_proposals():
    # Both ingestion paths must filter: accepted triples AND rejected edge-type proposals (the latter
    # so auto-promotion can't replay the pollution back into the graph).
    import types
    from nmem_sym.extract import _triple_is_self_ref, _proposal_is_self_ref

    sr = types.SimpleNamespace(subject_label="Spwig", object_label="goal #17")
    ok = types.SimpleNamespace(subject_label="Spwig", object_label="e-commerce platform")
    assert _triple_is_self_ref(sr) and not _triple_is_self_ref(ok)

    sr_prop = {"triple_data": {"subject": {"label": "goal #17"}, "object": {"label": "Spwig"}}}
    ok_prop = {"triple_data": {"subject": {"label": "Spwig"}, "object": {"label": "AGPL"}}}
    assert _proposal_is_self_ref(sr_prop) and not _proposal_is_self_ref(ok_prop)
    assert not _proposal_is_self_ref({})            # malformed → safe (not self-ref)


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
