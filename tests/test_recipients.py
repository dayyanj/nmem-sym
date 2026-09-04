"""Recipient model — the "model of the other" (relevance_to_you).

Proves recipients.py from docs/design/desire-to-communicate.md: per-person interests →
relevance scoring, best-recipient selection, the social-cost judgement, and the generic
empty-registry fallback.
"""
import pytest

from nmem_sym import config as sym_config
from nmem_sym import recipients
from nmem_sym.recipients import (
    Recipient, relevance, worth_contacting, best_match,
    register_recipient, clear_recipients, get_recipients, set_present,
)


@pytest.fixture(autouse=True)
def _clean():
    clear_recipients()
    yield
    clear_recipients()


def _payload(**over):
    p = {"source": "drive:competence", "action_type": "recall",
         "text": "my recall for drive:competence came out worse than expected"}
    p.update(over)
    return p


# ── relevance scoring ────────────────────────────────────────────

def test_relevance_matches_interest_token():
    r = Recipient(id="dj", interests=["recall"])
    assert relevance(_payload(), r) == pytest.approx(1.0)


def test_relevance_zero_when_no_overlap():
    r = Recipient(id="dj", interests=["marketing", "sales pipeline"])
    assert relevance(_payload(), r) == 0.0


def test_relevance_partial_multi_word_interest():
    # "code regression" — only "code" present in subject → 1 of 2 tokens.
    r = Recipient(id="dj", interests=["code regression"])
    p = _payload(action_type="code_investigate", text="investigating a code fix")
    assert relevance(p, r) == pytest.approx(0.5)


def test_relevance_no_interests_is_zero():
    assert relevance(_payload(), Recipient(id="dj")) == 0.0


def test_relevance_takes_best_matching_interest():
    r = Recipient(id="dj", interests=["marketing", "recall"])
    assert relevance(_payload(), r) == pytest.approx(1.0)   # best of the two, not averaged


# ── social-cost judgement ────────────────────────────────────────

def test_worth_contacting_combines_magnitude_relevance_and_cost():
    r = Recipient(id="dj", interests=["recall"], interrupt_cost=0.5)
    # magnitude 0.9 × relevance 1.0 − cost 0.5 = 0.4  → worth interrupting
    assert worth_contacting(_payload(), r, magnitude=0.9) == pytest.approx(0.4)


def test_worth_contacting_negative_when_cost_dominates():
    r = Recipient(id="dj", interests=["recall"], interrupt_cost=0.9)
    # 0.2 × 1.0 − 0.9 < 0 → not worth the interruption
    assert worth_contacting(_payload(), r, magnitude=0.2) < 0


# ── selection + registry ─────────────────────────────────────────

def test_best_match_empty_registry_is_permissive():
    assert best_match(_payload()) == ("", 1.0)


def test_best_match_picks_most_relevant_recipient():
    register_recipient(Recipient(id="ops", interests=["deployment", "latency"]))
    register_recipient(Recipient(id="dj", interests=["recall", "memory"]))
    addressee, score = best_match(_payload())
    assert addressee == "dj"
    assert score == pytest.approx(1.0)


def test_register_and_present_state():
    register_recipient(Recipient(id="dj", interests=["recall"]))
    assert [r.id for r in get_recipients()] == ["dj"]
    set_present("dj", True)
    assert get_recipients()[0].present_now is True


def test_env_seed_when_configured(monkeypatch):
    # Default config is empty → no recipient (nmem-sym stays generic).
    clear_recipients()
    recipients._seeded = False            # allow re-seed for this test
    monkeypatch.setattr(sym_config, "RECIPIENT_ID", "founder")
    monkeypatch.setattr(sym_config, "RECIPIENT_NAME", "DJ")
    monkeypatch.setattr(sym_config, "RECIPIENT_INTERESTS", ["recall", "nmem"])
    monkeypatch.setattr(sym_config, "RECIPIENT_INTERRUPT_COST", 0.4)
    recs = get_recipients()
    assert [r.id for r in recs] == ["founder"]
    assert recs[0].interests == ["recall", "nmem"]
    assert recs[0].interrupt_cost == pytest.approx(0.4)
