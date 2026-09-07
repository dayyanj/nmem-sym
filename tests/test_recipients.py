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


# ── embedding relevance (R2) ─────────────────────────────────────

class StubEmbedder:
    """Deterministic keyword-basis embedder: each vocab word is a dimension. Returns a plain
    list (exercises _embed's non-.tolist() path)."""
    VOCAB = ["recall", "memory", "marketing", "sales", "code", "regression", "verify"]

    def __init__(self):
        self.calls = []

    def encode(self, text):
        self.calls.append(text)
        t = (text or "").lower()
        return [1.0 if w in t else 0.0 for w in self.VOCAB]


@pytest.fixture
def embedding_on(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "pending_utterance_embedding_relevance", True)


def test_embedding_relevance_semantic_match(embedding_on):
    r = Recipient(id="dj", interests=["recall memory"])
    p = {"source": "drive:competence", "action_type": "recall",
         "text": "my recall for memory came out worse"}
    assert relevance(p, r, embedder=StubEmbedder()) == pytest.approx(1.0)


def test_embedding_relevance_zero_when_unrelated(embedding_on):
    r = Recipient(id="dj", interests=["marketing"])
    p = {"source": "", "action_type": "recall", "text": "recall memory"}
    assert relevance(p, r, embedder=StubEmbedder()) == 0.0


def test_embedder_ignored_when_flag_off():
    # flag off → token path even if an embedder is passed
    r = Recipient(id="dj", interests=["recall"])
    assert relevance(_payload(), r, embedder=StubEmbedder()) == pytest.approx(1.0)


def test_no_embedder_falls_back_to_tokens(embedding_on):
    # flag on but no embedder supplied → token path (generic/standalone contract)
    r = Recipient(id="dj", interests=["recall"])
    assert relevance(_payload(), r) == pytest.approx(1.0)


def test_interest_embeddings_are_cached(embedding_on):
    r = Recipient(id="dj", interests=["recall"])
    emb = StubEmbedder()
    relevance({"source": "", "action_type": "", "text": "recall event one"}, r, embedder=emb)
    relevance({"source": "", "action_type": "", "text": "recall event two"}, r, embedder=emb)
    # the interest "recall" is embedded once (cached); the two distinct subjects each once.
    assert emb.calls.count("recall") == 1
    assert len(emb.calls) == 3


def test_best_match_uses_embedder(embedding_on):
    register_recipient(Recipient(id="ops", interests=["deployment"]))
    register_recipient(Recipient(id="dj", interests=["recall memory"]))
    p = {"source": "", "action_type": "recall", "text": "recall memory issue"}
    addressee, score = best_match(p, embedder=StubEmbedder())
    assert addressee == "dj"
    assert score > 0.5


def test_best_match_embeds_subject_once_across_recipients(embedding_on):
    register_recipient(Recipient(id="a", interests=["recall"]))
    register_recipient(Recipient(id="b", interests=["memory"]))
    emb = StubEmbedder()
    p = {"source": "", "action_type": "recall", "text": "recall memory event"}
    best_match(p, embedder=emb)
    subject = "recall recall memory event"          # _subject_text(source+action+text)
    assert emb.calls.count(subject) == 1            # embedded once, not once per recipient


def test_env_seed_when_configured(monkeypatch):
    # Default config is empty → no recipient (nmem-sym stays generic).
    clear_recipients()
    recipients._seeded = False            # allow re-seed for this test
    monkeypatch.setattr(sym_config.settings, "recipient_id", "founder")
    monkeypatch.setattr(sym_config.settings, "recipient_name", "DJ")
    monkeypatch.setattr(sym_config.settings, "recipient_interests", ["recall", "nmem"])
    monkeypatch.setattr(sym_config.settings, "recipient_interrupt_cost", 0.4)
    recs = get_recipients()
    assert [r.id for r in recs] == ["founder"]
    assert recs[0].interests == ["recall", "nmem"]
    assert recs[0].interrupt_cost == pytest.approx(0.4)
