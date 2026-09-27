"""Recipient model — the "model of the other" (`relevance_to_you`).

Design: docs/design/desire-to-communicate.md.

`worth_saying = surprise_to_me × relevance_to_you`. The surprise generator supplies
`surprise_to_me`; this module supplies the other, load-bearing half: a model of *who* a
surprise might be worth saying to, and *how much it bears on what they care about*. It
powers two things the rest of the pipeline needs:

  - the **addressee** — which person a pending utterance is directed at (Stage ④);
  - the **social-cost gate** — `worth_contacting = magnitude·relevance − interrupt_cost`,
    the "don't cry wolf" judgement used at delivery time (Stage ③/④).

A recipient is rich/per-person: `interests` (what they care about), `interrupt_cost` (how
expensive it is to interrupt them), and `present_now` (are they reachable — runtime state
the host updates).

**Genericity:** nmem-sym ships NO recipients and NO domain interests. The HOST registers
them (`register_recipient`) with real per-person interests, so this package stays
agent-agnostic. An empty registry makes `best_match` permissive (relevance 1.0, no
addressee) — i.e. the pre-recipient behaviour, so enabling the consumer without a
configured recipient still works.

Relevance is a deterministic token-overlap score today (testable, no embedding
dependency). `relevance()` is the seam to upgrade to embedding similarity later.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from nmem_sym import config


@dataclass
class Recipient:
    """A person (or peer agent) a surprise might be worth saying to — or that can answer/do things.

    ``interests`` models the TELL side ("what they care about" → relevance_to_you). §6A adds the
    INVERSE, request-side directory: ``can_answer`` (topics this recipient can answer → ASK
    resolution) and ``can_do`` (task_types a PEER can perform → REQUEST resolution). ``kind``
    distinguishes a human recipient from a peer agent, so a resolved ASK/REQUEST is routed to the
    right sink (§5d). All default empty/human → byte-identical to the pre-§6A recipient."""
    id: str
    name: str = ""
    interests: list[str] = field(default_factory=list)
    interrupt_cost: float = 0.5          # 0..1 — cost of interrupting them
    present_now: bool = False            # reachable right now (host-updated runtime state)
    kind: str = "human"                  # 'human' | 'peer' — routes the resolved addressee's sink
    can_answer: list[str] = field(default_factory=list)  # topics this recipient can ANSWER (ASK)
    can_do: list[str] = field(default_factory=list)      # task_types a PEER can DO (REQUEST)
    permissive: bool = False             # "interested in everything" → relevance always 1.0. For a
    #   JUDGE-MANAGED recipient (the host decides worth downstream, not interest overlap): with empty
    #   interests best_match would score 0.0 and the producer's min_relevance gate would DROP the note
    #   at mint. permissive keeps it 1.0 so the note is stored + reaches the host's judge.
    # Lazy cache of interest embeddings (embedding-relevance path); not part of identity.
    _iemb: dict = field(default_factory=dict, compare=False, repr=False)


# ── registry (host-populated) ────────────────────────────────

_recipients: dict[str, Recipient] = {}
_seeded = False


def register_recipient(recipient: Recipient) -> None:
    """Register/replace a recipient. The host calls this with real per-person interests."""
    global _seeded
    _seeded = True
    _recipients[recipient.id] = recipient


def clear_recipients() -> None:
    """Remove all recipients (marks as seeded so no env default is re-applied). For tests
    and host re-configuration."""
    global _seeded
    _recipients.clear()
    _seeded = True


def unregister_recipient(recipient_id: str) -> bool:
    """Remove ONE recipient by id (no-op if absent). Returns True if one was removed. Lets a
    manager (e.g. the exchange directory sync) retract a recipient it added — e.g. a discovered
    peer whose card expired — without the blunt clear_recipients()."""
    return _recipients.pop(recipient_id, None) is not None


def unregister_recipient_identity(recipient: Recipient) -> bool:
    """Remove a recipient ONLY if the currently-registered object for its id IS this exact object
    (identity-checked). Returns True iff removed. This is the generation-safe retract: a manager
    (e.g. a stopping exchange-directory service) can drop the projections IT registered without
    clobbering an entry a REPLACEMENT manager has since installed under the same id — mirroring the
    identity-checked handler detach on the peer bus. A None/absent/superseded entry is a no-op."""
    if recipient is None:
        return False
    if _recipients.get(recipient.id) is recipient:
        del _recipients[recipient.id]
        return True
    return False


def set_present(recipient_id: str, present: bool) -> None:
    """Update a recipient's reachability (e.g. host sets True while a live channel is open)."""
    r = _recipients.get(recipient_id)
    if r is not None:
        r.present_now = present


def _ensure_seed() -> None:
    """Seed a single recipient from env config on first use, if one is configured. Default
    config is empty → no recipient, so nmem-sym stays generic unless explicitly told."""
    global _seeded
    if _seeded:
        return
    _seeded = True
    if config.settings.recipient_id:
        _recipients[config.settings.recipient_id] = Recipient(
            id=config.settings.recipient_id,
            name=config.settings.recipient_name or config.settings.recipient_id,
            interests=list(config.settings.recipient_interests),
            interrupt_cost=config.settings.recipient_interrupt_cost,
        )


def get_recipients() -> list[Recipient]:
    _ensure_seed()
    return list(_recipients.values())


# ── relevance + selection ────────────────────────────────────

def _tokens(s: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", (s or "").lower()) if t}


def _subject_tokens(payload: dict) -> set[str]:
    """The surprise's subject matter, from its source/action/text."""
    return _tokens(_subject_text(payload))


def _subject_text(payload: dict) -> str:
    return (f"{payload.get('source', '')} {payload.get('action_type', '')} "
            f"{payload.get('text', '')}").strip()


def _embed(embedder, text: str) -> list[float] | None:
    """Encode text → vector via the injected SentenceTransformer-style embedder. Tolerant of
    numpy-array or plain-list returns; None on any failure (caller falls back to tokens)."""
    try:
        v = embedder.embed(text)
        return v.tolist() if hasattr(v, "tolist") else list(v)
    except Exception:
        return None


def _cosine(a: list[float], b: list[float]) -> float:
    """Pure-python cosine (mirrors procedural._cosine_similarity); zero-vector safe."""
    if not a or not b:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _interest_emb(recipient: Recipient, interest: str, embedder) -> list[float] | None:
    """Embed an interest once and cache it on the recipient."""
    if interest not in recipient._iemb:
        recipient._iemb[interest] = _embed(embedder, interest)
    return recipient._iemb[interest]


def _relevance_tokens(payload: dict, recipient: Recipient) -> float:
    subject = _subject_tokens(payload)
    if not subject:
        return 0.0
    best = 0.0
    for interest in recipient.interests:
        itoks = _tokens(interest)
        if not itoks:
            continue
        best = max(best, len(itoks & subject) / len(itoks))
    return best


def _relevance_embedding(payload: dict, recipient: Recipient, embedder,
                         subject_emb: list[float] | None = None) -> float:
    if not recipient.interests:
        return 0.0
    if subject_emb is None:                    # not precomputed by best_match → compute here
        subj = _subject_text(payload)
        if not subj:
            return 0.0
        subject_emb = _embed(embedder, subj)
    if subject_emb is None:                    # embedder failed → token fallback
        return _relevance_tokens(payload, recipient)
    best = 0.0
    for interest in recipient.interests:
        iemb = _interest_emb(recipient, interest, embedder)
        if iemb is None:
            continue
        best = max(best, _cosine(subject_emb, iemb))
    return max(0.0, best)                       # cosine can be negative; clamp to [0,1]


def relevance(payload: dict, recipient: Recipient, *, embedder=None,
              subject_emb: list[float] | None = None) -> float:
    """How much this surprise bears on what `recipient` cares about, in [0, 1].

    Two paths, same shape (best-matching interest): token overlap by default, or embedding
    cosine when an `embedder` is supplied AND `PENDING_UTTERANCE_EMBEDDING_RELEVANCE` is on —
    semantic match ("a bug in production" ≈ interest "code regression"). No embedder / flag
    off → token overlap, preserving the generic/standalone contract. A recipient with no
    interests scores 0 (nothing is their concern), UNLESS it is `permissive` (judge-managed →
    interested in everything, 1.0). `subject_emb` lets best_match embed the
    (recipient-independent) subject once and reuse it across recipients."""
    if getattr(recipient, "permissive", False):
        return 1.0                                 # judge-managed: interested in everything (see Recipient)
    if embedder is not None and config.settings.pending_utterance_embedding_relevance:
        return _relevance_embedding(payload, recipient, embedder, subject_emb=subject_emb)
    return _relevance_tokens(payload, recipient)


def worth_score(magnitude: float, rel: float, interrupt_cost: float) -> float:
    """The social-cost judgement: `magnitude·relevance − interrupt_cost`. Positive → worth
    interrupting. Single definition of the formula, shared by worth_contacting (from a live
    payload) and the dispatch gate (from a stored utterance's magnitude/relevance)."""
    return magnitude * rel - interrupt_cost


def worth_contacting(payload: dict, recipient: Recipient, magnitude: float,
                     *, embedder=None) -> float:
    """Worth of interrupting `recipient` about this surprise now. `magnitude` is the
    surprise's `surprise_to_me`; relevance is scored live from the payload."""
    return worth_score(magnitude, relevance(payload, recipient, embedder=embedder),
                       recipient.interrupt_cost)


def best_match(payload: dict, *, embedder=None) -> tuple[str, float]:
    """Pick the recipient this surprise is most relevant to. Returns
    ``(addressee_id, relevance)``. Empty registry → ``("", 1.0)`` (permissive fallback =
    pre-recipient behaviour). Ties/zero-relevance still return a best recipient id so the
    utterance is addressed; the relevance value is what the store then gates on."""
    recs = get_recipients()
    if not recs:
        return ("", 1.0)
    # Embed the (recipient-independent) subject ONCE, not once per recipient.
    subject_emb = None
    if embedder is not None and config.settings.pending_utterance_embedding_relevance:
        subj = _subject_text(payload)
        subject_emb = _embed(embedder, subj) if subj else None
    best_r, best_score = recs[0], -1.0
    for r in recs:
        s = relevance(payload, r, embedder=embedder, subject_emb=subject_emb)
        if s > best_score:
            best_score, best_r = s, r
    return (best_r.id, best_score)


# ── §6A capability directory: who can ANSWER / who can DO ─────────
# The inverse of `interests`: `best_match`/`relevance` gate a TELL by "does this concern you";
# these resolve an ASK/REQUEST by "who can satisfy this need". v1 is token-overlap over the
# recipient's can_answer/can_do tags (deterministic, generic), with a configured default per
# speech-act as the fallback — the pragmatic §6A the design prescribes; an embedding/expertise
# upgrade is follow-on.

def _tag_relevance(payload: dict, tags: list[str]) -> float:
    """Best token overlap between the subject and any of `tags`, in [0,1]. Mirrors
    `_relevance_tokens` but over an arbitrary tag list (can_answer), so 0 when a recipient
    declares no capability tags — they're never resolved as an answerer by capability."""
    subject = _subject_tokens(payload)
    if not subject:
        return 0.0
    best = 0.0
    for tag in tags:
        ttoks = _tokens(tag)
        if ttoks:
            best = max(best, len(ttoks & subject) / len(ttoks))
    return best


def resolve_ask(payload: dict, *, embedder=None) -> tuple[str, str, float]:
    """Who can best ANSWER this gap → ``(addressee_id, recipient_kind, relevance)``.

    1) the registered recipient whose ``can_answer`` best overlaps the gap subject (positive
       match wins — a peer or a human);
    2) else the configured ``ask_default_recipient`` if set;
    3) else interest-based ``best_match`` — today's ASK-human behaviour, so an existing
       deployment with no ``can_answer`` tags and no default is byte-identical.
    ``('', 'human', 1.0)`` when no recipients are registered (permissive)."""
    recs = get_recipients()
    if not recs:
        return ("", "human", 1.0)
    best_r, best_score = None, 0.0
    for r in recs:
        s = _tag_relevance(payload, r.can_answer)
        if s > best_score:
            best_score, best_r = s, r
    if best_r is not None and best_score > 0.0:
        return (best_r.id, best_r.kind, best_score)
    default = _recipients.get(config.settings.ask_default_recipient)
    if default is not None:
        return (default.id, default.kind, 1.0)
    aid, score = best_match(payload, embedder=embedder)
    fallback = _recipients.get(aid)
    return (aid, fallback.kind if fallback is not None else "human", score)


def resolve_request(task_type: str) -> str:
    """The PEER addressee that can DO ``task_type`` (it appears in the peer's ``can_do``), else the
    configured ``request_default_peer`` if it's a peer, else ``''`` — the producer then HOLDS the
    request rather than mis-targeting it. Peer-only by construction: a REQUEST-ACTION runs over the
    delegation queue, which only peers serve."""
    tt = (task_type or "").strip()
    if tt:
        for r in get_recipients():
            if r.kind == "peer" and tt in r.can_do:
                return r.id
    default = _recipients.get(config.settings.request_default_peer)
    if default is not None and default.kind == "peer":
        return default.id
    return ""
