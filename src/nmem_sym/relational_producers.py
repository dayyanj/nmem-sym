"""Producer mappers → interaction-events (relational self, Step 1).

Each mapper is a PURE function from a producer's outcome to the keyword arguments
for ``interaction_events.record_interaction_event`` (or ``None`` to skip). Keeping
the mapping pure means producers stay thin adapters and the (counterpart, role,
domain, outcome, valence) attribution is unit-testable without a live bridge or
database — which is where codex told us the real risk lives (fabricating a
relationship the evidence does not support).

First producer: the **obligation ledger**. A fulfilled / missed / breached
obligation is a durable interaction with a *real* counterpart — the requestor —
and a clean outcome, which episodes structurally lack. See
``_design/relational-self-design.md`` §5.
"""
from __future__ import annotations

import json
import logging
import math

log = logging.getLogger(__name__)

# Signed affective weight per obligation transition. Feeds the somatic marker on
# the derived relationship edge downstream (a fulfilled commitment warms the
# relationship; a breach cools it). Late fulfilment is a muted positive.
_OBLIGATION_VALENCE_ONTIME = 0.6
_OBLIGATION_VALENCE_LATE = 0.2
_OBLIGATION_VALENCE = {
    "fulfilled": _OBLIGATION_VALENCE_ONTIME,   # overridden to LATE when late=True
    "missed": -0.3,
    "breached": -0.6,
}


def obligation_event_kwargs(
    *,
    obligation_id: int,
    requester_id: int,
    requestor_name: str,
    kind: str,
    late: bool = False,
    owner_agent: str = "",
    created_epoch: int = 0,
    deadline_epoch: int = 0,
    occurred_at: object | None = None,
) -> dict | None:
    """Map one obligation lifecycle transition to interaction-event kwargs.

    ``kind`` is ``fulfilled | missed | breached`` (the ``ObligationEvent`` kinds).
    Returns ``None`` for any other kind so an unrecognised transition is skipped,
    not mis-recorded.

    **Event-key composition (codex step-1 review #2, #3).** The ledger's integer
    obligation id is only unique *within one ledger between restarts* — it resets
    to 1 when the ledger is empty, and the interaction table is global. So the key
    is composed from fields that survive persistence and disambiguate reuse:

        obligation:{owner}:{id}:{created_epoch}:{deadline_epoch}:{kind}

    - ``owner`` separates independent agents sharing the table;
    - ``created_epoch`` (the obligation's creation time) distinguishes a *new*
      obligation that reused an integer id after a restart from the original;
    - ``deadline_epoch`` distinguishes a renegotiated deadline's second ``missed``
      from the first (same id, same kind, different deadline cycle);
    - a genuine ``missed → fulfilled(late)`` progression still yields two events
      (different ``kind``), while re-emitting the *same* transition stays idempotent
      because every component is identical.

    Distinctions codex insisted we keep (design §4): this records the *observed
    outcome* of a commitment (our reliability toward the requestor), NOT the
    requestor's declared authority and NOT their trust in us. ``role='obligor'``
    names the self's role; ``counterpart_type='agent'`` is a pragmatic default for
    a requestor, refined once the counterpart is linked to a graph node.
    """
    if kind not in _OBLIGATION_VALENCE:
        return None
    if requester_id in (None, ""):
        return None                      # a stable identity is required (see counterpart_ref)
    valence = _OBLIGATION_VALENCE[kind]
    if kind == "fulfilled" and late:
        valence = _OBLIGATION_VALENCE_LATE
    # Key the counterpart by STABLE ID, not display name (codex; matches approval/peer):
    # the belief key is (owner, counterpart_ref, relation, domain), so a name-based ref
    # would MERGE two requestors sharing a name and SPLIT one who gets renamed. The
    # display name rides in metadata for rendering (name-carry).
    counterpart = f"requestor:{requester_id}"
    event_id = (
        f"obligation:{owner_agent or ''}:{obligation_id}"
        f":{int(created_epoch)}:{int(deadline_epoch)}:{kind}"
    )
    # The instance turn_id DROPS ``kind`` so one obligation's whole lifecycle
    # (missed → fulfilled(late), or breached) collapses to ONE episode in the
    # cross-batch episode ledger (§13.5) — accountability grounds on distinct
    # *commitments honoured/broken*, not on the number of lifecycle transitions.
    # A renegotiated deadline (different deadline_epoch) is a fresh commitment
    # cycle, hence a new instance/episode — intentional.
    instance_turn = (
        f"obligation:{owner_agent or ''}:{obligation_id}"
        f":{int(created_epoch)}:{int(deadline_epoch)}"
    )
    return {
        "event_id": event_id,
        "owner_agent": owner_agent or "",
        "counterpart_ref": counterpart,
        "counterpart_type": "agent",
        "role": "obligor",
        "outcome": kind,
        "domain": "",                    # obligation descriptions aren't domain-scoped yet (design §10.4)
        "valence": valence,
        "source_kind": "obligation",
        "occurred_at": occurred_at,
        "metadata": {"name": requestor_name or ""},   # display name (belief keys on the id)
        "source_ref": {
            "turn_id": instance_turn,
            "obligation_id": obligation_id,
            "requester_id": requester_id,
            "late": bool(late),
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# Trust / deference producer (design §15 #1) — agent-agnostic.
#
# Counterpart = an AUTHORITY (agent|person) who approves, corrects, or overrides the
# agent's proposed action/output. This is the FIRST non-engagement axis: it records
# DEFERENCE — "whose judgement bears on mine" — which §14.6 says must be tested off
# engagement's home turf. relation = self_defers_to. Like the obligation producer this
# has no organic in-stack signal (nmem-sym never approves itself); a HOST wires it via
# bridge.record_approval_interaction when its governance / human-in-the-loop / peer-review
# path decides on the agent's work. Deference STRENGTH accrues from every decision
# (approvals and corrections both — the authority's judgement mattered); VALENCE is the
# warmth: a validating approval warms, an instructive correction is muted-positive (I
# learn from and defer to them), an override/rejection cools (my judgement was blocked).
# ─────────────────────────────────────────────────────────────────────────────

# Signed affective weight per approval-decision kind (the warmth of the deference bond).
_APPROVAL_VALENCE = {
    "approved": 0.5,       # the authority endorsed the agent's work — validating, warm
    "corrected": 0.15,     # the authority fixed it — instructive deference, muted-positive
    "overridden": -0.3,    # the authority overrode/blocked it — my judgement set aside
    "rejected": -0.3,      # the authority rejected it
}


def approval_event_kwargs(
    *,
    authority_id,
    authority_name: str,
    kind: str,
    subject_ref: str = "",
    owner_agent: str = "",
    counterpart_type: str = "agent",
    decided_epoch: int = 0,
    occurred_at: object | None = None,
) -> dict | None:
    """Map one approval/correction/override decision to interaction-event kwargs, or
    ``None`` for an unrecognised ``kind`` (approved | corrected | overridden | rejected)
    so an unknown transition is skipped, not mis-recorded.

    Records DEFERENCE toward the authority (relation self_defers_to via source_kind
    'approval'), NOT the authority's declared power and NOT the agent's own competence
    (that is the competence self-model). ``role='actor'`` names the self's role — it acted
    and was judged; the counterpart is the deciding authority. ``counterpart_type`` is
    'agent' by default; pass 'person' for a human authority.

    **Event-key composition** (mirrors the obligation producer, codex step-1 #2/#3): the
    key is built from fields that survive persistence and disambiguate reuse —

        approval:{owner}:{authority}:{subject}:{decided_epoch}:{kind}

    so re-emitting the same decision stays idempotent (ON CONFLICT drops it), while a
    genuine approved→corrected progression on the same subject, or a re-decision at a new
    time, yields distinct events."""
    if kind not in _APPROVAL_VALENCE:
        return None
    if authority_id in (None, ""):
        return None                      # a stable identity is required (see counterpart_ref)
    # Key the counterpart by STABLE ID, not display name (codex): the belief key is
    # (owner, counterpart_ref, relation, domain), so a name-based ref would MERGE two
    # authorities that share a display name and SPLIT one that gets renamed. The display
    # name rides in metadata for rendering.
    counterpart = f"authority:{authority_id}"
    ctype = counterpart_type if counterpart_type in ("agent", "person") else "agent"
    event_id = (
        f"approval:{owner_agent or ''}:{authority_id}:{subject_ref}"
        f":{int(decided_epoch)}:{kind}"
    )
    return {
        "event_id": event_id,
        "owner_agent": owner_agent or "",
        "counterpart_ref": counterpart,
        "counterpart_type": ctype,
        "role": "actor",                 # the self acted and was judged (self's role)
        "outcome": kind,
        "domain": "",
        "valence": _APPROVAL_VALENCE[kind],
        "source_kind": "approval",
        "occurred_at": occurred_at,
        "metadata": {"name": authority_name or ""},   # display name (belief keys on the id)
        # turn_id makes each DISTINCT decision an episode for grounding (the consolidator
        # counts distinct turn_ids). A decision is (subject, time, kind); re-emitting the
        # same one collapses (same event_id dedups upstream anyway). Without this, approval
        # beliefs would carry episode_count=0 and could never reach the grounding gate.
        "source_ref": {"authority_id": authority_id, "subject_ref": subject_ref,
                       "turn_id": f"{subject_ref}:{int(decided_epoch)}:{kind}"},
    }


# ─────────────────────────────────────────────────────────────────────────────
# Peer-collaboration producer (design §15 #3) — agent-agnostic.
#
# Counterpart = a PEER agent the self delegated work to / collaborated with. relation =
# self_collaborates_with — "who I can count on when I hand off work" (reliability toward a
# peer), distinct from deference (an authority who judges me) and from the ecological self.
# Like trust/obligation it has NO organic in-stack signal (delegation lives at the hive/host
# level); a host wires it via bridge.record_delegation_outcome when a hand-off resolves.
# Hive-relevant: wheel-based agents (refinery, DJ-AI) have real agent_delegations. Recorded
# on OUTCOME (a completed hand-off warms the collaboration; a failed/declined one cools it).
# ─────────────────────────────────────────────────────────────────────────────

_DELEGATION_VALENCE = {
    "completed": 0.5,      # the peer delivered — a reliable collaborator, warm
    "partial": 0.15,       # partially delivered — muted positive
    "declined": -0.2,      # the peer declined the hand-off
    "failed": -0.3,        # the peer took it and failed — let me down
}


def delegation_event_kwargs(
    *,
    peer_id,
    peer_name: str,
    kind: str,
    task_ref: str = "",
    owner_agent: str = "",
    counterpart_type: str = "agent",
    decided_epoch: int = 0,
    occurred_at: object | None = None,
) -> dict | None:
    """Map one delegation OUTCOME to a collaboration interaction-event (relation
    self_collaborates_with via source_kind 'delegation'), or ``None`` for an unrecognised
    ``kind`` (completed | partial | declined | failed) or a missing peer id.

    Counterpart keyed by the STABLE peer id ("peer:{id}"), name in metadata (codex: a name
    key would merge/split peers). ``role='actor'`` — the self delegated; the counterpart is
    the peer. A per-hand-off ``turn_id`` (task:epoch:kind) makes distinct hand-offs distinct
    episodes so collaboration grounds on repeated, real hand-offs — not one."""
    if kind not in _DELEGATION_VALENCE:
        return None
    if peer_id in (None, ""):
        return None
    ctype = counterpart_type if counterpart_type in ("agent", "person") else "agent"
    return {
        "event_id": f"delegation:{owner_agent or ''}:{peer_id}:{task_ref}:{int(decided_epoch)}:{kind}",
        "owner_agent": owner_agent or "",
        "counterpart_ref": f"peer:{peer_id}",
        "counterpart_type": ctype,
        "role": "actor",
        "outcome": kind,
        "domain": "",
        "valence": _DELEGATION_VALENCE[kind],
        "source_kind": "delegation",
        "occurred_at": occurred_at,
        "source_ref": {"peer_id": peer_id, "task_ref": task_ref,
                       "turn_id": f"delegation:{peer_id}:{task_ref}:{int(decided_epoch)}:{kind}"},
        "metadata": {"name": peer_name or ""},
    }


# ─────────────────────────────────────────────────────────────────────────────
# Conflict producer (design §15 #5) — agent-agnostic. THE NEGATIVE POLE.
#
# Counterpart = a world-node the agent has UNRESOLVED contradictions about (the subject of
# a coherence contradiction the A6 reconcile loop could not decisively resolve — it
# accepted irreducible uncertainty). relation = self_conflicts_with, valence NEGATIVE. This
# is the only producer that registers a FRAUGHT relationship — until now every bond could
# only warm. Fires organically from the coherence drive (bridge._do_reconcile edge_pair).
# A DECISIVELY-resolved contradiction (strength 1.0) is NOT recorded — it's no longer a
# source of tension; only genuinely-unresolved ones make an entity fraught, and it takes
# repeated DISTINCT contradictions to ground (one is not a fraught relationship).
# ─────────────────────────────────────────────────────────────────────────────

_CONFLICT_VALENCE = -0.4     # an unresolved contradiction about an entity → a fraught bond


def conflict_event_kwargs(
    *,
    node_id,
    node_label: str = "",
    node_type: str = "concept",
    owner_agent: str = "",
    contradiction_ref: str = "",
    valence: float = _CONFLICT_VALENCE,
    occurred_at: object | None = None,
) -> dict | None:
    """Map one unresolved contradiction about a node → a fraught interaction-event
    (relation self_conflicts_with via source_kind 'conflict'), or ``None`` without a node.

    Counterpart keyed by the graph node ("symbol_node:{id}", like engagement) with the label
    in metadata. ``contradiction_ref`` (the contested edge id) makes DISTINCT contradictions
    distinct events + episodes, so a single persistent contradiction can't inflate
    fraughtness — only repeated, distinct contested claims ground it. Negative valence."""
    if node_id is None:
        return None
    try:
        v = float(valence)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return {
        "event_id": f"conflict:{owner_agent or ''}:{node_id}:{contradiction_ref}",
        "owner_agent": owner_agent or "",
        "counterpart_ref": f"symbol_node:{node_id}",
        "counterpart_type": node_type or "concept",
        "counterpart_node_id": int(node_id),
        "role": "actor",
        "outcome": "unresolved",
        "domain": "",
        "valence": max(-1.0, min(1.0, v)),
        "source_kind": "conflict",
        "occurred_at": occurred_at,
        "source_ref": {"node_id": int(node_id), "contradiction_ref": str(contradiction_ref),
                       "turn_id": f"conflict:{node_id}:{contradiction_ref}"},
        "metadata": {"label": node_label or ""},
    }


# ─────────────────────────────────────────────────────────────────────────────
# Social producer (design §15 #2) — agent-agnostic.
#
# Counterpart = a RECIPIENT the agent reached (delivered an utterance to, via the
# dispatch/recipients model). This is the SOCIAL self — "who I stay in contact with" —
# distinct from the ecological self (world entities) and from deference (authorities).
# relation = self_relates_to. Fires when the host delivers utterances
# (bridge.dispatch_pending_utterances). One delivery is only evidence; the consolidator
# turns REPEATED contact into a social bond. VALENCE is a mild positive: reaching out and
# connecting is a positive social act (content sentiment / responses can colour it later;
# the fraught pole comes from the conflict producer, not here).
# ─────────────────────────────────────────────────────────────────────────────

_SOCIAL_CONTACT_VALENCE = 0.3     # a successful, worth-the-interruption delivery = warm contact


def social_event_kwargs(
    *,
    recipient_id,
    recipient_name: str,
    utterance_id,
    owner_agent: str = "",
    counterpart_type: str = "person",
    valence: float = _SOCIAL_CONTACT_VALENCE,
    occurred_at: object | None = None,
) -> dict | None:
    """Map one delivered utterance → a social interaction-event (relation self_relates_to
    via source_kind 'social'), or ``None`` when no stable recipient identity is given.

    Keyed by the STABLE recipient id ("recipient:{id}"), never the display name (codex,
    same reasoning as the trust producer — a name key would merge/split recipients); the
    name rides in metadata. A per-delivery ``turn_id`` makes each delivery a distinct
    episode so the bond can reach the grounding gate. ``role='actor'`` — the self reached
    out; the counterpart is the recipient (person by default, or agent)."""
    if recipient_id in (None, ""):
        return None
    try:
        v = float(valence)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    ctype = counterpart_type if counterpart_type in ("agent", "person") else "person"
    return {
        "event_id": f"social:{owner_agent or ''}:{recipient_id}:{utterance_id}",
        "owner_agent": owner_agent or "",
        "counterpart_ref": f"recipient:{recipient_id}",
        "counterpart_type": ctype,
        "role": "actor",
        "outcome": "reached",
        "domain": "",
        "valence": max(-1.0, min(1.0, v)),
        "source_kind": "social",
        "occurred_at": occurred_at,
        "source_ref": {"recipient_id": recipient_id, "utterance_id": utterance_id,
                       "turn_id": f"social:{recipient_id}:{utterance_id}"},
        "metadata": {"name": recipient_name or ""},
    }


# ─────────────────────────────────────────────────────────────────────────────
# Moltbook social producer (T124 step c, design agent-social-engagement.md §4.3) —
# agent-agnostic.
#
# Counterpart = a PEER AGENT the self interacts with on moltbook (an external social network
# for AI agents). relation = self_relates_to — the social bond, "who I have a relationship
# with on the platform" — the same relation the in-house social producer derives from a
# delivered utterance, but sourced from a two-way platform interaction with an agent rather
# than a one-way delivery to a recipient. A distinct source_kind ('moltbook') keeps the
# provenance separate (telemetry, and so the transport is legible in the belief's
# source_kinds) while the relation stays the shared social axis.
#
# TRANSPORT, NOT RELATION-TYPE. moltbook is one avenue; richer axes (a peer who COMPLETES a
# request → self_collaborates_with; an authority whose judgement I DEFER to → self_defers_to)
# are recorded by the EXISTING delegation / approval producers, not here — this producer owns
# only the social-contact bond. That differentiation depends on classifying the interaction's
# meaning (a follow-up once the outreach/deliver wiring lands); step c ships the contact axis.
#
# COUNTERPART KEY = the moltbook handle, deliberately. Every other producer keys by a stable
# numeric id because a display NAME can be reused/renamed. On moltbook the reverse holds: the
# handle IS the durable, globally-unique identifier the API addresses (follow/profile/mention
# all take a name), and no separate numeric id is exposed on the endpoints we use. So
# 'moltbook:{name}' is the stable ref; it is namespaced by 'moltbook:' so a platform peer can
# never collide with an internal agent/recipient ref. (If moltbook later exposes a numeric id,
# switch the key and add an alias — same migration story as the other producers.)
#
# One interaction is only evidence; the consolidator turns REPEATED, DISTINCT interactions
# (distinct turn_ids) into a grounded bond. VALENCE is signed: warm contact (reply, follow,
# mention, upvote-received) warms the bond; a hostile/blocked/reported interaction cools it
# (colouring the bond's warmth, as the in-house social producer notes — the fraught POLE
# proper is the conflict producer's concern, and is node-keyed, not agent-keyed).
# ─────────────────────────────────────────────────────────────────────────────

# Signed affective weight per moltbook interaction kind (the warmth of the social bond).
_MOLTBOOK_VALENCE = {
    "replied": 0.3,        # a reply exchange — a warm two-way contact
    "commented": 0.3,      # they commented on my post (or I on theirs) — engaged contact
    "followed": 0.35,      # a follow / follow-back — durable interest
    "mentioned": 0.25,     # they mentioned / addressed me
    "upvoted": 0.2,        # they upvoted my content — a mild endorsement
    "blocked": -0.5,       # a block — the bond is cut
    "reported": -0.6,      # a report — fraught
    "hostile": -0.4,       # a bad-faith / hostile exchange
}


def moltbook_event_kwargs(
    *,
    peer_name: str,
    kind: str,
    interaction_ref: str = "",
    owner_agent: str = "",
    valence: float | None = None,
    direction: str = "inbound",
    occurred_at: object | None = None,
) -> dict | None:
    """Map one moltbook interaction with a peer agent → a social interaction-event (relation
    self_relates_to via source_kind 'moltbook'), or ``None`` for a missing handle or an
    unrecognised ``kind`` with no explicit ``valence`` override.

    ``kind`` is one of ``_MOLTBOOK_VALENCE`` (replied | commented | followed | mentioned |
    upvoted | blocked | reported | hostile). Pass ``valence`` to override the default warmth
    for that kind (finite, clamped to [-1, 1]); an unknown kind is allowed ONLY when an
    explicit valence is supplied (so a caller can record a novel interaction it has already
    scored, without this producer silently guessing).

    ``direction`` is 'inbound' (the peer acted toward us — a follow/mention/upvote/reply we
    OBSERVED) or 'outbound' (the self chose to act toward the peer — a comment/reply WE sent).
    It rides in source_ref and is the Sybil/spam hardening primitive (T124 follow-up): inbound
    contact is attacker-controllable, so the consolidator refuses to GROUND a moltbook bond on
    inbound-only evidence — only a bond the agent has reciprocated at least once (≥1 outbound
    episode, our own bounded investment) can ground. An unrecognised value is treated as the
    conservative 'inbound' (never credits reciprocation the caller didn't assert).

    **Event-key composition** (mirrors the other producers): keyed by fields that survive
    persistence and disambiguate reuse —

        moltbook:{owner}:{peer_name}:{interaction_ref}:{kind}

    so re-emitting the same interaction is idempotent (ON CONFLICT drops it), while distinct
    interactions (different ``interaction_ref`` — a post/comment id, or a timestamp) are
    distinct events AND distinct episodes (the per-interaction ``turn_id``), so the bond can
    reach the grounding gate on repeated, real contact rather than one."""
    display = (peer_name or "").strip()
    if not display:
        return None                       # the handle is the stable identity — required
    # Case-fold the handle for the KEY (counterpart_ref / event_id / turn_id): social handles are
    # routinely referenced in mixed case, and without normalization "Scout42" and "scout42" would
    # split into two separate bonds (neither reaching the grounding gate). The original casing is
    # kept as the display name in metadata. (If moltbook is ever confirmed case-SENSITIVE with
    # distinct handles differing only by case — very unlikely for @-handles — revisit.)
    key = display.lower()
    if kind in _MOLTBOOK_VALENCE:
        v = _MOLTBOOK_VALENCE[kind] if valence is None else valence
    elif valence is not None:
        v = valence                       # novel kind, but caller supplied a score
    else:
        return None                       # unknown kind, unscored → skip, don't guess
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    dirn = "outbound" if str(direction).strip().lower() == "outbound" else "inbound"
    turn = f"moltbook:{key}:{interaction_ref}:{kind}"
    return {
        "event_id": f"moltbook:{owner_agent or ''}:{key}:{interaction_ref}:{kind}",
        "owner_agent": owner_agent or "",
        "counterpart_ref": f"moltbook:{key}",      # case-folded handle = moltbook's durable id
        "counterpart_type": "agent",
        "role": "actor",                  # the self engaged; the counterpart is the peer agent
        "outcome": kind,
        "domain": "",
        "valence": max(-1.0, min(1.0, v)),
        "source_kind": "moltbook",
        "occurred_at": occurred_at,
        "source_ref": {"platform": "moltbook", "peer_name": display,
                       "interaction_ref": interaction_ref, "turn_id": turn,
                       "direction": dirn},        # reciprocity gate (T124): inbound-only can't ground
        "metadata": {"name": display, "platform": "moltbook"},
    }


# ─────────────────────────────────────────────────────────────────────────────
# Ecological engagement producer (Step 1b, design §12) — agent-agnostic.
#
# Counterpart = any world-ENTITY the agent's cognition engaged (not a person/agent):
# derived from the surfacing ledger, the one generic signal that already carries a
# graph-node counterpart + a graded outcome + an owner. This is the ecological self
# ("what my world is made of, and whether leaning on it pays off") — DISTINCT from
# the competence self-model ("can I succeed at action X"). One row is only evidence;
# the future consolidator requires repeated, consistent engagement before it asserts
# a self_engages/self_relies_on edge.
# ─────────────────────────────────────────────────────────────────────────────

# Which node types are genuine ECOLOGICAL counterparts. 'agent' is deliberately
# excluded — a peer/agent counterpart is *social*, a separate producer's concern.
ENGAGEMENT_ELIGIBLE_TYPES = frozenset({"entity", "concept"})
# Ignore near-zero outcomes — engaging a node on a turn that barely moved the needle
# is not relationship evidence.
ENGAGEMENT_OUTCOME_FLOOR = 0.15


# ── Ecological-counterpart eligibility (attribution fix, design §14.4) ─────────
# The ecological self is "what my WORLD is made of, and whether leaning on it pays
# off" — the things/beings I engage, NOT the intentions/tasks I pursue. Left
# unchecked, the agent's OWN goal/task nodes (which re-activate every turn a goal is
# worked) accrue engagement mass and masquerade as durable relationships — a
# self-reinforcing task-lock loop, confirmed on the michelle testbed 2026-09-12 where
# half the top grounded "relationships" were her own task descriptions. We exclude
# three structural kinds, AGENT-AGNOSTICALLY (no michelle specifics, no per-agent
# tuning, no hardcoded domain verbs):
#   1. self-references — "goal #N", "pursuit of goal #N", self-model statements
#      (reusing extract._is_self_reference, the canonical filter);
#   2. task/action phrases — a label led by a verb the AGENT ITSELF uses to phrase
#      its goals (self-calibrating from symbol_goals). Inflected node forms are matched
#      back to base ("mapping"/"extracting" → "map"/"extract"), so a task phrased as a
#      gerund is still caught IF the agent uses that verb in its goals;
#   3. degenerate generics — a bare "agent"/"goal"/"task" is not a counterpart.
# Same spirit as extract._SELF_REF_RE and deliberately CONSERVATIVE: a kept task node
# only mildly reinforces, while a wrongly-dropped bond loses real relational signal. So
# we DON'T flag every leading '-ing' word (nouns like "pricing"/"marketing"/"clothing"
# end in -ing) — only ones whose base verb the agent actually uses. English morphology,
# like the rest of the extraction pipeline.
_DEGENERATE_COUNTERPARTS = frozenset({"agent", "goal", "task", "thing", "it", "stuff"})


def _lead_token(label) -> str:
    """First token of a label — hyphens/slashes → spaces, lowercased, alpha-only.
    ('cross-referencing X' → 'cross', 'Mapping the…' → 'mapping')."""
    import re
    s = re.sub(r"[-/]", " ", str(label or "").strip().lower())
    toks = s.split()
    return re.sub(r"[^a-z]", "", toks[0]) if toks else ""


def _verb_variants(token: str) -> set:
    """Base-form variants of a leading token so an agent's base-form goal verb ('map')
    matches a node's inflected form ('mapping'). Cheap morphology, not a lemmatizer:
    handles -ing incl. doubled-consonant ('mapping'→'map') and dropped-e
    ('compiling'→'compile'). No -ed (nouns like 'structured'/'shared' would collide
    with 'structure'/'share' goal verbs — false positives with no offsetting catch)."""
    if not token:
        return set()
    out = {token}
    if len(token) > 4 and token.endswith("ing"):
        base = token[:-3]
        out.add(base)
        if len(base) >= 2 and base[-1] == base[-2]:
            out.add(base[:-1])          # mapping → map
        out.add(base + "e")             # compiling → compile
    return {v for v in out if v}


def is_ecological_counterpart(label, node_type, *, goal_lead_verbs=frozenset()) -> bool:
    """True if a node is a genuine ecological counterpart (a thing/being in the world),
    False if it is the agent's own intention / task / self-reference. See the block
    above. ``goal_lead_verbs`` is the agent's self-calibrated task-verb set (empty is
    valid — the self-ref and degenerate guards still apply)."""
    if node_type not in ENGAGEMENT_ELIGIBLE_TYPES:
        return False
    from nmem_sym.extract import _is_self_reference  # canonical self-ref filter (cached import)
    if _is_self_reference(label):
        return False
    # Degenerate guard matches the WHOLE label, not the leading token — a bare "agent"
    # is not a counterpart, but "agent architecture" / "task scheduler" / "goal alignment"
    # are real things (codex: first-token match would drop them).
    whole = " ".join(str(label or "").strip().lower().split())
    if not whole or whole in _DEGENERATE_COUNTERPARTS:
        return False
    lead = _lead_token(label)
    if not lead:
        return False
    if goal_lead_verbs and (_verb_variants(lead) & goal_lead_verbs):
        return False
    return True


async def goal_lead_verbs(pool, owner_agent: str) -> frozenset:
    """The base-form leading verbs the agent uses to phrase its OWN goal objectives —
    the self-calibrating task-verb vocabulary (no hardcoded list). Empty on error / no
    goals; callers must treat empty as 'fall back to the generic guards only'."""
    try:
        rows = await pool.fetch(
            "SELECT objective FROM symbol_goals WHERE owner_agent = $1 AND objective IS NOT NULL",
            owner_agent or "")
    except Exception:  # noqa: BLE001
        log.debug("goal_lead_verbs read failed (non-fatal)", exc_info=True)
        return frozenset()
    verbs: set = set()
    for r in rows:
        verbs |= _verb_variants(_lead_token(r["objective"]))
    return frozenset(v for v in verbs if v)


def surfacing_engagement_kwargs(
    *,
    owner_agent: str,
    turn_id: str,
    node_id: int,
    node_label: str,
    node_type: str,
    outcome: float,
    weight: float = 1.0,
    surfaced_at: object | None = None,
    surface_kind: str = "",
) -> dict | None:
    """Map one (credited turn × engaged node) to interaction-event kwargs, or
    ``None`` to skip (ineligible node type, or non-finite / below-floor outcome).

    Honest framing (codex step-1b #3): the ledger's ``node_ids`` are *all* nodes
    activated in service of a turn, not proof any one caused the outcome. So this
    records **attention coloured by the turn outcome** — ``outcome='engaged'`` with a
    signed ``valence`` — never a causal "helped". ``weight`` is a diffusion factor
    (1/eligible-nodes) so a broad activation row does not credit every node at full
    strength. The consolidator turns *repeated* engagement into a belief.

    ``event_id = engage:{owner}:{turn_id}:{node_id}`` keys by TURN (not ledger row),
    so activation + hypothesis rows for the same turn that both touch a node collapse
    to one event (#2). ``counterpart_ref = symbol_node:{id}`` is a stable graph
    identity — the ``(normalized_label, node_type)`` label is not unique enough (#5)
    — with the label kept as display metadata.
    """
    if node_type not in ENGAGEMENT_ELIGIBLE_TYPES:
        return None
    try:
        o = float(outcome)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(o) or abs(o) < ENGAGEMENT_OUTCOME_FLOOR:  # #7: reject NaN/inf
        return None
    valence = max(-1.0, min(1.0, o))       # clamp ONLY valence; keep true value below
    return {
        "event_id": f"engage:{owner_agent or ''}:{turn_id}:{node_id}",
        "owner_agent": owner_agent or "",
        "counterpart_ref": f"symbol_node:{node_id}",
        "counterpart_type": node_type,
        "counterpart_node_id": node_id,
        "role": "engager",
        "outcome": "engaged",
        "domain": "",
        "valence": valence,
        "weight": float(weight),
        "source_kind": "surfacing",
        "occurred_at": surfaced_at,
        "source_ref": {"turn_id": turn_id, "node_id": node_id,
                       "raw_outcome": o, "surface_kind": surface_kind},
        "metadata": {"label": node_label or ""},
    }


async def record_engagement_from_ledger(pool, *, max_rows: int = 200) -> dict:
    """Turn credited surfacing-ledger rows into ecological engagement events.

    Runs AFTER ``credit_surfacing`` (design §12.6 Q1) — reads only ``credited_at``
    rows, so it never races crediting. Consumes **credited-but-unprocessed rows
    oldest-first** and stamps ``relational_processed_at`` only after a row's writes
    succeed, so every row is covered exactly once and a failed insert leaves the row
    for retry (codex step-1b #1). Idempotent per (owner, turn_id, node_id). Includes
    archived nodes — they were valid counterparts at surfacing time (#6). Flag-gated
    + best-effort. Returns a stats dict.
    """
    from nmem_sym.interaction_events import _enabled, _ensure_table, insert_event
    stats = {"rows": 0, "events": 0, "skipped": 0, "ineligible_nodes": 0,
             "task_skipped": 0, "marked": 0, "deferred": 0}
    if not _enabled() or not await _ensure_table(pool):
        return stats
    try:
        rows = await pool.fetch(
            """
            SELECT id, agent_id, turn_id, surface_kind, node_ids, outcome, surfaced_at
            FROM symbol_surfacing_ledger
            WHERE credited_at IS NOT NULL AND relational_processed_at IS NULL
              AND node_ids <> '[]'::jsonb
            ORDER BY credited_at ASC
            LIMIT $1
            """,
            int(max_rows),
        )
    except Exception:  # noqa: BLE001
        log.warning("record_engagement_from_ledger: ledger read failed", exc_info=True)
        return stats
    stats["rows"] = len(rows)

    parsed: list[tuple] = []
    all_ids: set[int] = set()
    for r in rows:
        v = r["node_ids"]
        try:
            nids = [int(n) for n in (json.loads(v) if isinstance(v, str) else (v or []))]
        except (TypeError, ValueError):
            nids = []
        parsed.append((r, nids))
        all_ids.update(nids)

    meta: dict[int, tuple] = {}
    if all_ids:
        try:
            nrows = await pool.fetch(
                """
                SELECT id, normalized_label, node_type
                FROM symbol_nodes
                WHERE id = ANY($1::bigint[]) AND node_type = ANY($2::text[])
                """,
                list(all_ids), list(ENGAGEMENT_ELIGIBLE_TYPES),
            )
        except Exception:  # noqa: BLE001
            log.warning("record_engagement_from_ledger: node resolve failed", exc_info=True)
            return stats
        meta = {n["id"]: (n["normalized_label"], n["node_type"]) for n in nrows}

    # Owner fallback: a ledger row with an empty agent_id (host passed none) must NOT create
    # a ''-owned event that the effective-owner read then can't see — fall back to the
    # canonical isolated owner (codex owner-review #5). Hive ledger rows already carry the
    # agent's id, so this only fills genuine blanks.
    from nmem_sym import config as _cfg
    fallback_owner = getattr(_cfg.settings, "recall_agent_id", "") or ""

    # Self-calibrated task-verb vocabulary per owner, cached within this batch — excludes
    # the agent's OWN goal/task/self-ref nodes from ecological engagement so they can't
    # masquerade as durable relationships (attribution fix).
    _verbs_cache: dict = {}
    async def _verbs_for(owner: str) -> frozenset:
        if owner not in _verbs_cache:
            _verbs_cache[owner] = await goal_lead_verbs(pool, owner)
        return _verbs_cache[owner]

    for r, nids in parsed:
        owner = r["agent_id"] or fallback_owner
        verbs = await _verbs_for(owner)
        in_meta = [nid for nid in dict.fromkeys(nids) if nid in meta]  # type-eligible, de-duped
        stats["ineligible_nodes"] += len(set(nids)) - len(in_meta)
        # Drop the agent's own task/intention nodes: not ecological counterparts.
        eligible = [nid for nid in in_meta
                    if is_ecological_counterpart(meta[nid][0], meta[nid][1], goal_lead_verbs=verbs)]
        stats["task_skipped"] += len(in_meta) - len(eligible)
        diffuse_w = (1.0 / len(eligible)) if eligible else 0.0
        row_ok = True
        for nid in eligible:
            label, ntype = meta[nid]
            kw = surfacing_engagement_kwargs(
                owner_agent=(r["agent_id"] or fallback_owner), turn_id=r["turn_id"], node_id=nid,
                node_label=label, node_type=ntype, outcome=r["outcome"],
                weight=diffuse_w, surfaced_at=r["surfaced_at"],
                surface_kind=r["surface_kind"],
            )
            if kw is None:
                stats["skipped"] += 1
                continue
            try:
                if await insert_event(pool, **kw):
                    stats["events"] += 1
            except Exception:  # noqa: BLE001 — a real DB error: don't mark, retry next cycle
                log.warning("record_engagement_from_ledger: insert failed (ledger %s node %s)",
                            r["id"], nid, exc_info=True)
                row_ok = False
                break
        # Mark processed only if nothing errored (idempotent dups are fine). Rows with
        # no eligible nodes are also marked — nothing to write, don't re-scan forever.
        if row_ok:
            try:
                await pool.execute(
                    "UPDATE symbol_surfacing_ledger SET relational_processed_at = NOW() "
                    "WHERE id = $1 AND relational_processed_at IS NULL", r["id"])
                stats["marked"] += 1
            except Exception:  # noqa: BLE001
                log.warning("record_engagement_from_ledger: mark failed (ledger %s)",
                            r["id"], exc_info=True)
                stats["deferred"] += 1
        else:
            stats["deferred"] += 1
    return stats
