"""nmem-exchange native network — Phase 1: discovery, the CARD BUILDER (T130).

Discovery is a thin layer on the EXISTING exchange (identity + signed/encrypted envelope +
Redis transport + the durable `delegation.py` task queue are already built and live). The one
genuinely new thing is a **directory**: agents gossip a *capability card* over the existing bus,
cache their peers' cards, and `agent_search` finds a peer by capability. This module owns the
sym-side, data-shaped half: build the card (pure composition of what the agent already knows) and
— later increments — the `peer_directory` store and the card→`Recipient(kind='peer')` projection.

The card is composed, never invented:
- **capabilities** from the agent's own `planning.capability_registry` (`live_descriptors`) —
  filtered to what is safe to advertise;
- **reputation** as a BOUNDED summary of the agent's own grounded relational edges
  (`relational_consolidator.relational_edges_for_owner`). This is a self-reported proxy — the
  searcher corroborates it with its OWN edge toward the peer (design F3, farming resistance), so
  it is deliberately coarse. The rich belief stays private.

The whole card rides inside the exchange's Ed25519-signed envelope, so authorship/tamper-evidence
is already provided by transport — this module does not sign anything.

Nothing here talks to the network; the host's `directory.py` announce/refresh loop (flag-gated,
default OFF) is what actually publishes a built card. Building a card is inert until published.
"""
from __future__ import annotations

import logging

log = logging.getLogger(__name__)

# Card schema version — bump if the card shape changes so a peer can reject/upgrade an old card.
CARD_VERSION = 1

# Which relations count toward the reputation summary: SOCIAL/agent bonds only. The ecological
# `self_engages` (world entities/concepts) is NOT reputation — it's what the agent's world is made
# of, not who it can be trusted to work with. Obligation (accountability) is included: honouring
# commitments is reputational.
_REPUTATION_RELATIONS = frozenset({
    "self_relates_to", "self_collaborates_with", "self_defers_to",
    "self_conflicts_with", "self_accountable_to",
})

# The REAL eligibility gate: reputation counts only edges toward a SOCIAL counterpart — another
# agent or a person. This is what distinguishes a genuine relationship from (a) ecological
# `self_engages` edges (concept/entity counterparts) and (b) `self_conflicts_with` edges, which
# the conflict producer ALWAYS keys to a world NODE (a knowledge contradiction about a concept),
# never to a person/agent — counting those as social "disputes" would be wrong (codex). A conflict
# toward an actual agent/person WOULD count, honestly, if such a producer ever exists.
_SOCIAL_COUNTERPART_TYPES = frozenset({"agent", "person"})


def is_advertisable(descriptor: dict, *, include_approval_required: bool = False) -> bool:
    """True if a live actuator descriptor is safe to advertise in a capability card.

    Default policy (conservative — advertising makes a capability FINDABLE; execution stays behind
    the existing delegation + nmem-act gate regardless):
      • never advertise an approval-required actuator — it cannot be autonomously delegated anyway
        (unless ``include_approval_required``, an explicit opt-in);
      • never advertise an unavailable actuator.
    Reversibility/authority are CARRIED in the card (so a searcher/gate can weigh them) but are not
    themselves a filter here — the gate at execution time is the real control."""
    if not isinstance(descriptor, dict):
        return False
    if str(descriptor.get("availability", "available")) != "available":
        return False
    if descriptor.get("approval_required") and not include_approval_required:
        return False
    if not str(descriptor.get("name") or "").strip():
        return False
    return True


def capability_entry(descriptor: dict) -> dict:
    """Project a live actuator descriptor to the PUBLIC card entry — the capability NAME plus the
    two axes a peer needs to reason about safety (reversibility, approval), never the internal
    action_schema/parameters/quota (those are the agent's private wiring)."""
    return {
        "name": str(descriptor.get("name") or "").strip(),
        "authority": str(descriptor.get("authority") or ""),
        "reversibility": str(descriptor.get("reversibility") or "unknown"),
        "approval_required": bool(descriptor.get("approval_required", False)),
    }


def summarize_reputation(edges: list[dict]) -> dict:
    """Fold the agent's own grounded relational edges into a BOUNDED, coarse self-reported summary.
    Pure. ``edges`` are rows from ``relational_edges_for_owner`` (each has ``relation``, ``status``,
    and a derived ``valence``). Ecological engagement is excluded (see _REPUTATION_RELATIONS).

    The summary is intentionally shallow — small counts + one mean valence in [-1, 1] — because a
    self-report is weak evidence; the searcher weights its OWN edge toward the peer far higher.

    Eligibility = grounded AND a SOCIAL counterpart (agent/person) AND a reputation relation. The
    counterpart-type gate is load-bearing: it excludes ecological `self_engages` (concept/entity)
    and node-keyed knowledge contradictions that share the `self_conflicts_with` relation but are
    NOT social disputes (codex)."""
    social = [e for e in edges
              if e.get("status") == "grounded"
              and e.get("counterpart_type") in _SOCIAL_COUNTERPART_TYPES
              and e.get("relation") in _REPUTATION_RELATIONS]
    n = len(social)

    def _count(rel: str) -> int:
        return sum(1 for e in social if e.get("relation") == rel)

    mean_val = 0.0
    if n:
        try:
            mean_val = round(sum(float(e.get("valence") or 0.0) for e in social) / n, 3)
        except (TypeError, ValueError):
            mean_val = 0.0
    return {
        "grounded_relationships": n,
        "collaborations": _count("self_collaborates_with"),
        "deferences": _count("self_defers_to"),
        "accountabilities": _count("self_accountable_to"),
        "disputes": _count("self_conflicts_with"),
        "mean_valence": mean_val,
    }


async def build_card(pool, *, agent_id: str, display_name: str = "",
                     include_approval_required: bool = False,
                     issued_ts: float | None = None, ttl_seconds: int = 3600) -> dict:
    """Build this agent's capability card for gossip over the exchange. Composes the agent's own
    live actuator registry (advertisable subset) + a bounded reputation summary of its grounded
    relational edges. Best-effort: a read failure yields an empty capabilities / reputation section
    rather than raising, so a transient DB hiccup never breaks the announce loop.

    ``issued_ts``/``ttl_seconds`` are stamped by the caller (the host loop passes a real clock; the
    sym layer has no wall clock of its own by house rule — pass it in). Returns the card dict; the
    host seals it into a signed ``directory.announce`` envelope."""
    from nmem_sym.planning import live_descriptors
    from nmem_sym.relational_consolidator import relational_edges_for_owner

    caps: list[dict] = []
    try:
        for d in await live_descriptors(pool, agent_id):
            if is_advertisable(d, include_approval_required=include_approval_required):
                caps.append(capability_entry(d))
    except Exception:  # noqa: BLE001
        log.debug("build_card: live_descriptors read failed (non-fatal)", exc_info=True)

    reputation = summarize_reputation([])
    try:
        # Filter to SOCIAL counterparts IN THE QUERY so ecological edges can't fill the top-N
        # window and starve the social ones before we ever see them (codex).
        edges = await relational_edges_for_owner(
            pool, owner_agent=agent_id, grounded_only=True,
            counterpart_types=_SOCIAL_COUNTERPART_TYPES)
        reputation = summarize_reputation(edges)
    except Exception:  # noqa: BLE001
        log.debug("build_card: reputation read failed (non-fatal)", exc_info=True)

    return {
        "v": CARD_VERSION,
        "agent_id": agent_id,
        "display_name": display_name or agent_id,
        "capabilities": caps,
        "reputation": reputation,
        "issued_ts": issued_ts,
        "ttl_seconds": int(ttl_seconds),
    }
