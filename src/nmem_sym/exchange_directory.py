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


# ─────────────────────────────────────────────────────────────────────────────
# Peer directory cache (T130 increment 2) — the local store of OTHER agents' cards.
# Owner-scoped, latest-card-per-peer, TTL'd. Fed by the host's inbound announce handler;
# read by agent_search + the card→Recipient projection. Nothing here touches the network.
# ─────────────────────────────────────────────────────────────────────────────

import json  # noqa: E402  (kept local to the directory section)

PEER_DIRECTORY_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS peer_directory (
    owner_agent   TEXT NOT NULL,
    peer_agent    TEXT NOT NULL,
    display_name  TEXT NOT NULL DEFAULT '',
    capabilities  JSONB NOT NULL DEFAULT '[]'::jsonb,
    reputation    JSONB NOT NULL DEFAULT '{}'::jsonb,
    card_v        INTEGER NOT NULL DEFAULT 1,
    issued_ts     DOUBLE PRECISION,
    ttl_seconds   INTEGER NOT NULL DEFAULT 3600,
    received_at   DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (owner_agent, peer_agent)
);
CREATE INDEX IF NOT EXISTS idx_peer_directory_owner ON peer_directory (owner_agent, received_at DESC);
"""

_dir_ready = False


async def _ensure_directory_table(pool) -> bool:
    global _dir_ready
    if _dir_ready:
        return True
    try:
        await pool.execute(PEER_DIRECTORY_TABLE_SQL)
        _dir_ready = True
    except Exception as e:  # noqa: BLE001
        log.warning("peer_directory table ensure failed: %s", e)
        return False
    return True


def is_fresh(received_at, ttl_seconds, now) -> bool:
    """Pure TTL check: a cached card is fresh while ``now <= received_at + ttl``. Uses OUR receive
    clock (not the peer's issued_ts) so it's robust to cross-agent clock skew. A non-finite/garbage
    value reads as STALE (fail-closed — a card we can't age is not trusted as current)."""
    try:
        return float(now) <= float(received_at) + max(0, int(ttl_seconds))
    except (TypeError, ValueError):
        return False


async def upsert_peer_card(pool, *, owner_agent: str, card: dict, received_at: float) -> bool:
    """Cache a peer's announced card (latest-card-per-peer, newer-wins). ``card`` is the announce
    body; ``received_at`` is OUR clock (host-supplied). Newer-wins on the peer's ``issued_ts`` so a
    replayed/stale card can't clobber a fresher one; when issued_ts is absent on either side the
    incoming card is accepted (best-effort). Ignores a card without a peer agent_id or naming
    ourselves. Best-effort True/False; never raises."""
    if not isinstance(card, dict):
        return False
    peer = str(card.get("agent_id") or "").strip()
    if not peer or peer == (owner_agent or ""):     # a card must name a peer, never ourselves
        return False
    if not await _ensure_directory_table(pool):
        return False
    try:
        await pool.execute(
            """
            INSERT INTO peer_directory
                (owner_agent, peer_agent, display_name, capabilities, reputation,
                 card_v, issued_ts, ttl_seconds, received_at)
            VALUES ($1,$2,$3,$4::jsonb,$5::jsonb,$6,$7,$8,$9)
            ON CONFLICT (owner_agent, peer_agent) DO UPDATE SET
                display_name = EXCLUDED.display_name,
                capabilities = EXCLUDED.capabilities,
                reputation   = EXCLUDED.reputation,
                card_v       = EXCLUDED.card_v,
                issued_ts    = EXCLUDED.issued_ts,
                ttl_seconds  = EXCLUDED.ttl_seconds,
                received_at  = EXCLUDED.received_at
            WHERE EXCLUDED.issued_ts IS NULL OR peer_directory.issued_ts IS NULL
               OR EXCLUDED.issued_ts >= peer_directory.issued_ts
            """,
            owner_agent or "", peer, str(card.get("display_name") or peer),
            json.dumps(card.get("capabilities") or []),
            json.dumps(card.get("reputation") or {}),
            int(card.get("v") or CARD_VERSION),
            card.get("issued_ts"), int(card.get("ttl_seconds") or 3600),
            float(received_at),
        )
        return True
    except Exception:  # noqa: BLE001
        log.debug("upsert_peer_card failed for peer %s (non-fatal)", peer, exc_info=True)
        return False


def _row_to_card(r) -> dict:
    d = dict(r)
    for k in ("capabilities", "reputation"):
        v = d.get(k)
        if isinstance(v, str):
            try:
                d[k] = json.loads(v)
            except (TypeError, ValueError):
                d[k] = [] if k == "capabilities" else {}
    return {
        "v": d.get("card_v", CARD_VERSION), "agent_id": d.get("peer_agent"),
        "display_name": d.get("display_name") or d.get("peer_agent"),
        "capabilities": d.get("capabilities") or [],
        "reputation": d.get("reputation") or {},
        "issued_ts": d.get("issued_ts"), "ttl_seconds": d.get("ttl_seconds", 3600),
        "received_at": d.get("received_at"),
    }


async def list_peer_cards(pool, *, owner_agent: str, now: float | None = None,
                          fresh_only: bool = True, limit: int = 500) -> list[dict]:
    """All cached peer cards for this owner (most-recently-received first). When ``fresh_only`` and
    ``now`` is given, stale (expired-TTL) cards are filtered out in Python via ``is_fresh`` (so the
    same rule governs reads and pruning). Best-effort → [] on failure."""
    if not await _ensure_directory_table(pool):
        return []
    try:
        rows = await pool.fetch(
            """
            SELECT owner_agent, peer_agent, display_name, capabilities, reputation,
                   card_v, issued_ts, ttl_seconds, received_at
            FROM peer_directory WHERE owner_agent = $1
            ORDER BY received_at DESC LIMIT $2
            """,
            owner_agent or "", int(limit),
        )
    except Exception:  # noqa: BLE001
        log.debug("list_peer_cards failed (non-fatal)", exc_info=True)
        return []
    cards = [_row_to_card(r) for r in rows]
    if fresh_only and now is not None:
        cards = [c for c in cards if is_fresh(c.get("received_at"), c.get("ttl_seconds"), now)]
    return cards


async def prune_stale_peers(pool, *, owner_agent: str, now: float) -> int:
    """Delete expired (TTL-past) peer cards for this owner — keeps the cache bounded and drops peers
    that stopped announcing. Uses received_at + ttl (our clock). Returns rows deleted; best-effort."""
    if not await _ensure_directory_table(pool):
        return 0
    try:
        status = await pool.execute(
            "DELETE FROM peer_directory WHERE owner_agent = $1 "
            "AND ($2::double precision) > received_at + ttl_seconds",
            owner_agent or "", float(now))
        return int((status or "DELETE 0").split()[-1])
    except Exception:  # noqa: BLE001
        log.debug("prune_stale_peers failed (non-fatal)", exc_info=True)
        return 0


def peer_recipient_from_card(card: dict):
    """Project a cached peer card → a ``recipients.Recipient(kind='peer')`` so the EXISTING
    ``recipients.resolve_request(task_type)`` can route a request to a discovered peer. ``can_do`` =
    the advertised capability names. Returns None for a card without an agent_id. present_now=True:
    a peer on the bus is reachable (delivery is the bus's job)."""
    from nmem_sym.recipients import Recipient
    peer = str((card or {}).get("agent_id") or "").strip()
    if not peer:
        return None
    caps = card.get("capabilities") or []
    can_do = [str(c.get("name")) for c in caps
              if isinstance(c, dict) and str(c.get("name") or "").strip()]
    return Recipient(id=peer, name=str(card.get("display_name") or peer),
                     kind="peer", can_do=can_do, present_now=True)


async def sync_peer_recipients(pool, *, owner_agent: str, now: float) -> int:
    """Register every FRESH cached peer as a ``Recipient(kind='peer')`` so request routing sees the
    discovered peers. Called by the host after a directory refresh. Returns the count registered;
    best-effort (a bad card is skipped, never aborts the sync)."""
    from nmem_sym.recipients import register_recipient
    n = 0
    for card in await list_peer_cards(pool, owner_agent=owner_agent, now=now, fresh_only=True):
        r = peer_recipient_from_card(card)
        if r is not None:
            try:
                register_recipient(r)
                n += 1
            except Exception:  # noqa: BLE001
                log.debug("sync_peer_recipients: register failed for a card", exc_info=True)
    return n
