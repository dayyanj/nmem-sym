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
import math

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


async def build_card(pool, *, agent_id: str, owner: str | None = None, display_name: str = "",
                     include_approval_required: bool = False,
                     issued_ts: float | None = None, ttl_seconds: int = 3600) -> dict:
    """Build this agent's capability card for gossip over the exchange. Composes the agent's own
    live actuator registry (advertisable subset) + a bounded reputation summary of its grounded
    relational edges. Best-effort: a read failure yields an empty capabilities / reputation section
    rather than raising, so a transient DB hiccup never breaks the announce loop.

    ``agent_id`` is the ADVERTISED, routable identity peers reach us by (the exchange identity) — it
    is only the card's ``agent_id`` field. ``owner`` is the COGNITION scope both the capabilities
    (``capability_registry``) and the reputation edges (``symbol_relational_edges``) are stored under,
    which is the host's goal/actuator owner (``hive.agent_id`` — an EMPTY string for an isolated
    appliance, since actuators register under NULL≡'' and edges under ``owner_agent or ''``). It is
    DISTINCT from the routable id: passing the route id here would read an empty registry/edge set for
    an isolated agent whose data lives under '' (codex). Defaults to ``agent_id`` when omitted so a
    caller that doesn't split the two (and the unit tests) is unchanged.

    ``issued_ts``/``ttl_seconds`` are stamped by the caller (the host loop passes a real clock; the
    sym layer has no wall clock of its own by house rule — pass it in). Returns the card dict; the
    host seals it into a signed ``directory.announce`` envelope."""
    from nmem_sym.planning import live_descriptors
    from nmem_sym.relational_consolidator import relational_edges_for_owner

    scope = agent_id if owner is None else owner

    caps: list[dict] = []
    try:
        for d in await live_descriptors(pool, scope):
            if is_advertisable(d, include_approval_required=include_approval_required):
                caps.append(capability_entry(d))
    except Exception:  # noqa: BLE001
        log.debug("build_card: live_descriptors read failed (non-fatal)", exc_info=True)

    reputation = summarize_reputation([])
    try:
        # Filter to SOCIAL counterparts IN THE QUERY so ecological edges can't fill the top-N
        # window and starve the social ones before we ever see them (codex).
        edges = await relational_edges_for_owner(
            pool, owner_agent=scope, grounded_only=True,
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


async def ensure_directory(pool) -> bool:
    """Public provisioning hook: create the peer_directory table if absent (idempotent). The host's
    directory loop calls this once at setup so a first inbound announce never races table creation;
    the store fns also ensure lazily, so calling this is belt-and-suspenders, not required."""
    return await _ensure_directory_table(pool)


def is_fresh(received_at, ttl_seconds, now) -> bool:
    """Pure TTL check: a cached card is fresh while ``now <= received_at + ttl``. Uses OUR receive
    clock (not the peer's issued_ts) so it's robust to cross-agent clock skew. Any non-finite or
    garbage value (NaN/inf, None, non-numeric) reads as STALE — fail-closed: a card we can't age
    honestly is not trusted as current (an infinite receive time must NOT read fresh forever)."""
    try:
        r, t, n = float(received_at), float(ttl_seconds), float(now)
    except (TypeError, ValueError):
        return False
    if not (math.isfinite(r) and math.isfinite(t) and math.isfinite(n)):
        return False
    return n <= r + max(0.0, t)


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
    try:
        recv = float(received_at)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(recv):                      # a non-finite receive time would read fresh forever
        return False
    # Preserve an EXPLICIT ttl_seconds=0 (expire-on-receipt) — only default when absent/null (codex).
    ttl_raw = card.get("ttl_seconds")
    try:
        ttl = 3600 if ttl_raw is None else int(ttl_raw)
    except (TypeError, ValueError):
        ttl = 3600
    v_raw = card.get("v")
    try:
        card_v = CARD_VERSION if v_raw is None else int(v_raw)
    except (TypeError, ValueError):
        card_v = CARD_VERSION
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
            card_v, card.get("issued_ts"), ttl, recv,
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
    """Cached peer cards for this owner (most-recently-received first). When ``fresh_only`` and
    ``now`` is given, expired-TTL cards are filtered IN THE QUERY (before the LIMIT) — so a batch of
    recently-received but short-TTL expired cards can't consume the window and hide older still-fresh
    peers (codex). Best-effort → [] on failure."""
    if not await _ensure_directory_table(pool):
        return []
    fresh_clause = ""
    args: list = [owner_agent or "", int(limit)]
    if fresh_only and now is not None:
        fresh_clause = "AND $3::double precision <= received_at + ttl_seconds"
        args.append(float(now))
    try:
        rows = await pool.fetch(
            f"""
            SELECT owner_agent, peer_agent, display_name, capabilities, reputation,
                   card_v, issued_ts, ttl_seconds, received_at
            FROM peer_directory WHERE owner_agent = $1 {fresh_clause}
            ORDER BY received_at DESC LIMIT $2
            """,
            *args,
        )
    except Exception:  # noqa: BLE001
        log.debug("list_peer_cards failed (non-fatal)", exc_info=True)
        return []
    return [_row_to_card(r) for r in rows]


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
    the advertised capability names. Returns None for a card without an agent_id. Tolerant of a
    malformed ``capabilities`` (non-list / non-dict entries are simply skipped — one bad card must
    never crash the projection). present_now=True: a peer on the bus is reachable."""
    from nmem_sym.recipients import Recipient
    peer = str((card or {}).get("agent_id") or "").strip()
    if not peer:
        return None
    caps = card.get("capabilities")
    if not isinstance(caps, list):
        caps = []
    can_do = [str(c.get("name")) for c in caps
              if isinstance(c, dict) and str(c.get("name") or "").strip()]
    return Recipient(id=peer, name=str(card.get("display_name") or peer),
                     kind="peer", can_do=can_do, present_now=True)


# The directory-managed peer projections, keyed by OWNER (not by service instance): {owner: {id: Recipient}}.
# OWNER-scoped, so it SURVIVES a hot-reload handoff — a replacement service for the same owner inherits
# the projections the old one registered and keeps managing/retracting them (an instance-scoped tracker
# would strand them: the old service forgets them and the new one never learns them → a leak, codex R8).
# Mutation is GENERATION-GATED (only the current generation ever writes/retracts — see the service's
# `active` predicate + is_current), which is what keeps a superseded old service from touching it.
_owner_projections: dict[str, dict] = {}

# The CURRENTLY-ACTIVE directory service token per owner. The recipient registry + _owner_projections are
# process-global, so if two directory services share an owner in one process (a hot-reload handoff), the
# LATER one to go live claims ownership; the earlier one's reconciliations then defer (see the service's
# `active` predicate) — so it can never overwrite, then retract, the replacement's projection (codex).
_owner_generation: dict[str, object] = {}


def claim_owner_generation(owner_agent: str, token: object) -> None:
    """A directory service going live claims itself the CURRENT generation for ``owner_agent``. A
    later claim supersedes an earlier one (last-writer-wins = the replacement is authoritative)."""
    _owner_generation[owner_agent or ""] = token


def is_current_generation(owner_agent: str, token: object) -> bool:
    """True iff ``token`` is still the current generation for ``owner_agent`` (identity). A superseded
    service reads False and must not mutate the shared recipient registry."""
    return _owner_generation.get(owner_agent or "") is token


def release_owner_generation(owner_agent: str, token: object) -> None:
    """Relinquish ownership on teardown — but ONLY if still current, so a stopping OLD service never
    clears the generation a replacement has since claimed."""
    owner = owner_agent or ""
    if _owner_generation.get(owner) is token:
        _owner_generation.pop(owner, None)


async def sync_peer_recipients(pool, *, owner_agent: str, now: float, active=None) -> int:
    """Reconcile the recipient registry with the FRESH cached peers for ``owner_agent``: register the
    current fresh set and RETRACT any directory peer no longer fresh (expired/pruned) — else
    ``resolve_request`` would keep routing to a dead peer forever (codex). Host-registered recipients
    are untouched (only ids tracked in ``_owner_projections[owner]`` are retracted). Returns the count
    of fresh peers registered; best-effort (a bad card is skipped inside the per-card boundary).

    Projections are OWNER-scoped (``_owner_projections[owner]``), so a replacement service inherits and
    keeps managing what an earlier generation registered (no handoff leak — codex R8). ``active`` is an
    optional predicate re-checked AFTER the (only) DB read and BEFORE any mutation — with NO await
    between, so it's race-free. The directory passes ``lambda: not stopping AND is_current``: a service
    that is stopping OR has been SUPERSEDED aborts before mutating, so only the current generation ever
    writes the shared registry/projection map (codex R3/R6)."""
    from nmem_sym.recipients import register_recipient, unregister_recipient_identity
    owner = owner_agent or ""
    fresh_ids: set = set()
    cards = await list_peer_cards(pool, owner_agent=owner, now=now, fresh_only=True)
    # Last await is done; from here the reconciliation is fully synchronous. Bail BEFORE mutating if
    # we're no longer the active generation (race-free: no await between this check and the writes).
    if active is not None and not active():
        return 0
    proj = _owner_projections.setdefault(owner, {})
    for card in cards:
        try:
            r = peer_recipient_from_card(card)   # inside the boundary: a malformed card can raise
            if r is not None:
                register_recipient(r)
                proj[r.id] = r                   # owner-scoped: survives a generation handoff
                fresh_ids.add(r.id)
        except Exception:  # noqa: BLE001 — skip the bad card, keep syncing the healthy ones
            log.debug("sync_peer_recipients: skipped a bad card", exc_info=True)
    # Retract projections that dropped out of the fresh set (identity-checked → never a host recipient).
    for gone in [i for i in proj if i not in fresh_ids]:
        try:
            unregister_recipient_identity(proj.pop(gone))
        except Exception:  # noqa: BLE001
            log.debug("sync_peer_recipients: retract failed for %s", gone, exc_info=True)
    return len(fresh_ids)


def retract_owner_projections(owner_agent: str) -> int:
    """Unregister EVERY directory peer projection for ``owner_agent`` and forget them — called on the
    CURRENT generation's teardown (a genuine shutdown / discovery-off), AFTER the loop terminated and
    inbound handlers drained, so a discovered peer stops being a routing target once discovery is off
    (``resolve_request`` does no TTL check). Owner-scoped, so it clears projections this generation
    inherited from an earlier one too (no handoff leak — codex R8). Identity-checked (a host recipient
    sharing an id is preserved). Best-effort; returns the count removed."""
    from nmem_sym.recipients import unregister_recipient_identity
    n = 0
    for obj in list(_owner_projections.pop(owner_agent or "", {}).values()):
        try:
            if unregister_recipient_identity(obj):
                n += 1
        except Exception:  # noqa: BLE001
            log.debug("retract_owner_projections: failed for %s", getattr(obj, "id", "?"), exc_info=True)
    return n
