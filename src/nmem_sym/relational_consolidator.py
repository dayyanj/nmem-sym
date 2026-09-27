"""The RelationalConsolidator (relational self, Step 2 — design §13).

Turns granular interaction-events (evidence) into durable relationship beliefs in
``symbol_relational_edges`` (the belief layer). Producers say "the self engaged X
on a turn that went well/badly"; the consolidator says "the self has a relationship
with X" — but only after **repeated, consistent** evidence (one event is never a
relationship).

Design decisions folded from two codex rounds:
- **Additive sufficient statistics**, not EWMA: a belief accumulates
  ``evidence_mass = Σ weight`` and ``sum_weighted_valence = Σ weight·valence``, so
  strength/valence are derived (mass, and Σwv/mass) and are independent of how
  events happened to be batched or ordered.
- **Strength from evidence MASS, not raw count** — the producer deliberately dilutes
  weight by ``1/eligible_nodes``, so a diffuse activation of 100 nodes cannot ground
  100 relationships.
- **Grounding needs BOTH** ``episode_count >= E`` (distinct turns — repetition) AND
  ``evidence_mass >= M`` (focus).
- **Exactly-once**: claim events ``FOR UPDATE SKIP LOCKED``, upsert beliefs, and
  mark the events consumed — all in ONE transaction on ONE connection.
- **Quarantined by construction**: the belief table is not in the symbol graph, so
  nothing surfaces it into activation/prompts until a deliberate later step.

v1 consolidates the **engagement** relation only (``source_kind='surfacing'`` →
``self_engages``). Obligation consolidation is deferred (its lifecycle events are
not independent commitments — design §13.5).
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

from nmem_sym import config
from nmem_sym.viz_events import viz_emit, viz_is_enabled

log = logging.getLogger(__name__)

_table_ready = False
_legacy_obl_migrated = False    # one-shot per process: legacy obligation-event normalization

RELATIONAL_EDGES_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS symbol_relational_edges (
    id                   BIGSERIAL PRIMARY KEY,
    owner_agent          TEXT NOT NULL,
    counterpart_ref      TEXT NOT NULL,
    relation             TEXT NOT NULL,
    domain               TEXT NOT NULL DEFAULT '',
    counterpart_node_id  BIGINT,
    counterpart_type     TEXT NOT NULL DEFAULT 'entity',
    event_count          INTEGER NOT NULL DEFAULT 0,
    episode_count        INTEGER NOT NULL DEFAULT 0,
    evidence_mass        DOUBLE PRECISION NOT NULL DEFAULT 0,
    sum_weighted_valence DOUBLE PRECISION NOT NULL DEFAULT 0,
    outbound_events      INTEGER NOT NULL DEFAULT 0,
    status               TEXT NOT NULL DEFAULT 'speculative',
    first_seen           TIMESTAMPTZ,
    last_reinforced      TIMESTAMPTZ,
    last_decayed         TIMESTAMPTZ,
    valid_until          TIMESTAMPTZ,
    derivation_version   INTEGER NOT NULL DEFAULT 1,
    source_kinds         JSONB NOT NULL DEFAULT '[]'::jsonb,
    metadata             JSONB NOT NULL DEFAULT '{}'::jsonb
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_relational_edges_identity
    ON symbol_relational_edges (owner_agent, counterpart_ref, relation, domain);
CREATE INDEX IF NOT EXISTS ix_relational_edges_owner
    ON symbol_relational_edges (owner_agent, status, evidence_mass DESC);
CREATE INDEX IF NOT EXISTS ix_relational_edges_node
    ON symbol_relational_edges (counterpart_node_id) WHERE counterpart_node_id IS NOT NULL;
"""

# One row per DISTINCT (belief, instance) — the durable set of occasions a belief has been
# evidenced by. episode_count is derived as the distinct count here, NOT accumulated per batch,
# so an instance whose events span multiple consolidation runs (an obligation's lifecycle)
# counts once (design §13.5 / codex). Idempotent insert (ON CONFLICT DO NOTHING).
RELATIONAL_EPISODES_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS symbol_relational_episodes (
    owner_agent     TEXT NOT NULL,
    counterpart_ref TEXT NOT NULL,
    relation        TEXT NOT NULL,
    domain          TEXT NOT NULL DEFAULT '',
    turn_id         TEXT NOT NULL,
    first_seen      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (owner_agent, counterpart_ref, relation, domain, turn_id)
);
"""

# One-shot backfill (codex P1): seed N synthetic instance rows per pre-existing belief so
# the ABSOLUTE episode_count starts from its historical value (the events that produced it
# are already consumed and their turn_ids unrecoverable). Namespaced ids can't collide with
# a real turn. Only seeds beliefs with NO ledger rows yet → idempotent, re-run safe. Mirrors
# migration 025 for the lazy initializer.
RELATIONAL_EPISODES_BACKFILL_SQL = """
INSERT INTO symbol_relational_episodes (owner_agent, counterpart_ref, relation, domain, turn_id)
SELECT re.owner_agent, re.counterpart_ref, re.relation, re.domain, '__backfill__:' || g
FROM symbol_relational_edges re
CROSS JOIN LATERAL generate_series(1, re.episode_count) AS g
WHERE re.episode_count > 0
  AND NOT EXISTS (
      SELECT 1 FROM symbol_relational_episodes e
      WHERE e.owner_agent = re.owner_agent AND e.counterpart_ref = re.counterpart_ref
        AND e.relation = re.relation AND e.domain = re.domain)
ON CONFLICT DO NOTHING;
"""

# One-shot legacy-event normalization (codex): before obligation was un-deferred, the
# bridge already RECORDED obligation transitions into symbol_interaction_events (the
# reverse-channel hook is flag-gated on relational_self, not on consolidation), so an
# existing deployment can hold UNCONSUMED obligation events in the OLD shape — name-keyed
# counterpart_ref, no metadata.name, no source_ref.turn_id. Claiming them as-is would
# create a dead name-keyed accountability belief with 0 episodes, split from the
# requestor:{id} beliefs new events accrue to. Rewrite them to the new scheme first:
# rekey to requestor:{requester_id}, move the old name into metadata.name (name-carry),
# and inject the instance turn_id. The turn_id is derived from event_id
# (obligation:{owner}:{id}:{created}:{deadline}:{kind}) by dropping the final :kind — which
# reproduces the new producer's turn_id EXACTLY (codex): keeping created/deadline means a
# reused id or renegotiated deadline stays a DISTINCT instance, and a legacy 'missed' plus a
# post-upgrade 'fulfilled' of the SAME obligation share one turn (not double-counted).
# Idempotent: NOT LIKE 'requestor:%' skips already-migrated and new-format rows.
LEGACY_OBLIGATION_NORMALIZE_SQL = r"""
UPDATE symbol_interaction_events e
SET counterpart_ref = 'requestor:' || (e.source_ref->>'requester_id'),
    metadata = COALESCE(e.metadata, '{}'::jsonb) || jsonb_build_object('name', e.counterpart_ref),
    source_ref = e.source_ref || jsonb_build_object(
        'turn_id', regexp_replace(e.event_id, ':[^:]*$', ''))
WHERE e.source_kind = 'obligation'
  AND e.consumed_at IS NULL
  AND e.counterpart_ref NOT LIKE 'requestor:%'
  AND e.source_ref ? 'requester_id'
  AND e.source_ref ? 'obligation_id';
"""

# Only these interaction-event source_kinds are consumed. Filtering BEFORE the claim
# means unsupported events (obligation, future producers) are never consumed without a
# derivation, nor left blocking the queue (codex #5). Must stay in sync with the relations
# in _RELATION_BY_SOURCE (a claimed kind with no relation would be dropped in aggregate).
SUPPORTED_SOURCE_KINDS = ("surfacing", "approval", "social", "conflict", "delegation",
                          "obligation", "moltbook")

# source_kind -> relation. Engagement is attention coloured by outcome, never promoted
# to reliance/trust (codex #11). Approval/correction is DEFERENCE toward an authority —
# a distinct axis (design §15 #1), so it maps to its own relation, never conflated with
# engagement. Obligation is ACCOUNTABILITY toward whoever the agent is bound to (§13.5):
# it grounds only now that episode_count is a cross-batch DISTINCT count (an obligation's
# imposed→missed→fulfilled lifecycle shares one instance turn_id = one episode).
_RELATION_BY_SOURCE = {"surfacing": "self_engages", "approval": "self_defers_to",
                       "social": "self_relates_to", "conflict": "self_conflicts_with",
                       "delegation": "self_collaborates_with",
                       "obligation": "self_accountable_to",
                       # moltbook = the social-contact bond with a peer agent on an external
                       # network (T124). Same social relation as 'social', distinct transport.
                       "moltbook": "self_relates_to"}


def relation_for_source(source_kind: str) -> str | None:
    return _RELATION_BY_SOURCE.get(source_kind)


# Source kinds whose evidence is EXTERNALLY solicitable — a peer/attacker can manufacture
# inbound interactions at will (a moltbook Sybil swarm following/mentioning us). A bond built
# from such a source may NOT reach 'grounded' on inbound-only evidence; it needs ≥1 self-initiated
# (outbound) episode — the agent's own bounded investment, which a peer cannot forge. This is the
# T124 Sybil/spam hardening (agent-social-engagement.md follow-up #2). In-stack sources
# (surfacing/approval/delegation/obligation/conflict/social) are NOT solicitable this way — their
# events originate inside the agent's own cognition/governance — so they are ungated (default 0
# outbound_events is inert for them).
RECIPROCATION_GATED_SOURCE_KINDS = frozenset({"moltbook"})


def requires_reciprocation(source_kinds) -> bool:
    """True if a belief drawing on ``source_kinds`` must be reciprocated (≥1 outbound episode)
    before it can ground — see RECIPROCATION_GATED_SOURCE_KINDS. Pure; used at the grounding gate."""
    return bool(set(source_kinds) & RECIPROCATION_GATED_SOURCE_KINDS)


def strength_of(evidence_mass: float, k_mass: float | None = None) -> float:
    """Derived relationship strength: saturating in evidence mass."""
    k = config.settings.relational_strength_k_mass if k_mass is None else k_mass
    if k <= 0:
        return 1.0
    return min(1.0, max(0.0, evidence_mass) / k)


def valence_of(sum_weighted_valence: float, evidence_mass: float) -> float:
    """Derived affective tone: the evidence-weighted mean valence."""
    if evidence_mass <= 0:
        return 0.0
    return max(-1.0, min(1.0, sum_weighted_valence / evidence_mass))


@dataclass
class _Belief:
    """Per-key additive accumulation from one batch (before it is folded into the row)."""
    owner_agent: str
    counterpart_ref: str
    relation: str
    domain: str
    counterpart_node_id: int | None = None
    counterpart_type: str = "entity"
    display_name: str | None = None      # from event metadata (name/label) — for id-keyed reads
    event_count: int = 0
    outbound_events: int = 0             # self-initiated events (reciprocity gate — T124 Sybil guard)
    evidence_mass: float = 0.0
    sum_weighted_valence: float = 0.0
    first_seen: object | None = None
    last_reinforced: object | None = None
    source_kinds: set = field(default_factory=set)
    _turns: set = field(default_factory=set)

    @property
    def episode_count(self) -> int:
        return len(self._turns)


def aggregate_events(events) -> dict:
    """Pure: fold a batch of interaction-event rows into per-key ``_Belief`` groups,
    keyed by the persisted identity (owner, counterpart_ref, relation, domain) —
    EXACTLY the unique key (codex #6). ``events`` are mapping-like rows with
    owner_agent, counterpart_ref, source_kind, counterpart_node_id, counterpart_type,
    valence, weight, occurred_at, and source_ref (holding turn_id). Rows whose
    source_kind has no relation mapping are skipped. Returns {key: _Belief}."""
    import math
    groups: dict[tuple, _Belief] = {}
    for e in events:
        relation = relation_for_source(e.get("source_kind"))
        if relation is None:
            continue  # unsupported source (shouldn't be claimed, but be robust)
        # Validate BEFORE creating the group (codex #3): a fully-invalid event must
        # contribute nothing and never leave an empty belief. Weight must be finite
        # and non-negative; valence finite.
        try:
            w = float(e["weight"])
            v = float(e["valence"])
        except (TypeError, ValueError, KeyError):
            continue
        if not (math.isfinite(w) and math.isfinite(v)) or w < 0:
            continue
        # Guard malformed source_ref / turn_id shapes so one bad row can't roll back
        # (and thus block) the whole batch forever (codex #4).
        src = e.get("source_ref")
        if isinstance(src, str):
            try:
                src = json.loads(src)
            except (TypeError, ValueError):
                src = None
        turn = src.get("turn_id") if isinstance(src, dict) else None
        if isinstance(turn, (list, dict, set)):
            turn = None  # non-scalar turn id is unusable
        # Reciprocity gate (T124): count self-initiated events. Only an explicit 'outbound' counts;
        # any other value (incl. a missing key on an in-stack producer) is treated as inbound, so
        # reciprocation is never credited to evidence the caller didn't assert as the agent's own.
        outbound = isinstance(src, dict) and str(src.get("direction", "")).lower() == "outbound"

        owner = e.get("owner_agent") or ""
        ref = e["counterpart_ref"]
        domain = e.get("domain") or ""
        key = (owner, ref, relation, domain)
        b = groups.get(key)
        if b is None:
            b = _Belief(owner_agent=owner, counterpart_ref=ref, relation=relation, domain=domain)
            groups[key] = b
        b.event_count += 1
        if outbound:
            b.outbound_events += 1
        b.evidence_mass += w
        b.sum_weighted_valence += w * v
        if e.get("counterpart_node_id") is not None:
            b.counterpart_node_id = e["counterpart_node_id"]
        if e.get("counterpart_type"):
            b.counterpart_type = e["counterpart_type"]
        # Carry a display name from event metadata (name/label) so id-keyed counterparts
        # (authority:/peer:/recipient:) read as names, not ids, at the surface. Latest
        # non-empty wins. Node-keyed counterparts get their label from symbol_nodes instead.
        md = e.get("metadata")
        if isinstance(md, str):
            try:
                md = json.loads(md)
            except (TypeError, ValueError):
                md = None
        if isinstance(md, dict):
            nm = md.get("name") or md.get("label")
            if nm:
                b.display_name = str(nm)
        b.source_kinds.add(e["source_kind"])
        if turn is not None:
            b._turns.add(turn)
        occ = e.get("occurred_at")
        if occ is not None:
            b.first_seen = occ if b.first_seen is None else min(b.first_seen, occ)
            b.last_reinforced = occ if b.last_reinforced is None else max(b.last_reinforced, occ)
    return groups


async def _ensure_table(pool_or_conn) -> bool:
    global _table_ready
    if _table_ready:
        return True
    try:
        await pool_or_conn.execute(RELATIONAL_EDGES_TABLE_SQL)
        # Idempotent additive column for STANDALONE deploys that use this lazy initializer
        # instead of the migration runner (migration 024 covers migrated DBs) — an EXISTING
        # table won't gain last_decayed from CREATE IF NOT EXISTS, so the decay query would
        # hit an undefined column (codex). Cheap + idempotent.
        await pool_or_conn.execute(
            "ALTER TABLE symbol_relational_edges ADD COLUMN IF NOT EXISTS last_decayed TIMESTAMPTZ")
        # Idempotent additive column for the reciprocity gate (migration 056) — same standalone-deploy
        # parity as last_decayed: an EXISTING table won't gain it from CREATE IF NOT EXISTS.
        await pool_or_conn.execute(
            "ALTER TABLE symbol_relational_edges ADD COLUMN IF NOT EXISTS outbound_events INTEGER NOT NULL DEFAULT 0")
        # Make the reciprocity gate RETROACTIVE (migration 059 parity for standalone deploys / codex):
        # demote any already-grounded moltbook bond with NO self-initiated evidence — the gate only
        # fires on the next consolidation, so a bond grounded before the gate existed would stay
        # trusted. Scoped to the reciprocation-gated sources; idempotent (a re-run matches nothing).
        await pool_or_conn.execute(
            "UPDATE symbol_relational_edges SET status = 'speculative' "
            "WHERE status = 'grounded' AND outbound_events = 0 AND source_kinds ?| $1::text[]",
            list(RECIPROCATION_GATED_SOURCE_KINDS))
        await pool_or_conn.execute(RELATIONAL_EPISODES_TABLE_SQL)   # distinct-instance episode set
        # Lazy-init parity with migration 025: seed synthetic episodes for pre-existing
        # beliefs so the absolute episode_count doesn't demote them after upgrade (codex P1).
        # Idempotent (only beliefs with NO ledger rows yet) — safe on every _ensure_table.
        await pool_or_conn.execute(RELATIONAL_EPISODES_BACKFILL_SQL)
        _table_ready = True
    except Exception as e:  # noqa: BLE001
        log.warning("symbol_relational_edges table ensure failed: %s", e)
        return False
    return True


_UPSERT_SQL = """
INSERT INTO symbol_relational_edges
    (owner_agent, counterpart_ref, relation, domain, counterpart_node_id,
     counterpart_type, event_count, episode_count, evidence_mass,
     sum_weighted_valence, outbound_events, status, first_seen, last_reinforced,
     source_kinds, metadata)
VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$18,
        -- Reciprocity gate ($19): a reciprocation-gated bond (moltbook) can't ground on
        -- inbound-only evidence — it needs ≥1 self-initiated (outbound) episode. Ungated
        -- sources pass $19=false, so this clause is inert for them.
        CASE WHEN $8::integer >= $14::integer
              AND $9::double precision >= $15::double precision
              AND (NOT $19::boolean OR $18::integer >= 1)
             THEN 'grounded' ELSE 'speculative' END,
        $11,$12,$13::jsonb,
        CASE WHEN $17::text <> '' THEN jsonb_build_object('name', $17::text) ELSE '{}'::jsonb END)
ON CONFLICT (owner_agent, counterpart_ref, relation, domain) DO UPDATE SET
    -- Keep the display name current for id-keyed counterparts (preserves other metadata
    -- keys like expired_reason); only overwrite when a fresh non-empty name is supplied.
    metadata = CASE WHEN $17::text <> ''
        THEN jsonb_set(COALESCE(symbol_relational_edges.metadata, '{}'::jsonb),
                       '{name}', to_jsonb($17::text))
        ELSE symbol_relational_edges.metadata END,
    event_count          = symbol_relational_edges.event_count + EXCLUDED.event_count,
    -- episode_count is ABSOLUTE (the DISTINCT-instance count from symbol_relational_episodes,
    -- computed cross-batch), NOT additive — else an instance whose events span consolidation
    -- batches (an obligation's missed-then-fulfilled) would be counted once per batch and
    -- inflate grounding (codex/§13.5). event_count/mass stay additive (total evidence).
    episode_count        = EXCLUDED.episode_count,
    evidence_mass        = symbol_relational_edges.evidence_mass + EXCLUDED.evidence_mass,
    sum_weighted_valence = symbol_relational_edges.sum_weighted_valence + EXCLUDED.sum_weighted_valence,
    -- Additive, like event_count; monotonic historical fact (decay never touches it). Feeds
    -- the reciprocity gate below: distinct outbound episodes = the agent's own investment.
    outbound_events      = symbol_relational_edges.outbound_events + EXCLUDED.outbound_events,
    counterpart_node_id  = COALESCE(EXCLUDED.counterpart_node_id, symbol_relational_edges.counterpart_node_id),
    counterpart_type     = COALESCE(EXCLUDED.counterpart_type, symbol_relational_edges.counterpart_type),
    first_seen           = LEAST(symbol_relational_edges.first_seen, EXCLUDED.first_seen),
    last_reinforced      = GREATEST(symbol_relational_edges.last_reinforced, EXCLUDED.last_reinforced),
    -- Reinforcement is renewed engagement → reset the decay clock so the fresh mass just
    -- added is NOT retroactively aged by the sweep (codex: else old+fresh mass takes the
    -- whole historical decay factor and can expire despite active reinforcement).
    last_decayed         = NOW(),
    -- Revive a DECAY-expired relationship when genuine reinforcement brings it back above
    -- the expiry floor — but never revive an attribution-swept (non-ecological) edge (codex).
    valid_until = CASE
        WHEN symbol_relational_edges.evidence_mass + EXCLUDED.evidence_mass >= $16::double precision
         AND (symbol_relational_edges.metadata->>'expired_reason') IS DISTINCT FROM 'non_ecological'
        THEN NULL ELSE symbol_relational_edges.valid_until END,
    source_kinds         = COALESCE((
        SELECT jsonb_agg(DISTINCT v) FROM jsonb_array_elements(
            symbol_relational_edges.source_kinds || EXCLUDED.source_kinds) AS v),
        '[]'::jsonb),
    status = CASE
        WHEN EXCLUDED.episode_count >= $14::integer
         AND symbol_relational_edges.evidence_mass + EXCLUDED.evidence_mass >= $15::double precision
         AND (NOT $19::boolean
              OR (symbol_relational_edges.outbound_events + EXCLUDED.outbound_events) >= 1)
        THEN 'grounded' ELSE 'speculative' END
"""


async def consolidate(pool, *, batch: int | None = None) -> dict:
    """Fold a batch of unconsumed engagement events into relationship beliefs, then
    mark them consumed — atomically. Flag-gated + best-effort. Returns a stats dict.

    One acquired connection, one transaction: claim events FOR UPDATE SKIP LOCKED,
    upsert beliefs (grouped by exact identity key, applied in sorted key order to
    avoid deadlocks, with atomic increments), mark those events consumed. A crash
    rolls back → events stay unconsumed → reprocessed (idempotent).
    """
    stats = {"claimed": 0, "beliefs": 0, "consumed": 0}
    if not getattr(config.settings, "relational_self_enabled", False):
        return stats
    # Ensure BOTH tables OUTSIDE the transaction (DDL before tx — codex #9).
    from nmem_sym.interaction_events import _ensure_table as _ensure_events
    if not await _ensure_events(pool) or not await _ensure_table(pool):
        return stats
    # One-shot: normalize any legacy (pre-un-defer) obligation events to the new identity
    # scheme BEFORE they can be claimed, so they don't create a dead name-keyed belief
    # split from the requestor:{id} beliefs (codex). Runs here (both tables guaranteed to
    # exist) rather than in _ensure_table (whose ordering vs interaction_events isn't fixed).
    global _legacy_obl_migrated
    if not _legacy_obl_migrated:
        try:
            await pool.execute(LEGACY_OBLIGATION_NORMALIZE_SQL)
            _legacy_obl_migrated = True
        except Exception:  # noqa: BLE001 — best-effort; retried next cycle
            log.debug("legacy obligation-event normalization failed (non-fatal)", exc_info=True)

    lim = int(batch if batch is not None else config.settings.relational_consolidate_batch)
    E = int(config.settings.relational_ground_episodes)
    M = float(config.settings.relational_ground_mass)
    floor = float(getattr(config.settings, "relational_decay_expire_floor", 0.05))  # revival gate ($16)
    kinds = list(SUPPORTED_SOURCE_KINDS)
    # If legacy normalization hasn't succeeded (transient failure above), do NOT claim
    # obligation events this batch — consuming an un-migrated (old-shape) obligation event
    # would strand a name-keyed 0-episode belief that the retry can't repair (it skips
    # consumed rows). Defer obligations until a later cycle's normalization succeeds (codex).
    if not _legacy_obl_migrated:
        kinds = [k for k in kinds if k != "obligation"]
    try:
        async with pool.acquire() as conn:
            async with conn.transaction():
                rows = await conn.fetch(
                    """
                    SELECT id, owner_agent, counterpart_ref, counterpart_node_id,
                           counterpart_type, source_kind, domain, valence, weight,
                           occurred_at, source_ref, metadata
                    FROM symbol_interaction_events
                    WHERE consumed_at IS NULL AND source_kind = ANY($1::text[])
                    ORDER BY id
                    LIMIT $2
                    FOR UPDATE SKIP LOCKED
                    """,
                    kinds, lim,
                )
                stats["claimed"] = len(rows)
                if not rows:
                    return stats
                groups = aggregate_events(rows)
                # Deterministic key order → no A→B/B→A deadlocks under concurrency.
                for key in sorted(groups):
                    b = groups[key]
                    # Serialize same-belief episode counting across concurrent consolidators
                    # (SKIP LOCKED lets them claim different turns of one belief in parallel).
                    # Without this, each txn's count excludes the other's uncommitted episode
                    # rows and the absolute upsert would under-count episode_count (codex P2).
                    # xact-scoped, released at commit; taken in the same sorted key order.
                    await conn.execute(
                        "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
                        f"{b.owner_agent}\x1f{b.counterpart_ref}\x1f{b.relation}\x1f{b.domain}")
                    # Record this batch's DISTINCT instance turn_ids — so a multi-event instance
                    # spanning batches counts ONCE (§13.5). Then ALWAYS read the absolute
                    # cross-batch distinct count from the ledger (never derive it from THIS
                    # batch): a batch with no/turnless events must not erase a belief's
                    # historical episodes (codex P2). episode_count is written ABSOLUTE.
                    if b._turns:
                        await conn.executemany(
                            "INSERT INTO symbol_relational_episodes "
                            "(owner_agent, counterpart_ref, relation, domain, turn_id) "
                            "VALUES ($1,$2,$3,$4,$5) ON CONFLICT DO NOTHING",
                            [(b.owner_agent, b.counterpart_ref, b.relation, b.domain, str(t))
                             for t in b._turns])
                    ep = await conn.fetchval(
                        "SELECT count(*) FROM symbol_relational_episodes "
                        "WHERE owner_agent=$1 AND counterpart_ref=$2 AND relation=$3 AND domain=$4",
                        b.owner_agent, b.counterpart_ref, b.relation, b.domain)
                    await conn.execute(
                        _UPSERT_SQL,
                        b.owner_agent, b.counterpart_ref, b.relation, b.domain,
                        b.counterpart_node_id, b.counterpart_type, b.event_count,
                        int(ep), b.evidence_mass, b.sum_weighted_valence,
                        b.first_seen, b.last_reinforced,
                        json.dumps(sorted(b.source_kinds)), E, M, floor,
                        b.display_name or "",                    # $17: id-keyed display name
                        int(b.outbound_events),                  # $18: self-initiated events (reciprocity)
                        requires_reciprocation(b.source_kinds),  # $19: gate inbound-only grounding
                    )
                    stats["beliefs"] += 1
                ids = [r["id"] for r in rows]
                await conn.execute(
                    "UPDATE symbol_interaction_events SET consumed_at = NOW() "
                    "WHERE id = ANY($1::bigint[])", ids)
                stats["consumed"] = len(ids)
    except Exception:  # noqa: BLE001
        log.warning("relational consolidate failed (non-fatal)", exc_info=True)
        return {"claimed": 0, "beliefs": 0, "consumed": 0}

    # nmem-viz: emit the CURRENT state of the beliefs this run touched (read back
    # outside the transaction). Guarded so it costs nothing when viz is disabled.
    if stats["beliefs"] and viz_is_enabled():
        try:
            await _emit_belief_updates(pool, list(groups.keys()))
        except Exception:  # noqa: BLE001
            log.debug("relational belief viz emit failed (non-fatal)", exc_info=True)
    return stats


async def _emit_belief_updates(pool, keys: list[tuple]) -> None:
    """Emit `relational.belief` viz events for the given identity keys, with current
    derived strength/valence/status. One targeted read via a VALUES join."""
    if not keys:
        return
    owners = [k[0] for k in keys]; refs = [k[1] for k in keys]
    rels = [k[2] for k in keys]; doms = [k[3] for k in keys]
    rows = await pool.fetch(
        """
        SELECT re.owner_agent, re.counterpart_ref, re.counterpart_node_id,
               re.counterpart_type, re.relation, re.domain, re.episode_count,
               re.evidence_mass, re.sum_weighted_valence, re.status, re.last_reinforced,
               COALESCE(n.label, n.normalized_label) AS label
        FROM symbol_relational_edges re
        JOIN unnest($1::text[], $2::text[], $3::text[], $4::text[])
             AS k(owner, ref, rel, dom)
          ON re.owner_agent = k.owner AND re.counterpart_ref = k.ref
         AND re.relation = k.rel AND re.domain = k.dom
        LEFT JOIN symbol_nodes n ON n.id = re.counterpart_node_id
        """,
        owners, refs, rels, doms,
    )
    for r in rows:
        await viz_emit("relational.belief", {
            "owner_agent": r["owner_agent"], "counterpart_ref": r["counterpart_ref"],
            "counterpart_node_id": r["counterpart_node_id"],
            "counterpart_type": r["counterpart_type"], "relation": r["relation"],
            "label": r["label"] or r["counterpart_ref"],
            "domain": r["domain"], "episode_count": r["episode_count"],
            "strength": strength_of(r["evidence_mass"]),
            "valence": valence_of(r["sum_weighted_valence"], r["evidence_mass"]),
            "status": r["status"],
        })


async def relational_edges_for_owner(pool, *, owner_agent: str, grounded_only: bool = False,
                                     counterpart_types=None, limit: int = 100) -> list[dict]:
    """Read an owner's current relational self, strongest first — with derived
    strength/valence. For future consumers (narrative/control) and validation.

    ``counterpart_types`` (e.g. ('agent','person')) filters by counterpart_type IN THE QUERY,
    before the LIMIT — so a caller wanting only SOCIAL counterparts isn't starved when the
    owner's strongest edges are ecological (concept/entity) ones that would fill the top-N
    window (codex: the filter must precede the limit, not follow it)."""
    if not getattr(config.settings, "relational_self_enabled", False):
        return []
    if not await _ensure_table(pool):
        return []
    try:
        clause = "AND status = 'grounded'" if grounded_only else ""
        ctypes = [str(t) for t in counterpart_types] if counterpart_types else None
        ctype_clause = "AND counterpart_type = ANY($3::text[])" if ctypes else ""
        args = [owner_agent, int(limit)] + ([ctypes] if ctypes else [])
        rows = await pool.fetch(
            f"""
            SELECT owner_agent, counterpart_ref, counterpart_node_id, counterpart_type,
                   relation, domain, event_count, episode_count, evidence_mass,
                   sum_weighted_valence, status, first_seen, last_reinforced
            FROM symbol_relational_edges
            WHERE owner_agent = $1 AND valid_until IS NULL {clause} {ctype_clause}
            ORDER BY evidence_mass DESC
            LIMIT $2
            """,
            *args,
        )
    except Exception:  # noqa: BLE001
        log.warning("relational_edges_for_owner failed", exc_info=True)
        return []
    out = []
    for r in rows:
        d = dict(r)
        d["strength"] = strength_of(r["evidence_mass"])
        d["valence"] = valence_of(r["sum_weighted_valence"], r["evidence_mass"])
        out.append(d)
    return out


async def strongest_edge_per_counterpart(pool, *, owner_agent: str, counterpart_refs,
                                         grounded_only: bool = True) -> list[dict]:
    """The owner's STRONGEST edge (by evidence_mass) toward EACH of ``counterpart_refs`` — exactly one
    row per ref, via ``DISTINCT ON`` in SQL. The purpose-built lookup for agent_search's F3 own-edge
    corroboration: a counterpart can hold many rows (the belief key is owner+ref+relation+domain), and
    a general top-N read would let one counterpart's rows starve another's — DISTINCT ON collapses to
    one-per-counterpart BEFORE any bound, so the result is exactly the (≤ len(refs)) edges asked for,
    strongest each (codex). Derived strength/valence attached, like :func:`relational_edges_for_owner`.
    Best-effort → []."""
    if not getattr(config.settings, "relational_self_enabled", False):
        return []
    refs = [str(r) for r in (counterpart_refs or []) if r]
    if not refs:
        return []
    if not await _ensure_table(pool):
        return []
    clause = "AND status = 'grounded'" if grounded_only else ""
    try:
        rows = await pool.fetch(
            f"""
            SELECT DISTINCT ON (counterpart_ref)
                   owner_agent, counterpart_ref, counterpart_node_id, counterpart_type,
                   relation, domain, event_count, episode_count, evidence_mass,
                   sum_weighted_valence, status, first_seen, last_reinforced
            FROM symbol_relational_edges
            WHERE owner_agent = $1 AND valid_until IS NULL {clause}
              AND counterpart_ref = ANY($2::text[])
            ORDER BY counterpart_ref, evidence_mass DESC
            """,
            owner_agent, refs,
        )
    except Exception:  # noqa: BLE001
        log.warning("strongest_edge_per_counterpart failed", exc_info=True)
        return []
    out = []
    for r in rows:
        d = dict(r)
        d["strength"] = strength_of(r["evidence_mass"])
        d["valence"] = valence_of(r["sum_weighted_valence"], r["evidence_mass"])
        out.append(d)
    return out


async def sweep_non_ecological_edges(pool, *, owner_agent: str, dry_run: bool = False) -> dict:
    """Soft-expire live relational edges whose counterpart is NOT a genuine ecological
    counterpart — the agent's own goal/task/self-ref nodes that accreted engagement mass
    and masqueraded as relationships (attribution repair, design §14.4).

    Reuses the SAME predicate the producer now applies at write time
    (relational_producers.is_ecological_counterpart), self-calibrated from the owner's
    goal-lead verbs, so the repair and the prevention can never diverge. Sets
    ``valid_until = NOW()`` (auditable soft-expire, NOT delete — the evidence trail
    stays) so the edges drop out of every read (all filter ``valid_until IS NULL``).
    Idempotent: already-expired edges are untouched. ``dry_run`` reports without
    writing. Returns {'scanned', 'expired', 'kept', ('labels': [...] when dry_run)}."""
    from nmem_sym.relational_producers import goal_lead_verbs, is_ecological_counterpart
    stats = {"scanned": 0, "expired": 0, "kept": 0}
    if not owner_agent or not await _ensure_table(pool):
        return stats
    try:
        rows = await pool.fetch(
            """
            SELECT re.id, re.counterpart_ref, re.counterpart_node_id,
                   COALESCE(n.normalized_label, re.counterpart_ref) AS label,
                   COALESCE(n.node_type, re.counterpart_type)       AS node_type
            FROM symbol_relational_edges re
            LEFT JOIN symbol_nodes n ON n.id = re.counterpart_node_id
            WHERE re.owner_agent = $1 AND re.valid_until IS NULL
            """,
            owner_agent,
        )
    except Exception:  # noqa: BLE001
        log.warning("sweep_non_ecological_edges: read failed", exc_info=True)
        return stats
    stats["scanned"] = len(rows)
    verbs = await goal_lead_verbs(pool, owner_agent)
    doomed: list[int] = []
    doomed_labels: list[str] = []
    for r in rows:
        if is_ecological_counterpart(r["label"], r["node_type"], goal_lead_verbs=verbs):
            stats["kept"] += 1
        else:
            doomed.append(r["id"])
            doomed_labels.append(r["label"])
    if dry_run:
        stats["labels"] = doomed_labels
        stats["expired"] = len(doomed)   # would-expire count
        return stats
    if doomed:
        try:
            # Mark the reason so the consolidator's revival path never resurrects a
            # non-ecological (task/goal) edge when it is somehow reinforced again (codex);
            # decay-expired edges carry no such marker and CAN revive on renewed evidence.
            status = await pool.execute(
                "UPDATE symbol_relational_edges "
                "SET valid_until = NOW(), "
                "    metadata = jsonb_set(COALESCE(metadata, '{}'::jsonb), "
                "                         '{expired_reason}', '\"non_ecological\"') "
                "WHERE id = ANY($1::bigint[]) AND valid_until IS NULL",
                doomed)
            stats["expired"] = int((status or "UPDATE 0").split()[-1])
        except Exception:  # noqa: BLE001
            log.warning("sweep_non_ecological_edges: expire failed", exc_info=True)
    return stats


async def decay_relational_edges(pool, *, owner_agent: str | None = None) -> dict:
    """Cool relationship beliefs that have stopped being reinforced (design §9.2/§13.6).

    Multiplies the additive statistics (evidence_mass, sum_weighted_valence) by an
    age-based half-life factor derived from the time since decay was LAST applied — which
    composes correctly with the additive fold (exp(-t1)·exp(-t2) = exp(-(t1+t2))) and, by
    scaling mass and Σweighted-valence together, cools STRENGTH while leaving the valence
    MEAN intact. Demotes grounded→speculative once decayed mass drops below the ground
    threshold (episode_count, a historical fact, is untouched → reinforcement re-promotes),
    and soft-expires (valid_until) near-dead edges so they drop out of every read.

    Reinforcement is independent: the consolidator upsert ADDS mass on its own clock; this
    only ever cools. ``owner_agent=None`` decays ALL owners (each by its own last_decayed
    clock — correct for a hive too). Idempotent-ish: a freshly reinforced/decayed edge has
    factor≈1 and is skipped, so re-running within a cycle is ~a no-op. Best-effort."""
    stats = {"decayed": 0, "demoted": 0, "expired": 0}
    if not getattr(config.settings, "relational_decay_enabled", False):
        return stats
    if not await _ensure_table(pool):
        return stats
    half_life_days = float(getattr(config.settings, "relational_decay_half_life_days", 30.0) or 30.0)
    half_life_seconds = max(1.0, half_life_days * 86400.0)
    ground_mass = float(getattr(config.settings, "relational_ground_mass", 0.5))
    floor = float(getattr(config.settings, "relational_decay_expire_floor", 0.05))
    owner_clause = "AND owner_agent = $5" if owner_agent else ""
    args = [half_life_seconds, ground_mass, floor, 0.9999]
    if owner_agent:
        args.append(owner_agent)
    try:
        rows = await pool.fetch(
            f"""
            UPDATE symbol_relational_edges e SET
                evidence_mass        = e.evidence_mass * f.factor,
                sum_weighted_valence = e.sum_weighted_valence * f.factor,
                last_decayed         = NOW(),
                status = CASE WHEN e.evidence_mass * f.factor < $2 THEN 'speculative' ELSE e.status END,
                valid_until = CASE WHEN e.evidence_mass * f.factor < $3 THEN NOW() ELSE e.valid_until END
            FROM (
                SELECT id, status AS old_status,
                       power(0.5, GREATEST(0, EXTRACT(EPOCH FROM
                             (NOW() - COALESCE(last_decayed, last_reinforced, first_seen)))) / $1) AS factor
                FROM symbol_relational_edges
                WHERE valid_until IS NULL {owner_clause}
            ) f
            WHERE e.id = f.id AND f.factor < $4
            RETURNING f.old_status AS old_status, e.status AS new_status, e.valid_until AS valid_until
            """,
            *args,
        )
    except Exception:  # noqa: BLE001
        log.warning("decay_relational_edges failed", exc_info=True)
        return stats
    stats["decayed"] = len(rows)
    stats["demoted"] = sum(1 for r in rows
                           if r["old_status"] == "grounded" and r["new_status"] == "speculative")
    stats["expired"] = sum(1 for r in rows if r["valid_until"] is not None)
    return stats
