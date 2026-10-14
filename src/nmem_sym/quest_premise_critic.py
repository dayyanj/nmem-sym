"""Quest kernel K0c — premise-grounding critic, Slice 2a SUBSTRATE (SHADOW, measure-only).

K0b (quest_would_decide) flags an "unverified premise" structurally but — being model-free — cannot
resolve it, so a confabulated premise (the live Spwig/nmem phantom) re-fires forever and even gets real
goals minted on it (the 26 PURSUE×minted cases K0b would greenlight). K0c grounds the premise. This
module is the SUBSTRATE the host-side grounding probe (Slice 2b) drives:

  • ``assign_premise``  — embedding-CLUSTER a captured candidate's target description into a premise
    (reusing the ``goal_reinforce_similarity`` cosine the producer already trusts), so the ~1266 Spwig
    proposals collapse to ONE premise and a verdict is amortized over the whole cluster. The cluster key
    is the DESCRIPTION EMBEDDING only — never the ephemeral ``target_key`` (which embeds a per-firing
    signal id and fragments 1-per-proposal) and never ``boundary_class`` (the 26 minted have none, the
    re-fires have ``auth`` — same premise, so including it would split the cross-terminal collapse).
  • ``premises_pending_grounding`` — the fair-rotation queue (``last_premise_check_at ASC NULLS FIRST`` +
    exponential backoff on repeated UNKNOWN) so one ungroundable premise can't monopolise the per-cycle
    cap or starve newcomers (the hypothesis-grounding-starvation lesson).
  • ``record_premise_verdict`` — write the grounded verdict back onto the cluster.

HARD INVARIANT (F3): this module writes ONLY ``quest_premise`` + ``quest_premise_observation``. It NEVER
writes agent memory, the symbol graph, or any producer-visible state — a write-back would raise the
confab's groundedness and FEED the very rumination K0c diagnoses. It takes NO outward action (that is
Slice 2b, gated by ``quest_premise_critic_outward``). Fail-open: a substrate error never raises into a
caller. OFF (``quest_premise_critic_shadow`` false) → every entrypoint is a no-op → byte-identical.

Verdict vocabulary — Slice 2a (read-only grounding, Slice 2b outward adds the rest):
  EXTERNALLY_CORROBORATED · SELF_GENERATED_ONLY · UNKNOWN   (2a: corroboration status, NOT truth)
  PREMISE_FALSE · PREMISE_TRUE_WALLED · PREMISE_TRUE_OPEN   (2b outward: actual refutation)
  PREMISE_NOT_CHECKABLE                                     (2c: not an externally-checkable claim)
  PREMISE_ABANDONED                        (K1.1a give-up: repeatedly ungroundable — retired, suppressing)
"""
from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone

from . import config

log = logging.getLogger(__name__)

# ── verdict vocabulary ──────────────────────────────────────────────────────────────────────────────
V_CORROBORATED = "EXTERNALLY_CORROBORATED"
V_SELF_ONLY = "SELF_GENERATED_ONLY"
V_UNKNOWN = "UNKNOWN"
V_FALSE = "PREMISE_FALSE"            # Slice 2b (outward) only
V_TRUE_WALLED = "PREMISE_TRUE_WALLED"
V_TRUE_OPEN = "PREMISE_TRUE_OPEN"
# Slice 2c: a premise that is NOT an externally-checkable factual claim (an internal cognitive state, an
# aspirational skill goal, or a bare procedural step) — so the outward probe cannot refute it. NON-DECISIVE
# for the K1.1a gate (only V_FALSE suppresses), but DECISIVE for the queue (re-probed only after the TTL,
# not on the short UNKNOWN backoff). Distinct from UNKNOWN ("couldn't resolve") — this is "not the kind of
# claim a lookup can settle."
V_NOT_CHECKABLE = "PREMISE_NOT_CHECKABLE"
# K1.1a premise GIVE-UP terminal (premise_giveup_enabled): a premise the outward critic repeatedly failed
# to ground — its UNKNOWN streak reached premise_giveup_attempts — is retired here. DECISIVE (so the queue
# re-probes it only after the TTL, giving a recovery path) and SUPPRESSING for the gate (treated like
# V_FALSE). The premise analogue of the hypothesis `unfalsified` terminal (T063). Distinct from
# NOT_CHECKABLE ("not the kind of claim a lookup settles", decided in one shot) — ABANDONED is "we tried
# to settle it N times and never could". Produced ONLY by record_premise_verdict when the give-up is armed.
V_ABANDONED = "PREMISE_ABANDONED"
_VALID_VERDICTS = frozenset({V_CORROBORATED, V_SELF_ONLY, V_UNKNOWN,
                             V_FALSE, V_TRUE_WALLED, V_TRUE_OPEN, V_NOT_CHECKABLE, V_ABANDONED})

_BACKOFF_CAP = 6   # exponential-backoff exponent cap (2^6 = 64× the base interval, then flat)

_counters = {"clustered_new": 0, "clustered_existing": 0, "verdicts_recorded": 0,
             "no_description": 0, "errors": 0, "disabled_skips": 0, "no_embedding": 0,
             "premises_abandoned": 0}


def _giveup_threshold() -> int:
    """Consecutive-UNKNOWN count at which a premise retires to PREMISE_ABANDONED, or 0 (never) when the
    give-up is disabled. Reading both knobs here keeps record_premise_verdict byte-identical when off: a
    0 threshold makes the terminal CASE a no-op (writes the probe verdict verbatim, as before)."""
    if not bool(getattr(config.settings, "premise_giveup_enabled", False)):
        return 0
    try:
        n = int(getattr(config.settings, "premise_giveup_attempts", 10))
    except (TypeError, ValueError):
        return 0
    return n if n > 0 else 0


def counters() -> dict:
    """Observer accounting — new-vs-existing clusters, verdicts, and the F6 denominator-honesty counter
    (``no_description`` = a candidate the caller couldn't read a premise text for, so it is NOT silently
    folded into 'distinct premises')."""
    return dict(_counters)


def enabled() -> bool:
    return bool(getattr(config.settings, "quest_premise_critic_shadow", False))


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS quest_premise (
    id                    BIGSERIAL   PRIMARY KEY,
    owner_scope           TEXT        NOT NULL DEFAULT '',
    centroid_emb          vector(384) NOT NULL,
    representative_text   TEXT        NOT NULL DEFAULT '',
    boundary_classes      JSONB       NOT NULL DEFAULT '[]'::jsonb,
    n_proposals           INT         NOT NULL DEFAULT 0,
    first_seen            TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_premise_check_at TIMESTAMPTZ,
    consecutive_unknown   INT         NOT NULL DEFAULT 0,
    verdict               TEXT,
    verdict_confidence    REAL,
    verdict_evidence      JSONB,
    verdict_at            TIMESTAMPTZ,
    updated_at            TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_quest_premise_rotation
    ON quest_premise (owner_scope, last_premise_check_at ASC NULLS FIRST);
CREATE TABLE IF NOT EXISTS quest_premise_observation (
    id            BIGSERIAL   PRIMARY KEY,
    proposal_id   TEXT        NOT NULL,
    premise_id    BIGINT      NOT NULL,
    owner_scope   TEXT,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (proposal_id)
);
CREATE INDEX IF NOT EXISTS idx_quest_premise_obs_premise ON quest_premise_observation (premise_id);
"""

_ACQUIRE_TIMEOUT = 2.0
_schema_ready: set[int] = set()


def _vec_literal(emb) -> str:
    """pgvector text form (``$n::vector``) — the codebase binds vectors as ``json.dumps(list)`` (asyncpg
    would send a raw list as an array, which pgvector rejects). Raises on an empty embedding."""
    seq = emb.tolist() if hasattr(emb, "tolist") else list(emb)
    if not seq:
        raise ValueError("empty embedding")
    return json.dumps(seq)


async def ensure_schema(pool) -> None:
    """Idempotent DDL (per pool). In production migration 076 provisions these, so this is a fast no-op."""
    key = id(pool)
    if key in _schema_ready:
        return
    async with pool.acquire(timeout=_ACQUIRE_TIMEOUT) as conn:
        await conn.execute(SCHEMA_SQL)
    _schema_ready.add(key)


async def assign_premise(
    pool, embedder, *, proposal_id: str, description: str, owner_scope: str | None,
    boundary_class: str | None = None, now: datetime | None = None,
) -> int | None:
    """Cluster a captured candidate's target DESCRIPTION into a premise (existing cluster if its centroid
    is >= ``goal_reinforce_similarity`` cosine, else a new one), map ``proposal_id`` → premise, and return
    the premise id. Reads/writes ONLY the two quest_premise* tables. Fail-open (→ None) and flag-gated.
    ``embedder.embed(text)`` supplies the vector (same seam goals.py uses). SYNCHRONOUS — the caller (the
    out-of-band Slice-2b scan) needs the id; this never runs on the 5s tick."""
    if not enabled():
        _counters["disabled_skips"] += 1
        return None
    text = (description or "").strip()
    if not text:
        _counters["no_description"] += 1    # F6: a candidate with no readable premise text is NOT a premise
        return None
    try:
        # Store the owner scope VERBATIM — the producer records candidates under effective_owner()
        # un-normalized, and the grounding queue queries with the same raw value, so stripping here would
        # store a cluster under a scope the queue can never match (codex R3 R2#6). Only None → ''.
        owner = owner_scope if owner_scope is not None else ""
        asof = now or datetime.now(timezone.utc)
        try:
            # P1#2: the embed is a synchronous (CPU/torch) call — run it off the event loop so a
            # ~100ms embed in the Slice-2b clustering pass can't delay the host's heartbeat tick.
            emb = await asyncio.to_thread(embedder.embed, text)
        except Exception as e:  # noqa: BLE001 — an embed failure must not break the substrate
            _counters["no_embedding"] += 1
            log.debug("quest premise: embed failed for proposal %s (ignored): %s", proposal_id, e)
            return None
        vec = _vec_literal(emb)
        thr = float(getattr(config.settings, "goal_reinforce_similarity", 0.85))
        await ensure_schema(pool)
        async with pool.acquire(timeout=_ACQUIRE_TIMEOUT) as conn:
            async with conn.transaction():
                # Serialize concurrent assigns of the SAME proposal (P2 #7): without this, two callers can
                # both see "no mapping, no cluster" and each create a cluster — one wins the observation
                # insert, the loser commits a zero-proposal orphan cluster. The xact-scoped advisory lock
                # makes the second caller wait, then fall through the idempotency short-circuit below. (The
                # grounding queue ALSO excludes zero-proposal clusters, so an orphan from any other path is
                # never probed.)
                await conn.execute("SELECT pg_advisory_xact_lock(hashtext($1))", f"{owner}:{proposal_id}")
                # IDEMPOTENCY short-circuit: a proposal maps to exactly one premise, first mapping wins. A
                # re-scan of the same proposal is a pure no-op (no cluster work, no n_proposals bump).
                prior = await conn.fetchval(
                    "SELECT premise_id FROM quest_premise_observation WHERE proposal_id = $1", proposal_id)
                if prior is not None:
                    return int(prior)
                # nearest existing cluster for this owner (cosine). `<=>` is cosine distance → sim = 1-dist.
                row = await conn.fetchrow(
                    """
                    SELECT id, 1 - (centroid_emb <=> $2::vector) AS sim
                    FROM quest_premise
                    WHERE owner_scope = $1
                    ORDER BY centroid_emb <=> $2::vector ASC
                    LIMIT 1
                    """, owner, vec)
                if row is not None and row["sim"] is not None and float(row["sim"]) >= thr:
                    premise_id = int(row["id"])
                    _counters["clustered_existing"] += 1
                else:
                    # new cluster, n_proposals=0 + empty boundary set — the bump below credits this proposal
                    # uniformly, so n_proposals counts DISTINCT mapped proposals (never idempotent re-maps).
                    premise_id = int(await conn.fetchval(
                        """
                        INSERT INTO quest_premise
                            (owner_scope, centroid_emb, representative_text, first_seen, updated_at)
                        VALUES ($1, $2::vector, $3, $4, $4)
                        RETURNING id
                        """, owner, vec, text[:2000], asof))  # Slice 2c: store fuller text so the outward
                        # probe sees any factual prerequisite past the old 500-char cap (clustering/embedding
                        # already use the FULL text, so a larger stored representative changes neither). The
                        # host probe additionally refuses NOT_CHECKABLE on a >=500-char (legacy) representative.
                    _counters["clustered_new"] += 1
                # the immutable proposal→premise map. ON CONFLICT guards a concurrent-insert race; the bump
                # fires ONLY when THIS call actually inserted the mapping (RETURNING id non-null).
                inserted = await conn.fetchval(
                    """
                    INSERT INTO quest_premise_observation (proposal_id, premise_id, owner_scope, created_at)
                    VALUES ($1, $2, $3, $4)
                    ON CONFLICT (proposal_id) DO NOTHING
                    RETURNING id
                    """, proposal_id, premise_id, owner or None, asof)
                if inserted is not None:
                    await conn.execute(
                        """
                        UPDATE quest_premise
                        SET n_proposals = n_proposals + 1, updated_at = $2,
                            boundary_classes = CASE
                                WHEN $3::text IS NULL OR boundary_classes ? $3 THEN boundary_classes
                                ELSE boundary_classes || to_jsonb($3::text) END
                        WHERE id = $1
                        """, premise_id, asof, boundary_class)
        return premise_id
    except Exception as e:  # noqa: BLE001 — the substrate must never raise into the caller
        _counters["errors"] += 1
        log.debug("quest premise: assign failed for proposal %s (ignored): %s", proposal_id, e)
        return None


async def premises_pending_grounding(
    pool, *, owner_scope: str | None = None, limit: int = 20,
    ttl_hours: int = 168, backoff_base_hours: int = 1, now: datetime | None = None,
) -> list[dict]:
    """The fair-rotation grounding queue: premises that need a (re)verdict — never grounded, OR a verdict
    older than ``ttl_hours`` (re-probe on expiry + record churn, not static re-serve) — excluding those
    still inside their exponential UNKNOWN backoff (base ``backoff_base_hours`` × 2^min(streak, cap)).
    Ordered ``last_premise_check_at ASC NULLS FIRST`` so one stuck premise can't starve newcomers. READ
    ONLY. Returns dicts the Slice-2b probe consumes. Fail-open → []."""
    if not enabled():                       # P2#8: substrate entrypoint is flag-gated (defense in depth)
        _counters["disabled_skips"] += 1
        return []
    try:
        asof = now or datetime.now(timezone.utc)
        await ensure_schema(pool)
        async with pool.acquire(timeout=_ACQUIRE_TIMEOUT) as conn:
            rows = await conn.fetch(
                """
                SELECT id, representative_text, boundary_classes, consecutive_unknown,
                       verdict, verdict_at, last_premise_check_at
                FROM quest_premise
                WHERE ($1::text IS NULL OR owner_scope = $1)
                  AND n_proposals > 0          -- P2 #7: never probe a zero-proposal orphan cluster
                  -- P2#6: an UNKNOWN is NOT a decisive verdict — it must stay eligible under the
                  -- exponential-backoff clause below, NOT be suppressed for ttl_hours (which would
                  -- defeat the backoff). Only a DECISIVE verdict gates on the TTL re-probe window.
                  AND (verdict IS NULL OR verdict = $7
                       OR verdict_at < $2::timestamptz - make_interval(hours => $3::int))
                  AND (last_premise_check_at IS NULL
                       OR last_premise_check_at < $2::timestamptz - make_interval(
                            hours => ($4::int * power(2, LEAST(consecutive_unknown, $5::int))::int)))
                ORDER BY last_premise_check_at ASC NULLS FIRST
                LIMIT $6::int
                """, owner_scope, asof, int(ttl_hours), int(backoff_base_hours),
                _BACKOFF_CAP, int(limit), V_UNKNOWN)
        return [dict(r) for r in rows]
    except Exception as e:  # noqa: BLE001
        _counters["errors"] += 1
        log.debug("quest premise: pending-grounding query failed (ignored): %s", e)
        return []


async def record_premise_verdict(
    pool, *, premise_id: int, verdict: str, confidence: float | None = None,
    evidence: dict | None = None, now: datetime | None = None,
) -> bool:
    """Write a grounding verdict onto the cluster + stamp the rotation cursor. UNKNOWN increments the
    backoff streak; any decisive verdict resets it. Writes ONLY quest_premise. Fail-open (→ False).
    (Slice 2a records the read-only corroboration verdicts; Slice 2b records the outward ones.)

    K1.1a PREMISE GIVE-UP (premise_giveup_enabled): when the incoming verdict is UNKNOWN and this makes the
    consecutive-UNKNOWN streak reach ``premise_giveup_attempts``, the EFFECTIVE verdict written is the
    decisive terminal PREMISE_ABANDONED instead of another UNKNOWN — the premise analogue of the hypothesis
    `unfalsified` terminal. The streak column still increments (it records how resistant the premise was and
    re-abandons immediately on any later UNKNOWN re-probe). When the give-up is off, the threshold is 0 and
    the terminal CASE never fires → byte-identical."""
    if not enabled():                       # P2#8: substrate entrypoint is flag-gated (defense in depth)
        _counters["disabled_skips"] += 1
        return False
    if verdict not in _VALID_VERDICTS:
        _counters["errors"] += 1
        log.debug("quest premise: refusing unknown verdict %r for premise %s", verdict, premise_id)
        return False
    giveup_at = _giveup_threshold()         # 0 when disabled → terminal CASE is inert (byte-identical)
    try:
        asof = now or datetime.now(timezone.utc)
        await ensure_schema(pool)
        async with pool.acquire(timeout=_ACQUIRE_TIMEOUT) as conn:
            # The effective verdict is computed in SQL from the row's CURRENT streak so it is atomic with the
            # increment: an UNKNOWN whose +1 streak reaches the (positive) give-up threshold is retired to
            # PREMISE_ABANDONED; everything else writes the probe verdict verbatim. RETURNING lets us tell an
            # abandonment from an ordinary UNKNOWN for the counter/log without a second read.
            row = await conn.fetchrow(
                """
                UPDATE quest_premise
                SET verdict = CASE
                        WHEN $2 = $6 AND $7::int > 0 AND consecutive_unknown + 1 >= $7::int THEN $8
                        ELSE $2 END,
                    verdict_confidence = $3, verdict_evidence = $4::jsonb,
                    verdict_at = $5, last_premise_check_at = $5, updated_at = $5,
                    consecutive_unknown = CASE WHEN $2 = $6 THEN consecutive_unknown + 1 ELSE 0 END
                WHERE id = $1
                RETURNING verdict, consecutive_unknown
                """, premise_id, verdict, confidence,
                json.dumps(evidence) if evidence is not None else None, asof,
                V_UNKNOWN, giveup_at, V_ABANDONED)
        ok = row is not None
        if ok:
            _counters["verdicts_recorded"] += 1
            if row["verdict"] == V_ABANDONED and verdict != V_ABANDONED:
                _counters["premises_abandoned"] += 1
                log.info("premise give-up: premise #%s retired to PREMISE_ABANDONED after %s consecutive "
                         "no-verdict groundings (threshold %s)", premise_id,
                         row["consecutive_unknown"], giveup_at)
        return ok
    except Exception as e:  # noqa: BLE001
        _counters["errors"] += 1
        log.debug("quest premise: record verdict failed for premise %s (ignored): %s", premise_id, e)
        return False
