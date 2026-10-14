"""Quest kernel K1.1a — premise-rejection ADMISSION gate (SHADOW → enforce).

The first enforcement slice of the commitment kernel, and the direct payoff of K0c. It CONSUMES the
grounded verdicts the premise critic (`quest_premise_critic`, K0c) wrote onto `quest_premise` clusters:
at `create_goal` (the sole insert, BEFORE dedup), look up whether the new goal's objective falls within a
premise cluster the critic has grounded to a SUPPRESSING terminal — ``PREMISE_FALSE`` (refuted) or
``PREMISE_ABANDONED`` (the K1.1a premise give-up: repeatedly ungroundable, see quest_premise_critic) — and
only then suppress the mint. That is the concrete result K0c was built for: the goals minted/reinforced on
a refuted or abandoned premise (the Spwig/DayyanJames GitHub-identity confab; an unachievable
"cryptographically verify the authorship" premise) never get created.

Deliberately NARROW — this is the admission half ONLY. It needs NO ``symbol_quests`` object, NO
``quest_id`` column, NO dedup rework, NO migration, NO CHECK constraint, so it is untouched by the
execution-authorization contracts (the hard, still-unsound V2.3 Contracts 1/2/3) and by the quest-identity
Contract-5 gaps. It is a pure read-only consult + an optional suppress.

Safety invariants (mirror the goal_close_gate shadow→enforce discipline):
  • ONLY a DECISIVE ``PREMISE_FALSE`` verdict on the NEAREST grounded cluster, within
    ``quest_premise_gate_similarity`` cosine, ever suppresses. Never UNKNOWN / TRUE_OPEN / unverdicted /
    below-threshold, and never when a nearer cluster carries a different verdict (so a goal that is
    actually about a TRUE/UNKNOWN premise is not collateral-suppressed).
  • READ-ONLY on the critic's tables — this module writes ONLY its own
    ``quest_premise_gate_observation`` shadow table; it never writes ``quest_premise`` / agent memory /
    the symbol graph.
  • FAIL-OPEN — any error (no embedder, DB hiccup, bad row) → admit the goal. A gate hiccup must never
    block a legitimate mint.
  • SHADOW first: ``quest_premise_gate_shadow`` records the would-suppress population without changing
    behaviour; ``quest_premise_gate_enforce`` (requires shadow) actually suppresses. Both off ⇒ no query,
    no write ⇒ byte-identical.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
from datetime import datetime, timezone

from . import config
from .quest_premise_critic import V_ABANDONED, V_FALSE

# The decisive verdicts that SUPPRESS a mint: a refuted premise (V_FALSE) and a repeatedly-ungroundable one
# retired by the premise give-up (V_ABANDONED, premise_giveup_enabled). Both are decisive "do not keep
# minting goals on this premise"; every other verdict (TRUE_OPEN / UNKNOWN / NOT_CHECKABLE / unverdicted)
# still ADMITS. V_ABANDONED simply never exists unless the give-up is armed, so this set is inert until then.
_SUPPRESS_VERDICTS = frozenset({V_FALSE, V_ABANDONED})

log = logging.getLogger(__name__)

_ACQUIRE_TIMEOUT = 2.0
_GATE_DEADLINE = 3.0     # whole-gate wall-clock budget — a stalled query/lock must fail OPEN (→ admit),
                         # not hang create_goal (codex P2 #2); pool.acquire's timeout bounds acquisition only
_schema_ready: set[int] = set()

_counters = {"evaluated": 0, "would_suppress": 0, "enforced_suppress": 0, "no_cluster": 0,
             "below_threshold": 0, "other_verdict": 0, "errors": 0, "disabled_skips": 0}


def counters() -> dict:
    return dict(_counters)


def shadow_enabled() -> bool:
    return bool(getattr(config.settings, "quest_premise_gate_shadow", False))


def enforce_enabled() -> bool:
    # enforce REQUIRES shadow (shadow is the measurement substrate; enforce is the behaviour change)
    return bool(getattr(config.settings, "quest_premise_gate_enforce", False)) and shadow_enabled()


def active() -> bool:
    """Shadow or enforce on — the gate does any work at all."""
    return shadow_enabled()


def _threshold() -> float:
    """The cosine suppression threshold. A non-finite or <=0 config value falls back to the clustering
    neighbourhood (goal_reinforce_similarity, itself finite-guarded) — a malformed knob (e.g. "nan") must
    NOT collapse the safety bar (codex P2 #1). Returned value is always finite and > 0."""
    try:
        thr = float(getattr(config.settings, "quest_premise_gate_similarity", 0.85))
    except (TypeError, ValueError):
        thr = 0.0
    if not math.isfinite(thr) or thr <= 0:
        try:
            thr = float(getattr(config.settings, "goal_reinforce_similarity", 0.85))
        except (TypeError, ValueError):
            thr = 0.85
        if not math.isfinite(thr) or thr <= 0:
            thr = 0.85
    return thr


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS quest_premise_gate_observation (
    id            BIGSERIAL   PRIMARY KEY,
    proposal_id   TEXT,
    premise_id    BIGINT,
    owner_scope   TEXT,
    objective     TEXT,
    source_type   TEXT,
    verdict       TEXT,
    similarity    REAL,
    would_suppress BOOLEAN    NOT NULL DEFAULT false,
    enforced      BOOLEAN     NOT NULL DEFAULT false,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_qpg_obs_created ON quest_premise_gate_observation (created_at);
CREATE INDEX IF NOT EXISTS idx_qpg_obs_premise ON quest_premise_gate_observation (premise_id);
"""


async def ensure_schema(pool) -> None:
    """Idempotent DDL (per pool). Migration 077 provisions this in production, so this is a fast no-op."""
    key = id(pool)
    if key in _schema_ready:
        return
    async with pool.acquire(timeout=_ACQUIRE_TIMEOUT) as conn:
        await conn.execute(SCHEMA_SQL)
    _schema_ready.add(key)


def _vec_literal(emb) -> str:
    seq = emb.tolist() if hasattr(emb, "tolist") else list(emb)
    if not seq:
        raise ValueError("empty embedding")
    return json.dumps(seq)


async def evaluate(
    pool, embedding, *, objective: str, owner_scope: str | None,
    source_type: str = "", proposal_id: str | None = None, now: datetime | None = None,
) -> dict | None:
    """Consult the grounded premise clusters for this goal's owner. If the NEAREST cluster is within the
    gate threshold AND its verdict is ``PREMISE_FALSE``, record a would-suppress observation and return a
    decision dict ``{would_suppress, enforced, verdict, premise_id, similarity}``; otherwise return None
    (admit). Records ONLY the would-suppress population (the actionable set); other outcomes bump counters.
    Read-only on ``quest_premise``. Fail-open → None. No-op (→ None) when the gate is inactive."""
    if not active():
        _counters["disabled_skips"] += 1
        return None
    thr = _threshold()
    if thr >= 1.0:                                # documented disable convention (codex P2 #3): >=1.0 off
        _counters["disabled_skips"] += 1
        return None
    try:
        _counters["evaluated"] += 1
        # Bound the WHOLE gate (schema + query + insert) on wall-clock, so a stalled query/lock fails OPEN
        # → admit, never hangs create_goal (codex P2 #2). pool.acquire's timeout covers acquisition only.
        return await asyncio.wait_for(
            _evaluate_inner(pool, embedding, objective=objective, owner_scope=owner_scope,
                            source_type=source_type, proposal_id=proposal_id, thr=thr, now=now),
            timeout=_GATE_DEADLINE)
    except asyncio.TimeoutError:
        _counters["errors"] += 1
        log.debug("quest premise gate: evaluate timed out (fail-open, admitting)")
        return None
    except Exception as e:  # noqa: BLE001 — the gate must NEVER block a mint on a hiccup
        _counters["errors"] += 1
        log.debug("quest premise gate: evaluate failed (fail-open, admitting): %s", e)
        return None


async def _evaluate_inner(pool, embedding, *, objective, owner_scope, source_type, proposal_id,
                          thr: float, now):
    vec = _vec_literal(embedding)
    owner = owner_scope if owner_scope is not None else ""
    await ensure_schema(pool)
    async with pool.acquire(timeout=_ACQUIRE_TIMEOUT) as conn:
        # The single NEAREST cluster for this owner — INCLUDING unverdicted ones. Suppress ONLY if that
        # nearest cluster is PREMISE_FALSE within threshold, so a goal closer to a TRUE / UNKNOWN / not-yet-
        # grounded premise is never collateral-suppressed by a farther FALSE cluster (codex qualification).
        row = await conn.fetchrow(
            """
            SELECT id, verdict, representative_text,
                   1 - (centroid_emb <=> $2::vector) AS sim
            FROM quest_premise
            WHERE owner_scope = $1
            ORDER BY centroid_emb <=> $2::vector ASC
            LIMIT 1
            """, owner, vec)
        if row is None:
            _counters["no_cluster"] += 1
            return None
        sim = float(row["sim"]) if row["sim"] is not None else float("nan")
        verdict = row["verdict"]
        if not math.isfinite(sim) or sim < thr:    # non-finite sim must ADMIT, not slip past `<` (P2 #1)
            _counters["below_threshold"] += 1
            return None
        if verdict not in _SUPPRESS_VERDICTS:       # nearest premise is TRUE/UNKNOWN/NOT_CHECKABLE/unverdicted
            # INVARIANT: ONLY a decisive SUPPRESSING verdict suppresses — a refuted PREMISE_FALSE or a
            # give-up PREMISE_ABANDONED (premise_giveup_enabled; a premise the critic repeatedly failed to
            # ground). Every other verdict admits — including the Slice-2c PREMISE_NOT_CHECKABLE (an
            # aspirational/internal premise is not refutable, so a goal near one is never collateral-
            # suppressed). V_ABANDONED is never produced unless the give-up is armed, so this is inert
            # (byte-identical to the FALSE-only gate) until then.
            _counters["other_verdict"] += 1
            return None
        premise_id = int(row["id"])
        enforced = enforce_enabled()
        asof = now or datetime.now(timezone.utc)
        await conn.execute(
            """
            INSERT INTO quest_premise_gate_observation
                (proposal_id, premise_id, owner_scope, objective, source_type,
                 verdict, similarity, would_suppress, enforced, created_at)
            VALUES ($1, $2, $3, $4, $5, $6, $7, true, $8, $9)
            """, proposal_id, premise_id, owner or None, (objective or "")[:500],
            source_type or None, verdict, sim, enforced, asof)
        _result = {"would_suppress": True, "enforced": enforced, "verdict": verdict,
                   "premise_id": premise_id, "similarity": sim,
                   "representative_text": row["representative_text"]}
    # Credit the suppression counters ONLY after the connection releases cleanly (codex P2 #4 tail): a
    # release/commit failure after the INSERT propagates to evaluate()'s except → fail-open admit, so a
    # counter must not already be claiming a suppression that the caller won't act on.
    _counters["would_suppress"] += 1
    if _result["enforced"]:
        _counters["enforced_suppress"] += 1
    return _result
