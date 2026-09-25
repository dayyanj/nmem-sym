"""Active Reflection (Integrated Agency, Phase 1) — the agent reflects on its OWN reasoning history and
accumulates grounded self-observations that (past a threshold) become part of its self-model.

Design: ``docs/integrated-agency-design.md``. This module is the STORE + the damping. The producer that
reads the reasoning record and calls an LLM to draft observations is wired from the bridge (KI-2).

The critical property (Michelle's "feedback explosion" risk): integration is EVIDENCE-ACCUMULATION,
never single-shot. A self-observation about the same (kind, subject) REINFORCES one row rather than
spawning duplicates; its ``strength`` rises with corroboration (EWMA toward 1) and DECAYS with time
since last reinforced (exp decay). Only observations whose strength crosses ``integrate_threshold`` are
surfaced as part of the self — so a one-off mistake stays "forming" and never rewrites the self, while a
durable, repeatedly-evidenced pattern does, gradually. This is the belief-accumulation math (hebbian
LTP + decay) applied to self-beliefs; the self has inertia by construction.
"""
from __future__ import annotations

import json
import logging
import math
import time

from nmem_sym import config

log = logging.getLogger(__name__)

SELF_OBSERVATIONS_TABLE_SQL = (
    "CREATE TABLE IF NOT EXISTS symbol_self_observations ("
    " owner_agent text NOT NULL,"
    " kind text NOT NULL,"                       # bias | contradiction | calibration | drift | strength | value
    " subject text NOT NULL,"                    # normalized key the corroboration dedups on
    " observation text NOT NULL,"                # the human-readable statement (latest phrasing)
    " strength double precision NOT NULL DEFAULT 0,"   # accumulated confidence [0,1] — grows/decays
    " evidence_count integer NOT NULL DEFAULT 0,"
    " evidence_refs jsonb NOT NULL DEFAULT '[]'::jsonb,"   # corroborating episode/prediction ids
    " status text NOT NULL DEFAULT 'forming',"   # forming | integrated (>= threshold)
    " first_seen double precision,"
    " last_reinforced double precision,"
    " created_at double precision NOT NULL DEFAULT 0,"
    " PRIMARY KEY (owner_agent, kind, subject))")

_VALID_KINDS = ("bias", "contradiction", "calibration", "drift", "strength", "value")

# Live (decayed) strength in SQL, so the hot-path read ORDERs/filters by CURRENT strength — a row that
# integrated once and faded must not win the window over a genuinely-live one (adversarial finding #1).
_LIVE_STRENGTH_SQL = "strength * exp(- GREATEST(0, ($%d - COALESCE(last_reinforced, $%d))) / $%d)"

# Create the table + hot-path index at most ONCE per process (per pool), mirroring the _maturity_loaded
# idiom — the per-turn CREATE/ALTER DDL is pure overhead and (for ALTER) takes an exclusive lock
# (finding #2/#3). Migration 048 schema-tracks the same DDL.
_ENSURED: set = set()


async def _ensure_table(pool) -> None:
    if id(pool) in _ENSURED:
        return
    await pool.execute(SELF_OBSERVATIONS_TABLE_SQL)
    await pool.execute(
        "CREATE INDEX IF NOT EXISTS idx_self_obs_integrated "
        "ON symbol_self_observations (owner_agent, last_reinforced DESC) WHERE status = 'integrated'")
    _ENSURED.add(id(pool))


def _decayed(strength: float, last_reinforced: float | None, now: float, tau_s: float) -> float:
    """Exponential decay of accumulated strength since it was last reinforced. Sparse (un-reinforced)
    observations fade; repeatedly-evidenced ones persist. tau = the decay time-constant."""
    if last_reinforced is None or tau_s <= 0 or strength <= 0:
        return max(0.0, strength)
    dt = max(0.0, now - float(last_reinforced))
    return max(0.0, strength * math.exp(-dt / tau_s))


async def record_self_observation(pool, owner_agent: str, kind: str, subject: str, observation: str,
                                  *, evidence_refs: list | None = None) -> dict | None:
    """Fold ONE drafted self-observation into the store with damping. Reinforces the existing (owner,
    kind, subject) row if present (decay-then-EWMA-toward-1, merge evidence, bump count), else seeds a
    new 'forming' row. Marks 'integrated' once strength >= the integrate threshold. Returns the row
    state {strength, status, evidence_count, newly_integrated} or None on failure. Fail-open."""
    kind = (kind or "").strip().lower()
    subject = (subject or "").strip()[:200]
    observation = (observation or "").strip()[:600]
    if kind not in _VALID_KINDS or not subject or not observation:
        return None
    alpha = float(config.settings.reflection_evidence_alpha)
    tau_s = float(config.settings.reflection_decay_tau_s)
    thresh = float(config.settings.reflection_integrate_threshold)
    refs = [str(r) for r in (evidence_refs or [])][:20]
    now = time.time()
    try:
        await _ensure_table(pool)
        row = await pool.fetchrow(
            "SELECT strength, evidence_count, evidence_refs, last_reinforced, status "
            "FROM symbol_self_observations WHERE owner_agent=$1 AND kind=$2 AND subject=$3",
            owner_agent, kind, subject)
    except Exception as e:  # noqa: BLE001
        log.debug("record_self_observation fetch failed: %s", e)
        return None
    was_integrated = bool(row and row["status"] == "integrated")
    if row is not None:
        prior = _decayed(float(row["strength"] or 0.0), row["last_reinforced"], now, tau_s)
        strength = prior + alpha * (1.0 - prior)        # EWMA toward 1 — each corroboration moves a fraction
        count = int(row["evidence_count"] or 0) + 1
        existing = row["evidence_refs"]
        existing = (json.loads(existing) if isinstance(existing, str) else existing) or []
        merged = list(dict.fromkeys([str(r) for r in existing] + refs))[:40]
    else:
        strength = alpha * 1.0                          # a lone observation seeds LOW (stays 'forming')
        count, merged = 1, refs
    # Integration needs BOTH strength past the threshold AND >= 2 corroborations — so a single
    # observation can NEVER rewrite the self even if alpha is misconfigured >= threshold (finding #5:
    # the hard guarantee of the anti-feedback-explosion property, independent of tuning).
    status = "integrated" if (strength >= thresh and count >= 2) else "forming"
    try:
        await pool.execute(
            "INSERT INTO symbol_self_observations"
            " (owner_agent, kind, subject, observation, strength, evidence_count, evidence_refs,"
            "  status, first_seen, last_reinforced, created_at)"
            " VALUES ($1,$2,$3,$4,$5,$6,$7::jsonb,$8,$9,$9,$9)"
            " ON CONFLICT (owner_agent, kind, subject) DO UPDATE SET"
            "  observation = EXCLUDED.observation, strength = EXCLUDED.strength,"
            "  evidence_count = EXCLUDED.evidence_count, evidence_refs = EXCLUDED.evidence_refs,"
            "  status = EXCLUDED.status, last_reinforced = EXCLUDED.last_reinforced",
            owner_agent, kind, subject, observation, round(strength, 4), count,
            json.dumps(merged), status, now)
    except Exception as e:  # noqa: BLE001
        log.debug("record_self_observation upsert failed: %s", e)
        return None
    return {"strength": round(strength, 4), "status": status, "evidence_count": count,
            "newly_integrated": status == "integrated" and not was_integrated}


async def recent_self_observations(pool, owner_agent: str, *, limit: int = 5) -> list[dict]:
    """The INTEGRATED self-observations for the boot-state readout — durable, corroborated patterns
    only, decay-applied so faded ones drop out. Ordered by live (decayed) strength. Read-only, fail-open.
    """
    tau_s = float(config.settings.reflection_decay_tau_s)
    thresh = float(config.settings.reflection_integrate_threshold)
    now = time.time()
    try:
        await _ensure_table(pool)
        # ORDER BY the LIVE (decayed) strength in SQL, so a faded-but-high-stored row can't crowd a
        # genuinely-live one out of the window (finding #1). Fetch a small liveness-ordered window.
        rows = await pool.fetch(
            "SELECT kind, subject, observation, strength, last_reinforced, evidence_count FROM "
            "symbol_self_observations WHERE owner_agent=$1 AND status='integrated' ORDER BY "
            + (_LIVE_STRENGTH_SQL % (2, 2, 3)) + " DESC LIMIT $4",
            owner_agent, now, tau_s, max(1, limit) * 4)
    except Exception as e:  # noqa: BLE001
        log.debug("recent_self_observations failed: %s", e)
        return []
    out = []
    for r in rows:
        live = _decayed(float(r["strength"] or 0.0), r["last_reinforced"], now, tau_s)
        if live >= thresh:                              # decay may have dropped it below integration
            out.append({"kind": r["kind"], "subject": r["subject"], "observation": r["observation"],
                        "strength": round(live, 3), "evidence_count": int(r["evidence_count"] or 0)})
    return out[:max(0, limit)]


async def prune_self_observations(pool, owner_agent: str, *, floor: float = 0.05) -> int:
    """Delete self-observations whose LIVE (decayed) strength has faded below a floor — bounds the table
    so the hot-path read stays cheap and the window stays live (adversarial finding #4: no unbounded
    growth). Called from the ~6-hourly reflection producer. Returns rows removed. Fail-open → 0."""
    tau_s = float(config.settings.reflection_decay_tau_s)
    now = time.time()
    try:
        await _ensure_table(pool)
        res = await pool.execute(
            "DELETE FROM symbol_self_observations WHERE owner_agent=$1 AND "
            + (_LIVE_STRENGTH_SQL % (2, 2, 3)) + " < $4", owner_agent, now, tau_s, float(floor))
        return int(res.split()[-1]) if isinstance(res, str) and res.split()[-1].isdigit() else 0
    except Exception as e:  # noqa: BLE001
        log.debug("prune_self_observations failed: %s", e)
        return 0
